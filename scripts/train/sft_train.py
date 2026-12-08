#!/usr/bin/env python3
"""SFT 训练薄入口脚本（调用 LLaMA-Factory 执行 LoRA 微调并存档训练清单）。

核心特性：
  1. 配置驱动 + 命令行点号覆写：`--set train.learning_rate=5e-5 --set train.lora_rank=32`；
  2. 支持 `--dry-run`：仅做配置合并、必填项校验、提示词指纹核验与目录打印，不占用 GPU；
  3. 断点续训与防误覆盖：支持 `--resume` 接续最新 checkpoint，已完成实验默认拒绝覆写；
  4. 失败留痕：任一阶段报错均会将 `train_manifest.json` 标记为 `failed` 并记录错误摘要；
  5. W&B 按 `group=exp_id` + `job_type=train` 独立上报，训练结束后自动补写汇总信息；
  6. 可选 `--prune-optimizer`：训练完整结束后清理 checkpoint 中的大型优化器状态文件。
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verilog_sft.config import (  # noqa: E402
    apply_config_overrides,
    load_experiment_config,
    validate_experiment_config,
)
from verilog_sft.prompt import DEFAULT_PROMPT_FILE, load_prompt_template  # noqa: E402
from verilog_sft.runtime import (  # noqa: E402
    check_gpu_hardware,
    collect_dataset_hashes,
    collect_environment_info,
    discover_checkpoints,
    find_latest_checkpoint,
    is_training_finished,
    prune_optimizer_states,
    read_trainer_summary,
    stream_command,
    utc_now_iso,
    write_json_atomic,
)
from verilog_sft.wandb_logger import (  # noqa: E402
    build_train_wandb_env,
    log_train_summary_to_wandb,
)


def build_llamafactory_train_yaml(
    cfg: dict[str, Any],
    dataset_dir: Path,
    checkpoints_dir: Path,
    resume_ckpt: Path | None,
    *,
    no_wandb: bool = False,
) -> dict[str, Any]:
    """根据合并后的实验配置生成 LLaMA-Factory 可直接执行的训练 YAML 字典。"""
    train_cfg = dict(cfg["train"])
    train_cfg["dataset_dir"] = str(dataset_dir)
    train_cfg["output_dir"] = str(checkpoints_dir)
    train_cfg["run_name"] = f"{cfg['exp_id']}/train"
    train_cfg["overwrite_output_dir"] = True
    if train_cfg.get("finetuning_type") == "full":
        for k in ("lora_rank", "lora_alpha", "lora_dropout", "lora_target"):
            train_cfg.pop(k, None)
    if no_wandb:
        train_cfg["report_to"] = "none"
    if resume_ckpt is not None:
        train_cfg["resume_from_checkpoint"] = str(resume_ckpt)
    else:
        train_cfg.pop("resume_from_checkpoint", None)
    return train_cfg


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """执行单次 SFT 训练流程（配置校验 -> 存档 -> LLaMA-Factory 训练 -> 汇总与可选清理）。"""
    t_all = time.time()
    cfg = load_experiment_config(args.config)
    cfg = apply_config_overrides(cfg, args.overrides)
    if args.exp_id:
        cfg["exp_id"] = args.exp_id
    validate_experiment_config(cfg, stage="train")

    exp_id: str = cfg["exp_id"]
    prompt_ref = (
        args.prompt_file
        or cfg.get("prompt", {}).get("prompt_file")
        or DEFAULT_PROMPT_FILE
    )
    prompt_tpl = load_prompt_template(prompt_ref)
    try:
        prompt_rel = str(prompt_tpl.source_path.relative_to(REPO_ROOT))
    except ValueError:
        prompt_rel = str(prompt_tpl.source_path)

    cfg.setdefault("prompt", {})
    cfg["prompt"]["prompt_file"] = prompt_rel
    cfg["prompt"]["prompt_id"] = prompt_tpl.prompt_id
    cfg["prompt"]["prompt_sha256"] = prompt_tpl.sha256
    print(
        f"[prompt] 提示词配置: {prompt_tpl.prompt_id} "
        f"({prompt_rel}, sha256={prompt_tpl.sha256[:12]})"
    )

    # 强制核验数据集打包时的提示词指纹，防止训练集和后续推理模板不一致
    pack_meta_path = args.dataset_dir / "pack_meta.json"
    if pack_meta_path.exists():
        pack_meta = json.loads(pack_meta_path.read_text(encoding="utf-8"))
        packed_sha = pack_meta.get("prompt_sha256")
        if packed_sha and packed_sha != prompt_tpl.sha256:
            raise ValueError(
                f"提示词不一致：数据集 {args.dataset_dir} 打包使用的是 "
                f"{pack_meta.get('prompt_id')} ({packed_sha[:12]})，"
                f"但当前配置为 {prompt_tpl.prompt_id} ({prompt_tpl.sha256[:12]})。"
                "请先用同一份 --prompt-file 重新打包数据集后再启动训练！"
            )

    run_dir = args.runs_root / exp_id
    checkpoints_dir = run_dir / "checkpoints"
    manifest_path = run_dir / "train_manifest.json"

    if args.dry_run:
        resume_ckpt = (
            find_latest_checkpoint(checkpoints_dir) if args.resume else None
        )
        lf_yaml = build_llamafactory_train_yaml(
            cfg,
            args.dataset_dir,
            checkpoints_dir,
            resume_ckpt,
            no_wandb=args.no_wandb,
        )
        print("\n========== [DRY-RUN] 训练配置校验通过 ==========")
        print(f"exp_id         : {exp_id}")
        print(f"run_dir        : {run_dir}")
        print(f"dataset_dir    : {args.dataset_dir}")
        print(f"resume_ckpt    : {resume_ckpt or 'NONE'}")
        print(f"prune_optimizer: {args.prune_optimizer}")
        print("--- 即将生成的 LLaMA-Factory YAML ---")
        print(yaml.safe_dump(lf_yaml, allow_unicode=True, sort_keys=False))
        print("================================================\n")
        return {
            "status": "dry_run",
            "exp_id": exp_id,
            "run_dir": str(run_dir),
            "config": cfg,
            "llamafactory_yaml": lf_yaml,
        }

    # 1. 硬件守卫检查（早失败，避免白跑）
    gpu_info: dict[str, Any] | None = None
    if not args.skip_gpu_check:
        gpu_info = check_gpu_hardware(cfg.get("hardware", {}))
        print(
            f"[gpu] 硬件核验通过: {gpu_info['name']} | "
            f"CC={gpu_info['compute_capability']} | VRAM={gpu_info['vram_gb']} GB"
        )

    # 2. 检查防覆盖保护与复用旧清单
    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            prev_manifest.get("status") == "completed"
            and not args.resume
            and not args.force
        ):
            raise FileExistsError(
                f"训练目录 {run_dir} 已标记为 completed，为保护历史权重拒绝覆盖。"
                "如需断点续训请加 --resume，确认重训请加 --force，或更换 --exp-id。"
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    wandb_run_id = prev_manifest.get("wandb_run_id") or secrets.token_hex(4)

    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    dataset_hashes = collect_dataset_hashes(args.dataset_dir)
    manifest: dict[str, Any] = {
        "exp_id": exp_id,
        "stage": "train",
        "mode": cfg["mode"],
        "description": cfg.get("description", ""),
        "status": "running",
        "current_step": "init",
        "started_at": prev_manifest.get("started_at") or utc_now_iso(),
        "updated_at": utc_now_iso(),
        "config_source": str(args.config),
        "cli_overrides": list(args.overrides or []),
        "prompt": {
            "prompt_id": prompt_tpl.prompt_id,
            "prompt_file": prompt_rel,
            "prompt_sha256": prompt_tpl.sha256,
        },
        "wandb_project": cfg.get("tracking", {}).get("wandb_project", "verilog-sft"),
        "wandb_group": exp_id,
        "wandb_job_type": "train",
        "wandb_run_id": wandb_run_id,
        "gpu": gpu_info,
        "environment": collect_environment_info(REPO_ROOT, args.llamafactory_dir),
        "dataset_hashes": dataset_hashes,
    }
    write_json_atomic(manifest_path, manifest)

    current_step = "train"
    try:
        target_epochs = float(cfg["train"]["num_train_epochs"])
        if args.resume and is_training_finished(checkpoints_dir, target_epochs):
            print(
                f"[train] 检测到 {checkpoints_dir} 已完整跑完 {target_epochs} 个 epoch，跳过训练。"
            )
        else:
            resume_ckpt = (
                find_latest_checkpoint(checkpoints_dir) if args.resume else None
            )
            if resume_ckpt is not None:
                print(f"[train] 检测到历史断点，将从 {resume_ckpt.name} 继续训练。")

            lf_yaml = build_llamafactory_train_yaml(
                cfg,
                args.dataset_dir,
                checkpoints_dir,
                resume_ckpt,
                no_wandb=args.no_wandb,
            )
            lf_yaml_path = run_dir / "train_llamafactory.yaml"
            lf_yaml_path.write_text(
                yaml.safe_dump(lf_yaml, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )

            train_env = build_train_wandb_env(
                os.environ, cfg, wandb_run_id, disabled=args.no_wandb
            )
            manifest["current_step"] = "llamafactory_train"
            manifest["updated_at"] = utc_now_iso()
            write_json_atomic(manifest_path, manifest)

            stream_command(
                ["llamafactory-cli", "train", str(lf_yaml_path)],
                cwd=args.llamafactory_dir
                if args.llamafactory_dir.exists()
                else REPO_ROOT,
                env=train_env,
                log_path=run_dir / "train.log",
            )

        current_step = "post_train"
        targets = discover_checkpoints(checkpoints_dir)
        ckpt_tags = [t.tag for t in targets]
        train_summary = read_trainer_summary(checkpoints_dir)

        prune_info: dict[str, Any] | None = None
        if args.prune_optimizer:
            prune_info = prune_optimizer_states(checkpoints_dir)
            print(
                f"[train] 已清理优化器状态文件 {prune_info['removed_count']} 个，"
                f"释放空间 {prune_info['freed_mb']} MB。"
            )

        elapsed_sec = round(time.time() - t_all, 2)
        if not args.no_wandb:
            current_step = "wandb_summary"
            log_train_summary_to_wandb(
                cfg,
                wandb_run_id,
                train_summary=train_summary,
                checkpoints=ckpt_tags,
                dataset_hashes=dataset_hashes,
                elapsed_sec=elapsed_sec,
            )

        manifest["status"] = "completed"
        manifest["current_step"] = "done"
        manifest["finished_at"] = utc_now_iso()
        manifest["updated_at"] = manifest["finished_at"]
        manifest["total_elapsed_sec"] = elapsed_sec
        manifest["checkpoints"] = ckpt_tags
        manifest["train_summary"] = train_summary
        if prune_info is not None:
            manifest["optimizer_pruned"] = prune_info
        manifest.pop("error", None)
        manifest.pop("failed_stage", None)
        write_json_atomic(manifest_path, manifest)

        print(
            f"\n[train] 训练全部完成: exp_id={exp_id} | 耗时={elapsed_sec}s | "
            f"产出 checkpoint ({len(ckpt_tags)} 个): {', '.join(ckpt_tags)}\n"
        )
        return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failed_stage"] = current_step
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["updated_at"] = utc_now_iso()
        manifest["total_elapsed_sec"] = round(time.time() - t_all, 2)
        write_json_atomic(manifest_path, manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verilog SFT 训练薄入口（配置合并 + 覆写 + LLaMA-Factory 训练 + W&B 存档）"
    )
    parser.add_argument("--config", type=Path, required=True, help="实验 YAML 路径")
    parser.add_argument("--exp-id", type=str, default=None, help="可选覆盖实验编号")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="命令行点号覆盖任意配置字段，可多次传入（如 --set train.learning_rate=5e-5）",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="可选覆盖提示词 YAML 配置路径",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, required=True, help="解压后的训练数据目录"
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=REPO_ROOT / "runs",
        help="实验独立存档根目录（Colab 指向 Google Drive）",
    )
    parser.add_argument(
        "--llamafactory-dir",
        type=Path,
        default=Path("/content/LLaMA-Factory"),
        help="LLaMA-Factory 本地源码目录（用于记录 commit 哈希）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅做配置合并、字段校验与参数打印，不启动 GPU 训练",
    )
    parser.add_argument(
        "--resume", action="store_true", help="断点续训（自动从最新 checkpoint 继续）"
    )
    parser.add_argument(
        "--force", action="store_true", help="强制覆盖已完成实验目录并重新训练"
    )
    parser.add_argument(
        "--prune-optimizer",
        action="store_true",
        help="训练完整结束后清理 checkpoint 中的 optimizer.pt 等大型优化器状态文件",
    )
    parser.add_argument(
        "--skip-gpu-check", action="store_true", help="跳过 A100 40GB 显卡守卫检查"
    )
    parser.add_argument(
        "--no-wandb", action="store_true", help="本次训练不上报 W&B"
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_train(args)


if __name__ == "__main__":
    main()
