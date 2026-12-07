#!/usr/bin/env python3
"""Verilog SFT 统一实验调度脚本（训练 -> 多 Checkpoint 推理 -> iverilog 仿真评测 -> W&B 与总表存档）。

设计原则：
  1. 配置驱动：读取 configs/exp/*.yaml（自动合并基础配置），所有超参均来自版本化 YAML；
  2. 严格硬件守卫：默认固定要求 A100 40GB（BF16 + 显存 >= 35GB），杜绝误分小卡静默降级；
  3. 不可变实验目录：每次实验独立存档于 <runs_root>/<exp_id>/，自动写入 manifest.json 与
     config_resolved.yaml，禁止无意覆盖已完成实验；
  4. 断点续训与幂等恢复：支持 --resume 自动识别最新 checkpoint 续训，并跳过已完成的推理与评测；
  5. 端到端自动闭环：训完后单次加载 vLLM 推理全部 epoch checkpoint，立刻调用 iverilog 评测，
     将每个 checkpoint 的 Apply@1 / Compile@1 / Pass@1 / Pass@5 同步到同一个 W&B Run 与全局总表。
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_verilog_patch import run_eval  # noqa: E402
from experiment_utils import (  # noqa: E402
    SPLIT_FILE_MAP,
    CheckpointTarget,
    append_registry_row,
    collect_dataset_hashes,
    collect_environment_info,
    discover_checkpoints,
    find_latest_checkpoint,
    format_registry_table,
    load_experiment_config,
    utc_now_iso,
    validate_eval_splits,
)


def check_gpu_hardware(hw_cfg: dict[str, Any]) -> dict[str, Any]:
    """核验当前 GPU 是否满足配置要求的精度与显存（默认严格要求 A100 40GB）。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 Colab 中切换至 A100 GPU 运行时。")

    props = torch.cuda.get_device_properties(0)
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(props.total_memory / 1e9, 2)
    gpu_info = {
        "name": props.name,
        "compute_capability": f"{cap_major}.{cap_minor}",
        "vram_gb": vram_gb,
        "device_count": torch.cuda.device_count(),
    }

    require_bf16 = bool(hw_cfg.get("require_bf16", True))
    min_vram_gb = float(hw_cfg.get("min_vram_gb", 35.0))

    if require_bf16 and cap_major < 8:
        raise RuntimeError(
            f"当前显卡 {props.name}（计算能力 {cap_major}.{cap_minor}）不支持原生 BF16，"
            "为确保消融实验口径严格一致，已中止运行。请更换为 A100 40GB。"
        )
    if vram_gb < min_vram_gb:
        raise RuntimeError(
            f"当前显卡 {props.name} 显存仅 {vram_gb} GB，低于本配置要求的 {min_vram_gb} GB（A100 40GB）。"
            "已中止运行，避免显存不足或降级配置污染对比实验。"
        )
    return gpu_info


def _is_training_finished(checkpoints_dir: Path, target_epochs: float) -> bool:
    """判断上次训练是否已经完整跑完目标 epoch，供 --resume 直接跳过训练进入推理评测。"""
    state_path = checkpoints_dir / "trainer_state.json"
    if not state_path.exists():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        done_epoch = float(state.get("epoch", 0.0))
        return done_epoch >= (target_epochs - 1e-3)
    except Exception:
        return False


def _stream_command(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None = None,
) -> None:
    """执行子进程命令并将输出实时打印到终端，同时可选写入日志文件。"""
    print(f"[cmd] {' '.join(cmd)}")
    log_f = open(log_path, "a", encoding="utf-8") if log_path is not None else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_f is not None:
                log_f.write(line)
                log_f.flush()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"命令执行失败（exit={ret}）: {' '.join(cmd)}")
    finally:
        if log_f is not None:
            log_f.close()


def _build_llamafactory_train_yaml(
    cfg: dict[str, Any],
    dataset_dir: Path,
    checkpoints_dir: Path,
    resume_ckpt: Path | None,
) -> dict[str, Any]:
    """根据合并后的实验配置生成 LLaMA-Factory 可直接执行的训练 YAML 字典。"""
    train_cfg = dict(cfg["train"])
    train_cfg["dataset_dir"] = str(dataset_dir)
    train_cfg["output_dir"] = str(checkpoints_dir)
    train_cfg["run_name"] = cfg["exp_id"]
    train_cfg["overwrite_output_dir"] = True
    if resume_ckpt is not None:
        train_cfg["resume_from_checkpoint"] = str(resume_ckpt)
    else:
        train_cfg.pop("resume_from_checkpoint", None)
    return train_cfg


def _build_registry_row(
    cfg: dict[str, Any],
    target: CheckpointTarget,
    split: str,
    summary: dict[str, Any],
    run_dir: Path,
    wandb_run_id: str,
) -> dict[str, Any]:
    """从单次评测结果摘要提取结构化指标，组成全局总表的一行记录。"""
    ov = summary["overall"]
    by_sub = summary.get("by_eval_subset", {})
    seen = by_sub.get("seen", {})
    unseen = by_sub.get("unseen", {})
    train_cfg = cfg.get("train", {})
    infer_cfg = cfg.get("infer", {})

    eff_bs = (
        int(train_cfg.get("per_device_train_batch_size", 0))
        * int(train_cfg.get("gradient_accumulation_steps", 0))
        if cfg.get("mode") == "sft"
        else None
    )

    return {
        "ts": utc_now_iso(),
        "exp_id": cfg["exp_id"],
        "mode": cfg["mode"],
        "description": cfg.get("description", ""),
        "model": train_cfg.get("model_name_or_path"),
        "dataset": train_cfg.get("dataset") if cfg.get("mode") == "sft" else "NONE",
        "lora_rank": train_cfg.get("lora_rank") if cfg.get("mode") == "sft" else None,
        "effective_bs": eff_bs,
        "learning_rate": train_cfg.get("learning_rate") if cfg.get("mode") == "sft" else None,
        "checkpoint": target.tag,
        "step": target.step,
        "epoch": target.epoch,
        "split": split,
        "n_samples": infer_cfg.get("n"),
        "temperature": infer_cfg.get("temperature"),
        "apply_at_1": ov.get("apply_at_k", {}).get("@1"),
        "compile_at_1": ov.get("compile_at_k", {}).get("@1"),
        "pass_at_1_micro": ov.get("pass_at_k_micro", {}).get("@1"),
        "pass_at_5_micro": ov.get("pass_at_k_micro", {}).get("@5"),
        "pass_at_1_macro": ov.get("pass_at_k_macro", {}).get("@1"),
        "pass_at_5_macro": ov.get("pass_at_k_macro", {}).get("@5"),
        "seen_pass_at_1": seen.get("pass_at_k_micro", {}).get("@1"),
        "seen_pass_at_5": seen.get("pass_at_k_micro", {}).get("@5"),
        "unseen_pass_at_1": unseen.get("pass_at_k_micro", {}).get("@1"),
        "unseen_pass_at_5": unseen.get("pass_at_k_micro", {}).get("@5"),
        "truncation_rate": ov.get("truncation_rate"),
        "over_edit_rate_passed": ov.get("edit_on_passed", {}).get("over_edit_rate"),
        "median_lines_passed": ov.get("edit_on_passed", {}).get("median_lines_changed"),
        "wandb_run_id": wandb_run_id,
        "run_dir": str(run_dir),
    }


def _log_eval_to_wandb(
    cfg: dict[str, Any],
    wandb_run_id: str,
    registry_rows: list[dict[str, Any]],
) -> None:
    """将各 checkpoint 的 iverilog 评测指标与最优汇总写入同一个 W&B Run。"""
    if not registry_rows:
        return
    try:
        import wandb
    except ImportError:
        print("[wandb] 未安装 wandb，跳过上报评测指标。")
        return

    tracking_cfg = cfg.get("tracking", {})
    project = tracking_cfg.get("wandb_project", "verilog-sft")
    tags = list(tracking_cfg.get("wandb_tags", []))

    run = wandb.init(
        project=project,
        id=wandb_run_id,
        name=cfg["exp_id"],
        resume="allow",
        tags=tags,
        config={
            "exp_id": cfg["exp_id"],
            "mode": cfg["mode"],
            "train": cfg.get("train", {}),
            "infer": cfg.get("infer", {}),
        },
        reinit=True,
    )

    columns = [
        "checkpoint",
        "epoch",
        "step",
        "split",
        "apply_at_1",
        "compile_at_1",
        "pass_at_1_micro",
        "pass_at_5_micro",
        "pass_at_1_macro",
        "seen_pass_at_1",
        "unseen_pass_at_1",
        "truncation_rate",
        "over_edit_rate_passed",
    ]
    table_data = [[r.get(c) for c in columns] for r in registry_rows]
    run.log({"eval/summary_table": wandb.Table(columns=columns, data=table_data)})

    # 按 checkpoint 写入可绘制趋势曲线的标量指标
    for idx, r in enumerate(registry_rows, 1):
        sp = r["split"]
        prefix = f"eval_{sp}"
        payload = {
            f"{prefix}/checkpoint_idx": idx,
            f"{prefix}/epoch": r["epoch"] if r["epoch"] is not None else 0.0,
            f"{prefix}/apply_at_1": r["apply_at_1"],
            f"{prefix}/compile_at_1": r["compile_at_1"],
            f"{prefix}/pass_at_1_micro": r["pass_at_1_micro"],
            f"{prefix}/pass_at_5_micro": r["pass_at_5_micro"],
            f"{prefix}/pass_at_1_macro": r["pass_at_1_macro"],
            f"{prefix}/seen_pass_at_1": r["seen_pass_at_1"],
            f"{prefix}/unseen_pass_at_1": r["unseen_pass_at_1"],
            f"{prefix}/truncation_rate": r["truncation_rate"],
        }
        run.log({k: v for k, v in payload.items() if v is not None})

    # 以 dev 集 Pass@1 (micro) 选出本轮最优 checkpoint 记入 W&B Summary
    dev_rows = [r for r in registry_rows if r["split"] == "dev"]
    if dev_rows:
        best = max(dev_rows, key=lambda x: float(x.get("pass_at_1_micro") or -1.0))
        run.summary["best/checkpoint"] = best["checkpoint"]
        run.summary["best/epoch"] = best["epoch"]
        run.summary["best/dev_pass_at_1_micro"] = best["pass_at_1_micro"]
        run.summary["best/dev_pass_at_5_micro"] = best["pass_at_5_micro"]
        run.summary["best/dev_pass_at_1_macro"] = best["pass_at_1_macro"]
        run.summary["best/dev_seen_pass_at_1"] = best["seen_pass_at_1"]
        run.summary["best/dev_unseen_pass_at_1"] = best["unseen_pass_at_1"]
        run.summary["best/dev_apply_at_1"] = best["apply_at_1"]
        run.summary["best/dev_compile_at_1"] = best["compile_at_1"]

    run.finish()


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """执行完整单次实验流程：核验 -> 存档清单 -> 训练 -> 推理 -> 仿真评测 -> 汇总。"""
    t_all = time.time()
    cfg = load_experiment_config(args.config)
    exp_id: str = args.exp_id or cfg["exp_id"]
    cfg["exp_id"] = exp_id
    mode: str = cfg["mode"]
    assert mode in {"zeroshot", "sft"}, f"不支持的 mode: {mode}"

    eval_splits = validate_eval_splits(
        args.splits if args.splits else cfg["infer"]["eval_splits"],
        allow_test_eval=args.allow_test_eval,
    )
    cfg["infer"]["eval_splits"] = eval_splits

    # 1. 硬件与评测依赖前置检查（早失败，不白耗算力）
    gpu_info: dict[str, Any] | None = None
    if not args.skip_gpu_check:
        gpu_info = check_gpu_hardware(cfg.get("hardware", {}))
        print(
            f"[gpu] 硬件核验通过: {gpu_info['name']} | "
            f"CC={gpu_info['compute_capability']} | VRAM={gpu_info['vram_gb']} GB"
        )

    if not args.skip_eval:
        if shutil.which("iverilog") is None:
            raise RuntimeError(
                "未找到 iverilog 命令，请先安装（Colab 执行: apt-get -qq install -y iverilog）。"
            )
        problems_json = args.eval_assets_dir / "problems.json"
        testcases_dir = args.eval_assets_dir / "testcases"
        if not problems_json.exists() or not testcases_dir.exists():
            raise FileNotFoundError(
                f"评测资产不完整，请确认 {problems_json} 与 {testcases_dir} 存在。"
            )

    # 2. 创建不可变实验目录并防误覆盖
    run_dir = args.runs_root / exp_id
    checkpoints_dir = run_dir / "checkpoints"
    preds_dir = run_dir / "preds"
    eval_dir = run_dir / "eval"
    manifest_path = run_dir / "manifest.json"

    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            prev_manifest.get("status") == "completed"
            and not args.resume
            and not args.force
        ):
            raise FileExistsError(
                f"实验目录 {run_dir} 已标记为 completed，为保护历史存档拒绝覆盖。"
                "如需断点补跑请加 --resume，确认覆盖请加 --force，或换新的 exp_id。"
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 复用已有 wandb_run_id 以便断点续跑和评测结果归入同一条 W&B 记录
    wandb_run_id = prev_manifest.get("wandb_run_id") or secrets.token_hex(4)

    # 保存最终合并后的配置快照
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "exp_id": exp_id,
        "mode": mode,
        "description": cfg.get("description", ""),
        "status": "running",
        "started_at": prev_manifest.get("started_at") or utc_now_iso(),
        "updated_at": utc_now_iso(),
        "config_source": str(args.config),
        "wandb_project": cfg.get("tracking", {}).get("wandb_project", "verilog-sft"),
        "wandb_run_id": wandb_run_id,
        "gpu": gpu_info,
        "environment": collect_environment_info(REPO_ROOT, args.llamafactory_dir),
        "dataset_hashes": collect_dataset_hashes(args.dataset_dir),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. 执行 SFT 训练阶段
    if mode == "sft" and not args.skip_train:
        target_epochs = float(cfg["train"].get("num_train_epochs", 3.0))
        if args.resume and _is_training_finished(checkpoints_dir, target_epochs):
            print(
                f"[train] 检测到 {checkpoints_dir} 已完成 {target_epochs} 个 epoch，直接跳过训练进入推理与评测。"
            )
        else:
            resume_ckpt = (
                find_latest_checkpoint(checkpoints_dir) if args.resume else None
            )
            if resume_ckpt is not None:
                print(f"[train] 检测到历史断点，将从 {resume_ckpt.name} 继续训练。")
            lf_yaml = _build_llamafactory_train_yaml(
                cfg, args.dataset_dir, checkpoints_dir, resume_ckpt
            )
            lf_yaml_path = run_dir / "train_llamafactory.yaml"
            lf_yaml_path.write_text(
                yaml.safe_dump(lf_yaml, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )

            train_env = os.environ.copy()
            tracking_cfg = cfg.get("tracking", {})
            train_env["WANDB_PROJECT"] = tracking_cfg.get("wandb_project", "verilog-sft")
            train_env["WANDB_NAME"] = exp_id
            train_env["WANDB_RUN_ID"] = wandb_run_id
            train_env["WANDB_RESUME"] = "allow"
            if tracking_cfg.get("wandb_tags"):
                train_env["WANDB_TAGS"] = ",".join(tracking_cfg["wandb_tags"])

            _stream_command(
                ["llamafactory-cli", "train", str(lf_yaml_path)],
                cwd=args.llamafactory_dir if args.llamafactory_dir.exists() else REPO_ROOT,
                env=train_env,
                log_path=run_dir / "train.log",
            )

    # 4. 收集待评测目标（零样本基座 或 全部 epoch checkpoint）
    if mode == "zeroshot":
        targets = [CheckpointTarget(tag="zeroshot", adapter_path=None, step=0, epoch=0.0)]
    else:
        targets = discover_checkpoints(checkpoints_dir)
        if not targets:
            raise RuntimeError(f"未在 {checkpoints_dir} 中找到任何 LoRA checkpoint！")
    print(
        f"[targets] 待推理与评测目标 ({len(targets)} 个): "
        + ", ".join(t.tag for t in targets)
    )

    # 5. 单次启动 vLLM 子进程，一次性连续推理全部 checkpoint × split
    infer_cfg = cfg["infer"]
    model_name = cfg["train"]["model_name_or_path"]
    if not args.skip_infer:
        infer_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/infer_vllm.py"),
            "--model-name-or-path",
            model_name,
            "--dataset-dir",
            str(args.dataset_dir),
            "--splits",
            *eval_splits,
            "--output-dir",
            str(preds_dir),
            "--max-model-len",
            str(infer_cfg["max_model_len"]),
            "--max-new-tokens",
            str(infer_cfg["max_new_tokens"]),
            "--max-lora-rank",
            str(infer_cfg["max_lora_rank"]),
            "--gpu-memory-utilization",
            str(infer_cfg["gpu_memory_utilization"]),
            "--temperature",
            str(infer_cfg["temperature"]),
            "--top-p",
            str(infer_cfg["top_p"]),
            "--top-k",
            str(infer_cfg["top_k"]),
            "--min-p",
            str(infer_cfg["min_p"]),
            "--n",
            str(infer_cfg["n"]),
            "--seed",
            str(infer_cfg["seed"]),
            "--batch-size",
            str(infer_cfg["batch_size"]),
        ]
        if args.allow_test_eval:
            infer_cmd.append("--allow-test-eval")
        if args.force:
            infer_cmd.append("--overwrite")
        for t in targets:
            spec = f"{t.tag}={t.adapter_path}" if t.adapter_path is not None else t.tag
            infer_cmd.extend(["--target", spec])

        _stream_command(
            infer_cmd,
            cwd=REPO_ROOT,
            env=os.environ.copy(),
            log_path=run_dir / "infer.log",
        )

    # 6. 逐个 checkpoint × split 执行 iverilog 仿真评测并写入总表与 W&B
    registry_rows: list[dict[str, Any]] = []
    if not args.skip_eval:
        eval_cfg = cfg.get("eval", {})
        pass_ks = [int(k) for k in eval_cfg.get("pass_ks", [1, 5])]
        workers = int(args.eval_workers or eval_cfg.get("workers", 8))
        problems_json = args.eval_assets_dir / "problems.json"
        testcases_dir = args.eval_assets_dir / "testcases"

        for t in targets:
            for sp in eval_splits:
                pred_file = preds_dir / f"{t.tag}_{sp}.jsonl"
                out_json = eval_dir / f"{t.tag}_{sp}.json"
                details_jsonl = eval_dir / f"{t.tag}_{sp}_details.jsonl"

                if out_json.exists() and not args.force:
                    print(f"[eval] 复用已有评测结果: {out_json.name}")
                    summary = json.loads(out_json.read_text(encoding="utf-8"))
                else:
                    print(f"\n[eval] === 评测 {t.tag} / {sp} ===")
                    summary = run_eval(
                        eval_file=args.dataset_dir / SPLIT_FILE_MAP[sp],
                        preds_file=pred_file,
                        use_gold=False,
                        output_json=out_json,
                        details_jsonl=details_jsonl,
                        workers=workers,
                        problems_json=problems_json,
                        testcases_dir=testcases_dir,
                        pass_ks=pass_ks,
                    )

                row = _build_registry_row(
                    cfg=cfg,
                    target=t,
                    split=sp,
                    summary=summary,
                    run_dir=run_dir,
                    wandb_run_id=wandb_run_id,
                )
                append_registry_row(args.registry_file, row)
                registry_rows.append(row)

        if not args.no_wandb:
            _log_eval_to_wandb(cfg, wandb_run_id, registry_rows)

    # 7. 更新清单并输出对比总表
    dev_rows = [r for r in registry_rows if r["split"] == "dev"]
    best_dev = (
        max(dev_rows, key=lambda x: float(x.get("pass_at_1_micro") or -1.0))
        if dev_rows
        else None
    )
    manifest["status"] = "completed"
    manifest["finished_at"] = utc_now_iso()
    manifest["updated_at"] = manifest["finished_at"]
    manifest["total_elapsed_sec"] = round(time.time() - t_all, 2)
    manifest["checkpoints_evaluated"] = [t.tag for t in targets]
    manifest["best_dev_checkpoint"] = (
        {
            "checkpoint": best_dev["checkpoint"],
            "epoch": best_dev["epoch"],
            "pass_at_1_micro": best_dev["pass_at_1_micro"],
            "pass_at_5_micro": best_dev["pass_at_5_micro"],
            "pass_at_1_macro": best_dev["pass_at_1_macro"],
            "unseen_pass_at_1": best_dev["unseen_pass_at_1"],
        }
        if best_dev
        else None
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n================ 历史实验汇总对比（dev） ================")
    print(format_registry_table(args.registry_file, split_filter="dev"))
    print("=========================================================\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verilog SFT 统一实验调度脚本（训练 + 推理 + 仿真评测 + W&B 存档）"
    )
    parser.add_argument("--config", type=Path, required=True, help="实验 YAML 路径")
    parser.add_argument("--exp-id", type=str, default=None, help="可选覆盖实验编号")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="解压后的训练/评测数据目录")
    parser.add_argument(
        "--eval-assets-dir",
        type=Path,
        default=REPO_ROOT / "data/verilog",
        help="包含 problems.json 与 testcases/ 的评测资产目录",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=REPO_ROOT / "runs",
        help="实验独立存档根目录（Colab 指向 Google Drive）",
    )
    parser.add_argument(
        "--registry-file",
        type=Path,
        default=REPO_ROOT / "registry/experiments.jsonl",
        help="全局实验汇总总表路径",
    )
    parser.add_argument(
        "--llamafactory-dir",
        type=Path,
        default=Path("/content/LLaMA-Factory"),
        help="LLaMA-Factory 本地源码目录（用于记录 commit 哈希）",
    )
    parser.add_argument("--splits", nargs="+", default=None, help="可选覆盖要评测的分片")
    parser.add_argument("--eval-workers", type=int, default=None, help="覆盖 iverilog 并行进程数")
    parser.add_argument("--resume", action="store_true", help="断点续跑（复用已有 checkpoint 与已完成预测/评测）")
    parser.add_argument("--force", action="store_true", help="强制重跑并覆盖当前 exp_id 的预测与评测")
    parser.add_argument("--skip-train", action="store_true", help="跳过训练，直接跑推理与评测")
    parser.add_argument("--skip-infer", action="store_true", help="跳过推理，直接对已有预测跑评测")
    parser.add_argument("--skip-eval", action="store_true", help="跳过 iverilog 仿真评测")
    parser.add_argument("--skip-gpu-check", action="store_true", help="跳过 A100 40GB 显卡守卫检查")
    parser.add_argument("--no-wandb", action="store_true", help="本次评测结果不上报 W&B")
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="显式授权评测 test.jsonl（仅用于最终定稿模型）",
    )
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
