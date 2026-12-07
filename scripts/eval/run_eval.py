#!/usr/bin/env python3
"""Verilog 模型评测薄入口（vLLM 推理 -> iverilog 仿真判题 -> 总表 -> W&B 独立 Eval Run）。

设计特点：
  1. 与训练彻底解耦：可对任意零样本基座或已完成训练的 `<runs_root>/<exp_id>/checkpoints` 运行；
  2. 每次评测独立隔离存档于 `runs/<exp_id>/evals/<eval_tag>/`（含 `preds/`、`reports/`、
     `config_resolved.yaml`、`eval_manifest.json`、`infer.log`），同一模型换提示词或采样温度互不覆盖；
  3. 支持 `--set infer.temperature=0 --set infer.n=1` 点号覆写与 `--dry-run` 预检；
  4. W&B 上报为 `group=exp_id` + `job_type="eval"` 的独立 Run，包含多维度标量、
     失败原因分布、推理吞吐、Checkpoint 汇总表及默认 30 条分层抽样案例表；
  5. 失败时自动把 `eval_manifest.json` 标记为 `failed` 并记录出错阶段与异常信息。
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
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
    SPLIT_FILE_MAP,
    apply_config_overrides,
    build_eval_tag,
    load_experiment_config,
    validate_eval_splits,
    validate_experiment_config,
)
from verilog_sft.metrics import build_registry_row, run_patch_eval  # noqa: E402
from verilog_sft.prompt import DEFAULT_PROMPT_FILE, load_prompt_template  # noqa: E402
from verilog_sft.registry import append_registry_row, format_registry_table  # noqa: E402
from verilog_sft.runtime import (  # noqa: E402
    CheckpointTarget,
    check_gpu_hardware,
    collect_dataset_hashes,
    collect_environment_info,
    discover_checkpoints,
    stream_command,
    utc_now_iso,
    write_json_atomic,
)
from verilog_sft.wandb_logger import EvalArtifactBundle, log_eval_to_wandb  # noqa: E402


def _resolve_eval_targets(
    mode: str,
    checkpoints_dir: Path,
    selected_tags: list[str] | None = None,
) -> list[CheckpointTarget]:
    """根据实验模式与可选筛选列表确定待评测的 checkpoint 目标。"""
    if mode == "zeroshot":
        targets = [
            CheckpointTarget(tag="zeroshot", adapter_path=None, step=0, epoch=0.0)
        ]
    else:
        targets = discover_checkpoints(checkpoints_dir)
        if not targets:
            raise RuntimeError(
                f"未在 {checkpoints_dir} 中找到任何 LoRA checkpoint！请先运行 scripts/train/sft_train.py。"
            )
    if selected_tags:
        wanted = set(selected_tags)
        filtered = [t for t in targets if t.tag in wanted]
        missing = sorted(wanted - {t.tag for t in filtered})
        if missing:
            raise ValueError(
                f"未找到指定的 checkpoint 标签 {missing}，当前可用: {[t.tag for t in targets]}"
            )
        targets = filtered
    return targets


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """执行完整评测流程：配置核验 -> 隔离目录 -> vLLM 推理 -> iverilog 仿真 -> 总表与 W&B。"""
    t_all = time.time()
    cfg = load_experiment_config(args.config)
    cfg = apply_config_overrides(cfg, args.overrides)
    if args.exp_id:
        cfg["exp_id"] = args.exp_id

    eval_splits = validate_eval_splits(
        args.splits if args.splits else cfg["infer"]["eval_splits"],
        allow_test_eval=args.allow_test_eval,
    )
    cfg["infer"]["eval_splits"] = eval_splits
    validate_experiment_config(cfg, stage="eval")

    exp_id: str = cfg["exp_id"]
    mode: str = cfg["mode"]

    # 加载提示词模板（命令行 --prompt-file 优先于 YAML / --set）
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

    eval_tag = build_eval_tag(
        prompt_tpl.prompt_id,
        cfg["infer"],
        explicit_tag=args.eval_tag,
    )

    run_dir = args.runs_root / exp_id
    checkpoints_dir = args.checkpoints_dir or (run_dir / "checkpoints")
    eval_root = run_dir / "evals" / eval_tag
    preds_dir = eval_root / "preds"
    reports_dir = eval_root / "reports"
    manifest_path = eval_root / "eval_manifest.json"
    resolved_cfg_path = eval_root / "config_resolved.yaml"

    print(
        f"[eval] exp_id={exp_id} | mode={mode} | eval_tag={eval_tag} | "
        f"splits={eval_splits} | prompt={prompt_tpl.prompt_id} ({prompt_tpl.sha256[:12]})"
    )

    if args.dry_run:
        available_targets = (
            ["zeroshot"]
            if mode == "zeroshot"
            else [t.tag for t in discover_checkpoints(checkpoints_dir)]
        )
        print("\n========== [DRY-RUN] 评测配置校验通过 ==========")
        print(f"exp_id           : {exp_id}")
        print(f"eval_tag         : {eval_tag}")
        print(f"eval_root        : {eval_root}")
        print(f"checkpoints_dir  : {checkpoints_dir}")
        print(f"available_targets: {available_targets}")
        print(f"splits           : {eval_splits}")
        print(f"infer_cfg        : {cfg['infer']}")
        print(f"eval_cfg         : {cfg.get('eval', {})}")
        print("================================================\n")
        return {
            "status": "dry_run",
            "exp_id": exp_id,
            "eval_tag": eval_tag,
            "eval_root": str(eval_root),
            "config": cfg,
        }

    # 1. 前置环境核验
    gpu_info: dict[str, Any] | None = None
    if not args.skip_infer and not args.skip_gpu_check:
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

    # 2. 扫描待评测目标
    targets = _resolve_eval_targets(mode, checkpoints_dir, args.targets)
    print(
        f"[targets] 待评测目标 ({len(targets)} 个): "
        + ", ".join(t.tag for t in targets)
    )

    # 3. 检查该 eval_tag 是否已完成，防止误覆盖历史评测结果
    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            prev_manifest.get("status") == "completed"
            and not args.resume
            and not args.force
        ):
            raise FileExistsError(
                f"评测目录 {eval_root} 已标记为 completed，为保护历史评测拒绝覆盖。"
                "如需补跑未完成分片请加 --resume，确认覆写请加 --force，或换新的 --eval-tag。"
            )

    eval_root.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    wandb_run_id = prev_manifest.get("wandb_run_id") or secrets.token_hex(4)
    resolved_cfg_path.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    dataset_hashes = collect_dataset_hashes(args.dataset_dir)
    manifest: dict[str, Any] = {
        "exp_id": exp_id,
        "eval_tag": eval_tag,
        "stage": "eval",
        "mode": mode,
        "description": cfg.get("description", ""),
        "status": "running",
        "current_step": "init",
        "started_at": prev_manifest.get("started_at") or utc_now_iso(),
        "updated_at": utc_now_iso(),
        "config_source": str(args.config),
        "cli_overrides": list(args.overrides or []),
        "eval_splits": eval_splits,
        "targets": [t.tag for t in targets],
        "prompt": {
            "prompt_id": prompt_tpl.prompt_id,
            "prompt_file": prompt_rel,
            "prompt_sha256": prompt_tpl.sha256,
        },
        "wandb_project": cfg.get("tracking", {}).get("wandb_project", "verilog-sft"),
        "wandb_group": exp_id,
        "wandb_job_type": "eval",
        "wandb_run_id": wandb_run_id,
        "gpu": gpu_info,
        "environment": collect_environment_info(REPO_ROOT),
        "dataset_hashes": dataset_hashes,
    }
    write_json_atomic(manifest_path, manifest)

    current_step = "infer"
    try:
        # 4. 单次启动 vLLM 子进程，直接从 config_resolved.yaml 读取推理超参
        if not args.skip_infer:
            manifest["current_step"] = "infer"
            manifest["updated_at"] = utc_now_iso()
            write_json_atomic(manifest_path, manifest)

            infer_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts/eval/infer_vllm.py"),
                "--config",
                str(resolved_cfg_path),
                "--dataset-dir",
                str(args.dataset_dir),
                "--output-dir",
                str(preds_dir),
            ]
            if args.allow_test_eval:
                infer_cmd.append("--allow-test-eval")
            if args.force:
                infer_cmd.append("--overwrite")
            for t in targets:
                spec = (
                    f"{t.tag}={t.adapter_path}"
                    if t.adapter_path is not None
                    else t.tag
                )
                infer_cmd.extend(["--target", spec])

            stream_command(
                infer_cmd,
                cwd=REPO_ROOT,
                env=os.environ.copy(),
                log_path=eval_root / "infer.log",
            )

        # 5. 逐个 checkpoint × split 执行 iverilog 仿真评测并写入总表与 W&B
        bundles: list[EvalArtifactBundle] = []
        if not args.skip_eval:
            current_step = "judge"
            manifest["current_step"] = "judge"
            manifest["updated_at"] = utc_now_iso()
            write_json_atomic(manifest_path, manifest)

            eval_cfg = cfg.get("eval", {})
            pass_ks = [int(k) for k in eval_cfg.get("pass_ks", [1, 5])]
            workers = int(args.eval_workers or eval_cfg.get("workers", 8))
            sample_cases_limit = int(eval_cfg.get("wandb_sample_cases", 30))
            problems_json = args.eval_assets_dir / "problems.json"
            testcases_dir = args.eval_assets_dir / "testcases"

            for t in targets:
                for sp in eval_splits:
                    pred_file = preds_dir / f"{t.tag}_{sp}.jsonl"
                    meta_file = pred_file.with_suffix(".meta.json")
                    out_json = reports_dir / f"{t.tag}_{sp}.json"
                    details_jsonl = reports_dir / f"{t.tag}_{sp}_details.jsonl"

                    infer_meta = (
                        json.loads(meta_file.read_text(encoding="utf-8"))
                        if meta_file.exists()
                        else None
                    )

                    can_reuse_eval = (
                        out_json.exists()
                        and not args.force
                        and (
                            not pred_file.exists()
                            or out_json.stat().st_mtime >= pred_file.stat().st_mtime
                        )
                    )
                    if can_reuse_eval:
                        print(f"[eval] 复用已有仿真报告: {out_json.name}")
                        summary = json.loads(out_json.read_text(encoding="utf-8"))
                    else:
                        print(f"\n[eval] === 仿真评测 {t.tag} / {sp} ===")
                        summary = run_patch_eval(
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

                    row = build_registry_row(
                        cfg=cfg,
                        eval_tag=eval_tag,
                        target=t,
                        split=sp,
                        summary=summary,
                        eval_dir=eval_root,
                        wandb_run_id=wandb_run_id,
                        prompt_tpl=prompt_tpl,
                        infer_meta=infer_meta,
                    )
                    append_registry_row(args.registry_file, row)
                    bundles.append(
                        EvalArtifactBundle(
                            row=row,
                            summary=summary,
                            infer_meta=infer_meta,
                            details_jsonl=details_jsonl,
                            preds_jsonl=pred_file,
                        )
                    )

            if not args.no_wandb:
                current_step = "wandb_eval"
                manifest["current_step"] = "wandb_eval"
                manifest["updated_at"] = utc_now_iso()
                write_json_atomic(manifest_path, manifest)
                log_eval_to_wandb(
                    cfg,
                    eval_tag=eval_tag,
                    wandb_run_id=wandb_run_id,
                    bundles=bundles,
                    dataset_hashes=dataset_hashes,
                    sample_cases_limit=sample_cases_limit,
                )

        # 6. 收尾更新清单并输出对比总表
        primary_rows = [b.row for b in bundles if b.row["split"] == "dev"] or [
            b.row for b in bundles
        ]
        best_row = (
            max(
                primary_rows,
                key=lambda x: float(x.get("pass_at_1_micro") or -1.0),
            )
            if primary_rows
            else None
        )

        manifest["status"] = "completed"
        manifest["current_step"] = "done"
        manifest["finished_at"] = utc_now_iso()
        manifest["updated_at"] = manifest["finished_at"]
        manifest["total_elapsed_sec"] = round(time.time() - t_all, 2)
        manifest["best_checkpoint"] = (
            {
                "split": best_row["split"],
                "checkpoint": best_row["checkpoint"],
                "epoch": best_row["epoch"],
                "pass_at_1_micro": best_row["pass_at_1_micro"],
                "pass_at_5_micro": best_row["pass_at_5_micro"],
                "pass_at_1_macro": best_row["pass_at_1_macro"],
                "unseen_pass_at_1": best_row["unseen_pass_at_1"],
            }
            if best_row
            else None
        )
        manifest.pop("error", None)
        manifest.pop("failed_stage", None)
        write_json_atomic(manifest_path, manifest)

        table_split = "dev" if "dev" in eval_splits else eval_splits[0]
        print(f"\n================ 历史实验汇总对比（{table_split}） ================")
        print(format_registry_table(args.registry_file, split_filter=table_split))
        print("=========================================================\n")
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
        description="Verilog 统一评测薄入口（vLLM 推理 + iverilog 仿真 + 总表 + W&B 独立 Eval Run）"
    )
    parser.add_argument("--config", type=Path, required=True, help="实验 YAML 路径")
    parser.add_argument("--exp-id", type=str, default=None, help="可选覆盖实验编号")
    parser.add_argument(
        "--eval-tag",
        type=str,
        default=None,
        help="本次评测标签（留空则自动按 prompt_id 与采样参数生成，用于隔离不同评测配置）",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="命令行点号覆盖任意配置字段，可多次传入（如 --set infer.temperature=0 --set infer.n=1）",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="可选覆盖提示词 YAML 配置路径",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, required=True, help="解压后的评测数据目录"
    )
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
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="可选覆盖待扫描的 checkpoints 目录（默认 <runs_root>/<exp_id>/checkpoints）",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="可选仅评测指定 checkpoint 标签（如 ckpt_ep3_step729）",
    )
    parser.add_argument(
        "--registry-file",
        type=Path,
        default=REPO_ROOT / "registry/experiments.jsonl",
        help="全局实验汇总总表路径",
    )
    parser.add_argument("--splits", nargs="+", default=None, help="可选覆盖要评测的分片")
    parser.add_argument(
        "--eval-workers", type=int, default=None, help="覆盖 iverilog 并行进程数"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅做配置合并、字段校验与路径预览，不启动推理或仿真",
    )
    parser.add_argument(
        "--resume", action="store_true", help="断点补跑（跳过该 eval_tag 下已完成的预测与仿真）"
    )
    parser.add_argument(
        "--force", action="store_true", help="强制覆写当前 eval_tag 的预测与仿真结果"
    )
    parser.add_argument(
        "--skip-infer", action="store_true", help="跳过推理，直接对已有预测文件跑仿真评测"
    )
    parser.add_argument(
        "--skip-eval", action="store_true", help="跳过 iverilog 仿真评测，仅跑推理"
    )
    parser.add_argument(
        "--skip-gpu-check", action="store_true", help="跳过 A100 40GB 显卡守卫检查"
    )
    parser.add_argument(
        "--no-wandb", action="store_true", help="本次评测结果不上报 W&B"
    )
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="显式授权评测 test.jsonl（仅用于最终定稿模型）",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
