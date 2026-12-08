#!/usr/bin/env python3
"""基于 vLLM 的单次加载多 Checkpoint 批量推理薄入口。

支持两种用法：
  1. 推荐：直接传入 `--config <config_resolved.yaml>`，自动读取全部模型、提示词与采样参数；
  2. 独立调用：通过命令行直接传 `--model-name-or-path`、采样参数与 `--target`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verilog_sft.infer import (  # noqa: E402
    infer_kwargs_from_config,
    parse_target_spec,
    run_vllm_batch_inference,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 vLLM 的单次加载多 Checkpoint 批量推理薄入口"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="合并后的实验配置 YAML（如 evals/<eval_tag>/config_resolved.yaml）；传入后自动读取推理参数",
    )
    parser.add_argument("--model-name-or-path", type=str, default=None)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument(
        "--target",
        action="append",
        required=True,
        help="推理目标，可重复传入：'zeroshot' 或 'ckpt_ep1=/path/to/checkpoint'",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-test-eval", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-lora-rank", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prompt-file", type=Path, default=None)
    return parser


def resolve_infer_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """合并 --config 与显式 CLI 参数，命令行显式传入的值优先级更高。"""
    kwargs: dict[str, Any] = {
        "model_name_or_path": None,
        "splits": ["dev"],
        "max_model_len": 5632,
        "max_new_tokens": 1536,
        "max_lora_rank": 64,
        "gpu_memory_utilization": 0.88,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "n": 5,
        "seed": 42,
        "batch_size": 256,
        "prompt_file": None,
        "enable_thinking": None,
    }
    if args.config is not None:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        kwargs.update(infer_kwargs_from_config(cfg))

    cli_overrides = {
        "model_name_or_path": args.model_name_or_path,
        "splits": args.splits,
        "max_model_len": args.max_model_len,
        "max_new_tokens": args.max_new_tokens,
        "max_lora_rank": args.max_lora_rank,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "n": args.n,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "prompt_file": args.prompt_file,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            kwargs[k] = v

    if not kwargs["model_name_or_path"]:
        raise ValueError("必须通过 --config 或 --model-name-or-path 指定模型名称或路径。")
    return kwargs


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    kwargs = resolve_infer_kwargs(args)
    targets = [parse_target_spec(spec) for spec in args.target]
    run_vllm_batch_inference(
        dataset_dir=args.dataset_dir,
        targets=targets,
        output_dir=args.output_dir,
        allow_test_eval=args.allow_test_eval,
        overwrite=args.overwrite,
        **kwargs,
    )


if __name__ == "__main__":
    main()
