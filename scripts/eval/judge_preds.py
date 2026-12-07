#!/usr/bin/env python3
"""纯离线 Verilog 补丁仿真评测薄入口（支持对任意预测文件评测或 --gold 真值自检）。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verilog_sft.metrics import (  # noqa: E402
    DEFAULT_PROBLEMS_JSON,
    DEFAULT_TESTCASES_DIR,
    run_patch_eval,
)


def _parse_ks(raw: str | None) -> list[int] | None:
    """解析逗号分隔的 k 值列表（如 '1,5'）。"""
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verilog 补丁离线仿真评测薄入口")
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--preds-file", type=Path, default=None)
    parser.add_argument(
        "--gold", action="store_true", help="直接评测数据集中真值补丁（用于端到端自检）"
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--details", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument(
        "--problems-json",
        type=Path,
        default=DEFAULT_PROBLEMS_JSON,
        help="题目元数据 problems.json 路径",
    )
    parser.add_argument(
        "--testcases-dir",
        type=Path,
        default=DEFAULT_TESTCASES_DIR,
        help="官方测试点目录路径",
    )
    parser.add_argument(
        "--pass-ks",
        type=str,
        default=None,
        help="指定要计算的 k 列表，如 '1,5'；留空则自动按采样数计算 @1 与 @n",
    )
    args = parser.parse_args()

    run_patch_eval(
        eval_file=args.eval_file,
        preds_file=args.preds_file,
        use_gold=args.gold,
        output_json=args.output,
        details_jsonl=args.details,
        workers=args.workers,
        problems_json=args.problems_json,
        testcases_dir=args.testcases_dir,
        pass_ks=_parse_ks(args.pass_ks),
    )


if __name__ == "__main__":
    main()
