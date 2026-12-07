#!/usr/bin/env python3
"""查看全局实验汇总总表的终端分析薄入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verilog_sft.registry import format_registry_table  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="查看 Verilog SFT 全局实验对比总表")
    parser.add_argument(
        "--registry-file",
        type=Path,
        default=REPO_ROOT / "registry/experiments.jsonl",
        help="全局实验总表 JSONL 路径",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        help="按分片过滤（smoke / dev / test / all，默认 dev）",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="按实验 ID 子串过滤",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default=None,
        help="按指定数值字段降序排序（如 pass_at_1_micro、unseen_pass_at_1）",
    )
    args = parser.parse_args()

    split_filter = None if args.split.lower() == "all" else args.split
    print(
        format_registry_table(
            args.registry_file,
            split_filter=split_filter,
            exp_filter=args.exp,
            sort_by=args.sort_by,
        )
    )


if __name__ == "__main__":
    main()
