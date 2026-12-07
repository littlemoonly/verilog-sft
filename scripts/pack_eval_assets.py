#!/usr/bin/env python3
"""打包 Colab 端闭环评测所需的只读资产（eval_assets.zip）。

仅收集目标数据集（默认 data/cleaned/v2_clean_v1）中 smoke / dev / test 实际引用到的
problem_id 对应测试点目录与 problems.json，最小化上传 Google Drive 的体积。
打包产物位于 data/cleaned/eval_assets.zip（已被 .gitignore 忽略，严禁提交到 GitHub）。
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def collect_required_problem_ids(dataset_dir: Path, splits: list[str]) -> set[int]:
    """扫描指定分片 JSONL，提取所有涉及到的 problem_id 集合。"""
    pids: set[int] = set()
    for fn in splits:
        p = dataset_dir / fn
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                pids.add(int(row["problem_id"]))
    return pids


def pack_eval_assets(
    dataset_dir: Path,
    problems_json: Path,
    testcases_dir: Path,
    output_zip: Path,
    splits: list[str],
) -> dict[str, int | float | str]:
    """将 problems.json（按需裁剪）与对应测试点打包到 eval_assets.zip。"""
    assert problems_json.exists(), f"未找到 {problems_json}"
    assert testcases_dir.exists(), f"未找到 {testcases_dir}"

    pids = collect_required_problem_ids(dataset_dir, splits)
    assert pids, f"未在 {dataset_dir} 的 {splits} 中找到任何 problem_id"

    all_problems = json.loads(problems_json.read_text(encoding="utf-8"))
    if isinstance(all_problems, list):
        filtered_problems = [
            item for item in all_problems if int(item["id"]) in pids
        ]
    elif isinstance(all_problems, dict):
        filtered_problems = {
            k: v for k, v in all_problems.items() if int(k) in pids
        }
    else:
        filtered_problems = all_problems

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tc_files = 0
    missing_pids: list[int] = []

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "eval_assets/problems.json",
            json.dumps(filtered_problems, ensure_ascii=False, indent=2),
        )
        for pid in sorted(pids):
            pdir = testcases_dir / str(pid)
            if not pdir.exists():
                missing_pids.append(pid)
                continue
            for file_path in sorted(pdir.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(testcases_dir)
                    zf.write(file_path, arcname=f"eval_assets/testcases/{rel.as_posix()}")
                    tc_files += 1

    size_mb = round(output_zip.stat().st_size / (1024 * 1024), 2)
    summary = {
        "output_zip": str(output_zip),
        "problem_count": len(pids),
        "missing_problem_count": len(missing_pids),
        "testcase_files": tc_files,
        "size_mb": size_mb,
    }
    print(
        f"[pack_eval_assets] 完成: {output_zip} ({size_mb} MB) | "
        f"题目数={len(pids)} | 测试点文件数={tc_files} | 缺失题数={len(missing_pids)}"
    )
    if missing_pids:
        print(f"  [警告] 以下 problem_id 缺少测试点目录: {missing_pids}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 Colab 闭环评测所需测试点资产")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "data/cleaned/v2_clean_v1",
    )
    parser.add_argument(
        "--problems-json",
        type=Path,
        default=REPO_ROOT / "data/verilog/problems.json",
    )
    parser.add_argument(
        "--testcases-dir",
        type=Path,
        default=REPO_ROOT / "data/verilog/testcases",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/cleaned/eval_assets.zip",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["smoke_test.jsonl", "dev.jsonl", "test.jsonl"],
    )
    args = parser.parse_args()
    pack_eval_assets(
        dataset_dir=args.dataset_dir,
        problems_json=args.problems_json,
        testcases_dir=args.testcases_dir,
        output_zip=args.output,
        splits=args.splits,
    )


if __name__ == "__main__":
    main()
