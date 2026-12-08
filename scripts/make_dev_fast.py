#!/usr/bin/env python3
"""从 Clean V1 的 dev.jsonl 中按 (eval_subset, error_type, problem_id) 分层抽样生成 250 条快测集 dev_fast.jsonl。

设计原则：
  1. 固定随机种子（默认 seed=42），完全可复现；
  2. 严格保持 dev 集原有的 seen/unseen 比例、WA/CE/TLE 错误类型比例，并覆盖 dev 中全部题目；
  3. 输出保存到 data/cleaned/v2_clean_v1/dev_fast.jsonl，并在同目录记录抽样统计 dev_fast_meta.json。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "data/cleaned/v2_clean_v1"


def stratified_sample_dev_fast(
    rows: list[dict[str, Any]],
    target_size: int = 250,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """按 (eval_subset, error_type, problem_id) 比例分层抽样，同时确保每道题至少入选 1 条。"""
    if target_size >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    n_total = len(rows)

    # 先按 (eval_subset, error_type) 确定各层精确配额（保证最大余数法总和精确等于 target_size）
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (str(r.get("eval_subset", "seen")), str(r.get("error_type", "WA")))
        by_stratum[key].append(r)

    raw_quotas: dict[tuple[str, str], float] = {
        k: len(v) * target_size / n_total for k, v in by_stratum.items()
    }
    quotas: dict[tuple[str, str], int] = {
        k: max(1, int(q)) if len(by_stratum[k]) > 0 else 0
        for k, q in raw_quotas.items()
    }
    diff = target_size - sum(quotas.values())
    if diff > 0:
        order = sorted(
            by_stratum.keys(),
            key=lambda k: (raw_quotas[k] - int(raw_quotas[k]), k),
            reverse=True,
        )
        for k in order[:diff]:
            quotas[k] += 1
    elif diff < 0:
        order = sorted(
            [k for k in by_stratum.keys() if quotas[k] > 1],
            key=lambda k: (raw_quotas[k] - int(raw_quotas[k]), k),
        )
        for k in order[: -diff]:
            quotas[k] -= 1

    # 在每个层内按 problem_id 轮转均衡抽样，保证全题覆盖且各题比例自然贴合原分布
    selected: list[dict[str, Any]] = []
    for key in sorted(by_stratum.keys()):
        q = quotas[key]
        grp = list(by_stratum[key])
        by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in grp:
            by_pid[int(r["problem_id"])].append(r)

        for pid in sorted(by_pid.keys()):
            by_pid[pid].sort(key=lambda x: str(x["pair_id"]))
            rng.shuffle(by_pid[pid])

        # 先按题大小比例分配层内配额；若层内题目数 <= q，则每题至少给 1 条
        pids = sorted(by_pid.keys())
        if len(pids) <= q:
            pid_raw = {p: len(by_pid[p]) * q / len(grp) for p in pids}
            pid_q = {p: max(1, int(pid_raw[p])) for p in pids}
            pdiff = q - sum(pid_q.values())
            if pdiff > 0:
                porder = sorted(
                    pids,
                    key=lambda p: (pid_raw[p] - int(pid_raw[p]), len(by_pid[p]), p),
                    reverse=True,
                )
                for p in porder:
                    if pdiff == 0:
                        break
                    if pid_q[p] < len(by_pid[p]):
                        pid_q[p] += 1
                        pdiff -= 1
            elif pdiff < 0:
                porder = sorted(
                    [p for p in pids if pid_q[p] > 1],
                    key=lambda p: (pid_raw[p] - int(pid_raw[p]), -len(by_pid[p]), p),
                )
                for p in porder:
                    if pdiff == 0:
                        break
                    pid_q[p] -= 1
                    pdiff += 1
            for p in pids:
                selected.extend(by_pid[p][: pid_q[p]])
        else:
            # 极稀缺层（如 TLE）：按题轮抽直到凑满 q
            rng.shuffle(pids)
            for p in pids[:q]:
                selected.append(by_pid[p][0])

    # 按原始 dev 顺序稳定排序，便于后续对齐和复查
    selected_ids = {r["pair_id"] for r in selected}
    ordered = [r for r in rows if r["pair_id"] in selected_ids]
    assert len(ordered) == target_size, f"期望 {target_size} 条，实际 {len(ordered)} 条"
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 250 条分层快测集 dev_fast.jsonl")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dev_path = args.dataset_dir / "dev.jsonl"
    out_path = args.dataset_dir / "dev_fast.jsonl"
    meta_path = args.dataset_dir / "dev_fast_meta.json"

    rows = [
        json.loads(line)
        for line in dev_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sampled = stratified_sample_dev_fast(rows, target_size=args.size, seed=args.seed)

    with open(out_path, "w", encoding="utf-8") as wf:
        for r in sampled:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    dev_pids = {int(r["problem_id"]) for r in rows}
    fast_pids = {int(r["problem_id"]) for r in sampled}
    meta = {
        "source": str(dev_path),
        "output": str(out_path),
        "seed": args.seed,
        "target_size": args.size,
        "actual_size": len(sampled),
        "unique_problems": len(fast_pids),
        "dev_unique_problems": len(dev_pids),
        "missing_problems": sorted(dev_pids - fast_pids),
        "by_eval_subset": dict(Counter(r.get("eval_subset", "all") for r in sampled)),
        "by_error_type": dict(Counter(r.get("error_type", "UNKNOWN") for r in sampled)),
        "by_stratum": {
            f"{sub}_{err}": cnt
            for (sub, err), cnt in sorted(
                Counter(
                    (r.get("eval_subset", "all"), r.get("error_type", "UNKNOWN"))
                    for r in sampled
                ).items()
            )
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
