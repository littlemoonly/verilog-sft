#!/usr/bin/env python3
"""V2 流水线第一步：用 9 条明确代码规则（E01–E09）对纯 Verilog 数据做第一轮自动过滤。

输入：
  - data/cleaned/cache/s2_exec_verified.jsonl（仅筛选 domain == "verilog"，共 24,906 条）

输出：
  - data/cleaned/cache/v2_s1_code_eval.jsonl（仅保存通过全部 9 条规则的样本，附带 v2_s1_meta）
  - data/cleaned/audit/v2/step1_code_eval.json（结构化统计与抽样）
  - data/cleaned/audit/v2/step1_code_eval.md（可读摘要报告）

说明：
  - 每条样本均完整执行 E01–E09 全部 9 条规则且不短路；
  - 独立生成 V2 报告，不再依赖已停用的旧版 scripts/audit_utils.py。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evals.verilog_code_evals import ALL_RULES, evaluate_record  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "data/cleaned/cache/s2_exec_verified.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data/cleaned/cache/v2_s1_code_eval.jsonl"
DEFAULT_AUDIT_DIR = REPO_ROOT / "data/cleaned/audit/v2"


class _Reservoir:
    """固定容量蓄水池抽样器：流式扫描全量数据时保证每条命中样本等概率入选。"""

    def __init__(self, k: int, rng: random.Random) -> None:
        self.k = k
        self.rng = rng
        self.seen = 0
        self.items: list[dict[str, Any]] = []

    def add(self, item: dict[str, Any]) -> None:
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = item


def _render_markdown(report: dict[str, Any]) -> str:
    """将第一步过滤统计与抽样结果渲染为简洁可读的 Markdown 报告。"""
    s = report["summary"]
    entered = s["entered"] or 1
    lines: list[str] = [
        "# V2 第一步：纯 Verilog 代码规则自动过滤报告（E01–E09）",
        "",
        f"> 生成时间：`{report['generated_at']}` | 耗时：`{s['elapsed_sec']}s`",
        f"> 输入：`{report['input_path']}` | 输出：`{report['output_path']}`",
        "",
        "## 1. 过滤总览",
        "",
        "| 指标 | 过滤前 | 过滤后 | 变化 / 留存率 |",
        "| :--- | --: | --: | --: |",
        f"| 样本条数 | {s['entered']:,} | {s['kept']:,} | 留存 {s['keep_rate']:.2%}（筛除 {s['dropped']:,} 条） |",
        f"| 覆盖题目数 | {s['problems_before']:,} | {s['problems_after']:,} | -{s['problems_before'] - s['problems_after']} 题 |",
        f"| 覆盖学生数 | {s['users_before']:,} | {s['users_after']:,} | -{s['users_before'] - s['users_after']} 人 |",
        "",
        "### 错误类型分布变化",
        "",
        "| 错误类型 | 过滤前 | 过滤后 | 留存率 |",
        "| :--- | --: | --: | --: |",
    ]

    for err_type, before_cnt in report["error_type_before"].items():
        after_cnt = report["error_type_after"].get(err_type, 0)
        rate = after_cnt / before_cnt if before_cnt else 0.0
        lines.append(f"| `{err_type}` | {before_cnt:,} | {after_cnt:,} | {rate:.2%} |")

    lines.extend(
        [
            "",
            "## 2. 各规则命中统计（全量执行不短路）",
            "",
            "| 规则编号 | 独立命中条数 | 占全量比例 | 仅命中本规则条数 |",
            "| :--- | --: | --: | --: |",
        ]
    )
    for rule_id, _ in ALL_RULES:
        hit_cnt = report["independent_rule_hits"].get(rule_id, 0)
        solo_cnt = report["solo_rule_hits"].get(rule_id, 0)
        lines.append(
            f"| `{rule_id}` | {hit_cnt:,} | {hit_cnt / entered:.2%} | {solo_cnt:,} |"
        )

    lines.extend(
        [
            "",
            "### 多规则共现统计",
            "",
            "- **单条被筛样本命中规则数分布**："
            + "、".join(
                f"{k} 条：{v:,}"
                for k, v in report["failed_rules_per_dropped_sample"].items()
            ),
            "",
            "| 规则组合（Top 10） | 样本数 |",
            "| :--- | --: |",
        ]
    )
    for combo, cnt in list(report["top15_rule_combinations"].items())[:10]:
        lines.append(f"| `{combo}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 3. 各规则命中样本均匀抽样（每类最多 5 条）",
            "",
        ]
    )
    for rule_id, _ in ALL_RULES:
        hit_cnt = report["independent_rule_hits"].get(rule_id, 0)
        samples = report["rule_samples"].get(rule_id, [])
        lines.append(f"### `{rule_id}`（独立命中 {hit_cnt:,} 条）")
        lines.append("")
        if not samples:
            lines.append("- 无命中样本。")
            lines.append("")
            continue
        for idx, item in enumerate(samples, 1):
            other_rules = [r for r in item["failed_rules"] if r != rule_id]
            extra = (
                f"（同时命中：{', '.join(other_rules)}）" if other_rules else ""
            )
            lines.append(
                f"{idx}. `{item['pair_id']}` (problem `{item['problem_id']}`){extra}：{item['reason']}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_step1_filter(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    sample_size: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """扫描输入 JSONL，执行 E01–E09 自动过滤并输出留存数据与 V2 报告。"""
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    rule_hit_counts: Counter[str] = Counter({rule_id: 0 for rule_id, _ in ALL_RULES})
    solo_hit_counts: Counter[str] = Counter({rule_id: 0 for rule_id, _ in ALL_RULES})
    rule_samples: dict[str, _Reservoir] = {
        rule_id: _Reservoir(sample_size, rng) for rule_id, _ in ALL_RULES
    }
    rule_combo_counts: Counter[str] = Counter()
    multi_hit_dist: Counter[int] = Counter()
    err_before: Counter[str] = Counter()
    err_after: Counter[str] = Counter()
    problems_before: set[int] = set()
    problems_after: set[int] = set()
    users_before: set[str] = set()
    users_after: set[str] = set()

    entered = 0
    kept = 0
    dropped = 0

    with (
        input_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("domain") != "verilog":
                continue

            entered += 1
            err_type = rec.get("error_type") or "UNKNOWN"
            err_before[err_type] += 1
            if rec.get("problem_id") is not None:
                problems_before.add(int(rec["problem_id"]))
            if rec.get("user_hash"):
                users_before.add(str(rec["user_hash"]))

            res = evaluate_record(rec)
            failed_rules: list[str] = res["failed_rules"]

            if res["passed"]:
                kept += 1
                err_after[err_type] += 1
                if rec.get("problem_id") is not None:
                    problems_after.add(int(rec["problem_id"]))
                if rec.get("user_hash"):
                    users_after.add(str(rec["user_hash"]))

                # 附加第一步语义改动指标，供第二步及后续分析直接复用
                rec_out = dict(rec)
                rec_out["v2_s1_meta"] = {
                    "passed": True,
                    **res["metrics"],
                }
                fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            else:
                dropped += 1
                multi_hit_dist[len(failed_rules)] += 1
                if len(failed_rules) == 1:
                    solo_hit_counts[failed_rules[0]] += 1
                rule_combo_counts[" + ".join(failed_rules)] += 1

                for rid in failed_rules:
                    rule_hit_counts[rid] += 1
                    rule_samples[rid].add(
                        {
                            "pair_id": rec.get("pair_id", ""),
                            "problem_id": rec.get("problem_id"),
                            "failed_rules": failed_rules,
                            "reason": res["reasons"][rid],
                        }
                    )

    if entered != kept + dropped:
        raise RuntimeError(
            f"计数不一致：entered={entered} != kept({kept}) + dropped({dropped})"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    json_path = audit_dir / "step1_code_eval.json"
    md_path = audit_dir / "step1_code_eval.md"

    report: dict[str, Any] = {
        "step": "v2_step1_code_eval",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_path": str(input_path.relative_to(REPO_ROOT))
        if input_path.is_relative_to(REPO_ROOT)
        else str(input_path),
        "output_path": str(output_path.relative_to(REPO_ROOT))
        if output_path.is_relative_to(REPO_ROOT)
        else str(output_path),
        "summary": {
            "entered": entered,
            "kept": kept,
            "dropped": dropped,
            "keep_rate": round(kept / entered, 4) if entered else 0.0,
            "problems_before": len(problems_before),
            "problems_after": len(problems_after),
            "dropped_problems": sorted(problems_before - problems_after),
            "users_before": len(users_before),
            "users_after": len(users_after),
            "elapsed_sec": elapsed,
        },
        "error_type_before": dict(err_before.most_common()),
        "error_type_after": dict(err_after.most_common()),
        "independent_rule_hits": {
            rid: rule_hit_counts[rid] for rid, _ in ALL_RULES
        },
        "solo_rule_hits": {rid: solo_hit_counts[rid] for rid, _ in ALL_RULES},
        "failed_rules_per_dropped_sample": {
            str(k): v for k, v in sorted(multi_hit_dist.items())
        },
        "top15_rule_combinations": dict(rule_combo_counts.most_common(15)),
        "rule_samples": {
            rid: rule_samples[rid].items for rid, _ in ALL_RULES
        },
    }

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(_render_markdown(report), encoding="utf-8")

    return {
        **report["summary"],
        "independent_rule_hits": report["independent_rule_hits"],
        "report_json": str(json_path),
        "report_md": str(md_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V2 第一步：使用 E01–E09 自动过滤规则筛选纯 Verilog 样本"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="输入 JSONL 路径（默认 s2_exec_verified.jsonl）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="输出留存 JSONL 路径（默认 v2_s1_code_eval.jsonl）",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
        help="V2 报告输出目录（默认 data/cleaned/audit/v2）",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="每条规则均匀抽样条数（默认 5）",
    )
    args = parser.parse_args()

    result = run_step1_filter(
        input_path=args.input,
        output_path=args.output,
        audit_dir=args.audit_dir,
        sample_size=args.sample_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
