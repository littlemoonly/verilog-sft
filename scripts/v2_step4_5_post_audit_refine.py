#!/usr/bin/env python3
"""第四步后置人工审查精修脚本（步骤 4.5）。

基于 40 条人工审查沉淀出的客观失败模式，对 v2_s4_split.jsonl（10,565 条）执行确定性精修：
  1. LOHO 机械副作用检测与无损回退：
     - 误删显式 wire 声明（导致隐式未声明线网，如 verilog_396_357600_357638）；
     - 还原学生原本干净删除的废弃 reg/wire/integer 声明及死代码（如 verilog_1469_999973_999982）；
     触发时无损回退至已通过全量官方测试点的 ac_code_orig，并复核改动预算（orig_merged_hunks <= 4 且通过 E01–E13），
     若回退后仍超预算或违规，则直接筛除。
  2. 全量执行 E01–E13 共 13 条确定性代码规则（重点新增 E10 组合 initial、E11 SV 运算符、
     E12 十进制字面量溢出、E13 显式组合敏感列表漏信号），任一不通过即筛除。
  3. 剥离 fail_comment 尾部夹带的 OJ 额外 Hint 评分提示，消除潜在提示泄漏与错误分支误导。

输出：
  - data/cleaned/cache/v2_s4_5_refined.jsonl
  - data/cleaned/audit/v2/step4_5_refine.json（仅输出结构化 JSON，不生成 Markdown 报告）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evals.verilog_code_evals import (  # noqa: E402
    ALL_RULES_V2,
    compute_semantic_diff_metrics,
    evaluate_record_v2,
    strip_comments,
    strip_comments_and_strings,
    strip_oj_hint,
)

DEFAULT_IN = REPO_ROOT / "data/cleaned/cache/v2_s4_split.jsonl"
DEFAULT_OUT = REPO_ROOT / "data/cleaned/cache/v2_s4_5_refined.jsonl"
DEFAULT_STATS = REPO_ROOT / "data/cleaned/audit/v2/step4_5_refine.json"
DEFAULT_JUDGMENTS = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4/judgments.json"

_RE_TIMESCALE = re.compile(r"`timescale[^\n]*")
_RE_WIRE_DECL = re.compile(r"(?m)(?:^|;)\s*wire\b[^;]*;")
_RE_VAR_DECL = re.compile(r"(?m)(?:^|;)\s*(?:reg|wire|integer)\b")


def _count_semantic_lines_no_timescale(code: str) -> int:
    """统计去除注释、timescale 预处理指令及空行后的有效代码行数。"""
    cleaned = _RE_TIMESCALE.sub("", strip_comments(code))
    return sum(1 for ln in cleaned.splitlines() if ln.strip())


def detect_loho_mechanical_side_effect(record: dict[str, Any]) -> str | None:
    """检测 LOHO 是否引入了可由代码规则精确判定的机械副作用。

    返回触发原因标识（'loho_deleted_wire_decl' / 'loho_restored_dead_decl'），无则返回 None。
    """
    s2_meta = record.get("v2_s2_meta") or {}
    if int(s2_meta.get("loho_removed_hunks") or 0) <= 0:
        return None
    orig = record.get("ac_code_orig")
    ac = record.get("ac_code") or ""
    if not orig or orig == ac:
        return None

    orig_clean = strip_comments_and_strings(orig)
    ac_clean = strip_comments_and_strings(ac)

    # 1. LOHO 误删显式 wire 声明（可能导致隐式线网）
    if len(_RE_WIRE_DECL.findall(ac_clean)) < len(_RE_WIRE_DECL.findall(orig_clean)):
        return "loho_deleted_wire_decl"

    # 2. LOHO 还原了学生原本已删除的 reg/wire/integer 声明，导致有效代码行数反增
    ac_sem_cnt = _count_semantic_lines_no_timescale(ac)
    orig_sem_cnt = _count_semantic_lines_no_timescale(orig)
    if ac_sem_cnt > orig_sem_cnt:
        orig_decls = len(_RE_VAR_DECL.findall(strip_comments(orig)))
        ac_decls = len(_RE_VAR_DECL.findall(strip_comments(ac)))
        if ac_decls > orig_decls:
            return "loho_restored_dead_decl"

    return None


def refine_single_record(
    record: dict[str, Any],
    max_revert_merged_hunks: int = 4,
) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
    """对单条记录执行步骤 4.5 精修。

    返回 (kept, refined_record_or_None, trace_info)。
    """
    rec = dict(record)
    s2_meta = dict(rec.get("v2_s2_meta") or {})
    trace: dict[str, Any] = {
        "loho_side_effect": None,
        "loho_reverted": False,
        "loho_revert_rejected_reason": None,
        "oj_hint_stripped": False,
        "failed_rules": [],
    }

    # 第一步：检测 LOHO 机械副作用并尝试无损回退至 ac_code_orig
    side_effect = detect_loho_mechanical_side_effect(rec)
    if side_effect is not None:
        trace["loho_side_effect"] = side_effect
        orig_merged_hunks = int(s2_meta.get("orig_merged_hunks") or 0)
        if orig_merged_hunks > max_revert_merged_hunks:
            trace["loho_revert_rejected_reason"] = (
                f"orig_merged_hunks={orig_merged_hunks} > {max_revert_merged_hunks}"
            )
            return False, None, trace

        # 回退至 ac_code_orig，并同步更新 v2_s2_meta 中的改动统计指标
        orig_code = str(rec["ac_code_orig"])
        orig_metrics = compute_semantic_diff_metrics(rec.get("fail_code") or "", orig_code)
        rec["ac_code"] = orig_code
        s2_meta["final_hunks"] = orig_merged_hunks
        s2_meta["final_raw_hunks"] = int(s2_meta.get("orig_raw_hunks") or orig_merged_hunks)
        s2_meta["final_sem_changed"] = orig_metrics["sem_changed"]
        s2_meta["final_sem_edit_ratio"] = orig_metrics["sem_edit_ratio"]
        s2_meta["loho_removed_hunks"] = 0
        s2_meta["ac_modified"] = False
        rec["v2_s2_meta"] = s2_meta
        trace["loho_reverted"] = True

    # 第二步：清洗 fail_comment 尾部夹带的 OJ 额外 Hint 评分提示
    cleaned_comment, stripped = strip_oj_hint(rec.get("fail_comment") or "")
    if stripped:
        rec["fail_comment"] = cleaned_comment
        trace["oj_hint_stripped"] = True

    # 第三步：全量执行 E01–E13 共 13 条代码规则（不短路）
    eval_res = evaluate_record_v2(rec)
    if not eval_res["passed"]:
        trace["failed_rules"] = list(eval_res["failed_rules"])
        return False, None, trace

    rec["v2_s4_5_meta"] = {
        "loho_side_effect": trace["loho_side_effect"],
        "loho_reverted": trace["loho_reverted"],
        "oj_hint_stripped": trace["oj_hint_stripped"],
    }
    return True, rec, trace


def run_refine(
    in_path: Path,
    out_path: Path,
    stats_path: Path,
    judgments_path: Path | None = None,
) -> dict[str, Any]:
    """执行全量步骤 4.5 精修并写入精修数据集与结构化统计 JSON。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    total_in = 0
    total_kept = 0
    total_dropped = 0
    loho_side_effect_counts: Counter[str] = Counter()
    loho_reverted_kept = 0
    loho_reverted_dropped = 0
    loho_revert_rejected = 0
    oj_hint_stripped_total = 0
    oj_hint_stripped_kept = 0
    rule_hits: Counter[str] = Counter({rid: 0 for rid, _ in ALL_RULES_V2})
    split_in: Counter[str] = Counter()
    split_kept: Counter[str] = Counter()
    subset_kept: Counter[str] = Counter()
    kept_problems: set[int] = set()
    kept_users: set[str] = set()
    record_outcome: dict[str, dict[str, Any]] = {}

    with (
        in_path.open("r", encoding="utf-8") as fin,
        out_path.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            total_in += 1
            sp = str(rec.get("split") or "train")
            es = str(rec.get("eval_subset") or sp)
            split_in[sp] += 1

            kept, refined, trace = refine_single_record(rec)
            record_outcome[rec["pair_id"]] = {"kept": kept, **trace}

            if trace["loho_side_effect"]:
                loho_side_effect_counts[trace["loho_side_effect"]] += 1
            if trace["loho_revert_rejected_reason"]:
                loho_revert_rejected += 1
            if trace["oj_hint_stripped"]:
                oj_hint_stripped_total += 1
            for rid in trace["failed_rules"]:
                rule_hits[rid] += 1

            if kept and refined is not None:
                total_kept += 1
                split_kept[sp] += 1
                subset_key = "train" if sp == "train" else f"{sp}_{es}"
                subset_kept[subset_key] += 1
                kept_problems.add(int(refined["problem_id"]))
                if refined.get("user_hash"):
                    kept_users.add(str(refined["user_hash"]))
                if trace["loho_reverted"]:
                    loho_reverted_kept += 1
                if trace["oj_hint_stripped"]:
                    oj_hint_stripped_kept += 1
                fout.write(json.dumps(refined, ensure_ascii=False) + "\n")
            else:
                total_dropped += 1
                if trace["loho_reverted"]:
                    loho_reverted_dropped += 1

    # 核对 40 条人工审查样本的对齐表现（如果文件存在）
    audit_alignment: dict[str, Any] = {}
    if judgments_path and judgments_path.exists():
        juds = json.loads(judgments_path.read_text(encoding="utf-8"))
        pass_kept = pass_dropped = fail_dropped = fail_reverted = fail_remaining = 0
        fail_remaining_ids: list[str] = []
        pass_dropped_ids: list[str] = []
        for rid, info in juds.items():
            lbl = info.get("label")
            out = record_outcome.get(rid)
            if not out:
                continue
            if lbl == "pass":
                if out["kept"]:
                    pass_kept += 1
                else:
                    pass_dropped += 1
                    pass_dropped_ids.append(rid)
            elif lbl == "fail":
                if not out["kept"]:
                    fail_dropped += 1
                elif out["loho_reverted"]:
                    fail_reverted += 1
                else:
                    fail_remaining += 1
                    fail_remaining_ids.append(rid)
        audit_alignment = {
            "total_judged": len(juds),
            "human_pass_kept": pass_kept,
            "human_pass_dropped": pass_dropped,
            "human_pass_dropped_ids": pass_dropped_ids,
            "human_fail_dropped_by_rules": fail_dropped,
            "human_fail_fixed_by_loho_revert": fail_reverted,
            "human_fail_remaining_for_llm_judge": fail_remaining,
            "human_fail_remaining_ids": fail_remaining_ids,
        }

    stats = {
        "input_file": str(in_path.relative_to(REPO_ROOT)),
        "output_file": str(out_path.relative_to(REPO_ROOT)),
        "total_in": total_in,
        "total_kept": total_kept,
        "total_dropped": total_dropped,
        "keep_rate": round(total_kept / total_in, 4) if total_in else 0.0,
        "kept_unique_problems": len(kept_problems),
        "kept_unique_users": len(kept_users),
        "split_in": dict(split_in),
        "split_kept": dict(split_kept),
        "subset_kept": dict(sorted(subset_kept.items())),
        "loho_side_effect_detected": dict(loho_side_effect_counts),
        "loho_reverted_kept": loho_reverted_kept,
        "loho_reverted_dropped_after_check": loho_reverted_dropped,
        "loho_revert_rejected_too_many_hunks": loho_revert_rejected,
        "oj_hint_stripped_total": oj_hint_stripped_total,
        "oj_hint_stripped_kept": oj_hint_stripped_kept,
        "rule_hits": {k: v for k, v in rule_hits.items() if v > 0},
        "audit_40_alignment": audit_alignment,
    }
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="执行步骤 4.5 人工审查后置规则精修")
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS)
    args = parser.parse_args()

    stats = run_refine(args.input, args.output, args.stats, args.judgments)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
