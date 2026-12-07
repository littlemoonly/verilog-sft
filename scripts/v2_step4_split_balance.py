#!/usr/bin/env python3
"""V2 流水线第四步：按学年防泄漏切分（暂不做热门题降采样，留待人工 review 后再议）。

输入：
  - data/cleaned/cache/v2_s3_deduped.jsonl（第三步去重留存样本）
  - data/cleaned/problem_dedup_map.json（用于核验姊妹题组的 seen/unseen 归属一致性）
  - data/verilog/problems.json（可选，用于审计 JSON 中的题目名称展示）

输出：
  - data/cleaned/v2_split_manifest.json（完整划分清单，含每条样本的去留、归属与防泄漏摘要）
  - data/cleaned/cache/v2_s4_split.jsonl（最终留存样本，附带 split、eval_subset 与 v2_s4_meta）
  - data/cleaned/audit/v2/step4_split_balance.json（结构化统计与防泄漏自检审计，不生成 Markdown 报告）

三阶段处理逻辑：
  1. 按学年切分并核验姊妹题归属：
     - <= 2024 学年归入 train；2025 学年归入 dev；2026 学年归入 test；
     - 凡在 train 出现过的题目及其 leakage_groups 姊妹题均视为已见题（seen），
       为 dev 与 test 标注 eval_subset（seen / unseen），为 train 标注 train。
  2. 剔除跨年重合学生（早年优先保留）：
     - dev 中剔除在 train 出现过的学生；test 中剔除在 train 或 dev 出现过的学生；
     - 保证 train / dev / test 三集学生 ID（user_hash）两两严格零交集，且不损失训练数据。
  3. 严格跨集代码相似度排查：
     - 复用第三步去注释词法切分 + 5-gram Token 集合 + 前缀过滤精确计算；
     - 凡与 dev 或 test 任一样本的 fail_code 5-gram Jaccard >= 0.80 的 train 样本一律删除；
     - dev 与 test 之间的高相似配对仅作统计记录，不删评测样本；
     - 本步骤保留全量清洗后的 train / dev / test（不做单题截断降采样）。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from v2_step3_dedup import (
    build_token_shingles,
    exact_jaccard_pairs,
    load_problem_names,
    strip_verilog_comments,
    tokenize_verilog,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

DEFAULT_INPUT = DATA_DIR / "cleaned" / "cache" / "v2_s3_deduped.jsonl"
DEFAULT_OUTPUT = DATA_DIR / "cleaned" / "cache" / "v2_s4_split.jsonl"
DEFAULT_MANIFEST = DATA_DIR / "cleaned" / "v2_split_manifest.json"
DEFAULT_AUDIT_JSON = DATA_DIR / "cleaned" / "audit" / "v2" / "step4_split_balance.json"
DEFAULT_DEDUP_MAP = DATA_DIR / "cleaned" / "problem_dedup_map.json"
DEFAULT_PROBLEMS_JSON = DATA_DIR / "verilog" / "problems.json"


# ---------------------------------------------------------------------------
# 基础提取与配置加载
# ---------------------------------------------------------------------------


def extract_year(rec: dict[str, Any]) -> int:
    """提取样本提交年份（优先 ac_submitted_at，缺失时回退 fail_submitted_at）。"""
    for field in ("ac_submitted_at", "fail_submitted_at"):
        val = str(rec.get(field) or "").strip()
        if len(val) >= 4 and val[:4].isdigit():
            return int(val[:4])
    raise ValueError(f"样本 {rec.get('pair_id')} 缺少有效的提交年份字段")


def load_leakage_groups(dedup_map_path: Path) -> list[dict[str, Any]]:
    """从 problem_dedup_map.json 加载防泄漏姊妹题组列表。"""
    if not dedup_map_path.exists():
        return []
    data = json.loads(dedup_map_path.read_text(encoding="utf-8"))
    groups: list[dict[str, Any]] = []
    for grp in data.get("leakage_groups", []):
        pids = sorted({int(p) for p in grp.get("canonical_pids", [])})
        if len(pids) >= 2:
            groups.append(
                {
                    "leakage_group_id": str(grp.get("leakage_group_id", "")),
                    "domain": str(grp.get("domain", "")),
                    "canonical_pids": pids,
                    "reason": str(grp.get("reason", "")),
                }
            )
    return groups


def expand_seen_pids_with_leakage_groups(
    raw_train_pids: set[int],
    leakage_groups: list[dict[str, Any]],
) -> tuple[set[int], list[dict[str, Any]]]:
    """把在 train 中出现过的题目扩展到其所属姊妹题组的全部成员，防止同族题误标为 unseen。"""
    expanded = set(raw_train_pids)
    triggered: list[dict[str, Any]] = []
    for grp in leakage_groups:
        grp_pids = set(grp["canonical_pids"])
        if grp_pids & raw_train_pids:
            newly_added = sorted(grp_pids - raw_train_pids)
            expanded |= grp_pids
            if newly_added:
                triggered.append(
                    {
                        "leakage_group_id": grp["leakage_group_id"],
                        "group_pids": grp["canonical_pids"],
                        "added_as_seen": newly_added,
                    }
                )
    return expanded, triggered


def infer_circuit_type(records: list[dict[str, Any]]) -> str:
    """根据题目通过代码中是否普遍出现边沿触发（posedge/negedge）判断组合/时序类型。"""
    if not records:
        return "unknown"
    sample = records[:30]
    seq_hits = 0
    for rec in sample:
        code_no_comment = strip_verilog_comments(str(rec.get("ac_code") or ""))
        if "posedge" in code_no_comment or "negedge" in code_no_comment:
            seq_hits += 1
    return "seq" if seq_hits >= len(sample) * 0.5 else "comb"


# ---------------------------------------------------------------------------
# 阶段 1 & 2：按学年切分与跨年重合学生剔除
# ---------------------------------------------------------------------------


def split_by_academic_year(
    records: list[dict[str, Any]],
    *,
    train_end_year: int = 2024,
    dev_year: int = 2025,
    test_year: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """按学年将全量样本划分为 train 候选池、dev 原始池和 test 原始池。"""
    train_raw: list[dict[str, Any]] = []
    dev_raw: list[dict[str, Any]] = []
    test_raw: list[dict[str, Any]] = []
    other_years: Counter[int] = Counter()
    fail_ac_year_mismatch = 0

    for rec in records:
        yr = extract_year(rec)
        f_ts = str(rec.get("fail_submitted_at") or "").strip()
        a_ts = str(rec.get("ac_submitted_at") or "").strip()
        if len(f_ts) >= 4 and len(a_ts) >= 4 and f_ts[:4] != a_ts[:4]:
            fail_ac_year_mismatch += 1

        if yr <= train_end_year:
            train_raw.append(rec)
        elif yr == dev_year:
            dev_raw.append(rec)
        elif yr == test_year:
            test_raw.append(rec)
        else:
            other_years[yr] += 1

    if other_years:
        raise ValueError(f"存在未落入 train/dev/test 年份区间的样本：{dict(other_years)}")

    meta = {
        "train_end_year": train_end_year,
        "dev_year": dev_year,
        "test_year": test_year,
        "fail_ac_year_mismatch": fail_ac_year_mismatch,
        "raw_counts": {
            "train": len(train_raw),
            "dev": len(dev_raw),
            "test": len(test_raw),
        },
    }
    return train_raw, dev_raw, test_raw, meta


def remove_cross_year_overlapping_users(
    train_raw: list[dict[str, Any]],
    dev_raw: list[dict[str, Any]],
    test_raw: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """按早年优先原则剔除跨年重合学生，确保三集学生两两严格零交集。

    规则：
      - train（早年）全部保留；
      - dev 中剔除在 train 出现过的学生；
      - test 中剔除在 train 或 dev 出现过的学生。
    """
    train_users = {str(r["user_hash"]) for r in train_raw}
    dev_raw_users = {str(r["user_hash"]) for r in dev_raw}

    dropped: list[dict[str, Any]] = []
    dev_clean: list[dict[str, Any]] = []
    dev_dropped_users: set[str] = set()

    for rec in dev_raw:
        uid = str(rec["user_hash"])
        if uid in train_users:
            dev_dropped_users.add(uid)
            dropped.append(
                {
                    "pair_id": rec["pair_id"],
                    "problem_id": int(rec["problem_id"]),
                    "user_hash": uid,
                    "year": extract_year(rec),
                    "error_type": rec["error_type"],
                    "orig_split": "dev",
                    "drop_reason": "cross_year_user_overlap_train",
                }
            )
        else:
            dev_clean.append(rec)

    dev_clean_users = {str(r["user_hash"]) for r in dev_clean}
    test_clean: list[dict[str, Any]] = []
    test_dropped_train_users: set[str] = set()
    test_dropped_dev_users: set[str] = set()

    for rec in test_raw:
        uid = str(rec["user_hash"])
        in_tr = uid in train_users
        in_dev = uid in dev_clean_users or uid in dev_raw_users
        if in_tr or in_dev:
            # 若同时在 train 与 dev 出现，优先归因为与 train 重合
            if in_tr:
                test_dropped_train_users.add(uid)
                reason = "cross_year_user_overlap_train"
            else:
                test_dropped_dev_users.add(uid)
                reason = "cross_year_user_overlap_dev"
            dropped.append(
                {
                    "pair_id": rec["pair_id"],
                    "problem_id": int(rec["problem_id"]),
                    "user_hash": uid,
                    "year": extract_year(rec),
                    "error_type": rec["error_type"],
                    "orig_split": "test",
                    "drop_reason": reason,
                }
            )
        else:
            test_clean.append(rec)

    stats = {
        "policy": "earlier_year_first",
        "dev_dropped_users": len(dev_dropped_users),
        "dev_dropped_rows": sum(1 for d in dropped if d["orig_split"] == "dev"),
        "test_dropped_train_users": len(test_dropped_train_users),
        "test_dropped_dev_only_users": len(test_dropped_dev_users),
        "test_dropped_rows": sum(1 for d in dropped if d["orig_split"] == "test"),
        "total_dropped_rows": len(dropped),
    }
    return train_raw, dev_clean, test_clean, dropped, stats


# ---------------------------------------------------------------------------
# 阶段 3：严格跨集代码相似度排查（5-gram Token Jaccard >= 0.80）
# ---------------------------------------------------------------------------


def remove_cross_split_similar_train(
    train_pool: list[dict[str, Any]],
    dev_clean: list[dict[str, Any]],
    test_clean: list[dict[str, Any]],
    *,
    sim_threshold: float = 0.80,
    shingle_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """删除 train 中与 dev/test 任一样本 5-gram Jaccard >= threshold 的样本。

    dev 与 test 之间的高相似配对仅作审计统计，不删除评测样本。
    """
    n_tr = len(train_pool)
    n_dev = len(dev_clean)
    all_records = train_pool + dev_clean + test_clean
    shingles = [
        build_token_shingles(tokenize_verilog(str(r.get("fail_code") or "")), k=shingle_k)
        for r in all_records
    ]

    pairs = exact_jaccard_pairs(shingles, threshold=sim_threshold)

    # 记录每条被命中的 train 样本的最高相似度与对端详情
    tr_hit_best: dict[int, dict[str, Any]] = {}
    same_pid_hits: set[int] = set()
    diff_pid_hits: set[int] = set()
    dev_test_pairs = 0
    dev_test_same_pid_pairs = 0

    for i, j, sim in pairs:
        si = "train" if i < n_tr else ("dev" if i < n_tr + n_dev else "test")
        sj = "train" if j < n_tr else ("dev" if j < n_tr + n_dev else "test")
        if si == sj:
            continue
        if {si, sj} == {"dev", "test"}:
            dev_test_pairs += 1
            if int(all_records[i]["problem_id"]) == int(all_records[j]["problem_id"]):
                dev_test_same_pid_pairs += 1
            continue

        tr_idx = i if si == "train" else j
        ev_idx = j if si == "train" else i
        ev_split = sj if si == "train" else si
        same_pid = int(all_records[tr_idx]["problem_id"]) == int(all_records[ev_idx]["problem_id"])
        if same_pid:
            same_pid_hits.add(tr_idx)
        else:
            diff_pid_hits.add(tr_idx)

        prev = tr_hit_best.get(tr_idx)
        if prev is None or sim > prev["max_sim"]:
            tr_hit_best[tr_idx] = {
                "max_sim": round(sim, 4),
                "matched_split": ev_split,
                "matched_pair_id": all_records[ev_idx]["pair_id"],
                "matched_problem_id": int(all_records[ev_idx]["problem_id"]),
                "same_problem": same_pid,
            }

    train_clean: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    hit_by_pid: Counter[int] = Counter()

    for idx, rec in enumerate(train_pool):
        hit_info = tr_hit_best.get(idx)
        if hit_info is not None:
            pid = int(rec["problem_id"])
            hit_by_pid[pid] += 1
            dropped.append(
                {
                    "pair_id": rec["pair_id"],
                    "problem_id": pid,
                    "user_hash": str(rec["user_hash"]),
                    "year": extract_year(rec),
                    "error_type": rec["error_type"],
                    "orig_split": "train",
                    "drop_reason": f"cross_split_code_sim_ge_{sim_threshold:.2f}",
                    "sim_detail": hit_info,
                }
            )
        else:
            train_clean.append(rec)

    stats = {
        "sim_threshold": sim_threshold,
        "shingle_k": shingle_k,
        "train_dropped_rows": len(dropped),
        "train_hit_same_pid_rows": len(same_pid_hits),
        "train_hit_diff_pid_rows": len(diff_pid_hits),
        "train_dropped_top_problems": [
            {"problem_id": pid, "dropped_count": cnt}
            for pid, cnt in hit_by_pid.most_common(15)
        ],
        "dev_test_high_sim_pairs_audit_only": dev_test_pairs,
        "dev_test_high_sim_same_pid_pairs": dev_test_same_pid_pairs,
    }
    return train_clean, dropped, stats


# ---------------------------------------------------------------------------
# 最终防泄漏硬核验与统计构建
# ---------------------------------------------------------------------------


def verify_zero_leakage(
    train_final: list[dict[str, Any]],
    dev_final: list[dict[str, Any]],
    test_final: list[dict[str, Any]],
    *,
    train_seen_pids: set[int],
    leakage_groups: list[dict[str, Any]],
    sim_threshold: float,
    shingle_k: int = 5,
    total_input_count: int,
    total_dropped_count: int,
) -> dict[str, Any]:
    """对最终三集执行全套防泄漏与完整性硬核验，任一项不通过则抛出 AssertionError。"""
    tr_ids = {str(r["pair_id"]) for r in train_final}
    dv_ids = {str(r["pair_id"]) for r in dev_final}
    te_ids = {str(r["pair_id"]) for r in test_final}

    # 1. 样本完整性与 pair_id 互斥
    assert not (tr_ids & dv_ids), "train 与 dev 存在重复 pair_id"
    assert not (tr_ids & te_ids), "train 与 test 存在重复 pair_id"
    assert not (dv_ids & te_ids), "dev 与 test 存在重复 pair_id"
    assert len(train_final) + len(dev_final) + len(test_final) + total_dropped_count == total_input_count, (
        "留存样本数 + 剔除样本数 != 输入样本总数"
    )

    # 2. 学生三集两两零交集
    tr_u = {str(r["user_hash"]) for r in train_final}
    dv_u = {str(r["user_hash"]) for r in dev_final}
    te_u = {str(r["user_hash"]) for r in test_final}
    assert not (tr_u & dv_u), f"train 与 dev 存在重合学生：{len(tr_u & dv_u)}"
    assert not (tr_u & te_u), f"train 与 test 存在重合学生：{len(tr_u & te_u)}"
    assert not (dv_u & te_u), f"dev 与 test 存在重合学生：{len(dv_u & te_u)}"

    # 3. unseen 题目与姊妹题零泄漏
    tr_pids_actual = {int(r["problem_id"]) for r in train_final}
    expanded_tr_pids, _ = expand_seen_pids_with_leakage_groups(tr_pids_actual, leakage_groups)
    dev_unseen_pids = {int(r["problem_id"]) for r in dev_final if r["eval_subset"] == "unseen"}
    test_unseen_pids = {int(r["problem_id"]) for r in test_final if r["eval_subset"] == "unseen"}
    assert not (dev_unseen_pids & expanded_tr_pids), "dev_unseen 包含 train 题目或姊妹题"
    assert not (test_unseen_pids & expanded_tr_pids), "test_unseen 包含 train 题目或姊妹题"
    assert not (dev_unseen_pids & train_seen_pids), "dev_unseen 与 train_seen_pids 重合"
    assert not (test_unseen_pids & train_seen_pids), "test_unseen 与 train_seen_pids 重合"

    # 4. train 与 dev/test 跨集 5-gram Jaccard 严格 < sim_threshold
    all_final = train_final + dev_final + test_final
    n_tr = len(train_final)
    shingles = [
        build_token_shingles(tokenize_verilog(str(r.get("fail_code") or "")), k=shingle_k)
        for r in all_final
    ]
    sim_pairs = exact_jaccard_pairs(shingles, threshold=sim_threshold)
    cross_tr_eval_violations = sum(
        1 for i, j, _ in sim_pairs if (i < n_tr) != (j < n_tr)
    )
    assert cross_tr_eval_violations == 0, (
        f"train 与 dev/test 仍存在 {cross_tr_eval_violations} 对 >= {sim_threshold} 的近似代码"
    )

    tr_pid_counts = Counter(int(r["problem_id"]) for r in train_final)
    return {
        "all_checks_passed": True,
        "pair_id_disjoint": True,
        "record_accounting_exact": True,
        "user_disjoint_train_dev_test": True,
        "unseen_problem_and_sister_group_zero_leakage": True,
        "train_downsampling_enabled": False,
        "train_max_per_problem": max(tr_pid_counts.values(), default=0),
        "cross_train_eval_sim_violations": cross_tr_eval_violations,
        "dev_unseen_and_test_unseen_overlap_pids": sorted(dev_unseen_pids & test_unseen_pids),
    }


def _summarize_split(
    records: list[dict[str, Any]],
    problem_names: dict[int, str],
) -> dict[str, Any]:
    """生成单个数据集（train/dev/test 或其 seen/unseen 子集）的结构化统计摘要。"""
    by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pid[int(r["problem_id"])].append(r)

    et_cnt = Counter(str(r["error_type"]) for r in records)
    yr_cnt = Counter(extract_year(r) for r in records)
    users = {str(r["user_hash"]) for r in records}
    circuit_cnt = Counter(infer_circuit_type(grp) for grp in by_pid.values())

    pid_rows = []
    for pid, grp in sorted(by_pid.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        pid_rows.append(
            {
                "problem_id": pid,
                "name": problem_names.get(pid, ""),
                "circuit_type": infer_circuit_type(grp),
                "count": len(grp),
                "error_types": dict(Counter(str(r["error_type"]) for r in grp)),
            }
        )

    top10_sum = sum(row["count"] for row in pid_rows[:10])
    return {
        "rows": len(records),
        "problems": len(by_pid),
        "users": len(users),
        "error_types": dict(et_cnt),
        "years": {str(y): c for y, c in sorted(yr_cnt.items())},
        "circuit_types_by_problem": dict(circuit_cnt),
        "top10_problem_share": round(top10_sum / len(records), 4) if records else 0.0,
        "top_problems": pid_rows[:15],
        "all_problem_ids": sorted(by_pid.keys()),
    }


# ---------------------------------------------------------------------------
# 主流水线入口
# ---------------------------------------------------------------------------


def run_step4_pipeline(
    *,
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    manifest_path: Path = DEFAULT_MANIFEST,
    audit_path: Path = DEFAULT_AUDIT_JSON,
    dedup_map_path: Path = DEFAULT_DEDUP_MAP,
    problems_path: Path = DEFAULT_PROBLEMS_JSON,
    train_end_year: int = 2024,
    dev_year: int = 2025,
    test_year: int = 2026,
    sim_threshold: float = 0.80,
    shingle_k: int = 5,
) -> dict[str, Any]:
    """执行完整的第四步防泄漏切分流程（暂不降采样），输出清单、缓存与审计 JSON。"""
    t0 = time.perf_counter()

    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    leakage_groups = load_leakage_groups(dedup_map_path)
    problem_names = load_problem_names(problems_path)

    # 阶段 1：按学年划分
    train_raw, dev_raw, test_raw, year_meta = split_by_academic_year(
        records,
        train_end_year=train_end_year,
        dev_year=dev_year,
        test_year=test_year,
    )

    # 阶段 2：剔除跨年重合学生（早年优先）
    train_pool, dev_clean, test_clean, user_dropped, user_stats = (
        remove_cross_year_overlapping_users(train_raw, dev_raw, test_raw)
    )

    # 阶段 3：严格跨集 5-gram Jaccard >= 0.80 排查（删除 train 侧近重复）
    train_clean, sim_dropped, sim_stats = remove_cross_split_similar_train(
        train_pool,
        dev_clean,
        test_clean,
        sim_threshold=sim_threshold,
        shingle_k=shingle_k,
    )

    # 确定 train 已见题目集合（并按 leakage_groups 扩展姊妹题，确保 unseen 绝对干净）
    raw_train_pids = {int(r["problem_id"]) for r in train_clean}
    train_seen_pids, sister_group_expansions = expand_seen_pids_with_leakage_groups(
        raw_train_pids,
        leakage_groups,
    )

    # 为最终留存样本附加 split、eval_subset 与 v2_s4_meta
    def _tag_records(
        items: list[dict[str, Any]],
        split_name: str,
    ) -> list[dict[str, Any]]:
        tagged: list[dict[str, Any]] = []
        for rec in items:
            pid = int(rec["problem_id"])
            subset = (
                "train"
                if split_name == "train"
                else ("seen" if pid in train_seen_pids else "unseen")
            )
            out = dict(rec)
            out["split"] = split_name
            out["eval_subset"] = subset
            out["v2_s4_meta"] = {
                "split": split_name,
                "eval_subset": subset,
                "year": extract_year(rec),
            }
            tagged.append(out)
        return tagged

    train_final = _tag_records(train_clean, "train")
    dev_final = _tag_records(dev_clean, "dev")
    test_final = _tag_records(test_clean, "test")

    all_dropped = user_dropped + sim_dropped

    # 最终防泄漏硬核验
    verification = verify_zero_leakage(
        train_final,
        dev_final,
        test_final,
        train_seen_pids=train_seen_pids,
        leakage_groups=leakage_groups,
        sim_threshold=sim_threshold,
        shingle_k=shingle_k,
        total_input_count=len(records),
        total_dropped_count=len(all_dropped),
    )

    # 写出带标签留存样本 JSONL（按 train -> dev -> test 顺序）
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in train_final + dev_final + test_final:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 构造汇总统计
    dev_seen = [r for r in dev_final if r["eval_subset"] == "seen"]
    dev_unseen = [r for r in dev_final if r["eval_subset"] == "unseen"]
    test_seen = [r for r in test_final if r["eval_subset"] == "seen"]
    test_unseen = [r for r in test_final if r["eval_subset"] == "unseen"]

    elapsed_sec = round(time.perf_counter() - t0, 3)
    now_iso = datetime.now().isoformat(timespec="seconds")

    config_block = {
        "strategy": "academic_year_temporal_split",
        "train_end_year": train_end_year,
        "dev_year": dev_year,
        "test_year": test_year,
        "cross_year_user_policy": "earlier_year_first",
        "cross_split_sim_threshold": sim_threshold,
        "cross_split_shingle_k": shingle_k,
        "cap_train": None,
        "eval_cap": None,
    }

    splits_summary = {
        "train": _summarize_split(train_final, problem_names),
        "dev": {
            "overall": _summarize_split(dev_final, problem_names),
            "seen": _summarize_split(dev_seen, problem_names),
            "unseen": _summarize_split(dev_unseen, problem_names),
            "seen_ratio": round(len(dev_seen) / len(dev_final), 4) if dev_final else 0.0,
            "unseen_ratio": round(len(dev_unseen) / len(dev_final), 4) if dev_final else 0.0,
        },
        "test": {
            "overall": _summarize_split(test_final, problem_names),
            "seen": _summarize_split(test_seen, problem_names),
            "unseen": _summarize_split(test_unseen, problem_names),
            "seen_ratio": round(len(test_seen) / len(test_final), 4) if test_final else 0.0,
            "unseen_ratio": round(len(test_unseen) / len(test_final), 4) if test_final else 0.0,
        },
    }

    # 写出完整划分清单 manifest
    manifest_records: list[dict[str, Any]] = []
    for rec in train_final + dev_final + test_final:
        manifest_records.append(
            {
                "pair_id": rec["pair_id"],
                "problem_id": int(rec["problem_id"]),
                "user_hash": str(rec["user_hash"]),
                "year": rec["v2_s4_meta"]["year"],
                "error_type": rec["error_type"],
                "status": "kept",
                "split": rec["split"],
                "eval_subset": rec["eval_subset"],
                "drop_reason": None,
            }
        )
    for item in all_dropped:
        manifest_records.append(
            {
                "pair_id": item["pair_id"],
                "problem_id": item["problem_id"],
                "user_hash": item["user_hash"],
                "year": item["year"],
                "error_type": item["error_type"],
                "status": "dropped",
                "split": item["orig_split"],
                "eval_subset": None,
                "drop_reason": item["drop_reason"],
            }
        )

    manifest_obj = {
        "generated_at": now_iso,
        "input_file": str(input_path),
        "output_file": str(output_path),
        "config": config_block,
        "counts": {
            "input_total": len(records),
            "kept_total": len(train_final) + len(dev_final) + len(test_final),
            "dropped_total": len(all_dropped),
            "train": len(train_final),
            "dev": len(dev_final),
            "dev_seen": len(dev_seen),
            "dev_unseen": len(dev_unseen),
            "test": len(test_final),
            "test_seen": len(test_seen),
            "test_unseen": len(test_unseen),
        },
        "problem_sets": {
            "train_pids": sorted(raw_train_pids),
            "train_seen_pids_with_sisters": sorted(train_seen_pids),
            "dev_seen_pids": sorted({int(r["problem_id"]) for r in dev_seen}),
            "dev_unseen_pids": sorted({int(r["problem_id"]) for r in dev_unseen}),
            "test_seen_pids": sorted({int(r["problem_id"]) for r in test_seen}),
            "test_unseen_pids": sorted({int(r["problem_id"]) for r in test_unseen}),
            "sister_group_expansions": sister_group_expansions,
        },
        "verification": verification,
        "records": manifest_records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 写出结构化审计 JSON（不生成 Markdown 报告）
    audit_obj = {
        "generated_at": now_iso,
        "elapsed_sec": elapsed_sec,
        "input_file": str(input_path),
        "output_file": str(output_path),
        "manifest_file": str(manifest_path),
        "config": config_block,
        "funnel": {
            "input_s3_deduped": len(records),
            "year_split_raw": year_meta["raw_counts"],
            "after_cross_year_user_removal": {
                "train": len(train_pool),
                "dev": len(dev_clean),
                "test": len(test_clean),
            },
            "final_kept": {
                "total": len(train_final) + len(dev_final) + len(test_final),
                "train": len(train_final),
                "dev": len(dev_final),
                "dev_seen": len(dev_seen),
                "dev_unseen": len(dev_unseen),
                "test": len(test_final),
                "test_seen": len(test_seen),
                "test_unseen": len(test_unseen),
            },
        },
        "stage1_year_split": year_meta,
        "stage2_cross_year_users": user_stats,
        "stage3_cross_split_similarity": sim_stats,
        "sister_group_expansions": sister_group_expansions,
        "splits_summary": splits_summary,
        "verification": verification,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit_obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return audit_obj


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="V2 流水线第四步：按学年防泄漏切分（暂不降采样）"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="输入 JSONL（第三步产出）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出带标签 JSONL")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="输出划分清单 JSON")
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_JSON, help="输出统计审计 JSON")
    parser.add_argument("--dedup-map", type=Path, default=DEFAULT_DEDUP_MAP, help="姊妹题映射表 JSON")
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS_JSON, help="题目信息 JSON")
    parser.add_argument("--train-end-year", type=int, default=2024, help="训练集截止年份（含）")
    parser.add_argument("--dev-year", type=int, default=2025, help="验证集年份")
    parser.add_argument("--test-year", type=int, default=2026, help="测试集年份")
    parser.add_argument("--sim-threshold", type=float, default=0.80, help="跨集 5-gram Jaccard 排查阈值")
    return parser.parse_args()


def main() -> None:
    """命令行入口：执行流水线并在终端打印简明摘要。"""
    args = parse_args()
    audit = run_step4_pipeline(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest,
        audit_path=args.audit,
        dedup_map_path=args.dedup_map,
        problems_path=args.problems,
        train_end_year=args.train_end_year,
        dev_year=args.dev_year,
        test_year=args.test_year,
        sim_threshold=args.sim_threshold,
    )
    fk = audit["funnel"]["final_kept"]
    print(
        f"[Step4 完成] 耗时 {audit['elapsed_sec']}s | 输入 {audit['funnel']['input_s3_deduped']} -> "
        f"留存 {fk['total']}（train={fk['train']}, dev={fk['dev']} [seen={fk['dev_seen']}, unseen={fk['dev_unseen']}], "
        f"test={fk['test']} [seen={fk['test_seen']}, unseen={fk['test_unseen']}]）"
    )
    print(
        f"  跨年重合学生剔除: {audit['stage2_cross_year_users']['total_dropped_rows']} 条 | "
        f"跨集近重复剔除(train): {audit['stage3_cross_split_similarity']['train_dropped_rows']} 条 | "
        f"降采样: 已关闭"
    )
    print(f"  防泄漏硬核验: {audit['verification']['all_checks_passed']}")


if __name__ == "__main__":
    main()
