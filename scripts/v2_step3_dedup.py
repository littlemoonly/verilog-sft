#!/usr/bin/env python3
"""V2 流水线第三步：冲突处理与多层次去重。

输入：
  - data/cleaned/cache/v2_s2_loho_pruned.jsonl（第二步补丁清理留存样本）
  - data/cleaned/problem_dedup_map.json（用于核验跨题高相似对是否已被防泄漏题目组覆盖）
  - data/verilog/problems.json（可选，用于统计 JSON 中的题目名称展示）

输出：
  - data/cleaned/cache/v2_s3_deduped.jsonl（去重后的留存样本，附带 v2_s3_meta）
  - data/cleaned/audit/v2/step3_dedup.json（结构化统计与抽样，不生成 Markdown 报告）

三层处理逻辑：
  1. 第一层（同一错代码冲突处理）：
     - 先去掉注释（保留字符串字面量），再按 Verilog 词法切分为 Token 序列求哈希；
     - 按 (problem_id, fail_tok_hash) 分组，每组只保留 1 条最优修复；
     - 优先级：改动块数最少 -> 实质改动行数最少 -> 无注释改动 -> 组内多数人采用的主流改法
       -> 提交时间最新 -> pair_id 稳定兜底。
  2. 第二层（同学生同题去重）：
     - 按 (problem_id, user_hash) 分组，每组最多保留 1 条；
     - 优先级：稀缺错误类型优先（CONSTRAINT > TLE > WA/CE）-> 改动块数最少 -> 实质改动行数最少
       -> 无注释改动 -> 提交时间最新 -> pair_id 稳定兜底。
  3. 第三层（题内近似代码去重）：
     - 在每道题内使用 5-gram Token 集合 + 前缀过滤（Prefix Filtering）精确计算 Jaccard >= 0.85
       的所有样本对（无 MinHash 随机误差）；
     - 仅在同 error_type 内建边，且满足双条件：补丁 2-gram Jaccard >= 0.40 或错代码相似度 >= 0.95；
     - 按综合质量从优到劣执行贪心中心聚类（Greedy Leader Clustering），彻底避免并查集滚雪球，
       每簇仅保留中心代表 1 条。
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

DEFAULT_INPUT = DATA_DIR / "cleaned" / "cache" / "v2_s2_loho_pruned.jsonl"
DEFAULT_OUTPUT = DATA_DIR / "cleaned" / "cache" / "v2_s3_deduped.jsonl"
DEFAULT_AUDIT_JSON = DATA_DIR / "cleaned" / "audit" / "v2" / "step3_dedup.json"
DEFAULT_DEDUP_MAP = DATA_DIR / "cleaned" / "problem_dedup_map.json"
DEFAULT_PROBLEMS_JSON = DATA_DIR / "verilog" / "problems.json"

# 稀缺错误类型保护优先级（数字越小优先级越高）
ERROR_TYPE_PRIORITY: dict[str, int] = {
    "CONSTRAINT": 0,
    "TLE": 1,
    "CE": 2,
    "WA": 2,
}

# 词法正则：同步识别字符串字面量与单行/块注释，避免误删字符串内的 // 或 /*
_RE_COMMENT = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*|/\*[\s\S]*?\*/)')

# Verilog 词法切分正则：忽略纯空白排版，完整保留字符串、进制字面量、标识符、多字符运算符与标点
_RE_VERILOG_TOKEN = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|\d*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+"
    r"|\d+"
    r"|[A-Za-z_`\$][A-Za-z0-9_\$]*"
    r"|===|!==|<=|>=|==|!=|&&|\|\||<<<|>>>|<<|>>|\^\~|\~\^|\~&|\~\|"
    r"|[^\s]"
)


# ---------------------------------------------------------------------------
# 词法归一化、Shingle 构造与补丁特征提取
# ---------------------------------------------------------------------------


def strip_verilog_comments(code: str, replacement: str = " ") -> str:
    """移除 Verilog 注释，同时完整保留字符串字面量中的内容。"""
    return _RE_COMMENT.sub(
        lambda m: m.group(1) if m.group(1) is not None else replacement,
        code,
    )


def tokenize_verilog(code: str) -> list[str]:
    """将去注释后的 Verilog 代码切分为标准词法 Token 序列。"""
    cleaned = strip_verilog_comments(code, replacement=" ")
    return _RE_VERILOG_TOKEN.findall(cleaned)


def hash_token_sequence(tokens: list[str]) -> str:
    """对 Token 序列计算稳定的 MD5 摘要，用于判断代码是否词法等价。"""
    joined = "\x1f".join(tokens)
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def build_token_shingles(tokens: list[str], k: int = 5) -> set[tuple[str, ...]]:
    """构造 k-gram 词法集合；当代码短于 k 个 Token 时退化为整段单元素集合。"""
    if not tokens:
        return set()
    if len(tokens) < k:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _normalize_semantic_lines(code: str) -> list[str]:
    """去掉注释并压缩行内空白，返回非空代码行列表（用于对齐提取补丁差异）。"""
    cleaned = strip_verilog_comments(code, replacement="")
    result: list[str] = []
    for line in cleaned.splitlines():
        compact = " ".join(line.split())
        if compact:
            result.append(compact)
    return result


def build_patch_2gram_shingles(fail_code: str, ac_code: str) -> set[tuple[str, ...]]:
    """提取补丁差异区间的带方向 2-gram Token 集合。

    设计说明：
      - 只针对 SequenceMatcher 识别出的非 equal 改动块提取特征，不受未改动模板代码干扰；
      - 分别给删除/修改前（'F'）与新增/修改后（'A'）的词法序列生成 2-gram，
        既能区分同一代码框架上的不同 Bug，又能容忍同类修复的少量局部写法差异。
    """
    fail_lines = _normalize_semantic_lines(fail_code)
    ac_lines = _normalize_semantic_lines(ac_code)
    matcher = difflib.SequenceMatcher(None, fail_lines, ac_lines, autojunk=False)
    shingles: set[tuple[str, ...]] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        fail_toks = _RE_VERILOG_TOKEN.findall(" ".join(fail_lines[i1:i2]))
        ac_toks = _RE_VERILOG_TOKEN.findall(" ".join(ac_lines[j1:j2]))
        if fail_toks:
            if len(fail_toks) == 1:
                shingles.add(("F", fail_toks[0]))
            else:
                for idx in range(len(fail_toks) - 1):
                    shingles.add(("F", fail_toks[idx], fail_toks[idx + 1]))
        if ac_toks:
            if len(ac_toks) == 1:
                shingles.add(("A", ac_toks[0]))
            else:
                for idx in range(len(ac_toks) - 1):
                    shingles.add(("A", ac_toks[idx], ac_toks[idx + 1]))
    return shingles


def jaccard_similarity(set_a: set[Any], set_b: set[Any]) -> float:
    """计算两个集合的精确 Jaccard 相似度（双空集合约定为 1.0）。"""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    return inter / (len(set_a) + len(set_b) - inter)


def exact_jaccard_pairs(
    shingle_sets: list[set[tuple[str, ...]]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """基于全局稀缺频次排序与前缀过滤，精确找出所有 Jaccard >= threshold 的索引对。

    数学保证：
      设集合 A、B 均按同一全局元素顺序排列且 |A| <= |B|，若 Jaccard(A, B) >= t，
      则 |A ∩ B| >= ceil(t * |B|) >= ceil(t * |A|)。
      因此 A ∩ B 中排在最前的元素必然同时落在 A 的前 |A| - ceil(t*|A|) + 1 个元素，
      以及 B 的前 |B| - ceil(t*|B|) + 1 个元素中，不会漏检任何真实相似对。
      计算前缀长度时加入 1e-12 容差，避免浮点精度导致前缀短 1 位。
    """
    n = len(shingle_sets)
    if n < 2:
        return []

    freq: Counter[tuple[str, ...]] = Counter()
    for s in shingle_sets:
        freq.update(s)

    ordered: list[list[tuple[str, ...]]] = [
        sorted(s, key=lambda tok: (freq[tok], tok)) for s in shingle_sets
    ]
    inv_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    pairs: list[tuple[int, int, float]] = []

    # 按集合大小从小到大扫描，配合长度下界剪枝提升效率
    sorted_indices = sorted(range(n), key=lambda i: (len(shingle_sets[i]), i))
    for idx in sorted_indices:
        cur_set = shingle_sets[idx]
        cur_len = len(cur_set)
        if cur_len == 0:
            continue

        min_overlap = math.ceil(threshold * cur_len - 1e-12)
        prefix_len = max(1, cur_len - min_overlap + 1)
        prefix_tokens = ordered[idx][:prefix_len]

        candidates: set[int] = set()
        for tok in prefix_tokens:
            for other in inv_index.get(tok, ()):
                candidates.add(other)

        min_other_len = threshold * cur_len - 1e-12
        for other in candidates:
            other_set = shingle_sets[other]
            other_len = len(other_set)
            if other_len < min_other_len:
                continue
            inter = len(cur_set & other_set)
            sim = inter / (cur_len + other_len - inter)
            if sim + 1e-12 >= threshold:
                a, b = (other, idx) if other < idx else (idx, other)
                pairs.append((a, b, sim))

        for tok in prefix_tokens:
            inv_index[tok].append(idx)

    pairs.sort()
    return pairs


# ---------------------------------------------------------------------------
# 样本优先级排序辅助函数
# ---------------------------------------------------------------------------


def _extract_s2_quality(rec: dict[str, Any]) -> tuple[int, int, int]:
    """提取第二步产出的补丁紧凑度三元组：(块数, 实质改动行数, 是否含注释改动)。"""
    meta = rec.get("v2_s2_meta") or {}
    return (
        int(meta.get("final_hunks", 99)),
        int(meta.get("final_sem_changed", 999)),
        1 if meta.get("has_comment_diff", False) else 0,
    )


def sort_layer1_candidates(
    group: list[dict[str, Any]],
    ac_hash_map: dict[str, str],
) -> list[dict[str, Any]]:
    """第一层组内排序（靠前更优）：块数 -> 行数 -> 无注释 -> 多数改法 -> 提交最新 -> pair_id。"""
    ac_counts = Counter(ac_hash_map[r["pair_id"]] for r in group)
    # 利用 Python 稳定排序从次要键到主要键依次排，避免时间戳字符串倒排构造开销
    ordered = sorted(group, key=lambda r: str(r["pair_id"]))
    ordered.sort(key=lambda r: str(r.get("ac_submitted_at") or ""), reverse=True)
    ordered.sort(
        key=lambda r: (
            *_extract_s2_quality(r),
            -ac_counts[ac_hash_map[r["pair_id"]]],
        )
    )
    return ordered


def sort_quality_with_rare_et(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """第二层与第三层通用排序（靠前更优）：稀缺错误类型优先 -> 块数 -> 行数 -> 无注释 -> 最新 -> pair_id。"""
    ordered = sorted(group, key=lambda r: str(r["pair_id"]))
    ordered.sort(key=lambda r: str(r.get("ac_submitted_at") or ""), reverse=True)
    ordered.sort(
        key=lambda r: (
            ERROR_TYPE_PRIORITY.get(str(r.get("error_type", "")), 2),
            *_extract_s2_quality(r),
        )
    )
    return ordered


# ---------------------------------------------------------------------------
# 三层核心去重函数
# ---------------------------------------------------------------------------


def dedup_layer1_exact_conflicts(
    records: list[dict[str, Any]],
    fail_hash_map: dict[str, str],
    ac_hash_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """第一层：按 (problem_id, fail_tok_hash) 处理完全等价错代码的重复与多解冲突。"""
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        pid = int(rec["problem_id"])
        groups[(pid, fail_hash_map[rec["pair_id"]])].append(rec)

    kept: list[dict[str, Any]] = []
    meta_by_pair: dict[str, dict[str, Any]] = {}

    multi_groups = 0
    same_ac_groups = 0
    conflict_groups = 0
    diff_error_type_groups = 0
    majority_override_latest_groups = 0
    conflict_samples: list[dict[str, Any]] = []

    for (pid, _fhash), grp in groups.items():
        ranked = sort_layer1_candidates(grp, ac_hash_map)
        winner = ranked[0]
        kept.append(winner)

        unique_acs = {ac_hash_map[r["pair_id"]] for r in grp}
        is_conflict = len(unique_acs) > 1
        meta_by_pair[winner["pair_id"]] = {
            "l1_group_size": len(grp),
            "l1_unique_ac_count": len(unique_acs),
            "l1_is_conflict": is_conflict,
        }

        if len(grp) > 1:
            multi_groups += 1
            if is_conflict:
                conflict_groups += 1
                # 检查在最小改动打平的子集中，多数投票是否改写了“纯按时间最新”的选择
                best_q = _extract_s2_quality(winner)
                tied = [r for r in grp if _extract_s2_quality(r) == best_q]
                if len({ac_hash_map[r["pair_id"]] for r in tied}) > 1:
                    latest_tied = sorted(
                        sorted(tied, key=lambda r: str(r["pair_id"])),
                        key=lambda r: str(r.get("ac_submitted_at") or ""),
                        reverse=True,
                    )[0]
                    if ac_hash_map[latest_tied["pair_id"]] != ac_hash_map[winner["pair_id"]]:
                        majority_override_latest_groups += 1
                conflict_samples.append(
                    {
                        "problem_id": pid,
                        "group_size": len(grp),
                        "unique_ac_count": len(unique_acs),
                        "kept_pair_id": winner["pair_id"],
                        "kept_error_type": winner.get("error_type"),
                        "kept_hunks": (winner.get("v2_s2_meta") or {}).get("final_hunks"),
                        "kept_sem_changed": (winner.get("v2_s2_meta") or {}).get("final_sem_changed"),
                    }
                )
            else:
                same_ac_groups += 1

            if len({r.get("error_type") for r in grp}) > 1:
                diff_error_type_groups += 1

    # 按原输入顺序稳定输出，便于复现与对比
    orig_pos = {r["pair_id"]: idx for idx, r in enumerate(records)}
    kept.sort(key=lambda r: orig_pos[r["pair_id"]])

    conflict_samples.sort(key=lambda x: (-x["group_size"], x["kept_pair_id"]))
    stats = {
        "entered": len(records),
        "kept": len(kept),
        "dropped": len(records) - len(kept),
        "multi_record_groups": multi_groups,
        "exact_same_ac_groups": same_ac_groups,
        "true_conflict_groups": conflict_groups,
        "diff_error_type_groups": diff_error_type_groups,
        "majority_override_latest_groups": majority_override_latest_groups,
        "top_conflict_samples": conflict_samples[:15],
    }
    return kept, meta_by_pair, stats


def dedup_layer2_user_problem(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """第二层：按 (problem_id, user_hash) 去重，同学生同题最多保留 1 条并优先保护稀缺错误类型。"""
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[(int(rec["problem_id"]), str(rec["user_hash"]))].append(rec)

    kept: list[dict[str, Any]] = []
    meta_by_pair: dict[str, dict[str, Any]] = {}

    multi_groups = 0
    rare_et_saved: Counter[str] = Counter()
    group_size_dist: Counter[int] = Counter()

    for _key, grp in groups.items():
        group_size_dist[len(grp)] += 1
        ranked = sort_quality_with_rare_et(grp)
        winner = ranked[0]
        kept.append(winner)
        meta_by_pair[winner["pair_id"]] = {"l2_group_size": len(grp)}

        if len(grp) > 1:
            multi_groups += 1
            # 统计稀缺错误类型保护实际挽救了多少条样本（对比不看错误类型的纯改动排序）
            naive_ranked = sorted(grp, key=lambda r: str(r["pair_id"]))
            naive_ranked.sort(key=lambda r: str(r.get("ac_submitted_at") or ""), reverse=True)
            naive_ranked.sort(key=_extract_s2_quality)
            if naive_ranked[0]["pair_id"] != winner["pair_id"]:
                rare_et_saved[str(winner.get("error_type"))] += 1

    orig_pos = {r["pair_id"]: idx for idx, r in enumerate(records)}
    kept.sort(key=lambda r: orig_pos[r["pair_id"]])

    stats = {
        "entered": len(records),
        "kept": len(kept),
        "dropped": len(records) - len(kept),
        "multi_record_groups": multi_groups,
        "rare_error_type_saved": dict(rare_et_saved),
        "group_size_dist": {str(k): v for k, v in sorted(group_size_dist.items())},
    }
    return kept, meta_by_pair, stats


def dedup_layer3_intra_problem_near_dup(
    records: list[dict[str, Any]],
    shingles_map: dict[str, set[tuple[str, ...]]],
    patch_shingles_map: dict[str, set[tuple[str, ...]]],
    fail_sim_threshold: float = 0.85,
    patch_sim_threshold: float = 0.40,
    hard_fail_sim_threshold: float = 0.95,
    require_same_error_type: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """第三层：题内精确 5-gram + 补丁保护双条件 + 贪心中心聚类去重。"""
    by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_pid[int(rec["problem_id"])].append(rec)

    kept: list[dict[str, Any]] = []
    meta_by_pair: dict[str, dict[str, Any]] = {}

    total_raw_fail_edges = 0
    filtered_diff_et_edges = 0
    filtered_diff_patch_edges = 0
    accepted_patch_match_edges = 0
    accepted_hard_override_edges = 0
    multi_clusters = 0
    max_cluster_size = 1
    max_cluster_pid: int | None = None
    cluster_samples: list[dict[str, Any]] = []
    per_problem_drops: list[dict[str, Any]] = []

    for pid in sorted(by_pid.keys()):
        grp = by_pid[pid]
        n = len(grp)
        sh_list = [shingles_map[r["pair_id"]] for r in grp]
        raw_edges = exact_jaccard_pairs(sh_list, fail_sim_threshold)
        total_raw_fail_edges += len(raw_edges)

        # 按同错误类型与补丁双条件建无向邻接表
        adj: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        for u, v, fail_sim in raw_edges:
            if require_same_error_type and grp[u].get("error_type") != grp[v].get("error_type"):
                filtered_diff_et_edges += 1
                continue
            p_sim = jaccard_similarity(
                patch_shingles_map[grp[u]["pair_id"]],
                patch_shingles_map[grp[v]["pair_id"]],
            )
            if p_sim + 1e-12 >= patch_sim_threshold:
                accepted_patch_match_edges += 1
            elif fail_sim + 1e-12 >= hard_fail_sim_threshold:
                accepted_hard_override_edges += 1
            else:
                filtered_diff_patch_edges += 1
                continue
            adj[u].append((v, fail_sim, p_sim))
            adj[v].append((u, fail_sim, p_sim))

        # 按质量排序后执行贪心中心聚类：每个被吸收样本均与中心代表直接满足相似条件
        ranked_records = sort_quality_with_rare_et(grp)
        idx_by_pid_local = {r["pair_id"]: idx for idx, r in enumerate(grp)}
        order = [idx_by_pid_local[r["pair_id"]] for r in ranked_records]

        visited = [False] * n
        pid_kept = 0
        for leader_idx in order:
            if visited[leader_idx]:
                continue
            visited[leader_idx] = True
            leader_rec = grp[leader_idx]
            absorbed_sims: list[float] = []
            absorbed_ids: list[str] = []

            # 对邻居按相似度降序处理以保持统计确定性
            for nb_idx, f_sim, _p_sim in sorted(adj[leader_idx], key=lambda x: (-x[1], x[0])):
                if not visited[nb_idx]:
                    visited[nb_idx] = True
                    absorbed_sims.append(f_sim)
                    absorbed_ids.append(grp[nb_idx]["pair_id"])

            cl_size = 1 + len(absorbed_ids)
            pid_kept += 1
            kept.append(leader_rec)
            meta_by_pair[leader_rec["pair_id"]] = {
                "l3_cluster_size": cl_size,
                "l3_max_sim": round(max(absorbed_sims), 4) if absorbed_sims else None,
                "l3_min_sim": round(min(absorbed_sims), 4) if absorbed_sims else None,
            }

            if cl_size > 1:
                multi_clusters += 1
                if cl_size > max_cluster_size:
                    max_cluster_size = cl_size
                    max_cluster_pid = pid
                cluster_samples.append(
                    {
                        "problem_id": pid,
                        "cluster_size": cl_size,
                        "leader_pair_id": leader_rec["pair_id"],
                        "error_type": leader_rec.get("error_type"),
                        "min_sim_to_leader": round(min(absorbed_sims), 4),
                        "max_sim_to_leader": round(max(absorbed_sims), 4),
                        "absorbed_sample_ids": absorbed_ids[:5],
                    }
                )

        if pid_kept < n:
            per_problem_drops.append(
                {
                    "problem_id": pid,
                    "before": n,
                    "after": pid_kept,
                    "dropped": n - pid_kept,
                    "drop_rate": round((n - pid_kept) / n, 4),
                }
            )

    orig_pos = {r["pair_id"]: idx for idx, r in enumerate(records)}
    kept.sort(key=lambda r: orig_pos[r["pair_id"]])

    cluster_samples.sort(key=lambda x: (-x["cluster_size"], x["leader_pair_id"]))
    per_problem_drops.sort(key=lambda x: (-x["dropped"], x["problem_id"]))

    stats = {
        "entered": len(records),
        "kept": len(kept),
        "dropped": len(records) - len(kept),
        "raw_fail_sim_edges": total_raw_fail_edges,
        "filtered_diff_error_type_edges": filtered_diff_et_edges,
        "filtered_diff_patch_edges": filtered_diff_patch_edges,
        "accepted_patch_match_edges": accepted_patch_match_edges,
        "accepted_hard_override_edges": accepted_hard_override_edges,
        "multi_member_clusters": multi_clusters,
        "max_cluster_size": max_cluster_size,
        "max_cluster_problem_id": max_cluster_pid,
        "top_clusters": cluster_samples[:15],
        "top_dropped_problems": per_problem_drops[:15],
    }
    return kept, meta_by_pair, stats


# ---------------------------------------------------------------------------
# 跨题高相似审计（为第四步防泄漏切分提供核验）
# ---------------------------------------------------------------------------


def load_leakage_group_pairs(dedup_map_path: Path) -> set[tuple[int, int]]:
    """读取 problem_dedup_map.json 中已登记的 Verilog 防泄漏题目对集合。"""
    if not dedup_map_path.exists():
        return set()
    with open(dedup_map_path, encoding="utf-8") as f:
        data = json.load(f)
    covered: set[tuple[int, int]] = set()
    for grp in data.get("leakage_groups", []):
        if grp.get("domain") != "verilog":
            continue
        pids = [int(p) for p in grp.get("canonical_pids", [])]
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                a, b = (pids[i], pids[j]) if pids[i] < pids[j] else (pids[j], pids[i])
                covered.add((a, b))
    return covered


def load_problem_names(problems_path: Path) -> dict[int, str]:
    """读取题目 ID 到名称的映射（仅用于统计输出更易读）。"""
    if not problems_path.exists():
        return {}
    with open(problems_path, encoding="utf-8") as f:
        raw = json.load(f)
    names: dict[int, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            names[int(k)] = str(v.get("name") or v.get("title") or k)
    elif isinstance(raw, list):
        for v in raw:
            names[int(v["id"])] = str(v.get("name") or v.get("title") or v["id"])
    return names


def audit_cross_problem_similarity(
    records: list[dict[str, Any]],
    shingles_map: dict[str, set[tuple[str, ...]]],
    covered_pairs: set[tuple[int, int]],
    prob_names: dict[int, str],
    threshold: float = 0.80,
) -> dict[str, Any]:
    """全库扫描跨题 5-gram 相似度 >= threshold 的配对，核验是否均已被防泄漏组覆盖。"""
    sh_list = [shingles_map[r["pair_id"]] for r in records]
    all_pairs = exact_jaccard_pairs(sh_list, threshold)

    pair_counts: Counter[tuple[int, int]] = Counter()
    max_sim_by_pair: dict[tuple[int, int], float] = {}
    for u, v, sim in all_pairs:
        p1, p2 = int(records[u]["problem_id"]), int(records[v]["problem_id"])
        if p1 == p2:
            continue
        key = (p1, p2) if p1 < p2 else (p2, p1)
        pair_counts[key] += 1
        if sim > max_sim_by_pair.get(key, 0.0):
            max_sim_by_pair[key] = sim

    details: list[dict[str, Any]] = []
    uncovered_count = 0
    for (p1, p2), cnt in pair_counts.most_common():
        is_covered = (p1, p2) in covered_pairs
        if not is_covered:
            uncovered_count += 1
        details.append(
            {
                "problem_ids": [p1, p2],
                "problem_names": [prob_names.get(p1, str(p1)), prob_names.get(p2, str(p2))],
                "high_sim_pairs": cnt,
                "max_jaccard": round(max_sim_by_pair[(p1, p2)], 4),
                "covered_by_leakage_groups": is_covered,
            }
        )

    return {
        "threshold": threshold,
        "cross_problem_pair_groups": len(details),
        "uncovered_problem_pair_groups": uncovered_count,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 端到端流水线编排与命令行入口
# ---------------------------------------------------------------------------


def run_step3_pipeline(
    records: list[dict[str, Any]],
    *,
    shingle_k: int = 5,
    fail_sim_threshold: float = 0.85,
    patch_sim_threshold: float = 0.40,
    hard_fail_sim_threshold: float = 0.95,
    require_same_error_type: bool = True,
    cross_problem_threshold: float = 0.80,
    dedup_map_path: Path = DEFAULT_DEDUP_MAP,
    problems_path: Path = DEFAULT_PROBLEMS_JSON,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """执行完整第三步三层去重并返回 (留存记录列表, 结构化审计统计)。"""
    t0 = time.perf_counter()

    # 预计算词法哈希、5-gram 集合与补丁 2-gram 集合
    fail_hash_map: dict[str, str] = {}
    ac_hash_map: dict[str, str] = {}
    shingles_map: dict[str, set[tuple[str, ...]]] = {}
    patch_shingles_map: dict[str, set[tuple[str, ...]]] = {}

    for rec in records:
        pid_key = rec["pair_id"]
        fail_toks = tokenize_verilog(rec["fail_code"])
        ac_toks = tokenize_verilog(rec["ac_code"])
        fail_hash_map[pid_key] = hash_token_sequence(fail_toks)
        ac_hash_map[pid_key] = hash_token_sequence(ac_toks)
        shingles_map[pid_key] = build_token_shingles(fail_toks, k=shingle_k)
        patch_shingles_map[pid_key] = build_patch_2gram_shingles(rec["fail_code"], rec["ac_code"])

    # 第一层：同一错代码冲突处理
    after_l1, l1_meta, l1_stats = dedup_layer1_exact_conflicts(
        records, fail_hash_map, ac_hash_map
    )

    # 第二层：同学生同题去重（稀缺错误类型优先）
    after_l2, l2_meta, l2_stats = dedup_layer2_user_problem(after_l1)

    # 第三层：题内精确 5-gram + 补丁保护 + 贪心中心聚类
    after_l3, l3_meta, l3_stats = dedup_layer3_intra_problem_near_dup(
        after_l2,
        shingles_map,
        patch_shingles_map,
        fail_sim_threshold=fail_sim_threshold,
        patch_sim_threshold=patch_sim_threshold,
        hard_fail_sim_threshold=hard_fail_sim_threshold,
        require_same_error_type=require_same_error_type,
    )

    # 为最终留存记录写入可追溯元数据 v2_s3_meta（不修改原有业务字段）
    output_records: list[dict[str, Any]] = []
    for rec in after_l3:
        pid_key = rec["pair_id"]
        out_rec = dict(rec)
        out_rec["v2_s3_meta"] = {
            "fail_tok_hash": fail_hash_map[pid_key],
            "ac_tok_hash": ac_hash_map[pid_key],
            **l1_meta[pid_key],
            **l2_meta[pid_key],
            **l3_meta[pid_key],
        }
        output_records.append(out_rec)

    # 跨题高相似审计
    covered_pairs = load_leakage_group_pairs(dedup_map_path)
    prob_names = load_problem_names(problems_path)
    cross_audit = audit_cross_problem_similarity(
        output_records,
        shingles_map,
        covered_pairs,
        prob_names,
        threshold=cross_problem_threshold,
    )

    elapsed = round(time.perf_counter() - t0, 2)

    probs_before = {int(r["problem_id"]) for r in records}
    probs_after = {int(r["problem_id"]) for r in output_records}
    users_before = {str(r["user_hash"]) for r in records}
    users_after = {str(r["user_hash"]) for r in output_records}
    pid_counts_after = Counter(int(r["problem_id"]) for r in output_records)

    audit: dict[str, Any] = {
        "step": "v2_step3_dedup",
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "shingle_k": shingle_k,
            "fail_sim_threshold": fail_sim_threshold,
            "patch_sim_threshold": patch_sim_threshold,
            "hard_fail_sim_threshold": hard_fail_sim_threshold,
            "require_same_error_type": require_same_error_type,
            "cross_problem_threshold": cross_problem_threshold,
            "error_type_priority": ERROR_TYPE_PRIORITY,
        },
        "summary": {
            "entered": len(records),
            "after_layer1": len(after_l1),
            "after_layer2": len(after_l2),
            "kept": len(output_records),
            "dropped_total": len(records) - len(output_records),
            "keep_rate": round(len(output_records) / len(records), 4) if records else 0.0,
            "problems_before": len(probs_before),
            "problems_after": len(probs_after),
            "dropped_problems": sorted(probs_before - probs_after),
            "users_before": len(users_before),
            "users_after": len(users_after),
            "elapsed_sec": elapsed,
        },
        "error_type_funnel": {
            "before": dict(Counter(str(r.get("error_type")) for r in records)),
            "after_layer1": dict(Counter(str(r.get("error_type")) for r in after_l1)),
            "after_layer2": dict(Counter(str(r.get("error_type")) for r in after_l2)),
            "after_layer3": dict(Counter(str(r.get("error_type")) for r in output_records)),
        },
        "layer1_exact_conflicts": l1_stats,
        "layer2_user_problem": l2_stats,
        "layer3_intra_problem_near_dup": l3_stats,
        "cross_problem_similarity_audit": cross_audit,
        "problem_size_buckets_after": {
            "ge_200": sum(1 for c in pid_counts_after.values() if c >= 200),
            "80_to_199": sum(1 for c in pid_counts_after.values() if 80 <= c < 200),
            "20_to_79": sum(1 for c in pid_counts_after.values() if 20 <= c < 80),
            "5_to_19": sum(1 for c in pid_counts_after.values() if 5 <= c < 20),
            "1_to_4": sum(1 for c in pid_counts_after.values() if c < 5),
        },
        "top_15_problems_after": [
            {
                "problem_id": pid,
                "name": prob_names.get(pid, str(pid)),
                "count": cnt,
            }
            for pid, cnt in pid_counts_after.most_common(15)
        ],
    }
    return output_records, audit


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="V2 流水线第三步：冲突处理与多层次去重")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="输入 JSONL 路径")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出去重后 JSONL 路径")
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON, help="输出结构化统计 JSON 路径")
    parser.add_argument("--dedup-map", type=Path, default=DEFAULT_DEDUP_MAP, help="重复题与防泄漏组映射文件")
    parser.add_argument("--problems-json", type=Path, default=DEFAULT_PROBLEMS_JSON, help="题目元信息文件")
    parser.add_argument("--shingle-k", type=int, default=5, help="错代码词法 k-gram 长度（默认 5）")
    parser.add_argument("--fail-sim", type=float, default=0.85, help="题内错代码 5-gram Jaccard 合并门槛（默认 0.85）")
    parser.add_argument("--patch-sim", type=float, default=0.40, help="补丁 2-gram Jaccard 保护门槛（默认 0.40）")
    parser.add_argument("--hard-fail-sim", type=float, default=0.95, help="极高错代码相似度兜底合并门槛（默认 0.95）")
    parser.add_argument("--cross-sim", type=float, default=0.80, help="跨题相似度核验门槛（默认 0.80）")
    return parser.parse_args()


def main() -> None:
    """命令行主入口：读取第二步输出，执行三层去重并保存数据与统计 JSON。"""
    args = parse_args()

    records: list[dict[str, Any]] = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    kept_records, audit = run_step3_pipeline(
        records,
        shingle_k=args.shingle_k,
        fail_sim_threshold=args.fail_sim,
        patch_sim_threshold=args.patch_sim,
        hard_fail_sim_threshold=args.hard_fail_sim,
        cross_problem_threshold=args.cross_sim,
        dedup_map_path=args.dedup_map,
        problems_path=args.problems_json,
    )
    audit["input_path"] = str(args.input)
    audit["output_path"] = str(args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.audit_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    s = audit["summary"]
    et = audit["error_type_funnel"]["after_layer3"]
    cross = audit["cross_problem_similarity_audit"]
    print(
        f"[Step 3 完成] 输入 {s['entered']} -> L1 {s['after_layer1']} -> "
        f"L2 {s['after_layer2']} -> 最终留存 {s['kept']} 条 "
        f"(留存率 {s['keep_rate'] * 100:.2f}%，覆盖 {s['problems_after']}/{s['problems_before']} 题，"
        f"{s['users_after']} 名学生，耗时 {s['elapsed_sec']}s)"
    )
    print(f"  错误类型分布: {et}")
    print(
        f"  跨题高相似(>= {cross['threshold']}): 发现 {cross['cross_problem_pair_groups']} 组，"
        f"未覆盖 {cross['uncovered_problem_pair_groups']} 组"
    )
    print(f"  数据已保存到: {args.output}")
    print(f"  统计已保存到: {args.audit_json}")


if __name__ == "__main__":
    main()
