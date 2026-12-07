#!/usr/bin/env python3
"""Stage 2 异常样本 Error Discovery 数据准备脚本。

功能：
  1. 将 data/cleaned/audit/s2_smoke_anomalies.jsonl（249 条）与
     s1_normalized.jsonl、p0_canonical_problems.jsonl、problems.json 及官方 tb.v 关联，
     补全完整 fail_code、ac_code、Unified Diff、规范题面与测试台上下文；
  2. 提取结构与类别特征，使用纯 numpy 执行标准化 KMeans 聚类（8 簇）与 PCA 2D 投影，
     计算各簇凸包及数据集级分位数异常标记（Header Outlier Flags）；
  3. 按 65% 簇中心代表 + 35% 全量随机抽样生成多样化初始复核样本（20 条），
     落盘至 data/cleaned/audit/error_discovery_s2/ 供交互式复核界面使用。
"""

from __future__ import annotations

import difflib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ANOMALIES_PATH = REPO_ROOT / "data/cleaned/audit/s2_smoke_anomalies.jsonl"
S1_PATH = REPO_ROOT / "data/cleaned/cache/s1_normalized.jsonl"
CANON_PATH = REPO_ROOT / "data/synthetic/p0_canonical_problems.jsonl"
PROBLEMS_JSON = REPO_ROOT / "data/verilog/problems.json"
TC_DIR = REPO_ROOT / "data/verilog/testcases"
OUT_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_s2"

# 结构特征正则（仅用于无监督聚类辅助区分模式，不替代人工归因）
_RE_INITIAL = re.compile(r"\binitial\b")
_RE_MOD_STRING = re.compile(r"\bmodule\s+string\b")
_RE_FUNC_OR_TASK = re.compile(r"\b(?:function|task)\b")
_RE_PORT_REDECL = re.compile(r"\b(?:output|input)\s+(?:reg|wire)\b")


def compute_diff_info(fail_code: str, ac_code: str) -> dict[str, Any]:
    """计算 fail_code -> ac_code 的 Unified Diff 与行级结构指标。"""
    fail_lines = fail_code.splitlines()
    ac_lines = ac_code.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            fail_lines,
            ac_lines,
            fromfile="fail_solution.v",
            tofile="ac_solution.v",
            n=3,
            lineterm="",
        )
    )
    added = 0
    deleted = 0
    hunks = 0
    for ln in diff_lines:
        if ln.startswith("@@"):
            hunks += 1
        elif ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            deleted += 1

    changed = added + deleted
    denom = max(len(fail_lines), len(ac_lines), 1)
    return {
        "unified_diff": "\n".join(diff_lines),
        "fail_loc": len(fail_lines),
        "ac_loc": len(ac_lines),
        "diff_added": added,
        "diff_deleted": deleted,
        "changed_lines": changed,
        "num_hunks": hunks,
        "line_edit_ratio": round(changed / denom, 4),
    }


def load_tb_snippet(pid: int, tc_id: int | None, problems_by_pid: dict[int, dict[str, Any]]) -> tuple[str, int | None]:
    """从官方测试点压缩包读取失败测试点（或首个测试点）的 tb.v 内容。"""
    prob = problems_by_pid.get(pid)
    if not prob:
        return "", None
    tcs = prob.get("testcases") or []
    target_tc_id = tc_id
    if target_tc_id is None and tcs:
        target_tc_id = int(tcs[0].get("id") or tcs[0].get("testcase_id"))
    if target_tc_id is None:
        return "", None

    pid_dir = TC_DIR / str(pid)
    zips = sorted(pid_dir.glob(f"{target_tc_id}_*.zip"))
    if not zips and tcs:
        fallback_id = int(tcs[0].get("id") or tcs[0].get("testcase_id"))
        zips = sorted(pid_dir.glob(f"{fallback_id}_*.zip"))
        target_tc_id = fallback_id
    if not zips:
        return "", target_tc_id

    try:
        with zipfile.ZipFile(zips[0]) as zf:
            for name in zf.namelist():
                if name.startswith("__MACOSX/") or name.endswith("/"):
                    continue
                if Path(name).name == "tb.v":
                    raw = zf.read(name).decode("utf-8", errors="replace")
                    # 截断超长测试激励，保留模块例化与前 180 行以便快速定位端口与采样
                    lines = raw.splitlines()
                    if len(lines) > 180:
                        return "\n".join(lines[:180]) + f"\n// ... (已截断，共 {len(lines)} 行)", target_tc_id
                    return raw, target_tc_id
    except Exception:
        return "", target_tc_id
    return "", target_tc_id


def convex_hull_2d(points: list[tuple[float, float]]) -> list[list[float]]:
    """使用 Andrew 单调链算法计算二维点集凸包，用于聚类图背景区域绘制。"""
    pts = sorted(set((round(x, 5), round(y, 5)) for x, y in points))
    if len(pts) <= 2:
        return [[x, y] for x, y in pts]

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return [[x, y] for x, y in hull]


def kmeans_numpy(X: np.ndarray, k: int = 8, seed: int = 42, n_iter: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """纯 numpy 实现 KMeans++ 聚类，返回 (labels, centroids)。"""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = min(k, n)

    # KMeans++ 初始化中心，避免陷入局部退化簇
    centroids = np.empty((k, X.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centroids[0] = X[first_idx]
    for c in range(1, k):
        dists = np.min(
            np.sum((X[:, None, :] - centroids[None, :c, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists))
        if total <= 1e-12:
            centroids[c] = X[int(rng.integers(0, n))]
        else:
            probs = dists / total
            centroids[c] = X[int(rng.choice(n, p=probs))]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        d2 = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centroids[c] = X[mask].mean(axis=0)
            else:
                centroids[c] = X[int(rng.integers(0, n))]

    return labels, centroids


def pca_2d(X: np.ndarray) -> np.ndarray:
    """使用 SVD 将特征矩阵投影至二维平面用于可视化散点图。"""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[:2].T
    # 轻微归一化至 [-1, 1] 方便前端统一绘图比例
    scale = np.max(np.abs(proj), axis=0, keepdims=True)
    scale[scale < 1e-9] = 1.0
    return proj / scale


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载全部 Stage 2 冒烟异常记录
    anomalies: list[dict[str, Any]] = []
    with ANOMALIES_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                anomalies.append(json.loads(ln))
    target_pair_ids = {a["pair_id"] for a in anomalies}

    # 2. 按需索引 s1_normalized.jsonl，补全 fail_code / ac_code / 提交时间
    s1_by_id: dict[str, dict[str, Any]] = {}
    with S1_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            pid_key = rec.get("pair_id")
            if pid_key in target_pair_ids:
                s1_by_id[pid_key] = rec

    # 3. 加载规范题面与原始题目元数据
    canon_by_pid: dict[int, dict[str, Any]] = {}
    with CANON_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            c = json.loads(ln)
            if c.get("domain") == "verilog":
                canon_by_pid[int(c["problem_id"])] = c

    problems_by_pid: dict[int, dict[str, Any]] = {}
    for p in json.loads(PROBLEMS_JSON.read_text(encoding="utf-8")):
        problems_by_pid[int(p.get("id") or p.get("problem_id"))] = p

    # 4. 组装全量富上下文记录并计算 Diff 与结构指标
    tb_cache: dict[tuple[int, int | None], tuple[str, int | None]] = {}
    corpus: list[dict[str, Any]] = []

    for idx, anom in enumerate(anomalies):
        pair_id = anom["pair_id"]
        pid = int(anom["problem_id"])
        s1 = s1_by_id.get(pair_id, {})
        canon = canon_by_pid.get(pid, {})
        prob = problems_by_pid.get(pid, {})

        fail_code = s1.get("fail_code", "")
        ac_code = s1.get("ac_code", "")
        diff_info = compute_diff_info(fail_code, ac_code)

        failed_tc_id = anom.get("failed_tc_id")
        tb_key = (pid, failed_tc_id)
        if tb_key not in tb_cache:
            tb_cache[tb_key] = load_tb_snippet(pid, failed_tc_id, problems_by_pid)
        tb_snippet, tb_tc_id = tb_cache[tb_key]

        ac_ts = str(anom.get("ac_submitted_at") or "")
        ac_year = int(ac_ts[:4]) if len(ac_ts) >= 4 and ac_ts[:4].isdigit() else 2021

        corpus.append(
            {
                "id": pair_id,
                "idx": idx,
                "problem_id": pid,
                "raw_problem_id": anom.get("raw_problem_id"),
                "problem_name": prob.get("name") or canon.get("orig_name") or f"pid_{pid}",
                "anomaly_type": anom["anomaly_type"],
                "orig_error_type": anom["orig_error_type"],
                "local_result": anom["local_result"],
                "error_sig": anom["error_sig"],
                "orig_fail_tc_id": anom.get("orig_fail_tc_id"),
                "orig_tc_in_current": bool(anom.get("orig_tc_in_current")),
                "failed_tc_id": failed_tc_id,
                "ac_submitted_at": ac_ts,
                "ac_year": ac_year,
                "local_detail": anom.get("local_detail") or "",
                "orig_fail_comment": anom.get("orig_fail_comment") or s1.get("fail_comment") or "",
                "port_width_warn_fail": bool(anom.get("port_width_warn_fail", False)),
                "port_width_warn_ac": bool(anom.get("port_width_warn_ac", False)),
                "fail_code": fail_code,
                "ac_code": ac_code,
                "unified_diff": diff_info["unified_diff"],
                "stats": {
                    "fail_loc": diff_info["fail_loc"],
                    "ac_loc": diff_info["ac_loc"],
                    "diff_added": diff_info["diff_added"],
                    "diff_deleted": diff_info["diff_deleted"],
                    "changed_lines": diff_info["changed_lines"],
                    "num_hunks": diff_info["num_hunks"],
                    "line_edit_ratio": diff_info["line_edit_ratio"],
                    "has_initial": bool(_RE_INITIAL.search(ac_code)),
                    "has_mod_string": bool(_RE_MOD_STRING.search(ac_code)),
                    "has_func_or_task": bool(_RE_FUNC_OR_TASK.search(ac_code)),
                    "has_port_redecl": bool(_RE_PORT_REDECL.search(ac_code)),
                },
                "canonical_description": canon.get("canonical_description") or "",
                "spec_confidence": canon.get("confidence") or "",
                "spec_tier": canon.get("tier") or "",
                "tb_tc_id": tb_tc_id,
                "tb_snippet": tb_snippet,
                "outlier_flags": [],
            }
        )

    # 5. 计算全局结构分布与异常徽标（仅 top/bottom 10% 触发，保持 Header 简洁）
    changed_arr = np.array([r["stats"]["changed_lines"] for r in corpus], dtype=np.float64)
    loc_arr = np.array([r["stats"]["fail_loc"] for r in corpus], dtype=np.float64)
    ratio_arr = np.array([r["stats"]["line_edit_ratio"] for r in corpus], dtype=np.float64)

    p90_changed = float(np.percentile(changed_arr, 90))
    p90_loc = float(np.percentile(loc_arr, 90))
    p10_loc = float(np.percentile(loc_arr, 10))
    p90_ratio = float(np.percentile(ratio_arr, 90))

    for r in corpus:
        flags: list[str] = []
        st = r["stats"]
        if st["changed_lines"] >= p90_changed and st["changed_lines"] > 0:
            pct = int(round(100 * float(np.mean(changed_arr < st["changed_lines"]))))
            flags.append(f"大改 {st['changed_lines']} 行 (> {pct}%)")
        elif st["line_edit_ratio"] >= p90_ratio and st["line_edit_ratio"] >= 0.4:
            flags.append(f"高编辑比 {st['line_edit_ratio']:.0%}")
        if st["fail_loc"] >= p90_loc:
            flags.append(f"长代码 {st['fail_loc']} 行 (Top 10%)")
        elif st["fail_loc"] <= p10_loc:
            flags.append(f"短代码 {st['fail_loc']} 行 (Bottom 10%)")
        if r["ac_year"] <= 2018:
            flags.append(f"极早期提交 ({r['ac_year']})")
        if not r["orig_tc_in_current"]:
            flags.append("原测试点已迁移")
        r["outlier_flags"] = flags[:2]  # 保持每条记录最多展示 2 个最关键异常旗标

    # 6. 构建特征矩阵执行 KMeans (k=8) + PCA 2D 投影
    anom_types = sorted({r["anomaly_type"] for r in corpus})
    sigs = sorted({r["error_sig"] for r in corpus})
    orig_errs = sorted({r["orig_error_type"] for r in corpus})
    pid_counts = Counter(r["problem_id"] for r in corpus)
    top_pids = [pid for pid, _ in pid_counts.most_common(10)]

    feats: list[list[float]] = []
    for r in corpus:
        st = r["stats"]
        row: list[float] = []
        # 类别维度权重稍高，保证不同异常机理优先分簇
        for t in anom_types:
            row.append(2.2 if r["anomaly_type"] == t else 0.0)
        for s in sigs:
            row.append(1.8 if r["error_sig"] == s else 0.0)
        for oe in orig_errs:
            row.append(0.9 if r["orig_error_type"] == oe else 0.0)
        for tp in top_pids:
            row.append(1.1 if r["problem_id"] == tp else 0.0)
        # 连续与布尔结构维度
        row.extend(
            [
                math.log1p(st["fail_loc"]),
                math.log1p(st["changed_lines"]),
                st["line_edit_ratio"],
                float(st["num_hunks"]),
                1.0 if r["orig_tc_in_current"] else 0.0,
                (r["ac_year"] - 2020) / 3.0,
                1.0 if r["orig_fail_comment"].strip() else 0.0,
                1.0 if st["has_mod_string"] else 0.0,
                1.0 if st["has_func_or_task"] else 0.0,
                1.0 if st["has_port_redecl"] else 0.0,
            ]
        )
        feats.append(row)

    X = np.array(feats, dtype=np.float64)
    # 设置标准差下限 0.35，防止仅 1~3 条命中的极稀疏独热特征被过度放大形成孤立单点簇
    std = np.maximum(X.std(axis=0, keepdims=True), 0.35)
    X_norm = (X - X.mean(axis=0, keepdims=True)) / std

    k_clusters = 8
    labels, centroids = kmeans_numpy(X_norm, k=k_clusters, seed=42)
    coords = pca_2d(X_norm)

    # 给每个簇生成简洁可读的语义标题（基于簇内主异常类型 + 主签名 + 高频题）
    cluster_members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(labels):
        cluster_members[int(c)].append(i)

    cluster_meta: dict[int, dict[str, Any]] = {}
    for c in range(k_clusters):
        idxs = cluster_members[c]
        top_anom = Counter(corpus[i]["anomaly_type"] for i in idxs).most_common(1)[0][0]
        top_sig = Counter(corpus[i]["error_sig"] for i in idxs).most_common(1)[0][0]
        top_pid = Counter(corpus[i]["problem_id"] for i in idxs).most_common(1)[0][0]
        pts = [(float(coords[i, 0]), float(coords[i, 1])) for i in idxs]
        cluster_meta[c] = {
            "id": c,
            "name": f"C{c}: {top_anom} / {top_sig} (pid={top_pid}等, n={len(idxs)})",
            "count": len(idxs),
            "hull": convex_hull_2d(pts),
        }
        for i in idxs:
            corpus[i]["cluster"] = c
            corpus[i]["cluster_name"] = cluster_meta[c]["name"]

    # 7. 多样化初始抽样：20 条（约 65% 簇代表 + 35% 全局随机，去重）
    rng = random.Random(42)
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    used_pids_in_rep: Counter[int] = Counter()

    # 每簇挑 1–2 个离质心最近且尽量覆盖不同 problem_id / anomaly_type 的代表样本（目标 13 条）
    for c in range(k_clusters):
        idxs = cluster_members[c]
        dists = sorted(
            idxs,
            key=lambda i: float(np.sum((X_norm[i] - centroids[c]) ** 2)),
        )
        quota = 2 if len(idxs) >= 22 else 1
        picked_for_c = 0
        for i in dists:
            if i in selected_set:
                continue
            # 若已有同题代表则尽量跳到下一个近质心点，提升跨题多样性
            if picked_for_c >= 1 and used_pids_in_rep[corpus[i]["problem_id"]] >= 2 and len(dists) > 3:
                continue
            selected_indices.append(i)
            selected_set.add(i)
            used_pids_in_rep[corpus[i]["problem_id"]] += 1
            picked_for_c += 1
            if picked_for_c >= quota:
                break

    # 若簇代表不足 13 条，按大簇补齐至 13 条
    big_clusters = sorted(range(k_clusters), key=lambda c: len(cluster_members[c]), reverse=True)
    for c in big_clusters:
        if len(selected_indices) >= 13:
            break
        dists = sorted(
            cluster_members[c],
            key=lambda i: float(np.sum((X_norm[i] - centroids[c]) ** 2)),
        )
        for i in dists:
            if i not in selected_set:
                selected_indices.append(i)
                selected_set.add(i)
                break

    # 全局随机补充至 20 条（35% 随机探索，弥补聚类盲区）
    remaining = [i for i in range(len(corpus)) if i not in selected_set]
    rng.shuffle(remaining)
    random_picks: set[int] = set()
    for i in remaining:
        if len(selected_indices) >= 20:
            break
        selected_indices.append(i)
        selected_set.add(i)
        random_picks.add(i)

    sample_entries = [
        {
            "id": corpus[i]["id"],
            "selection_reason": "random_explore" if i in random_picks else f"cluster_rep_C{corpus[i]['cluster']}",
            "cluster": corpus[i]["cluster"],
        }
        for i in selected_indices
    ]

    # 8. 构造 2D 聚类图数据 graph.json
    graph_nodes = [
        {
            "id": r["id"],
            "x": round(float(coords[i, 0]), 5),
            "y": round(float(coords[i, 1]), 5),
            "cluster": r["cluster"],
            "anomaly_type": r["anomaly_type"],
            "error_sig": r["error_sig"],
            "problem_id": r["problem_id"],
            "problem_name": r["problem_name"],
            "orig_error_type": r["orig_error_type"],
            "local_result": r["local_result"],
            "in_sample": i in selected_set,
        }
        for i, r in enumerate(corpus)
    ]

    # 9. 落盘全部文件（若 annotations.json 已存在则保留历史标注）
    (OUT_DIR / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "samples.json").write_text(json.dumps(sample_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "graph.json").write_text(
        json.dumps({"nodes": graph_nodes, "clusters": list(cluster_meta.values())}, ensure_ascii=False),
        encoding="utf-8",
    )
    for fname, default_val in (("annotations.json", []), ("patterns.json", {}), ("suggestions.json", [])):
        p = OUT_DIR / fname
        if not p.exists():
            p.write_text(json.dumps(default_val, ensure_ascii=False, indent=2), encoding="utf-8")

    # 10. 输出准备摘要
    print(f"[prepare_s2_error_discovery] 已生成 {len(corpus)} 条富上下文记录，输出目录：{OUT_DIR}")
    print("聚类分布（8 簇）：")
    for c in range(k_clusters):
        print(f"  - {cluster_meta[c]['name']}")
    print(f"\n初始抽样 {len(sample_entries)} 条（簇代表 {len(sample_entries) - len(random_picks)} 条 + 随机 {len(random_picks)} 条）：")
    print("  anomaly_type 分布:", dict(Counter(corpus[i]["anomaly_type"] for i in selected_indices)))
    print("  error_sig 分布:", dict(Counter(corpus[i]["error_sig"] for i in selected_indices)))
    print("  覆盖独立题目数:", len({corpus[i]["problem_id"] for i in selected_indices}))


if __name__ == "__main__":
    main()
