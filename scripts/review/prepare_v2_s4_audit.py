#!/usr/bin/env python3
"""第四步切分结果（v2_s4_split.jsonl）人工数据审查数据准备脚本。

功能：
  1. 扫描 data/cleaned/cache/v2_s4_split.jsonl 全部 10,565 条记录（覆盖 train / dev / test，
     并区分 seen / unseen），结合标准题面与官方测试台 tb.v，计算残余风险特征与全量分位数；
  2. 按 A–E 五大切面分层抽样构建 560 条后台图谱语料池（corpus.json）：
       - A（裁剪与清理副作用）：低测点 LOHO、LOHO 删 ≥3 块、防还原拦截、残余注释差异、评测集 LOHO
       - B（硬件带病隐患）：组合 case 缺 default、组合 if 缺 else、显式敏感列表、AC 新增/无复位 initial、纯删行、x/z/casex/多模块
       - C（测点与反馈薄弱）：1–2 个测试点、无有效输出、CE 截断、TLE/CONSTRAINT、失联测点重放、medium/Tier C 题面
       - D（长度与编辑边界）：10–15 行大改、3 块分散改动、>25% 短文件豁免、>250 行长代码、多解冲突胜出
       - E（跨分布随机基线）：按 split_group 与题目热度档位（热门/中频/低频/长尾）均衡纯随机
  3. 使用 14 维结构特征执行标准化 KMeans++（8 簇）与 PCA 2D 投影（graph.json）；
  4. 挑选首批 40 条多样化人工复核队列（samples.json：70% 切面聚类代表 + 30% 跨分布随机基线，
     覆盖全部 8 簇、三集 seen/unseen 与各热度档位，单题最多 1–2 条）。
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
S4_PATH = REPO_ROOT / "data/cleaned/cache/v2_s4_split.jsonl"
CANON_PATH = REPO_ROOT / "data/synthetic/p0_canonical_problems.jsonl"
PROBLEMS_JSON = REPO_ROOT / "data/verilog/problems.json"
TC_DIR = REPO_ROOT / "data/verilog/testcases"
OUT_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4"

# 词法与结构检测正则（仅用于无监督特征与风险切面召回）
_RE_COMMENT = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_RE_STRING_AND_COMMENT = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*)|(/\*[\s\S]*?\*/)')
_RE_INITIAL = re.compile(r"\binitial\b")
_RE_SEQ_ALWAYS = re.compile(r"\balways\s*@\s*\(\s*(?:posedge|negedge)\b")
_RE_COMB_ALWAYS = re.compile(r"\balways\s*@\s*\(\s*(?:\*|(?!posedge\b|negedge\b)[^)]+)\)")
_RE_EXPLICIT_COMB_SENS = re.compile(r"\balways\s*@\s*\(\s*(?!\*)(?!posedge\b)(?!negedge\b)[^)]+\)")
_RE_CASE = re.compile(r"\bcase[xz]?\b")
_RE_CASEX = re.compile(r"\bcasex\b")
_RE_DEFAULT = re.compile(r"\bdefault\s*:")
_RE_IF = re.compile(r"\bif\s*\(")
_RE_ELSE = re.compile(r"\belse\b")
_RE_RST = re.compile(r"\b(?:rst|reset|clr|clear)\b", re.I)
_RE_XZ_LITERAL = re.compile(r"\d*'[bBoOhHdD][0-9a-fA-F_]*[xXzZ?]")
_RE_MODULE = re.compile(r"\bmodule\b")

SLICE_LABELS = {
    "A": "切面A · 裁剪副作用",
    "B": "切面B · 硬件带病隐患",
    "C": "切面C · 测点与反馈薄弱",
    "D": "切面D · 边界与冲突",
    "E": "切面E · 随机盲抽基线",
}

POP_TIER_LABELS = {
    "head": "热门题(≥200)",
    "mid": "中频题(50-199)",
    "low": "低频题(10-49)",
    "tail": "长尾题(1-9)",
}


def strip_comments(code: str) -> str:
    """移除 Verilog 单行与多行注释。"""
    return _RE_COMMENT.sub("", code)


def strip_comments_and_strings(code: str) -> str:
    """将注释与字符串替换为单个空格，避免注释关键词触发误判。"""
    return _RE_STRING_AND_COMMENT.sub(" ", code)


def normalize_semantic_lines(code: str) -> list[str]:
    """提取去注释、压缩空白后的有效代码行。"""
    cleaned = strip_comments(code)
    out: list[str] = []
    for ln in cleaned.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if s:
            out.append(s)
    return out


def make_unified_diff(old_code: str, new_code: str, fromfile: str, tofile: str) -> str:
    """生成带 3 行上下文的 Unified Diff 文本。"""
    lines = difflib.unified_diff(
        old_code.splitlines(),
        new_code.splitlines(),
        fromfile=fromfile,
        tofile=tofile,
        n=3,
        lineterm="",
    )
    return "\n".join(lines)


def infer_problem_circuit_types(records: list[dict[str, Any]]) -> dict[int, str]:
    """按题目推断电路类型（与第四步切分脚本口径一致：前 30 条中 ≥50% 含边沿触发则为时序电路）。"""
    by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pid[int(r["problem_id"])].append(r)

    result: dict[int, str] = {}
    for pid, grp in by_pid.items():
        sample = grp[:30]
        seq_hits = 0
        for rec in sample:
            cleaned = strip_comments(str(rec.get("ac_code") or ""))
            if "posedge" in cleaned or "negedge" in cleaned:
                seq_hits += 1
        result[pid] = "seq" if seq_hits >= len(sample) * 0.5 else "comb"
    return result


def get_popularity_tier(pid_count: int) -> str:
    """将单题样本总数映射为 4 个热度档位。"""
    if pid_count >= 200:
        return "head"
    if pid_count >= 50:
        return "mid"
    if pid_count >= 10:
        return "low"
    return "tail"


def get_split_group(rec: dict[str, Any]) -> str:
    """组合 split 与 eval_subset，形成 5 类分布标签。"""
    sp = str(rec.get("split") or "train")
    es = str(rec.get("eval_subset") or sp)
    if sp == "train":
        return "train"
    return f"{sp}_{es}"


def compute_record_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    """计算单条记录的残余风险与结构指标。"""
    fail_code = str(rec.get("fail_code") or "")
    ac_code = str(rec.get("ac_code") or "")
    ac_code_orig = str(rec.get("ac_code_orig") or "")

    fail_loc = len(fail_code.splitlines())
    ac_loc = len(ac_code.splitlines())
    ac_orig_loc = len(ac_code_orig.splitlines()) if ac_code_orig else ac_loc

    # 检查是否为纯删行修复（语义行仅包含删除操作）
    fl_sem = normalize_semantic_lines(fail_code)
    al_sem = normalize_semantic_lines(ac_code)
    sm_sem = difflib.SequenceMatcher(None, fl_sem, al_sem)
    ops = [op for op in sm_sem.get_opcodes() if op[0] != "equal"]
    pure_sem_deletion = bool(ops and all(op[0] == "delete" for op in ops))

    # 在去注释/字符串的代码区检测剩余硬件坏味道
    ac_area = strip_comments_and_strings(ac_code)
    fc_area = strip_comments_and_strings(fail_code)

    has_initial = bool(_RE_INITIAL.search(ac_area))
    ac_added_initial = bool(has_initial and not _RE_INITIAL.search(fc_area))
    has_seq_block = bool(_RE_SEQ_ALWAYS.search(ac_area))
    has_rst_kw = bool(_RE_RST.search(ac_area))
    seq_initial_no_rst = bool(has_initial and has_seq_block and not has_rst_kw)
    comb_has_initial = bool(has_initial and not has_seq_block)

    has_comb_block = bool(_RE_COMB_ALWAYS.search(ac_area))
    comb_case_no_default = bool(has_comb_block and _RE_CASE.search(ac_area) and not _RE_DEFAULT.search(ac_area))
    comb_if_no_else = bool(has_comb_block and _RE_IF.search(ac_area) and not _RE_ELSE.search(ac_area))
    explicit_comb_sens = bool(_RE_EXPLICIT_COMB_SENS.search(ac_area))
    has_xz_or_casex = bool(_RE_XZ_LITERAL.search(ac_area) or _RE_CASEX.search(ac_area))
    multi_module = len(_RE_MODULE.findall(ac_area)) >= 2

    # 原始行改动量（用于观察静态清理后是否还有残留格式差异）
    sm_raw = difflib.SequenceMatcher(None, fail_code.splitlines(), ac_code.splitlines())
    raw_ops = [op for op in sm_raw.get_opcodes() if op[0] != "equal"]
    raw_changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in raw_ops)

    s2m = rec.get("v2_s2_meta") or {}
    final_sem_changed = int(s2m.get("final_sem_changed") or 0)
    final_sem_edit_ratio = float(s2m.get("final_sem_edit_ratio") or 0.0)
    final_hunks = int(s2m.get("final_hunks") or 1)
    loho_removed_hunks = int(s2m.get("loho_removed_hunks") or 0)
    loho_guard_blocked = int(s2m.get("loho_guard_blocked") or 0)
    ac_modified = bool(s2m.get("ac_modified"))

    return {
        "fail_loc": fail_loc,
        "ac_loc": ac_loc,
        "ac_orig_loc": ac_orig_loc,
        "raw_changed": raw_changed,
        "final_sem_changed": final_sem_changed,
        "final_sem_edit_ratio": round(final_sem_edit_ratio, 4),
        "final_hunks": final_hunks,
        "loho_removed_hunks": loho_removed_hunks,
        "loho_guard_blocked": loho_guard_blocked,
        "ac_modified": ac_modified,
        "has_comment_diff": bool(s2m.get("has_comment_diff")),
        "static_clean_status": str(s2m.get("static_clean_status") or "unchanged"),
        "commented_out_lines_removed": int(s2m.get("commented_out_lines_removed") or 0),
        "pure_sem_deletion": pure_sem_deletion,
        "has_initial": has_initial,
        "ac_added_initial": ac_added_initial,
        "seq_initial_no_rst": seq_initial_no_rst,
        "comb_has_initial": comb_has_initial,
        "comb_case_no_default": comb_case_no_default,
        "comb_if_no_else": comb_if_no_else,
        "explicit_comb_sens": explicit_comb_sens,
        "has_xz_or_casex": has_xz_or_casex,
        "multi_module": multi_module,
    }


def load_tb_snippet(
    pid: int,
    tc_id: int | None,
    problems_by_pid: dict[int, dict[str, Any]],
) -> tuple[str, int | None]:
    """从官方测试点压缩包读取失败测试点（或首个测试点）的 tb.v 代码片段。"""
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
                    lines = raw.splitlines()
                    if len(lines) > 200:
                        return "\n".join(lines[:200]) + f"\n// ... (已截断，共 {len(lines)} 行)", target_tc_id
                    return raw, target_tc_id
    except Exception:
        return "", target_tc_id
    return "", target_tc_id


def convex_hull_2d(points: list[tuple[float, float]]) -> list[list[float]]:
    """使用 Andrew 单调链计算二维凸包，用于聚类图谱背景轮廓。"""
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

    return [[x, y] for x, y in (lower[:-1] + upper[:-1])]


def kmeans_numpy(X: np.ndarray, k: int = 8, seed: int = 42, n_iter: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """纯 numpy 实现 KMeans++ 聚类，返回 (labels, centroids)。"""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = min(k, n)

    centroids = np.empty((k, X.shape[1]), dtype=np.float64)
    centroids[0] = X[int(rng.integers(0, n))]
    for c in range(1, k):
        dists = np.min(np.sum((X[:, None, :] - centroids[None, :c, :]) ** 2, axis=2), axis=1)
        total = float(np.sum(dists))
        if total <= 1e-12:
            centroids[c] = X[int(rng.integers(0, n))]
        else:
            centroids[c] = X[int(rng.choice(n, p=dists / total))]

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
    """使用 SVD 将标准化特征矩阵投影到 [-1, 1] 二维散点平面。"""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[:2].T
    scale = np.max(np.abs(proj), axis=0, keepdims=True)
    scale[scale < 1e-9] = 1.0
    return proj / scale


def pick_diverse_by_pid(
    candidates: list[int],
    records: list[dict[str, Any]],
    quota: int,
    already_picked: set[int],
    rng: random.Random,
    max_per_pid: int = 3,
    prefer_eval_ratio: float = 0.35,
) -> list[int]:
    """在候选集合内跨题均衡抽样，并兼顾 dev/test 样本曝光度，避免热门题独占配额。"""
    avail = [i for i in candidates if i not in already_picked]
    if not avail or quota <= 0:
        return []
    rng.shuffle(avail)

    # 先按 (是否评测集, problem_id) 分桶，在评测集和训练集之间均衡轮询
    by_pid: dict[int, list[int]] = defaultdict(list)
    for i in avail:
        by_pid[int(records[i]["problem_id"])].append(i)

    # 每个题内部让 dev/test（尤其 unseen）排在前面一定比例，保证评测集新题不被淹没
    for pid, bucket in by_pid.items():
        eval_items = [i for i in bucket if records[i].get("split") != "train"]
        train_items = [i for i in bucket if records[i].get("split") == "train"]
        rng.shuffle(eval_items)
        rng.shuffle(train_items)
        merged: list[int] = []
        # 交错放入：优先穿插评测集样本
        while eval_items or train_items:
            if eval_items and (not train_items or rng.random() < prefer_eval_ratio):
                merged.append(eval_items.pop())
            elif train_items:
                merged.append(train_items.pop())
        by_pid[pid] = merged

    pids = list(by_pid.keys())
    rng.shuffle(pids)
    picked: list[int] = []
    pid_taken: Counter[int] = Counter()

    while len(picked) < quota:
        progressed = False
        for pid in pids:
            if len(picked) >= quota:
                break
            if pid_taken[pid] >= max_per_pid:
                continue
            bucket = by_pid[pid]
            if bucket:
                picked.append(bucket.pop())
                pid_taken[pid] += 1
                progressed = True
        if not progressed:
            break

    if len(picked) < quota:
        picked_set = set(picked)
        for i in avail:
            if len(picked) >= quota:
                break
            if i not in picked_set:
                picked.append(i)
                picked_set.add(i)

    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261206)

    print("[prepare_v2_s4_audit] 正在加载并扫描全部 v2_s4_split.jsonl 记录...", flush=True)
    records: list[dict[str, Any]] = []
    with S4_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    canon_by_pid: dict[int, dict[str, Any]] = {}
    with CANON_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("domain") == "verilog":
                canon_by_pid[int(c["problem_id"])] = c

    problems_by_pid: dict[int, dict[str, Any]] = {}
    for p in json.loads(PROBLEMS_JSON.read_text(encoding="utf-8")):
        problems_by_pid[int(p.get("id") or p.get("problem_id"))] = p

    n_total = len(records)
    pid_cnt = Counter(int(r["problem_id"]) for r in records)
    circuit_by_pid = infer_problem_circuit_types(records)
    metrics_list = [compute_record_metrics(r) for r in records]

    # 计算全量 10,565 条结构分位数，用于顶部离群旗标
    loc_arr = np.array([m["ac_loc"] for m in metrics_list], dtype=np.float64)
    sem_arr = np.array([m["final_sem_changed"] for m in metrics_list], dtype=np.float64)
    ratio_arr = np.array([m["final_sem_edit_ratio"] for m in metrics_list], dtype=np.float64)

    p90_loc = float(np.percentile(loc_arr, 90))
    p10_loc = float(np.percentile(loc_arr, 10))
    p90_sem = float(np.percentile(sem_arr, 90))
    p90_ratio = float(np.percentile(ratio_arr, 90))

    # =========================================================================
    # 一、按 A–E 五大切面建立全量风险子桶索引
    # =========================================================================
    sub_buckets: dict[str, list[int]] = defaultdict(list)
    for i, (rec, m) in enumerate(zip(records, metrics_list)):
        pid = int(rec["problem_id"])
        s2_meta = rec.get("s2_meta") or {}
        s3_meta = rec.get("v2_s3_meta") or {}
        canon = canon_by_pid.get(pid, {})
        cmt = (rec.get("fail_comment") or "").strip()
        et = str(rec.get("error_type") or "WA")
        vtcs = int(s2_meta.get("verified_tcs") or 0)

        # 切面 A：第二步裁剪与清理副作用
        if m["loho_removed_hunks"] > 0 and vtcs <= 2:
            sub_buckets["A:loho_low_tc"].append(i)
        if m["loho_removed_hunks"] >= 3:
            sub_buckets["A:loho_heavy_prune"].append(i)
        if m["loho_guard_blocked"] > 0:
            sub_buckets["A:loho_guard_blocked"].append(i)
        if (
            m["has_comment_diff"]
            or m["static_clean_status"] == "reverted_all"
            or m["commented_out_lines_removed"] > 0
        ):
            sub_buckets["A:static_comment_residual"].append(i)
        if m["loho_removed_hunks"] > 0 and rec.get("split") != "train":
            sub_buckets["A:loho_eval_split"].append(i)

        # 切面 B：规则漏网的硬件带病隐患
        if m["comb_case_no_default"]:
            sub_buckets["B:comb_case_no_default"].append(i)
        if m["comb_if_no_else"]:
            sub_buckets["B:comb_if_no_else"].append(i)
        if m["explicit_comb_sens"]:
            sub_buckets["B:explicit_comb_sens"].append(i)
        if m["ac_added_initial"]:
            sub_buckets["B:ac_added_initial"].append(i)
        if m["seq_initial_no_rst"] or m["comb_has_initial"]:
            sub_buckets["B:initial_no_rst_or_comb"].append(i)
        if m["pure_sem_deletion"]:
            sub_buckets["B:pure_sem_deletion"].append(i)
        if m["has_xz_or_casex"] or m["multi_module"]:
            sub_buckets["B:xz_casex_or_multimod"].append(i)

        # 切面 C：测试点单薄、弱报错与题面风险
        if vtcs <= 2:
            sub_buckets["C:low_tc_1_2"].append(i)
        if "We got no valid output." in cmt:
            sub_buckets["C:no_valid_output"].append(i)
        if s2_meta.get("ce_truncated"):
            sub_buckets["C:ce_truncated"].append(i)
        if et in ("TLE", "CONSTRAINT"):
            sub_buckets["C:tle_or_constraint"].append(i)
        if s2_meta.get("replayed_on_new_tc"):
            sub_buckets["C:replayed_new_tc"].append(i)
        if canon.get("confidence") != "high" or canon.get("tier") == "C":
            sub_buckets["C:medium_spec_or_tierC"].append(i)

        # 切面 D：长度、编辑规模与冲突边界
        if m["final_sem_changed"] >= 10:
            sub_buckets["D:large_patch_10_15"].append(i)
        if m["final_hunks"] == 3:
            sub_buckets["D:three_hunks"].append(i)
        if m["final_sem_edit_ratio"] > 0.25:
            sub_buckets["D:short_high_ratio"].append(i)
        if m["ac_loc"] > 250:
            sub_buckets["D:long_file_gt250"].append(i)
        if s3_meta.get("l1_is_conflict"):
            sub_buckets["D:l1_conflict_winner"].append(i)

    # =========================================================================
    # 二、分层抽样构建 560 条后台图谱语料池（A:115, B:130, C:105, D:90, E:120）
    # =========================================================================
    bucket_quotas: list[tuple[str, int, int]] = [
        # 切面 A（115）
        ("A:loho_low_tc", 28, 4),
        ("A:loho_heavy_prune", 24, 3),
        ("A:loho_guard_blocked", 22, 3),
        ("A:static_comment_residual", 21, 3),
        ("A:loho_eval_split", 20, 3),
        # 切面 B（130）
        ("B:comb_case_no_default", 24, 3),
        ("B:comb_if_no_else", 22, 3),
        ("B:explicit_comb_sens", 20, 3),
        ("B:ac_added_initial", 20, 3),
        ("B:initial_no_rst_or_comb", 16, 2),
        ("B:pure_sem_deletion", 18, 3),
        ("B:xz_casex_or_multimod", 10, 3),
        # 切面 C（105）
        ("C:low_tc_1_2", 24, 3),
        ("C:no_valid_output", 18, 3),
        ("C:ce_truncated", 16, 3),
        ("C:tle_or_constraint", 18, 4),
        ("C:replayed_new_tc", 15, 2),
        ("C:medium_spec_or_tierC", 14, 3),
        # 切面 D（90）
        ("D:large_patch_10_15", 20, 3),
        ("D:three_hunks", 18, 3),
        ("D:short_high_ratio", 18, 3),
        ("D:long_file_gt250", 18, 3),
        ("D:l1_conflict_winner", 16, 3),
    ]

    pool_indices: list[int] = []
    pool_set: set[int] = set()
    primary_trigger: dict[int, str] = {}

    for bkey, quota, max_per_pid in bucket_quotas:
        picks = pick_diverse_by_pid(sub_buckets[bkey], records, quota, pool_set, rng, max_per_pid=max_per_pid)
        for idx in picks:
            pool_indices.append(idx)
            pool_set.add(idx)
            primary_trigger[idx] = bkey

    # 切面 E（120 条）：按 split_group 与热度档位分层纯随机，确保覆盖三集新题与长尾题
    e_quotas = [
        ("E:random_dev_unseen", [i for i in range(n_total) if get_split_group(records[i]) == "dev_unseen"], 20, 3),
        ("E:random_test_unseen", [i for i in range(n_total) if get_split_group(records[i]) == "test_unseen"], 20, 4),
        ("E:random_dev_seen", [i for i in range(n_total) if get_split_group(records[i]) == "dev_seen"], 16, 2),
        ("E:random_test_seen", [i for i in range(n_total) if get_split_group(records[i]) == "test_seen"], 16, 2),
        (
            "E:random_train_tail_low",
            [
                i
                for i in range(n_total)
                if records[i].get("split") == "train"
                and get_popularity_tier(pid_cnt[int(records[i]["problem_id"])]) in ("tail", "low")
            ],
            24,
            2,
        ),
        (
            "E:random_train_mid_head",
            [
                i
                for i in range(n_total)
                if records[i].get("split") == "train"
                and get_popularity_tier(pid_cnt[int(records[i]["problem_id"])]) in ("mid", "head")
            ],
            24,
            2,
        ),
    ]

    for bkey, cands, quota, max_per_pid in e_quotas:
        picks = pick_diverse_by_pid(cands, records, quota, pool_set, rng, max_per_pid=max_per_pid)
        for idx in picks:
            pool_indices.append(idx)
            pool_set.add(idx)
            primary_trigger[idx] = bkey

    # 若仍有微小缺口，从剩余全池补足至 560 条
    if len(pool_indices) < 560:
        rem = [i for i in range(n_total) if i not in pool_set]
        extra = pick_diverse_by_pid(rem, records, 560 - len(pool_indices), pool_set, rng, max_per_pid=2)
        for idx in extra:
            pool_indices.append(idx)
            pool_set.add(idx)
            primary_trigger[idx] = "E:random_general"

    # =========================================================================
    # 三、组装 560 条富上下文审查语料（补齐标准题面、tb.v、LOHO Diff 与离群旗标）
    # =========================================================================
    tb_cache: dict[tuple[int, int | None], tuple[str, int | None]] = {}
    corpus: list[dict[str, Any]] = []

    for c_idx, orig_i in enumerate(pool_indices):
        rec = records[orig_i]
        m = metrics_list[orig_i]
        pid = int(rec["problem_id"])
        s2_meta = rec.get("s2_meta") or {}
        v2_s2 = rec.get("v2_s2_meta") or {}
        v2_s3 = rec.get("v2_s3_meta") or {}
        v2_s4 = rec.get("v2_s4_meta") or {}
        canon = canon_by_pid.get(pid, {})
        prob = problems_by_pid.get(pid, {})

        trig = primary_trigger[orig_i]
        slice_code = trig.split(":")[0]
        split_group = get_split_group(rec)
        pop_tier = get_popularity_tier(pid_cnt[pid])
        circuit_type = circuit_by_pid.get(pid, "comb")
        vtcs = int(s2_meta.get("verified_tcs") or 0)
        cmt = (rec.get("fail_comment") or "").strip()

        # 汇总该样本命中的全部残余风险标签
        risk_tags: list[str] = []
        if m["loho_removed_hunks"] > 0:
            risk_tags.append(f"LOHO删{m['loho_removed_hunks']}块")
        if m["loho_guard_blocked"] > 0:
            rules = ",".join(v2_s2.get("loho_guard_rules") or [])
            risk_tags.append(f"LOHO防还原拦截({rules or m['loho_guard_blocked']})")
        if m["has_comment_diff"]:
            risk_tags.append("残留注释差异")
        if m["commented_out_lines_removed"] > 0:
            risk_tags.append(f"删注释化旧行×{m['commented_out_lines_removed']}")
        if m["comb_case_no_default"]:
            risk_tags.append("组合case缺default")
        if m["comb_if_no_else"]:
            risk_tags.append("组合if缺else")
        if m["explicit_comb_sens"]:
            risk_tags.append("显式组合敏感列表")
        if m["ac_added_initial"]:
            risk_tags.append("AC新增initial")
        elif m["seq_initial_no_rst"]:
            risk_tags.append("无复位时序含initial")
        elif m["comb_has_initial"]:
            risk_tags.append("组合代码含initial")
        if m["pure_sem_deletion"]:
            risk_tags.append("纯删行修复")
        if m["has_xz_or_casex"]:
            risk_tags.append("含x/z或casex")
        if m["multi_module"]:
            risk_tags.append("多模块")
        if vtcs <= 2:
            risk_tags.append(f"弱测点(tcs={vtcs})")
        if "We got no valid output." in cmt:
            risk_tags.append("无有效输出")
        if s2_meta.get("ce_truncated"):
            risk_tags.append("CE截断")
        if s2_meta.get("replayed_on_new_tc"):
            risk_tags.append("新测点重放")
        if v2_s3.get("l1_is_conflict"):
            risk_tags.append(f"多解冲突胜出(×{v2_s3.get('l1_unique_ac_count', 2)})")

        # 顶部离群旗标（保持克制，最多 3 条）
        outlier_flags: list[str] = []
        if m["loho_removed_hunks"] >= 3:
            outlier_flags.append(f"LOHO 删掉 {m['loho_removed_hunks']} 块")
        if m["final_sem_changed"] >= max(10, p90_sem):
            outlier_flags.append(f"改动 {m['final_sem_changed']} 行 (Top 10%)")
        elif m["final_sem_edit_ratio"] >= max(0.25, p90_ratio):
            outlier_flags.append(f"高编辑比 {m['final_sem_edit_ratio']:.0%}")
        if m["ac_loc"] >= p90_loc:
            outlier_flags.append(f"长代码 {m['ac_loc']} 行 (Top 10%)")
        elif m["ac_loc"] <= p10_loc:
            outlier_flags.append(f"短代码 {m['ac_loc']} 行 (Bottom 10%)")
        if vtcs == 1:
            outlier_flags.append("仅 1 个官方测试点")

        tc_id = rec.get("fail_testcase_id")
        tb_key = (pid, tc_id)
        if tb_key not in tb_cache:
            tb_cache[tb_key] = load_tb_snippet(pid, tc_id, problems_by_pid)
        tb_snippet, tb_tc_id = tb_cache[tb_key]

        ac_code_orig = str(rec.get("ac_code_orig") or "")
        has_ac_orig = bool(ac_code_orig and ac_code_orig != rec["ac_code"])
        loho_diff = (
            make_unified_diff(ac_code_orig, rec["ac_code"], "ac_orig_before_step2.v", "ac_final_after_step2.v")
            if has_ac_orig
            else ""
        )

        corpus.append(
            {
                "id": rec["pair_id"],
                "idx": c_idx,
                "problem_id": pid,
                "raw_problem_id": rec.get("raw_problem_id"),
                "problem_name": prob.get("name") or canon.get("orig_name") or f"pid_{pid}",
                "problem_total_count": pid_cnt[pid],
                "popularity_tier": pop_tier,
                "popularity_label": POP_TIER_LABELS[pop_tier],
                "circuit_type": circuit_type,
                "split": str(rec.get("split") or "train"),
                "eval_subset": str(rec.get("eval_subset") or "train"),
                "split_group": split_group,
                "year": int(v2_s4.get("year") or 0),
                "slice": slice_code,
                "slice_label": SLICE_LABELS[slice_code],
                "slice_trigger": trig,
                "risk_tags": risk_tags[:8],
                "outlier_flags": outlier_flags[:3],
                "error_type": str(rec.get("error_type") or "WA"),
                "fail_testcase_id": tc_id,
                "fail_testcase_name": rec.get("fail_testcase_name") or "",
                "fail_comment": rec.get("fail_comment") or "",
                "ac_submitted_at": rec.get("ac_submitted_at") or "",
                "s2_meta": s2_meta,
                "v2_s2_meta": v2_s2,
                "v2_s3_meta": v2_s3,
                "fail_code": rec["fail_code"],
                "ac_code": rec["ac_code"],
                "ac_code_orig": ac_code_orig if has_ac_orig else "",
                "has_ac_orig": has_ac_orig,
                "unified_diff": make_unified_diff(rec["fail_code"], rec["ac_code"], "fail_code.v", "ac_final.v"),
                "loho_diff": loho_diff,
                "stats": m,
                "canonical_description": canon.get("canonical_description") or "",
                "spec_confidence": canon.get("confidence") or "",
                "spec_tier": canon.get("tier") or "",
                "tb_tc_id": tb_tc_id,
                "tb_snippet": tb_snippet,
            }
        )

    # =========================================================================
    # 四、14 维结构特征无监督聚类（KMeans++ k=8 + PCA 2D 散点投影）
    # =========================================================================
    pop_map = {"tail": 0.0, "low": 1.0, "mid": 2.0, "head": 3.0}
    feats: list[list[float]] = []
    for r in corpus:
        st = r["stats"]
        s2m = r["s2_meta"]
        et = r["error_type"]
        has_hw_smell = any(
            [
                st["comb_case_no_default"],
                st["comb_if_no_else"],
                st["explicit_comb_sens"],
                st["ac_added_initial"],
                st["pure_sem_deletion"],
                st["has_xz_or_casex"],
                st["multi_module"],
            ]
        )
        has_weak_fb = any(
            [
                int(s2m.get("verified_tcs") or 0) <= 2,
                "We got no valid output." in (r["fail_comment"] or ""),
                bool(s2m.get("ce_truncated")),
                bool(s2m.get("replayed_on_new_tc")),
                et in ("TLE", "CONSTRAINT"),
            ]
        )
        feats.append(
            [
                1.2 if r["circuit_type"] == "seq" else 0.0,  # 1. 电路类型
                pop_map[r["popularity_tier"]] / 3.0,  # 2. 题目热度档位
                1.2 if r["eval_subset"] == "unseen" else 0.0,  # 3. 是否新题
                1.3 if et == "CE" else 0.0,  # 4. CE 类型
                1.5 if et in ("TLE", "CONSTRAINT") else 0.0,  # 5. 稀缺错误类型
                1.3 if st["ac_modified"] else 0.0,  # 6. Step 2 是否修改 AC
                math.log1p(st["loho_removed_hunks"]),  # 7. LOHO 删块数
                float(st["final_hunks"]) / 3.0,  # 8. 最终改动块数
                math.log1p(st["final_sem_changed"]),  # 9. 最终实质改动行数
                min(st["final_sem_edit_ratio"], 1.0),  # 10. 最终语义编辑比
                math.log1p(st["ac_loc"]),  # 11. 代码行数
                min(float(s2m.get("verified_tcs") or 0), 10.0) / 10.0,  # 12. 官方测试点数
                1.3 if has_hw_smell else 0.0,  # 13. 硬件带病隐患信号
                1.1 if has_weak_fb else 0.0,  # 14. 弱测点/弱反馈信号
            ]
        )

    X = np.array(feats, dtype=np.float64)
    std = np.maximum(X.std(axis=0, keepdims=True), 0.30)
    X_norm = (X - X.mean(axis=0, keepdims=True)) / std

    k_clusters = 8
    labels, centroids = kmeans_numpy(X_norm, k=k_clusters, seed=42)
    coords = pca_2d(X_norm)

    cluster_members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(labels):
        cluster_members[int(c)].append(i)

    # 为每个簇生成自然可读的中文标签
    cluster_meta: dict[int, dict[str, Any]] = {}
    for c in range(k_clusters):
        idxs = cluster_members[c]
        seq_ratio = sum(1 for i in idxs if corpus[i]["circuit_type"] == "seq") / max(len(idxs), 1)
        ct_str = "时序" if seq_ratio >= 0.65 else ("组合" if seq_ratio <= 0.35 else "混合")
        top_err = Counter(corpus[i]["error_type"] for i in idxs).most_common(1)[0][0]
        loho_ratio = sum(1 for i in idxs if corpus[i]["stats"]["loho_removed_hunks"] > 0) / max(len(idxs), 1)
        unseen_ratio = sum(1 for i in idxs if corpus[i]["eval_subset"] == "unseen") / max(len(idxs), 1)
        avg_loc = sum(corpus[i]["stats"]["ac_loc"] for i in idxs) / max(len(idxs), 1)
        avg_hunks = sum(corpus[i]["stats"]["final_hunks"] for i in idxs) / max(len(idxs), 1)
        avg_tcs = sum(int((corpus[i]["s2_meta"] or {}).get("verified_tcs") or 0) for i in idxs) / max(len(idxs), 1)
        top_slice = Counter(corpus[i]["slice"] for i in idxs).most_common(1)[0][0]

        if unseen_ratio >= 0.5:
            trait = "新题unseen为主"
        elif top_err in ("TLE", "CONSTRAINT"):
            trait = "稀缺错误类型"
        elif loho_ratio >= 0.55:
            trait = "长代码LOHO裁剪" if avg_loc >= 100 else "中短代码LOHO裁剪"
        elif top_err == "CE":
            trait = "编译报错为主"
        elif avg_hunks >= 2.0:
            trait = "多块大改动边界"
        elif avg_tcs <= 2.5:
            trait = "低测点/弱反馈"
        else:
            trait = f"切面{top_slice}为主"

        pts = [(float(coords[i, 0]), float(coords[i, 1])) for i in idxs]
        cname = f"C{c}: {ct_str}·{trait} ({top_err}, n={len(idxs)})"
        cluster_meta[c] = {
            "id": c,
            "name": cname,
            "count": len(idxs),
            "hull": convex_hull_2d(pts),
        }
        for i in idxs:
            corpus[i]["cluster"] = c
            corpus[i]["cluster_name"] = cname

    # =========================================================================
    # 五、精选首批 40 条人工复核队列（28 条切面代表 + 12 条跨分布随机基线）
    #     硬约束：尽量单题 ≤1 条（最多 ≤2 条），覆盖全部 8 簇与三集 seen/unseen
    # =========================================================================
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    used_pids: Counter[int] = Counter()
    used_splits: Counter[str] = Counter()
    selection_reasons: dict[int, str] = {}

    def _pick_from_cands(
        cands: list[int],
        reason: str,
        prefer_splits: set[str] | None = None,
        max_pid_cap: int = 2,
    ) -> bool:
        avail = [i for i in cands if i not in selected_set and used_pids[corpus[i]["problem_id"]] < max_pid_cap]
        if not avail:
            avail = [i for i in cands if i not in selected_set]
        if not avail:
            return False
        # 优先选未抽过的题目、符合期望 split、且更接近所属簇质心的代表样本
        avail.sort(
            key=lambda i: (
                0 if (prefer_splits and corpus[i]["split_group"] in prefer_splits) else 1,
                used_pids[corpus[i]["problem_id"]],
                used_splits[corpus[i]["split_group"]] if corpus[i]["split_group"] != "train" else 0,
                float(np.sum((X_norm[i] - centroids[corpus[i]["cluster"]]) ** 2)),
            )
        )
        chosen = avail[0]
        selected_indices.append(chosen)
        selected_set.add(chosen)
        used_pids[corpus[chosen]["problem_id"]] += 1
        used_splits[corpus[chosen]["split_group"]] += 1
        selection_reasons[chosen] = reason
        return True

    def _pick_trigger(trig: str, reason: str, prefer_splits: set[str] | None = None) -> bool:
        cands = [i for i in range(len(corpus)) if corpus[i]["slice_trigger"] == trig]
        return _pick_from_cands(cands, reason, prefer_splits=prefer_splits)

    # 切面 A（7 条）
    for trig, label, pref in (
        ("A:loho_low_tc", "切面A · 低测点题被 LOHO 裁剪 #1", {"train"}),
        ("A:loho_low_tc", "切面A · 低测点题被 LOHO 裁剪 #2", {"dev_seen", "test_seen"}),
        ("A:loho_heavy_prune", "切面A · LOHO 删 ≥3 块 #1", None),
        ("A:loho_heavy_prune", "切面A · LOHO 删 ≥3 块 #2", {"dev_unseen", "test_unseen", "dev_seen", "test_seen"}),
        ("A:loho_guard_blocked", "切面A · LOHO 触发防还原拦截", None),
        ("A:static_comment_residual", "切面A · 静态清理后仍留注释差异", None),
        ("A:loho_eval_split", "切面A · 评测集新题被 LOHO 裁剪", {"dev_unseen", "test_unseen"}),
    ):
        _pick_trigger(trig, label, pref)

    # 切面 B（9 条）
    for trig, label, pref in (
        ("B:comb_case_no_default", "切面B · 组合块 case 缺 default #1", None),
        ("B:comb_case_no_default", "切面B · 组合块 case 缺 default #2", {"dev_unseen", "test_unseen", "dev_seen"}),
        ("B:comb_if_no_else", "切面B · 组合块 if 缺 else 疑似锁存器", None),
        ("B:explicit_comb_sens", "切面B · 手写显式组合敏感列表", None),
        ("B:ac_added_initial", "切面B · AC 新加 initial 块 #1", None),
        ("B:ac_added_initial", "切面B · AC 新加 initial 块 #2", {"dev_unseen", "test_unseen"}),
        ("B:initial_no_rst_or_comb", "切面B · 无复位时序/组合代码含 initial", None),
        ("B:pure_sem_deletion", "切面B · 纯删行修复（防删逻辑碰巧通过）", None),
        ("B:xz_casex_or_multimod", "切面B · 含 x/z、casex 或多模块", None),
    ):
        _pick_trigger(trig, label, pref)

    # 切面 C（6 条）
    for trig, label, pref in (
        ("C:low_tc_1_2", "切面C · 仅 1–2 个测试点（易有测点漏洞）", None),
        ("C:no_valid_output", "切面C · 弱报错 We got no valid output.", None),
        ("C:ce_truncated", "切面C · CE 报错截断", None),
        ("C:tle_or_constraint", "切面C · TLE 稀缺错误类型", {"dev_unseen", "test_unseen", "train"}),
        ("C:tle_or_constraint", "切面C · CONSTRAINT 稀缺错误类型", None),
        ("C:medium_spec_or_tierC", "切面C · medium/Tier C 题面核验", {"test_unseen", "train"}),
    ):
        _pick_trigger(trig, label, pref)

    # 切面 D（6 条）
    for trig, label, pref in (
        ("D:large_patch_10_15", "切面D · 10–15 行大补丁上限边界 #1", None),
        ("D:large_patch_10_15", "切面D · 10–15 行大补丁上限边界 #2", {"dev_unseen", "test_unseen"}),
        ("D:three_hunks", "切面D · 3 个分散改动块边界", None),
        ("D:short_high_ratio", "切面D · 短文件豁免 >25% 编辑比", None),
        ("D:long_file_gt250", "切面D · >250 行超长代码", None),
        ("D:l1_conflict_winner", "切面D · 第三步多解冲突胜出样本", None),
    ):
        _pick_trigger(trig, label, pref)

    # 切面 E（12 条，跨分布随机基线）：先补齐未覆盖的聚类簇，再按 split_group 与热度档位随机补齐至 40 条
    covered_clusters = {corpus[i]["cluster"] for i in selected_indices}
    for c in range(k_clusters):
        if len(selected_indices) >= 40:
            break
        if c not in covered_clusters:
            in_c = [i for i in cluster_members[c] if corpus[i]["slice"] == "E" and i not in selected_set]
            if not in_c:
                in_c = [i for i in cluster_members[c] if i not in selected_set]
            rng.shuffle(in_c)
            if in_c:
                _pick_from_cands(in_c, f"切面E随机 · 补齐簇 C{c}")
                covered_clusters.add(c)

    # 按目标分布补足 E 切面随机样本，确保 2025/2026 新题、老题与长尾题都有代表
    random_slots: list[tuple[str, list[int], str]] = [
        ("dev_unseen_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "dev_unseen"], "切面E · 2025 新题(dev_unseen)随机抽检"),
        ("dev_unseen_2", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "dev_unseen"], "切面E · 2025 新题(dev_unseen)随机抽检"),
        ("test_unseen_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "test_unseen"], "切面E · 2026 新题(test_unseen)随机抽检"),
        ("test_unseen_2", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "test_unseen"], "切面E · 2026 新题(test_unseen)随机抽检"),
        ("test_unseen_3", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "test_unseen"], "切面E · 2026 新题(test_unseen)随机抽检"),
        ("dev_seen_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "dev_seen"], "切面E · 2025 老题(dev_seen)随机抽检"),
        ("test_seen_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split_group"] == "test_seen"], "切面E · 2026 老题(test_seen)随机抽检"),
        ("train_tail_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split"] == "train" and corpus[i]["popularity_tier"] == "tail"], "切面E · 训练集长尾题(1-9条)随机基线"),
        ("train_low_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split"] == "train" and corpus[i]["popularity_tier"] == "low"], "切面E · 训练集低频题(10-49条)随机基线"),
        ("train_mid_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split"] == "train" and corpus[i]["popularity_tier"] == "mid"], "切面E · 训练集中频题(50-199条)随机基线"),
        ("train_head_1", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and corpus[i]["split"] == "train" and corpus[i]["popularity_tier"] == "head"], "切面E · 训练集热门题(≥200条)随机基线"),
        ("train_any", [i for i in range(len(corpus)) if corpus[i]["slice"] == "E"], "切面E · 全池随机盲抽基线"),
    ]

    for _, cands, reason in random_slots:
        if len(selected_indices) >= 40:
            break
        shuffled = [i for i in cands if i not in selected_set and used_pids[corpus[i]["problem_id"]] < 2]
        rng.shuffle(shuffled)
        if shuffled:
            chosen = shuffled[0]
            selected_indices.append(chosen)
            selected_set.add(chosen)
            used_pids[corpus[chosen]["problem_id"]] += 1
            used_splits[corpus[chosen]["split_group"]] += 1
            selection_reasons[chosen] = reason

    # 兜底补满 40 条
    if len(selected_indices) < 40:
        e_rem = [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and i not in selected_set]
        rng.shuffle(e_rem)
        for i in e_rem:
            if len(selected_indices) >= 40:
                break
            if used_pids[corpus[i]["problem_id"]] >= 2:
                continue
            selected_indices.append(i)
            selected_set.add(i)
            used_pids[corpus[i]["problem_id"]] += 1
            used_splits[corpus[i]["split_group"]] += 1
            selection_reasons[i] = "切面E · 纯随机盲抽基线"

    sample_entries = [
        {
            "id": corpus[i]["id"],
            "selection_reason": selection_reasons.get(i, f"slice_{corpus[i]['slice']}"),
            "slice": corpus[i]["slice"],
            "cluster": corpus[i]["cluster"],
            "split_group": corpus[i]["split_group"],
        }
        for i in selected_indices
    ]

    # 构造 2D 聚类散点图谱数据 graph.json
    graph_nodes = [
        {
            "id": r["id"],
            "x": round(float(coords[i, 0]), 5),
            "y": round(float(coords[i, 1]), 5),
            "cluster": r["cluster"],
            "slice": r["slice"],
            "slice_label": r["slice_label"],
            "slice_trigger": r["slice_trigger"],
            "split": r["split"],
            "eval_subset": r["eval_subset"],
            "split_group": r["split_group"],
            "circuit_type": r["circuit_type"],
            "popularity_tier": r["popularity_tier"],
            "error_type": r["error_type"],
            "problem_id": r["problem_id"],
            "problem_name": r["problem_name"],
            "final_sem_changed": r["stats"]["final_sem_changed"],
            "loho_removed_hunks": r["stats"]["loho_removed_hunks"],
            "ac_loc": r["stats"]["ac_loc"],
            "in_sample": i in selected_set,
        }
        for i, r in enumerate(corpus)
    ]

    pool_summary = {
        "source_file": str(S4_PATH.relative_to(REPO_ROOT)),
        "total_v2_s4_records": n_total,
        "unique_problems": len(pid_cnt),
        "audit_corpus_size": len(corpus),
        "initial_sample_size": len(sample_entries),
        "global_percentiles": {
            "p90_loc": p90_loc,
            "p10_loc": p10_loc,
            "p90_sem_changed": p90_sem,
            "p90_sem_ratio": p90_ratio,
        },
        "global_bucket_counts": {k: len(v) for k, v in sorted(sub_buckets.items())},
        "corpus_slice_counts": dict(Counter(r["slice"] for r in corpus)),
        "corpus_split_group_counts": dict(Counter(r["split_group"] for r in corpus)),
        "sample_slice_counts": dict(Counter(corpus[i]["slice"] for i in selected_indices)),
        "sample_split_group_counts": dict(Counter(corpus[i]["split_group"] for i in selected_indices)),
        "sample_popularity_counts": dict(Counter(corpus[i]["popularity_tier"] for i in selected_indices)),
        "sample_cluster_counts": dict(sorted(Counter(corpus[i]["cluster"] for i in selected_indices).items())),
        "sample_unique_problems": len({corpus[i]["problem_id"] for i in selected_indices}),
        "sample_max_per_problem": max(used_pids.values()) if used_pids else 0,
    }

    # 保存所有结构化产物（若标注/判定文件已存在则保护不覆盖）
    (OUT_DIR / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "samples.json").write_text(json.dumps(sample_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "graph.json").write_text(
        json.dumps({"nodes": graph_nodes, "clusters": list(cluster_meta.values())}, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "pool_summary.json").write_text(
        json.dumps(pool_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for fname, default_val in (
        ("annotations.json", []),
        ("judgments.json", {}),
        ("patterns.json", {}),
        ("suggestions.json", []),
    ):
        p = OUT_DIR / fname
        if not p.exists():
            p.write_text(json.dumps(default_val, ensure_ascii=False, indent=2), encoding="utf-8")

    # 输出构建摘要
    print(f"\n[prepare_v2_s4_audit] 已保存到：{OUT_DIR}")
    print(f"  全量第四步数据：{n_total:,} 条（{len(pid_cnt)} 题） -> 后台图谱池 {len(corpus)} 条 -> 首批样本 {len(sample_entries)} 条")
    print("  8 簇聚类分布：")
    for c in range(k_clusters):
        print(f"    - {cluster_meta[c]['name']}")
    print("  图谱池 split_group 分布:", pool_summary["corpus_split_group_counts"])
    print("  首批 40 条切面分布:", pool_summary["sample_slice_counts"])
    print("  首批 40 条 split_group 分布:", pool_summary["sample_split_group_counts"])
    print("  首批 40 条热度档位分布:", pool_summary["sample_popularity_counts"])
    print("  首批 40 条聚类覆盖:", pool_summary["sample_cluster_counts"])
    print(
        f"  首批 40 条覆盖独立题目数: {pool_summary['sample_unique_problems']} "
        f"(单题上限实测: {pool_summary['sample_max_per_problem']})"
    )


if __name__ == "__main__":
    main()
