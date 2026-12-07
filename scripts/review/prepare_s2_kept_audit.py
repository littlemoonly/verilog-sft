#!/usr/bin/env python3
"""Stage 2 留存 Verilog 样本 Error Discovery 数据准备脚本（覆盖 A–E 五大切面）。

功能：
  1. 扫描 data/cleaned/cache/s2_exec_verified.jsonl 中全部 24,906 条留存 Verilog 记录，
     在全量尺度上计算语义 Diff、编辑比、格式噪音比、硬件语义坏味道、重复/冲突目标统计
     以及全局分位数（P10 / P90）用于 Header 异常旗标；
  2. 按 A–E 五大切面分层抽样构建约 600 条富上下文审计语料池（corpus.json）：
       - A（输入反馈与改写保真度）：I give up / 零实质改动 / CE 截断 / 新测点重放 / 反馈覆写 / pid24 改名 / TLE / CONSTRAINT
       - B（过度编辑与噪音边界）：编辑比与语义行数阈值边界 / 大改重写 / 格式噪音重 / 新增调试语句 / 疑似打表 / 多 hunk
       - C（硬件语义坏味道 / 带病 AC）：时序块阻塞赋值 / RTL initial / 非可综合延时或 === / case 缺 default / AC 含 $display
       - D（重复、模板克隆与长文件）：同 fail_norm 多目标冲突 / 同人同题多对 / 超长文件 >300 行 / 头部高频题
       - E（纯随机盲抽基线）：从剩余池按题均衡纯随机抽取，防确认偏误
  3. 回查 s1_normalized.jsonl（对比 Stage 1 原反馈）、p0_canonical_problems.jsonl（规范题面）
     及官方测试台 tb.v，补全完整上下文；
  4. 对 600 条审计池执行标准化 KMeans++（8 簇）与 PCA 2D 投影，生成凸包图谱（graph.json），
     并挑选 25 条覆盖 A–E 全切面的首批复核样本（samples.json，约 64% 切面/簇代表 + 36% 随机探索）。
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
S2_PATH = REPO_ROOT / "data/cleaned/cache/s2_exec_verified.jsonl"
S1_PATH = REPO_ROOT / "data/cleaned/cache/s1_normalized.jsonl"
CANON_PATH = REPO_ROOT / "data/synthetic/p0_canonical_problems.jsonl"
PROBLEMS_JSON = REPO_ROOT / "data/verilog/problems.json"
TC_DIR = REPO_ROOT / "data/verilog/testcases"
OUT_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_s2_kept"

# 词法与结构检测正则（仅作无监督特征与高信号切面召回，最终由人工判别）
_RE_COMMENT = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_RE_STRING_AND_COMMENT = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*)|(/\*[\s\S]*?\*/)')
_RE_DEBUG_NOISE = re.compile(r"\$(?:display|monitor|write|strobe)\b|\b(?:TODO|FIXME|XXX)\b", re.I)
_RE_DISPLAY = re.compile(r"\$(?:display|monitor|write|strobe)\b")
_RE_INITIAL = re.compile(r"\binitial\b")
_RE_NONSYNTH = re.compile(r"===|!==|#\s*\d+")
_RE_CASE = re.compile(r"\bcase[xz]?\b")
_RE_DEFAULT = re.compile(r"\bdefault\s*:")
_RE_SEQ_ALWAYS = re.compile(r"\balways\s*@\s*\(\s*(?:posedge|negedge)\b")
# 在时序块行内粗检阻塞赋值（排除 <=、==、!=、>=、parameter/localparam/integer/for 头部）
_RE_BLOCKING_LINE = re.compile(
    r"^\s*(?!//|parameter\b|localparam\b|integer\b|genvar\b|for\b|if\b|else\b|case\b|wire\b|reg\b|assign\b)"
    r"[A-Za-z_]\w*(?:\s*\[[^\]]+\])*\s*=(?!=)"
)

SLICE_LABELS = {
    "A": "切面A · 反馈保真",
    "B": "切面B · 编辑边界",
    "C": "切面C · 硬件坏味道",
    "D": "切面D · 重复与长文",
    "E": "切面E · 随机基线",
}


def strip_comments(code: str) -> str:
    """移除 Verilog 单行与多行注释。"""
    return _RE_COMMENT.sub("", code)


def strip_comments_and_strings(code: str) -> str:
    """将注释与字符串替换为等意空格，仅保留有效代码区。"""
    return _RE_STRING_AND_COMMENT.sub(" ", code)


def normalize_semantic_lines(code: str) -> list[str]:
    """提取去注释、压缩空白后的非空有效代码行，用于语义 Diff 计算。"""
    cleaned = strip_comments(code)
    lines: list[str] = []
    for ln in cleaned.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if s:
            lines.append(s)
    return lines


def has_seq_blocking_assign(code: str) -> bool:
    """启发式检测 `always @(posedge/negedge ...)` 块内是否存在疑似阻塞赋值 `=`。"""
    cleaned = strip_comments(code)
    lines = cleaned.splitlines()
    in_seq = False
    depth = 0
    saw_begin = False
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if not in_seq:
            if _RE_SEQ_ALWAYS.search(ln):
                in_seq = True
                depth = len(re.findall(r"\bbegin\b", ln)) - len(re.findall(r"\bend\b", ln))
                saw_begin = depth > 0
                # 检查单行 always @(posedge clk) q = d;
                tail = re.sub(r".*\balways\s*@\s*\([^)]*\)\s*", "", ln)
                if tail and _RE_BLOCKING_LINE.match(tail):
                    return True
                if not saw_begin and ln.endswith(";"):
                    in_seq = False
            continue

        # 处于时序块内
        if _RE_BLOCKING_LINE.match(ln):
            return True
        b_cnt = len(re.findall(r"\bbegin\b", ln))
        e_cnt = len(re.findall(r"\bend\b", ln))
        depth += b_cnt - e_cnt
        if b_cnt > 0:
            saw_begin = True
        if saw_begin and depth <= 0:
            in_seq = False
            saw_begin = False
        elif not saw_begin and ln.endswith(";"):
            in_seq = False
    return False


def compute_structural_metrics(fail_code: str, ac_code: str) -> dict[str, Any]:
    """计算轻量结构指标（全量 24,906 条高速扫描阶段调用，暂不生成大字符串 diff）。"""
    fl = fail_code.splitlines()
    al = ac_code.splitlines()
    fail_loc = len(fl)
    ac_loc = len(al)
    loc_ratio = round(ac_loc / max(fail_loc, 1), 3)

    # 原始行级 diff 与 hunk 统计
    sm_raw = difflib.SequenceMatcher(None, fl, al)
    raw_ops = [op for op in sm_raw.get_opcodes() if op[0] != "equal"]
    raw_added = sum(j2 - j1 for _, _, _, j1, j2 in raw_ops)
    raw_deleted = sum(i2 - i1 for _, i1, i2, _, _ in raw_ops)
    raw_changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in raw_ops)

    # 按间距 <= 3 行合并原始 hunk，对齐 Stage 3/6 定义
    merged_hunks = 0
    last_end = -999
    for _, i1, i2, _, _ in raw_ops:
        if i1 - last_end > 3:
            merged_hunks += 1
        last_end = max(last_end, i2)

    # 语义视图（去注释/空行/多余空白）diff 统计
    fl_sem = normalize_semantic_lines(fail_code)
    al_sem = normalize_semantic_lines(ac_code)
    zero_sem_diff = fl_sem == al_sem
    sm_sem = difflib.SequenceMatcher(None, fl_sem, al_sem)
    sem_changed = sum(
        max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm_sem.get_opcodes() if tag != "equal"
    )
    sem_denom = max(len(fl_sem), len(al_sem), 1)
    sem_edit_ratio = round(sem_changed / sem_denom, 4)
    raw_edit_ratio = round(raw_changed / max(fail_loc, ac_loc, 1), 4)
    noise_ratio = round(raw_changed / max(sem_changed, 1), 2)

    # 硬件语义坏味道启发式特征（仅在去注释/字符串代码区检查）
    ac_area = strip_comments_and_strings(ac_code)
    fc_area = strip_comments_and_strings(fail_code)
    has_initial = bool(_RE_INITIAL.search(ac_area))
    has_seq_blocking = has_seq_blocking_assign(ac_code)
    has_nonsynth = bool(_RE_NONSYNTH.search(ac_area))
    has_case_no_default = bool(_RE_CASE.search(ac_area) and not _RE_DEFAULT.search(ac_area))
    has_ac_display = bool(_RE_DISPLAY.search(ac_area))
    ac_added_debug = bool(_RE_DEBUG_NOISE.search(ac_code) and not _RE_DEBUG_NOISE.search(fail_code))

    # 紧凑规范串用于冲突目标分组
    fail_norm_str = " ".join(fl_sem)
    ac_norm_str = " ".join(al_sem)

    return {
        "fail_loc": fail_loc,
        "ac_loc": ac_loc,
        "loc_ratio": loc_ratio,
        "raw_added": raw_added,
        "raw_deleted": raw_deleted,
        "raw_changed": raw_changed,
        "merged_hunks": merged_hunks,
        "sem_changed": sem_changed,
        "sem_edit_ratio": sem_edit_ratio,
        "raw_edit_ratio": raw_edit_ratio,
        "noise_ratio": noise_ratio,
        "zero_sem_diff": zero_sem_diff,
        "has_initial": has_initial,
        "has_seq_blocking": has_seq_blocking,
        "has_nonsynth": has_nonsynth,
        "has_case_no_default": has_case_no_default,
        "has_ac_display": has_ac_display,
        "ac_added_debug": ac_added_debug,
        "fail_norm_str": fail_norm_str,
        "ac_norm_str": ac_norm_str,
    }


def make_unified_diff(fail_code: str, ac_code: str) -> str:
    """构造带 3 行上下文的 Unified Diff 字符串。"""
    diff_lines = difflib.unified_diff(
        fail_code.splitlines(),
        ac_code.splitlines(),
        fromfile="fail_solution.v",
        tofile="ac_solution.v",
        n=3,
        lineterm="",
    )
    return "\n".join(diff_lines)


def load_tb_snippet(
    pid: int,
    tc_id: int | None,
    problems_by_pid: dict[int, dict[str, Any]],
) -> tuple[str, int | None]:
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
    """使用 SVD 将标准化特征矩阵投影至 [-1, 1] 二维散点平面。"""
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
) -> list[int]:
    """在候选下标集合中优先跨题均衡抽样，避免头部单题垄断子桶。"""
    avail = [i for i in candidates if i not in already_picked]
    if not avail or quota <= 0:
        return []
    rng.shuffle(avail)

    # 先按 problem_id 分桶轮询抽取，再补足配额
    by_pid: dict[int, list[int]] = defaultdict(list)
    for i in avail:
        by_pid[int(records[i]["problem_id"])].append(i)

    pids = list(by_pid.keys())
    rng.shuffle(pids)
    picked: list[int] = []
    pid_taken: Counter[int] = Counter()

    # 多轮轮询，每轮每题最多拿 1 条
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

    # 若受 max_per_pid 限制仍未满额，放开单题上限补齐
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
    rng = random.Random(2026)

    print("[prepare_s2_kept_audit] 正在加载并扫描全部 24,906 条留存 Verilog 记录...", flush=True)
    records: list[dict[str, Any]] = []
    metrics_list: list[dict[str, Any]] = []
    user_pid_cnt: Counter[tuple[int, str]] = Counter()
    fail_norm_to_acs: dict[tuple[int, str], set[str]] = defaultdict(set)
    pid_cnt: Counter[int] = Counter()

    with S2_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("domain") != "verilog":
                continue
            m = compute_structural_metrics(rec["fail_code"], rec["ac_code"])
            pid = int(rec["problem_id"])
            records.append(rec)
            metrics_list.append(m)
            pid_cnt[pid] += 1
            user_pid_cnt[(pid, str(rec.get("user_hash") or ""))] += 1
            fail_norm_to_acs[(pid, m["fail_norm_str"])].add(m["ac_norm_str"])

    n_total = len(records)
    top10_pids = {pid for pid, _ in pid_cnt.most_common(10)}

    # 回填每条记录的重复与冲突目标统计，并释放临时 norm 大字符串
    for rec, m in zip(records, metrics_list):
        pid = int(rec["problem_id"])
        m["user_pid_count"] = user_pid_cnt[(pid, str(rec.get("user_hash") or ""))]
        m["conflict_target_count"] = len(fail_norm_to_acs[(pid, m["fail_norm_str"])])
        del m["fail_norm_str"]
        del m["ac_norm_str"]

    # 计算全量 24,906 条全局分位数（用于 Header 离群旗标）
    sem_changed_arr = np.array([m["sem_changed"] for m in metrics_list], dtype=np.float64)
    sem_ratio_arr = np.array([m["sem_edit_ratio"] for m in metrics_list], dtype=np.float64)
    loc_arr = np.array([m["ac_loc"] for m in metrics_list], dtype=np.float64)
    hunk_arr = np.array([m["merged_hunks"] for m in metrics_list], dtype=np.float64)

    p90_sem_changed = float(np.percentile(sem_changed_arr, 90))
    p90_sem_ratio = float(np.percentile(sem_ratio_arr, 90))
    p90_loc = float(np.percentile(loc_arr, 90))
    p10_loc = float(np.percentile(loc_arr, 10))
    p90_hunks = float(np.percentile(hunk_arr, 90))

    # =========================================================================
    # 构建 A–E 五大切面的子桶索引（全量 24,906 扫描统计）
    # =========================================================================
    sub_buckets: dict[str, list[int]] = defaultdict(list)
    for i, (rec, m) in enumerate(zip(records, metrics_list)):
        meta = rec.get("s2_meta") or {}
        err_t = rec.get("error_type") or ""
        cmt = (rec.get("fail_comment") or "").strip()
        pid = int(rec["problem_id"])

        # 切面 A：输入反馈与改写保真度
        if cmt == "I give up.":
            sub_buckets["A:i_give_up"].append(i)
        if m["zero_sem_diff"]:
            sub_buckets["A:zero_sem_diff"].append(i)
        if meta.get("ce_truncated"):
            sub_buckets["A:ce_truncated"].append(i)
        if meta.get("replayed_on_new_tc"):
            sub_buckets["A:replayed_on_new_tc"].append(i)
        if meta.get("feedback_overwritten") and not meta.get("ce_backfilled") and not meta.get("replayed_on_new_tc"):
            sub_buckets["A:feedback_overwritten_same_prob"].append(i)
        if meta.get("module_renamed"):
            sub_buckets["A:pid24_module_renamed"].append(i)
        if "We got no valid output." in cmt:
            sub_buckets["A:no_valid_output"].append(i)
        if err_t == "TLE":
            sub_buckets["A:tle_feedback"].append(i)
        if err_t == "CONSTRAINT" and not m["zero_sem_diff"]:
            sub_buckets["A:constraint_real"].append(i)

        # 切面 B：过度编辑与噪音边界
        if meta.get("suspect_hardcode"):
            sub_buckets["B:suspect_hardcode"].append(i)
        if m["ac_added_debug"]:
            sub_buckets["B:ac_added_debug"].append(i)
        if m["raw_changed"] > 15 and m["noise_ratio"] > 2.5:
            sub_buckets["B:comment_heavy_noise"].append(i)
        if (10 <= m["sem_changed"] <= 25) or (0.18 <= m["sem_edit_ratio"] <= 0.35):
            sub_buckets["B:threshold_boundary"].append(i)
        if m["sem_changed"] > 25 or m["sem_edit_ratio"] > 0.45:
            sub_buckets["B:huge_rewrite"].append(i)
        if m["loc_ratio"] < 0.6 or m["loc_ratio"] > 1.6:
            sub_buckets["B:loc_ratio_outlier"].append(i)
        if m["merged_hunks"] >= 4:
            sub_buckets["B:multi_hunks_ge4"].append(i)

        # 切面 C：硬件语义坏味道 / 带病 AC
        if m["has_seq_blocking"]:
            sub_buckets["C:seq_blocking_assign"].append(i)
        if m["has_initial"]:
            sub_buckets["C:initial_in_rtl"].append(i)
        if m["has_nonsynth"]:
            sub_buckets["C:nonsynth_ops"].append(i)
        if m["has_case_no_default"]:
            sub_buckets["C:case_no_default"].append(i)
        if m["has_ac_display"]:
            sub_buckets["C:ac_has_display"].append(i)

        # 切面 D：重复、模板克隆与长文件
        if m["conflict_target_count"] > 1:
            sub_buckets["D:conflict_multi_ac"].append(i)
        if m["user_pid_count"] > 1:
            sub_buckets["D:dup_user_pid"].append(i)
        if m["ac_loc"] > 300:
            sub_buckets["D:long_file_gt300"].append(i)
        if pid in top10_pids and m["sem_changed"] <= 15:
            sub_buckets["D:head_problem_dense"].append(i)

    # =========================================================================
    # 按子桶配额分层抽样构建 ~600 条审计池（保证五大切面与稀有痛点全覆盖）
    # =========================================================================
    bucket_quotas: list[tuple[str, int, int]] = [
        # (sub_bucket_key, quota, max_per_pid)
        # --- 切面 A (~130) ---
        ("A:i_give_up", 10, 4),
        ("A:zero_sem_diff", 10, 4),
        ("A:ce_truncated", 24, 3),
        ("A:replayed_on_new_tc", 24, 3),
        ("A:feedback_overwritten_same_prob", 20, 3),
        ("A:pid24_module_renamed", 12, 12),
        ("A:no_valid_output", 12, 2),
        ("A:tle_feedback", 10, 3),
        ("A:constraint_real", 8, 4),
        # --- 切面 B (~138) ---
        ("B:suspect_hardcode", 3, 3),
        ("B:ac_added_debug", 18, 3),
        ("B:comment_heavy_noise", 24, 3),
        ("B:threshold_boundary", 38, 3),
        ("B:huge_rewrite", 20, 3),
        ("B:loc_ratio_outlier", 18, 3),
        ("B:multi_hunks_ge4", 17, 3),
        # --- 切面 C (~105) ---
        ("C:seq_blocking_assign", 28, 3),
        ("C:initial_in_rtl", 24, 3),
        ("C:nonsynth_ops", 18, 3),
        ("C:case_no_default", 20, 3),
        ("C:ac_has_display", 15, 3),
        # --- 切面 D (~102) ---
        ("D:conflict_multi_ac", 34, 4),
        ("D:dup_user_pid", 24, 3),
        ("D:long_file_gt300", 24, 3),
        ("D:head_problem_dense", 20, 2),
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

    # 切面 E：纯随机盲抽基线（125 条，覆盖尽可能多的题目，防确认偏误）
    all_remaining = [i for i in range(n_total) if i not in pool_set]
    e_picks = pick_diverse_by_pid(all_remaining, records, 125, pool_set, rng, max_per_pid=2)
    for idx in e_picks:
        pool_indices.append(idx)
        pool_set.add(idx)
        primary_trigger[idx] = "E:random_baseline"

    print(
        f"[prepare_s2_kept_audit] 审计池抽样完成：共 {len(pool_indices)} 条 "
        f"(切面分布: {dict(Counter(primary_trigger[i].split(':')[0] for i in pool_indices))})",
        flush=True,
    )

    # =========================================================================
    # 回查 Stage 1 原始反馈、规范题面与官方 tb.v
    # =========================================================================
    target_pair_ids = {records[i]["pair_id"] for i in pool_indices}
    s1_by_id: dict[str, dict[str, Any]] = {}
    with S1_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid_key = r.get("pair_id")
            if pid_key in target_pair_ids:
                s1_by_id[pid_key] = {
                    "orig_error_type": r.get("error_type") or "",
                    "orig_fail_tc_id": r.get("fail_testcase_id"),
                    "orig_fail_comment": r.get("fail_comment") or "",
                    "ac_submitted_at": r.get("ac_submitted_at") or "",
                }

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

    # 组装 600 条富上下文审计语料
    tb_cache: dict[tuple[int, int | None], tuple[str, int | None]] = {}
    corpus: list[dict[str, Any]] = []

    for c_idx, orig_i in enumerate(pool_indices):
        rec = records[orig_i]
        m = metrics_list[orig_i]
        meta = rec.get("s2_meta") or {}
        pair_id = rec["pair_id"]
        pid = int(rec["problem_id"])
        s1_info = s1_by_id.get(pair_id, {})
        canon = canon_by_pid.get(pid, {})
        prob = problems_by_pid.get(pid, {})

        trig = primary_trigger[orig_i]
        slice_code = trig.split(":")[0]

        # 收集该样本命中的全部风险标签（便于审计时一眼看全所有触发点）
        tags: list[str] = []
        cmt = (rec.get("fail_comment") or "").strip()
        if cmt == "I give up.":
            tags.append("A:i_give_up")
        if m["zero_sem_diff"]:
            tags.append("A:zero_sem_diff")
        if meta.get("ce_truncated"):
            tags.append("A:ce_truncated")
        if meta.get("replayed_on_new_tc"):
            tags.append("A:replayed_on_new_tc")
        elif meta.get("feedback_overwritten") and not meta.get("ce_backfilled"):
            tags.append("A:feedback_overwritten")
        if meta.get("ce_backfilled"):
            tags.append("A:ce_backfilled")
        if meta.get("module_renamed"):
            tags.append("A:pid24_renamed")
        if m["raw_changed"] > 15 and m["noise_ratio"] > 2.5:
            tags.append("B:comment_heavy_noise")
        if m["ac_added_debug"]:
            tags.append("B:ac_added_debug")
        if meta.get("suspect_hardcode"):
            tags.append("B:suspect_hardcode")
        if m["has_seq_blocking"]:
            tags.append("C:seq_blocking")
        if m["has_initial"]:
            tags.append("C:initial_in_rtl")
        if m["has_nonsynth"]:
            tags.append("C:nonsynth_ops")
        if m["has_case_no_default"]:
            tags.append("C:case_no_default")
        if m["conflict_target_count"] > 1:
            tags.append(f"D:conflict_x{m['conflict_target_count']}")
        if m["user_pid_count"] > 1:
            tags.append(f"D:dup_user_x{m['user_pid_count']}")
        if m["ac_loc"] > 300:
            tags.append("D:long_gt300")

        # 基于全量 24,906 分位数生成极简 Header 异常旗标（最多 3 条）
        outlier_flags: list[str] = []
        if cmt == "I give up.":
            outlier_flags.append("报错仅剩 I give up.")
        if m["zero_sem_diff"]:
            outlier_flags.append("去注释零实质改动")
        if m["sem_changed"] >= p90_sem_changed and m["sem_changed"] > 0:
            pct = int(round(100 * float(np.mean(sem_changed_arr < m["sem_changed"]))))
            outlier_flags.append(f"语义大改 {m['sem_changed']} 行 (>{pct}%)")
        elif m["sem_edit_ratio"] >= p90_sem_ratio and m["sem_edit_ratio"] >= 0.30:
            outlier_flags.append(f"高编辑比 {m['sem_edit_ratio']:.0%}")
        if m["raw_changed"] > 15 and m["noise_ratio"] > 2.5:
            outlier_flags.append(f"格式/注释噪音 {m['noise_ratio']}×")
        if m["ac_loc"] >= p90_loc:
            outlier_flags.append(f"长代码 {m['ac_loc']} 行 (Top 10%)")
        elif m["ac_loc"] <= p10_loc:
            outlier_flags.append(f"短代码 {m['ac_loc']} 行 (Bottom 10%)")
        if m["conflict_target_count"] > 1:
            outlier_flags.append(f"同错多目标 ×{m['conflict_target_count']}")
        if m["merged_hunks"] >= max(4, p90_hunks):
            outlier_flags.append(f"多处分散修改 {m['merged_hunks']} hunks")

        tc_id = rec.get("fail_testcase_id")
        tb_key = (pid, tc_id)
        if tb_key not in tb_cache:
            tb_cache[tb_key] = load_tb_snippet(pid, tc_id, problems_by_pid)
        tb_snippet, tb_tc_id = tb_cache[tb_key]

        ac_ts = str(rec.get("ac_submitted_at") or s1_info.get("ac_submitted_at") or "")
        ac_year = int(ac_ts[:4]) if len(ac_ts) >= 4 and ac_ts[:4].isdigit() else 2021

        corpus.append(
            {
                "id": pair_id,
                "idx": c_idx,
                "problem_id": pid,
                "raw_problem_id": rec.get("raw_problem_id"),
                "problem_name": prob.get("name") or canon.get("orig_name") or f"pid_{pid}",
                "slice": slice_code,
                "slice_label": SLICE_LABELS[slice_code],
                "slice_trigger": trig,
                "risk_tags": tags[:6],
                "error_type": rec.get("error_type") or "WA",
                "fail_testcase_id": tc_id,
                "fail_comment": rec.get("fail_comment") or "",
                "orig_s1_error_type": s1_info.get("orig_error_type") or "",
                "orig_s1_tc_id": s1_info.get("orig_fail_tc_id"),
                "orig_s1_comment": s1_info.get("orig_fail_comment") or "",
                "s2_meta": meta,
                "ac_submitted_at": ac_ts,
                "ac_year": ac_year,
                "fail_code": rec["fail_code"],
                "ac_code": rec["ac_code"],
                "unified_diff": make_unified_diff(rec["fail_code"], rec["ac_code"]),
                "stats": m,
                "canonical_description": canon.get("canonical_description") or "",
                "spec_confidence": canon.get("confidence") or "",
                "spec_tier": canon.get("tier") or "",
                "tb_tc_id": tb_tc_id,
                "tb_snippet": tb_snippet,
                "outlier_flags": outlier_flags[:3],
            }
        )

    # =========================================================================
    # KMeans++ (k=8) + PCA 2D 聚类投影
    # =========================================================================
    err_types = ["WA", "CE", "TLE", "CONSTRAINT"]
    slice_codes = ["A", "B", "C", "D", "E"]
    feats: list[list[float]] = []

    for r in corpus:
        st = r["stats"]
        meta = r["s2_meta"]
        row: list[float] = []
        # 切面与错误类型维度
        for sc in slice_codes:
            row.append(1.4 if r["slice"] == sc else 0.0)
        for et in err_types:
            row.append(1.6 if r["error_type"] == et else 0.0)
        # 连续与布尔结构维度（对齐 Stage 3–6 核心关注点）
        row.extend(
            [
                math.log1p(st["ac_loc"]),
                math.log1p(st["sem_changed"]),
                math.log1p(st["raw_changed"]),
                min(st["sem_edit_ratio"], 1.5),
                min(st["noise_ratio"], 6.0) / 3.0,
                min(float(st["merged_hunks"]), 8.0) / 2.0,
                1.2 if meta.get("replayed_on_new_tc") else 0.0,
                1.0 if meta.get("ce_backfilled") else 0.0,
                1.2 if meta.get("ce_truncated") else 0.0,
                1.2 if st["has_seq_blocking"] else 0.0,
                1.0 if st["has_initial"] else 0.0,
                1.0 if st["has_nonsynth"] else 0.0,
                1.0 if st["has_case_no_default"] else 0.0,
                1.2 if st["conflict_target_count"] > 1 else 0.0,
                1.0 if st["user_pid_count"] > 1 else 0.0,
                1.0 if st["ac_added_debug"] else 0.0,
                1.0 if st["zero_sem_diff"] else 0.0,
            ]
        )
        feats.append(row)

    X = np.array(feats, dtype=np.float64)
    std = np.maximum(X.std(axis=0, keepdims=True), 0.35)
    X_norm = (X - X.mean(axis=0, keepdims=True)) / std

    k_clusters = 8
    labels, centroids = kmeans_numpy(X_norm, k=k_clusters, seed=42)
    coords = pca_2d(X_norm)

    cluster_members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(labels):
        cluster_members[int(c)].append(i)

    cluster_meta: dict[int, dict[str, Any]] = {}
    for c in range(k_clusters):
        idxs = cluster_members[c]
        top_slice = Counter(corpus[i]["slice"] for i in idxs).most_common(1)[0][0]
        top_trig = Counter(corpus[i]["slice_trigger"].split(":")[1] for i in idxs).most_common(1)[0][0]
        top_err = Counter(corpus[i]["error_type"] for i in idxs).most_common(1)[0][0]
        pts = [(float(coords[i, 0]), float(coords[i, 1])) for i in idxs]
        cluster_meta[c] = {
            "id": c,
            "name": f"C{c}: 切面{top_slice} · {top_trig} ({top_err}, n={len(idxs)})",
            "count": len(idxs),
            "hull": convex_hull_2d(pts),
        }
        for i in idxs:
            corpus[i]["cluster"] = c
            corpus[i]["cluster_name"] = cluster_meta[c]["name"]

    # =========================================================================
    # 精选首批 25 条多样化初始复核样本（A:5, B:6, C:4, D:4, E:6 纯随机）
    # 兼顾：每个切面的代表性痛点 + 覆盖全部 8 个聚类 + 跨题多样性
    # =========================================================================
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    used_pids: Counter[int] = Counter()
    selection_reasons: dict[int, str] = {}

    def _pick_one_from_trigger(trigger_key: str, reason: str) -> bool:
        cands = [i for i in range(len(corpus)) if corpus[i]["slice_trigger"] == trigger_key and i not in selected_set]
        if not cands:
            return False
        # 优先选离所属簇质心近、且题目未重复的样本
        cands.sort(
            key=lambda i: (
                used_pids[corpus[i]["problem_id"]],
                float(np.sum((X_norm[i] - centroids[corpus[i]["cluster"]]) ** 2)),
            )
        )
        chosen = cands[0]
        selected_indices.append(chosen)
        selected_set.add(chosen)
        used_pids[corpus[chosen]["problem_id"]] += 1
        selection_reasons[chosen] = reason
        return True

    # 切面 A（5 条）：覆盖最关键的 5 种反馈风险
    for trig, label in (
        ("A:i_give_up", "切面A代表 · 报错仅剩 I give up."),
        ("A:zero_sem_diff", "切面A代表 · 去注释零实质改动"),
        ("A:ce_truncated", "切面A代表 · CE 报错截断"),
        ("A:replayed_on_new_tc", "切面A代表 · 失联测点重放覆写"),
        ("A:feedback_overwritten_same_prob", "切面A代表 · 同题反馈覆写"),
    ):
        _pick_one_from_trigger(trig, label)

    # 切面 B（6 条）：覆盖编辑阈值边界与噪音痛点
    for trig, label in (
        ("B:threshold_boundary", "切面B代表 · 编辑比/行数阈值边界 #1"),
        ("B:threshold_boundary", "切面B代表 · 编辑比/行数阈值边界 #2"),
        ("B:comment_heavy_noise", "切面B代表 · 格式/注释重噪音"),
        ("B:huge_rewrite", "切面B代表 · 大段重写样本"),
        ("B:ac_added_debug", "切面B代表 · AC 新增调试/TODO"),
        ("B:suspect_hardcode", "切面B代表 · 疑似硬编码打表"),
    ):
        _pick_one_from_trigger(trig, label)

    # 切面 C（4 条）：覆盖 4 类 Verilog 硬件语义坏味道
    for trig, label in (
        ("C:seq_blocking_assign", "切面C代表 · 时序块疑似阻塞赋值"),
        ("C:initial_in_rtl", "切面C代表 · RTL 含 initial 块"),
        ("C:nonsynth_ops", "切面C代表 · 含 ===/#delay 非可综合写法"),
        ("C:case_no_default", "切面C代表 · case 缺 default 分支"),
    ):
        _pick_one_from_trigger(trig, label)

    # 切面 D（4 条）：覆盖冲突目标、同人多对、超长文件与头部题
    for trig, label in (
        ("D:conflict_multi_ac", "切面D代表 · 同 fail_norm 多目标冲突"),
        ("D:dup_user_pid", "切面D代表 · 同人同题多对提交"),
        ("D:long_file_gt300", "切面D代表 · >300行超长代码"),
        ("D:head_problem_dense", "切面D代表 · 头部热门题样本"),
    ):
        _pick_one_from_trigger(trig, label)

    # 切面 E（6 条，纯随机探索，并优先补齐尚未被选中的簇以保证全图谱覆盖）
    covered_clusters = {corpus[i]["cluster"] for i in selected_indices}
    e_cands = [i for i in range(len(corpus)) if corpus[i]["slice"] == "E" and i not in selected_set]
    rng.shuffle(e_cands)

    # 先尝试覆盖漏掉的簇
    for c in range(k_clusters):
        if len(selected_indices) >= 25:
            break
        if c not in covered_clusters:
            in_c = [i for i in e_cands if corpus[i]["cluster"] == c and i not in selected_set]
            if not in_c:
                in_c = [i for i in cluster_members[c] if i not in selected_set]
            if in_c:
                chosen = in_c[0]
                selected_indices.append(chosen)
                selected_set.add(chosen)
                used_pids[corpus[chosen]["problem_id"]] += 1
                covered_clusters.add(c)
                selection_reasons[chosen] = f"切面E随机 · 补齐簇 C{c}"

    # 剩余配额用纯随机 E 切面补足至 25 条
    for i in e_cands:
        if len(selected_indices) >= 25:
            break
        if i in selected_set:
            continue
        selected_indices.append(i)
        selected_set.add(i)
        used_pids[corpus[i]["problem_id"]] += 1
        selection_reasons[i] = "切面E · 纯随机盲抽基线"

    sample_entries = [
        {
            "id": corpus[i]["id"],
            "selection_reason": selection_reasons.get(i, f"slice_{corpus[i]['slice']}"),
            "slice": corpus[i]["slice"],
            "cluster": corpus[i]["cluster"],
        }
        for i in selected_indices
    ]

    # 构造 2D 聚类图谱数据 graph.json
    graph_nodes = [
        {
            "id": r["id"],
            "x": round(float(coords[i, 0]), 5),
            "y": round(float(coords[i, 1]), 5),
            "cluster": r["cluster"],
            "slice": r["slice"],
            "slice_label": r["slice_label"],
            "slice_trigger": r["slice_trigger"],
            "error_type": r["error_type"],
            "problem_id": r["problem_id"],
            "problem_name": r["problem_name"],
            "sem_changed": r["stats"]["sem_changed"],
            "sem_edit_ratio": r["stats"]["sem_edit_ratio"],
            "in_sample": i in selected_set,
        }
        for i, r in enumerate(corpus)
    ]

    # 汇总全量 24,906 统计快照，供前端和后续规律沉淀参考
    pool_summary = {
        "total_kept_verilog": n_total,
        "unique_problems": len(pid_cnt),
        "audit_corpus_size": len(corpus),
        "initial_sample_size": len(sample_entries),
        "global_percentiles": {
            "p90_sem_changed": p90_sem_changed,
            "p90_sem_ratio": p90_sem_ratio,
            "p90_loc": p90_loc,
            "p10_loc": p10_loc,
            "p90_hunks": p90_hunks,
        },
        "global_bucket_counts": {k: len(v) for k, v in sorted(sub_buckets.items())},
        "corpus_slice_counts": dict(Counter(r["slice"] for r in corpus)),
        "sample_slice_counts": dict(Counter(corpus[i]["slice"] for i in selected_indices)),
    }

    # 落盘全部文件（若 annotations.json 已存在则保护不覆盖）
    (OUT_DIR / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "samples.json").write_text(json.dumps(sample_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "graph.json").write_text(
        json.dumps({"nodes": graph_nodes, "clusters": list(cluster_meta.values())}, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "pool_summary.json").write_text(
        json.dumps(pool_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for fname, default_val in (("annotations.json", []), ("patterns.json", {}), ("suggestions.json", [])):
        p = OUT_DIR / fname
        if not p.exists():
            p.write_text(json.dumps(default_val, ensure_ascii=False, indent=2), encoding="utf-8")

    # 输出可读构建摘要
    print(f"\n[prepare_s2_kept_audit] 已落盘至：{OUT_DIR}")
    print(f"  全量留存 Verilog：{n_total:,} 条（{len(pid_cnt)} 题） -> 审计池 {len(corpus)} 条 -> 首批样本 {len(sample_entries)} 条")
    print("  8 簇聚类分布：")
    for c in range(k_clusters):
        print(f"    - {cluster_meta[c]['name']}")
    print("  首批 25 条切面分布:", pool_summary["sample_slice_counts"])
    print("  首批 25 条错误类型分布:", dict(Counter(corpus[i]["error_type"] for i in selected_indices)))
    print("  首批 25 条覆盖独立题目数:", len({corpus[i]["problem_id"] for i in selected_indices}))


if __name__ == "__main__":
    main()
