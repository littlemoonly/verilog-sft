#!/usr/bin/env python3
"""使用 Verilator 与 Yosys 对步骤 4.5 留存样本做静态检查扫描与极简过滤。

支持两种模式：
  1. scan   : 并行扫描全量样本的 ac_code，缓存逐条诊断结果并输出统计 JSON，
              同时对照 40 条人工复核样本（judgments.json）输出各告警码的
              人工 pass / fail 命中情况，便于确认最终黑名单后再执行过滤。
  2. filter : 读取 scan 缓存，按确认后的告警/错误黑名单过滤样本，
              同时支持对训练集做按题上限降采样（目标约 4,000 条），
              输出清洗后的 JSONL 与结构化统计 JSON（不生成 Markdown 报告）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# 项目根目录与默认路径
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data/cleaned/cache/v2_s4_5_refined.jsonl"
DEFAULT_JUDGMENTS = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4/judgments.json"
DEFAULT_SCAN_CACHE = REPO_ROOT / "data/cleaned/audit/v2/step4_6_eda_scan_cache.jsonl"
DEFAULT_SCAN_SUMMARY = REPO_ROOT / "data/cleaned/audit/v2/step4_6_eda_scan.json"
DEFAULT_FILTER_OUTPUT = REPO_ROOT / "data/cleaned/cache/v2_s4_6_eda_cleaned.jsonl"
DEFAULT_FILTER_SUMMARY = REPO_ROOT / "data/cleaned/audit/v2/step4_6_eda_filter.json"

# 解析 Verilator 告警与错误
_RE_V_WARN = re.compile(r"%Warning-([A-Z0-9_]+):")
_RE_V_ERR_TAG = re.compile(r"%Error-([A-Z0-9_]+):")
_RE_V_ERR_LINE = re.compile(r"^%Error(?:-([A-Z0-9_]+))?:\s*(.+)$", re.MULTILINE)

# 解析 Yosys 告警与错误
_RE_Y_WARN = re.compile(r"^Warning:\s*(.+)$", re.MULTILINE)
_RE_Y_ERR = re.compile(r"^ERROR:\s*(.+)$", re.MULTILINE)


def _normalize_verilator_error(msg: str, tag: str | None) -> str:
    """将 Verilator 的 %Error 归类为稳定的错误标签，便于统计与规则配置。"""
    if tag:
        return f"V_ERR_{tag}"
    low = msg.lower()
    if "unsupported in c: varscope" in low and "same name as instance" in low:
        return "V_ERR_UNSUPPORTED_SAME_NAME_AS_INSTANCE"
    if "internal error" in low:
        return "V_ERR_INTERNAL"
    if "syntax error" in low:
        return "V_ERR_SYNTAX"
    if "cannot find file" in low or "cannot locate" in low:
        return "V_ERR_MISSING_REF"
    if "duplicate declaration" in low or "redeclaration" in low:
        return "V_ERR_DUPLICATE_DECL"
    if "not found" in low:
        return "V_ERR_NOT_FOUND"
    if "unsupported" in low:
        return "V_ERR_UNSUPPORTED_OTHER"
    return "V_ERR_OTHER"


def _normalize_yosys_error(msg: str) -> str:
    """将 Yosys 的 ERROR 行归类为稳定的错误标签。"""
    low = msg.lower()
    if "syntax error" in low or "parser error" in low:
        return "Y_ERR_SYNTAX"
    if "multiple edge" in low or "mixed" in low or "async" in low:
        return "Y_ERR_PROC_FF"
    if "cannot be synthesized" in low or "unsynthesizable" in low:
        return "Y_ERR_UNSYNTH"
    if "no top module" in low or "top module" in low:
        return "Y_ERR_TOP"
    if "latch" in low:
        return "Y_ERR_LATCH"
    if "driver" in low:
        return "Y_ERR_DRIVER"
    if "width" in low or "size" in low:
        return "Y_ERR_WIDTH"
    if "redefinition" in low or "already defined" in low:
        return "Y_ERR_REDEF"
    if "loop" in low:
        return "Y_ERR_LOOP"
    return "Y_ERR_OTHER"


def _classify_yosys_warning(msg: str) -> str:
    """将 Yosys Warning 行归类为语义标签，重点识别锁存器、多驱动、环路与未驱动信号。"""
    low = msg.lower()
    if "latch inferred" in low:
        return "Y_WARN_LATCH"
    if "found logic loop" in low or "combinational loop" in low:
        return "Y_WARN_COMB_LOOP"
    if "multiple conflicting drivers" in low or "has multiple drivers" in low:
        return "Y_WARN_MULTI_DRIVER"
    if "is used but has no driver" in low:
        return "Y_WARN_UNDRIVEN"
    if "conflicting driver" in low:
        return "Y_WARN_MULTI_DRIVER"
    if "tristate" in low:
        return "Y_WARN_TRISTATE"
    if "replace" in low and "memory" in low:
        return "Y_WARN_MEM"
    if "initial value" in low or "init" in low:
        return "Y_WARN_INIT"
    if "width" in low or "truncat" in low or "resized" in low:
        return "Y_WARN_WIDTH"
    if "unused" in low:
        return "Y_WARN_UNUSED"
    if "identifier" in low and "implicitly declared" in low:
        return "Y_WARN_IMPLICIT"
    if "range" in low and ("out of" in low or "select" in low):
        return "Y_WARN_RANGE"
    if "blocking assignment" in low or "non-blocking" in low:
        return "Y_WARN_ASSIGN_STYLE"
    return "Y_WARN_OTHER"


def _scan_one(task: tuple[str, int, str, str, str]) -> dict[str, Any]:
    """对单条样本的 ac_code 运行 Verilator 与 Yosys，返回结构化诊断字典。"""
    pair_id, problem_id, split, eval_subset, ac_code = task
    with tempfile.TemporaryDirectory(prefix="eda_lint_") as td:
        fp = os.path.join(td, "solution.v")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(ac_code)

        # 1. 运行 Verilator（Verilog-2005 语法模式，打开全部告警且不因告警提前终止）
        v_rc = -1
        v_timeout = False
        v_warnings: list[str] = []
        v_errors: list[str] = []
        v_err_samples: list[str] = []
        try:
            vp = subprocess.run(
                [
                    "verilator",
                    "--lint-only",
                    "-Wall",
                    "-Wno-fatal",
                    "--language",
                    "1364-2005",
                    fp,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            v_rc = vp.returncode
            v_text = vp.stderr or ""
            v_warnings = sorted(set(_RE_V_WARN.findall(v_text)))
            err_tags_set: set[str] = set()
            for m in _RE_V_ERR_LINE.finditer(v_text):
                tag = m.group(1)
                body = m.group(2).strip()
                # 忽略 Verilator 结尾汇总行（如 "%Error: Exiting due to ..."）
                if body.startswith("Exiting due to"):
                    continue
                err_tags_set.add(_normalize_verilator_error(body, tag))
                if len(v_err_samples) < 3:
                    v_err_samples.append(body[:200])
            v_errors = sorted(err_tags_set)
        except subprocess.TimeoutExpired:
            v_timeout = True
            v_errors = ["V_ERR_TIMEOUT"]

        # 2. 运行 Yosys（读入 Verilog -> 自动选顶层 -> 进程综合 -> 结构检查）
        y_rc = -1
        y_timeout = False
        y_warnings: list[str] = []
        y_errors: list[str] = []
        y_warn_samples: list[str] = []
        y_err_samples: list[str] = []
        try:
            yp = subprocess.run(
                [
                    "yosys",
                    "-q",
                    "-p",
                    f"read_verilog {fp}; hierarchy -auto-top; proc; check",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            y_rc = yp.returncode
            y_text = (yp.stdout or "") + "\n" + (yp.stderr or "")
            yw_set: set[str] = set()
            for m in _RE_Y_WARN.finditer(y_text):
                wmsg = m.group(1).strip()
                wtag = _classify_yosys_warning(wmsg)
                yw_set.add(wtag)
                if wtag in (
                    "Y_WARN_LATCH",
                    "Y_WARN_COMB_LOOP",
                    "Y_WARN_MULTI_DRIVER",
                    "Y_WARN_UNDRIVEN",
                    "Y_WARN_OTHER",
                ) and len(y_warn_samples) < 4:
                    y_warn_samples.append(f"{wtag}: {wmsg[:180]}")
            y_warnings = sorted(yw_set)

            ye_set: set[str] = set()
            for m in _RE_Y_ERR.finditer(y_text):
                emsg = m.group(1).strip()
                ye_set.add(_normalize_yosys_error(emsg))
                if len(y_err_samples) < 3:
                    y_err_samples.append(emsg[:200])
            if y_rc != 0 and not ye_set:
                ye_set.add("Y_ERR_NONZERO_RC")
            y_errors = sorted(ye_set)
        except subprocess.TimeoutExpired:
            y_timeout = True
            y_errors = ["Y_ERR_TIMEOUT"]

    return {
        "pair_id": pair_id,
        "problem_id": problem_id,
        "split": split,
        "eval_subset": eval_subset,
        "v_rc": v_rc,
        "v_timeout": v_timeout,
        "v_warnings": v_warnings,
        "v_errors": v_errors,
        "v_err_samples": v_err_samples,
        "y_rc": y_rc,
        "y_timeout": y_timeout,
        "y_warnings": y_warnings,
        "y_errors": y_errors,
        "y_warn_samples": y_warn_samples,
        "y_err_samples": y_err_samples,
    }


def run_scan(
    input_path: Path,
    judgments_path: Path,
    cache_path: Path,
    summary_path: Path,
    workers: int,
) -> dict[str, Any]:
    """对全量输入样本执行 Verilator + Yosys 诊断扫描并汇总统计与人工样本对照。"""
    t0 = time.time()
    tasks: list[tuple[str, int, str, str, str]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            tasks.append(
                (
                    rec["pair_id"],
                    int(rec["problem_id"]),
                    rec["split"],
                    rec.get("eval_subset", rec["split"]),
                    rec["ac_code"],
                )
            )

    total = len(tasks)
    print(f"[scan] 待扫描样本: {total} 条，进程数: {workers}")

    results: list[dict[str, Any]] = []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex, open(
        cache_path, "w", encoding="utf-8"
    ) as out_f:
        for idx, res in enumerate(ex.map(_scan_one, tasks, chunksize=32), 1):
            results.append(res)
            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            if idx % 2000 == 0 or idx == total:
                elapsed = time.time() - t0
                print(f"[scan] 进度 {idx}/{total} ({elapsed:.1f}s)")

    # 汇总各告警与错误码分布
    v_warn_counts: Counter[str] = Counter()
    v_err_counts: Counter[str] = Counter()
    y_warn_counts: Counter[str] = Counter()
    y_err_counts: Counter[str] = Counter()
    v_warn_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    y_warn_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    v_err_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    y_err_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    y_warn_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    by_pid: dict[str, dict[str, Any]] = {}
    for r in results:
        by_pid[r["pair_id"]] = r
        sp = r["split"]
        for w in r["v_warnings"]:
            v_warn_counts[w] += 1
            v_warn_by_split[sp][w] += 1
        for e in r["v_errors"]:
            v_err_counts[e] += 1
            if len(v_err_examples[e]) < 5:
                v_err_examples[e].append(
                    {
                        "pair_id": r["pair_id"],
                        "problem_id": r["problem_id"],
                        "split": sp,
                        "samples": r["v_err_samples"],
                    }
                )
        for w in r["y_warnings"]:
            y_warn_counts[w] += 1
            y_warn_by_split[sp][w] += 1
            if len(y_warn_examples[w]) < 5:
                y_warn_examples[w].append(
                    {
                        "pair_id": r["pair_id"],
                        "problem_id": r["problem_id"],
                        "split": sp,
                        "samples": r["y_warn_samples"],
                    }
                )
        for e in r["y_errors"]:
            y_err_counts[e] += 1
            if len(y_err_examples[e]) < 5:
                y_err_examples[e].append(
                    {
                        "pair_id": r["pair_id"],
                        "problem_id": r["problem_id"],
                        "split": sp,
                        "samples": r["y_err_samples"],
                    }
                )

    # 对照 40 条人工复核样本（其中部分已在步骤 4.5 筛除，此处仅核对仍在 10,210 条内的样本）
    judgments = json.loads(judgments_path.read_text(encoding="utf-8"))
    human_eval: list[dict[str, Any]] = []
    human_flag_hits: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"pass": [], "fail": []}
    )
    in_pool_pass = 0
    in_pool_fail = 0

    for pid, meta in judgments.items():
        lbl = meta["label"]
        if pid not in by_pid:
            continue
        if lbl == "pass":
            in_pool_pass += 1
        else:
            in_pool_fail += 1
        r = by_pid[pid]
        all_flags = (
            [f"V:{w}" for w in r["v_warnings"]]
            + [f"VE:{e}" for e in r["v_errors"]]
            + [f"Y:{w}" for w in r["y_warnings"]]
            + [f"YE:{e}" for e in r["y_errors"]]
        )
        for fl in all_flags:
            human_flag_hits[fl][lbl].append(pid)
        human_eval.append(
            {
                "pair_id": pid,
                "problem_id": meta["problem_id"],
                "label": lbl,
                "v_rc": r["v_rc"],
                "v_warnings": r["v_warnings"],
                "v_errors": r["v_errors"],
                "y_rc": r["y_rc"],
                "y_warnings": r["y_warnings"],
                "y_errors": r["y_errors"],
            }
        )

    elapsed = round(time.time() - t0, 2)
    summary = {
        "input_file": str(input_path.relative_to(REPO_ROOT)),
        "cache_file": str(cache_path.relative_to(REPO_ROOT)),
        "total_scanned": total,
        "elapsed_sec": elapsed,
        "verilator_rc_nonzero": sum(1 for r in results if r["v_rc"] != 0),
        "yosys_rc_nonzero": sum(1 for r in results if r["y_rc"] != 0),
        "verilator_warning_counts": dict(v_warn_counts.most_common()),
        "verilator_error_counts": dict(v_err_counts.most_common()),
        "yosys_warning_counts": dict(y_warn_counts.most_common()),
        "yosys_error_counts": dict(y_err_counts.most_common()),
        "verilator_warning_by_split": {
            sp: dict(c.most_common()) for sp, c in v_warn_by_split.items()
        },
        "yosys_warning_by_split": {
            sp: dict(c.most_common()) for sp, c in y_warn_by_split.items()
        },
        "verilator_error_examples": dict(v_err_examples),
        "yosys_error_examples": dict(y_err_examples),
        "yosys_warning_examples": dict(y_warn_examples),
        "human_40_in_pool": {
            "pass_count": in_pool_pass,
            "fail_count": in_pool_fail,
            "flag_hits": {
                k: {
                    "pass_n": len(v["pass"]),
                    "fail_n": len(v["fail"]),
                    "pass_ids": v["pass"],
                    "fail_ids": v["fail"],
                }
                for k, v in sorted(
                    human_flag_hits.items(),
                    key=lambda kv: (-len(kv[1]["fail"]), -len(kv[1]["pass"]), kv[0]),
                )
            },
            "per_sample": human_eval,
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[scan] 完成！耗时 {elapsed}s，汇总已保存至 {summary_path}")
    return summary


def _get_plan_a_reasons(diag: dict[str, Any]) -> list[str]:
    """按方案 A 返回单条样本命中的 Verilator / Yosys 硬伤原因列表；空列表表示通过。"""
    reasons: list[str] = []
    if diag.get("y_rc", 0) != 0:
        y_errs = diag.get("y_errors") or ["Y_ERR_NONZERO_RC"]
        reasons.extend(f"YE:{e}" for e in y_errs)

    y_warn_block = {
        "Y_WARN_MULTI_DRIVER",
        "Y_WARN_COMB_LOOP",
        "Y_WARN_UNDRIVEN",
        "Y_WARN_LATCH",
    }
    for w in diag.get("y_warnings", []):
        if w in y_warn_block:
            reasons.append(f"Y:{w}")

    v_err_block = {
        "V_ERR_ASSIGNIN",
        "V_ERR_SYNTAX",
        "V_ERR_OTHER",
        "V_ERR_TIMEOUT",
    }
    for e in diag.get("v_errors", []):
        if e in v_err_block:
            reasons.append(f"VE:{e}")

    v_warn_block = {
        "UNOPTFLAT",
        "UNDRIVEN",
        "BLKSEQ",
        "MULTIDRIVENPROC",
        "ALWNEVER",
        "SYNCASYNCNET",
        "SELRANGE",
        "LATCH",
        "IMPLICIT",
    }
    for w in diag.get("v_warnings", []):
        if w in v_warn_block:
            reasons.append(f"V:{w}")

    return sorted(set(reasons))


def _choose_problem_cap(counts: dict[int, int], target_total: int) -> int:
    """二分/线性搜索单题上限 cap，使 sum(min(c, cap)) 最接近 target_total。"""
    if sum(counts.values()) <= target_total:
        return max(counts.values(), default=0)
    best_cap = 1
    best_diff = 10**9
    for cap in range(1, max(counts.values()) + 1):
        tot = sum(min(c, cap) for c in counts.values())
        diff = abs(tot - target_total)
        if diff < best_diff:
            best_diff = diff
            best_cap = cap
    return best_cap


def _stratified_cap_problem(
    recs: list[dict[str, Any]], cap: int, seed: int
) -> list[dict[str, Any]]:
    """对单题样本按上限 cap 分层抽样：100% 保护稀缺类型（CONSTRAINT/TLE），其余按错误类型与改动块数均衡抽取。"""
    import random

    if len(recs) <= cap:
        return recs

    rng = random.Random(seed)
    rare = [r for r in recs if r.get("error_type") in ("CONSTRAINT", "TLE")]
    others = [r for r in recs if r.get("error_type") not in ("CONSTRAINT", "TLE")]

    if len(rare) >= cap:
        rare_sorted = sorted(rare, key=lambda r: r["pair_id"])
        rng.shuffle(rare_sorted)
        return rare_sorted[:cap]

    rem = cap - len(rare)
    # 按 error_type 分桶（主要是 WA / CE），按原占比分配配额，每桶至少保底 1 条
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in others:
        buckets[r.get("error_type", "OTHER")].append(r)

    total_others = len(others)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    used = 0
    for et in sorted(buckets.keys()):
        exact = rem * len(buckets[et]) / total_others
        q = min(len(buckets[et]), max(1, int(exact)))
        quotas[et] = q
        used += q
        remainders.append((exact - q, et))

    # 精确调整配额总和等于 rem
    if used < rem:
        for _, et in sorted(remainders, reverse=True):
            if used >= rem:
                break
            if quotas[et] < len(buckets[et]):
                quotas[et] += 1
                used += 1
    elif used > rem:
        for _, et in sorted(remainders):
            if used <= rem:
                break
            if quotas[et] > 1:
                quotas[et] -= 1
                used -= 1

    picked = list(rare)
    for et in sorted(buckets.keys()):
        q = quotas[et]
        grp = buckets[et]
        # 桶内按 (final_hunks, 提交年份) 轮询抽样，兼顾不同难度块数与不同学年
        sub_groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for r in sorted(grp, key=lambda x: x["pair_id"]):
            h = int(r.get("v2_s2_meta", {}).get("final_hunks", 1))
            yr = str(r.get("ac_submitted_at", ""))[:4]
            sub_groups[(h, yr)].append(r)
        for sg in sub_groups.values():
            rng.shuffle(sg)
        keys = sorted(sub_groups.keys())
        rng.shuffle(keys)
        et_picked: list[dict[str, Any]] = []
        while len(et_picked) < q:
            progressed = False
            for k in keys:
                if sub_groups[k] and len(et_picked) < q:
                    et_picked.append(sub_groups[k].pop())
                    progressed = True
            if not progressed:
                break
        picked.extend(et_picked)

    return picked


def run_filter(
    input_path: Path,
    cache_path: Path,
    output_path: Path,
    summary_path: Path,
    target_train: int,
    seed: int,
) -> dict[str, Any]:
    """读取 scan 缓存，按方案 A 过滤并执行训练集按题上限降采样。"""
    t0 = time.time()
    diag_by_pid: dict[str, dict[str, Any]] = {}
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            diag_by_pid[d["pair_id"]] = d

    kept_all: list[dict[str, Any]] = []
    drop_reason_counts: Counter[str] = Counter()
    split_in: Counter[str] = Counter()
    split_kept: Counter[str] = Counter()
    split_dropped: Counter[str] = Counter()
    subset_kept: Counter[str] = Counter()

    with open(input_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            pid = rec["pair_id"]
            sp = rec["split"]
            split_in[sp] += 1
            diag = diag_by_pid[pid]
            reasons = _get_plan_a_reasons(diag)
            if reasons:
                split_dropped[sp] += 1
                for rs in reasons:
                    drop_reason_counts[rs] += 1
                continue
            rec["v2_s4_6_meta"] = {
                "eda_plan": "plan_a",
                "v_warnings_ignored": [
                    w for w in diag.get("v_warnings", []) if w != "DECLFILENAME"
                ],
                "y_warnings_ignored": diag.get("y_warnings", []),
            }
            kept_all.append(rec)
            split_kept[sp] += 1
            subset_kept[rec.get("eval_subset", sp)] += 1

    # 对训练集按题上限降采样到 target_train 左右（dev / test 保持全量不变）
    train_recs = [r for r in kept_all if r["split"] == "train"]
    train_by_prob: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        train_by_prob[int(r["problem_id"])].append(r)

    prob_counts = {p: len(lst) for p, lst in train_by_prob.items()}
    cap = _choose_problem_cap(prob_counts, target_train)
    downsampled_ids: set[str] = set()
    for p in sorted(train_by_prob.keys()):
        chosen = _stratified_cap_problem(train_by_prob[p], cap=cap, seed=seed + p)
        for r in chosen:
            downsampled_ids.add(r["pair_id"])

    # 为所有留存记录写入 in_downsampled_train 标记（dev/test 统一为 None）
    train_ds_et: Counter[str] = Counter()
    train_full_et: Counter[str] = Counter()
    train_ds_prob_counts: Counter[int] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as out_f:
        for r in kept_all:
            if r["split"] == "train":
                in_ds = r["pair_id"] in downsampled_ids
                r["v2_s4_6_meta"]["in_downsampled_train"] = in_ds
                train_full_et[r.get("error_type", "UNKNOWN")] += 1
                if in_ds:
                    train_ds_et[r.get("error_type", "UNKNOWN")] += 1
                    train_ds_prob_counts[int(r["problem_id"])] += 1
            else:
                r["v2_s4_6_meta"]["in_downsampled_train"] = None
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计降采样前后热门题集中度
    top10_before = sum(v for _, v in Counter(prob_counts).most_common(10))
    top10_after = sum(v for _, v in train_ds_prob_counts.most_common(10))

    summary = {
        "input_file": str(input_path.relative_to(REPO_ROOT)),
        "scan_cache_file": str(cache_path.relative_to(REPO_ROOT)),
        "output_file": str(output_path.relative_to(REPO_ROOT)),
        "eda_plan": "plan_a",
        "elapsed_sec": round(time.time() - t0, 2),
        "total_in": sum(split_in.values()),
        "total_kept": len(kept_all),
        "total_dropped": sum(split_dropped.values()),
        "keep_rate": round(len(kept_all) / max(1, sum(split_in.values())), 4),
        "unique_problems_kept": len({int(r["problem_id"]) for r in kept_all}),
        "unique_users_kept": len({r["user_hash"] for r in kept_all}),
        "split_in": dict(split_in),
        "split_kept": dict(split_kept),
        "split_dropped": dict(split_dropped),
        "subset_kept": dict(subset_kept),
        "drop_reason_counts_non_exclusive": dict(drop_reason_counts.most_common()),
        "train_downsampling": {
            "target_train": target_train,
            "chosen_per_problem_cap": cap,
            "seed": seed,
            "train_full_count": len(train_recs),
            "train_downsampled_count": len(downsampled_ids),
            "train_unique_problems": len(train_ds_prob_counts),
            "train_full_error_types": dict(train_full_et),
            "train_downsampled_error_types": dict(train_ds_et),
            "top10_problems_share_before": round(top10_before / max(1, len(train_recs)), 4),
            "top10_problems_share_after": round(top10_after / max(1, len(downsampled_ids)), 4),
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[filter] 方案 A 过滤完成：留存 {len(kept_all)}/{sum(split_in.values())} 条 "
        f"(train={split_kept['train']} -> 降采样 cap={cap} 后 {len(downsampled_ids)} 条, "
        f"dev={split_kept['dev']}, test={split_kept['test']})"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verilator + Yosys 静态检查扫描与过滤工具")
    parser.add_argument("--mode", choices=["scan", "filter"], default="scan")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_SCAN_CACHE)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_FILTER_OUTPUT)
    parser.add_argument("--target-train", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()

    if args.mode == "scan":
        run_scan(
            input_path=args.input,
            judgments_path=args.judgments,
            cache_path=args.cache,
            summary_path=args.summary or DEFAULT_SCAN_SUMMARY,
            workers=args.workers,
        )
    else:
        run_filter(
            input_path=args.input,
            cache_path=args.cache,
            output_path=args.output,
            summary_path=args.summary or DEFAULT_FILTER_SUMMARY,
            target_train=args.target_train,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
