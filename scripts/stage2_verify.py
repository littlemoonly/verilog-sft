#!/usr/bin/env python3
"""Stage 2 数据清洗脚本：本地可执行回放验证（Execution-Based Filtering）。

输入：
  data/cleaned/cache/s1_normalized.jsonl
  data/verilog/problems.json
  data/verilog/testcases/<pid>/<tc_id>_*.zip

输出（全量模式）：
  data/cleaned/cache/s2_exec_verified.jsonl
  data/cleaned/audit/s2_audit.{json,md}
  data/cleaned/audit/s2_anomalies.jsonl
  data/cleaned/cleaning_report.{json,md}（自动刷新）

输出（冒烟模式，如 --sample-rate 0.1）：
  data/cleaned/audit/s2_smoke_audit.{json,md}
  data/cleaned/audit/s2_smoke_anomalies.jsonl
  （不覆盖正式 s2_exec_verified.jsonl 与全局 cleaning_report）
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_utils import StageAudit
from exec.mars_judge import (
    MarsTestcaseSpec,
    MarsTestcaseStore,
    judge_all_tcs as judge_all_mars_tcs,
    strip_mars_comments,
)
from exec.verilog_judge import (
    CODE_TO_ERROR_TYPE,
    ERROR_TYPE_TO_CODE,
    TestcaseSpec,
    VerilogTestcaseStore,
    extract_declared_modules,
    judge_all_tcs,
    strip_verilog_comments,
)

DATA_DIR = REPO_ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
CACHE_DIR = CLEANED_DIR / "cache"
AUDIT_DIR = CLEANED_DIR / "audit"
S1_JSONL = CACHE_DIR / "s1_normalized.jsonl"
S2_OUT_JSONL = CACHE_DIR / "s2_exec_verified.jsonl"

# 词法切片：匹配字符串字面量、行注释、块注释，用于安全改名与结构分析
_VERILOG_LEX_RE = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*)|(/\*[\s\S]*?\*/)')
_MOD_STRING_RE = re.compile(r"\bmodule\s+string\b")
_IDENT_STRING_RE = re.compile(r"\bstring\b")
_TB_TASK_RE = re.compile(r"\$(?:dumpfile|dumpvars|finish|stop)\b")
_LARGE_CONST_CMP_RE = re.compile(r"==\s*(?:(?:[89]|[1-9]\d+)'[hHbBdD][0-9a-fA-F_]+|\d{4,})")
_ABS_TMP_PATH_RE = re.compile(r"(?:/var/folders/|/tmp/|/opt/application/Grader)")

# 多进程 worker 全局只读状态（由 initializer 注入一次，避免每条重复序列化）
_WORKER_SPECS: dict[int, list[Any]] = {}
_WORKER_DIALECT: str = "-g2005"


def _init_worker(specs_by_pid: dict[int, list[Any]], dialect_flag: str) -> None:
    """初始化子进程只读测试点映射与编译方言参数。"""
    global _WORKER_SPECS, _WORKER_DIALECT
    _WORKER_SPECS = specs_by_pid
    _WORKER_DIALECT = dialect_flag


def _strip_comments_and_strings(code: str) -> str:
    """将注释与字符串字面量替换为空格，仅保留有效 Verilog 代码区。"""
    return _VERILOG_LEX_RE.sub(" ", code)


def _rename_module_string_safe(code: str) -> tuple[str, int]:
    """在跳过注释与字符串的前提下，将 `module string` 改写为 `module expr`。"""
    parts: list[str] = []
    pos = 0
    hits = 0
    for m in _VERILOG_LEX_RE.finditer(code):
        seg = code[pos : m.start()]
        new_seg, n = _MOD_STRING_RE.subn("module expr", seg)
        hits += n
        parts.append(new_seg)
        parts.append(m.group(0))
        pos = m.end()
    tail = code[pos:]
    new_tail, n = _MOD_STRING_RE.subn("module expr", tail)
    hits += n
    parts.append(new_tail)
    return "".join(parts), hits


def migrate_pid24_if_needed(
    fail_code: str,
    ac_code: str,
) -> tuple[str, str, str | None, str | None]:
    """针对 pid=24 历史样本执行 `module string -> module expr` 双端同步迁移。

    返回：(new_fail, new_ac, module_renamed_tag, drop_reason)。
    仅当 fail 与 ac 双端均声明 `module string` 时改名，避免抹去学生修模块名的真实 diff。
    """
    fail_code_area = _strip_comments_and_strings(fail_code)
    ac_code_area = _strip_comments_and_strings(ac_code)
    fail_has = bool(_MOD_STRING_RE.search(fail_code_area))
    ac_has = bool(_MOD_STRING_RE.search(ac_code_area))

    if not (fail_has and ac_has):
        return fail_code, ac_code, None, None

    new_fail, _ = _rename_module_string_safe(fail_code)
    new_ac, _ = _rename_module_string_safe(ac_code)

    # 若改名后代码区仍残留独立标识符 `string`（如内部引用/例化），直接剔除防不完整改名
    if _IDENT_STRING_RE.search(_strip_comments_and_strings(new_fail)) or _IDENT_STRING_RE.search(
        _strip_comments_and_strings(new_ac)
    ):
        return new_fail, new_ac, None, "pid24_residual_string_ref"

    return new_fail, new_ac, "string->expr", None


def check_garbage_and_cheats(
    fail_code: str,
    ac_code: str,
    uut_module: str,
) -> tuple[str | None, bool]:
    """执行 Verilog 垃圾文件与空壳过滤，并对疑似硬编码打表打审计标记。

    返回：(drop_reason_or_none, suspect_hardcode)。
    """
    ac_code_area = _strip_comments_and_strings(ac_code)
    declared_mods = extract_declared_modules(ac_code)

    # 1. 误交 testbench / 缺少目标 UUT 模块
    if uut_module and uut_module not in declared_mods:
        return "garbage_tb_or_missing_uut", False
    if _TB_TASK_RE.search(ac_code_area) and (not uut_module or uut_module not in declared_mods):
        return "garbage_tb_or_missing_uut", False

    # 2. 极短空壳（模块体内无实质逻辑语句）
    clean_lines = [ln.strip() for ln in strip_verilog_comments(ac_code).splitlines() if ln.strip()]
    if len(clean_lines) < 2:
        return "trivial_empty_shell", False

    # 3. 疑似硬编码打表初筛（冒烟期仅打标记供人工抽检确认零误杀）
    fail_hits = len(_LARGE_CONST_CMP_RE.findall(_strip_comments_and_strings(fail_code)))
    ac_hits = len(_LARGE_CONST_CMP_RE.findall(ac_code_area))
    suspect_hardcode = (ac_hits - fail_hits) >= 4 and not re.search(
        r"\b(for|always\s*@\s*\(\s*posedge)\b", ac_code_area
    )
    return None, suspect_hardcode


def _process_one_record(rec: dict[str, Any]) -> dict[str, Any]:
    """单条 Verilog 样本的完整 Stage 2 校验（在 worker 进程中运行）。"""
    pid = int(rec["problem_id"])
    tcs = _WORKER_SPECS.get(pid)
    if not tcs:
        return {
            "status": "drop",
            "drop_reason": "missing_problem_testcases",
            "detail": f"problem_id={pid} 无本地测试点",
            "rec": rec,
        }

    fail_code = rec["fail_code"]
    ac_code = rec["ac_code"]
    orig_tc_id = rec.get("fail_testcase_id")
    orig_err = rec.get("error_type") or CODE_TO_ERROR_TYPE.get(rec.get("fail_tc_result"), "UNKNOWN")
    orig_comment = rec.get("fail_comment") or ""
    current_tc_ids = {tc.tc_id for tc in tcs}
    orig_tc_in_current = orig_tc_id in current_tc_ids

    # 1. pid=24 历史接口迁移预处理
    module_renamed: str | None = None
    if pid == 24:
        fail_code, ac_code, module_renamed, mig_drop = migrate_pid24_if_needed(fail_code, ac_code)
        if mig_drop:
            return {
                "status": "drop",
                "drop_reason": mig_drop,
                "detail": "pid=24 改名后仍残留 string 标识符引用",
                "snippet": fail_code[:240],
                "rec": rec,
                "orig_tc_in_current": orig_tc_in_current,
            }

    # 2. 垃圾文件 / 空壳初筛
    uut_module = tcs[0].uut_module
    garbage_drop, suspect_hardcode = check_garbage_and_cheats(fail_code, ac_code, uut_module)
    if garbage_drop:
        return {
            "status": "drop",
            "drop_reason": garbage_drop,
            "detail": f"uut={uut_module}, declared={extract_declared_modules(ac_code)}",
            "snippet": ac_code[:240],
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
        }

    priority_tc = int(orig_tc_id) if orig_tc_in_current and orig_tc_id is not None else None

    # 3. 核验 ac_code：必须在当前题目全量官方测试点 PASS
    ac_res = judge_all_tcs(ac_code, tcs, priority_tc_id=priority_tc, dialect_flag=_WORKER_DIALECT)
    if not ac_res.passed:
        drop_reason = f"ac_fail_{ac_res.error_type.lower()}"
        anomaly = {
            "anomaly_type": "ac_failed",
            "pair_id": rec["pair_id"],
            "problem_id": pid,
            "raw_problem_id": rec.get("raw_problem_id"),
            "orig_error_type": orig_err,
            "orig_fail_tc_id": orig_tc_id,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_submitted_at": rec.get("ac_submitted_at"),
            "local_result": ac_res.error_type,
            "failed_tc_id": ac_res.tc_id,
            "error_sig": ac_res.error_sig,
            "local_detail": ac_res.comment[:500],
            "orig_fail_comment": orig_comment[:240],
            "fail_file": rec.get("fail_file"),
            "ac_file": rec.get("ac_file"),
        }
        return {
            "status": "drop",
            "drop_reason": drop_reason,
            "detail": f"tc={ac_res.tc_id} sig={ac_res.error_sig} | {ac_res.comment[:160]}",
            "snippet": ac_res.comment[:300],
            "anomaly": anomaly,
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_passed": False,
        }

    # 4. 核验 fail_code：必须在任一当前官方测试点复现 FAIL
    fail_res = judge_all_tcs(fail_code, tcs, priority_tc_id=priority_tc, dialect_flag=_WORKER_DIALECT)
    if fail_res.passed:
        anomaly = {
            "anomaly_type": "fail_passed",
            "pair_id": rec["pair_id"],
            "problem_id": pid,
            "raw_problem_id": rec.get("raw_problem_id"),
            "orig_error_type": orig_err,
            "orig_fail_tc_id": orig_tc_id,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_submitted_at": rec.get("ac_submitted_at"),
            "local_result": "PASS",
            "failed_tc_id": None,
            "error_sig": f"orig_{orig_err.lower()}",
            "local_detail": f"fail_code passed all {fail_res.verified_tcs} current tcs",
            "port_width_warn_fail": bool(fail_res.extra.get("port_width_warn")),
            "port_width_warn_ac": bool(ac_res.extra.get("port_width_warn")),
            "orig_fail_comment": orig_comment[:300],
            "fail_file": rec.get("fail_file"),
            "ac_file": rec.get("ac_file"),
        }
        return {
            "status": "drop",
            "drop_reason": "fail_passed_all_tcs",
            "detail": f"orig={orig_err} orig_tc_in_cur={orig_tc_in_current} | {orig_comment[:160]}",
            "snippet": orig_comment[:240],
            "anomaly": anomaly,
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_passed": True,
        }

    # 5. 报错与反馈同源回填
    new_rec = dict(rec)
    new_rec["fail_code"] = fail_code
    new_rec["ac_code"] = ac_code

    replayed_on_new_tc = not orig_tc_in_current
    feedback_overwritten = False
    ce_backfilled = False
    ce_truncated = False

    if orig_err == "CE":
        # 原 CE 在 Stage 1 已清空报错；仅保留本地同样复现为 CE 的样本并回填本地报错
        if fail_res.error_type != "CE":
            anomaly = {
                "anomaly_type": "ce_mismatch",
                "pair_id": rec["pair_id"],
                "problem_id": pid,
                "raw_problem_id": rec.get("raw_problem_id"),
                "orig_error_type": orig_err,
                "orig_fail_tc_id": orig_tc_id,
                "orig_tc_in_current": orig_tc_in_current,
                "ac_submitted_at": rec.get("ac_submitted_at"),
                "local_result": fail_res.error_type,
                "failed_tc_id": fail_res.tc_id,
                "error_sig": fail_res.error_sig,
                "local_detail": fail_res.comment[:500],
                "orig_fail_comment": "",
                "fail_file": rec.get("fail_file"),
                "ac_file": rec.get("ac_file"),
            }
            return {
                "status": "drop",
                "drop_reason": f"ce_reproduced_as_{fail_res.error_type.lower()}",
                "detail": f"原 CE 在本地编译通过并表现为 {fail_res.error_type} (tc={fail_res.tc_id})",
                "snippet": fail_res.comment[:240],
                "anomaly": anomaly,
                "rec": rec,
                "orig_tc_in_current": orig_tc_in_current,
                "ac_passed": True,
            }
        new_rec["fail_testcase_id"] = fail_res.tc_id
        new_rec["fail_tc_result"] = ERROR_TYPE_TO_CODE["CE"]
        new_rec["error_type"] = "CE"
        new_rec["fail_comment"] = fail_res.comment
        ce_backfilled = True
        ce_truncated = fail_res.ce_truncated
        feedback_overwritten = True
    elif replayed_on_new_tc:
        # 失联测试点重验证：抛弃旧测试点反馈，统一用命中的首个当前测试点覆写
        new_rec["fail_testcase_id"] = fail_res.tc_id
        new_rec["fail_tc_result"] = fail_res.tc_result
        new_rec["error_type"] = fail_res.error_type
        new_rec["fail_comment"] = fail_res.comment
        ce_truncated = fail_res.ce_truncated
        feedback_overwritten = True
    else:
        # 原测试点仍在当前题目下：若命中同一测试点且错误类型一致，保留原清洗反馈；否则同源覆写
        if (
            fail_res.tc_id == orig_tc_id
            and fail_res.error_type == orig_err
            and orig_comment.strip()
        ):
            new_rec["error_type"] = orig_err
            new_rec["fail_tc_result"] = ERROR_TYPE_TO_CODE.get(orig_err, rec.get("fail_tc_result"))
        else:
            new_rec["fail_testcase_id"] = fail_res.tc_id
            new_rec["fail_tc_result"] = fail_res.tc_result
            new_rec["error_type"] = fail_res.error_type
            new_rec["fail_comment"] = fail_res.comment
            ce_truncated = fail_res.ce_truncated
            feedback_overwritten = True

    new_rec["s2_meta"] = {
        "verified_tcs": len(tcs),
        "local_fail_tc_id": fail_res.tc_id,
        "local_fail_error_type": fail_res.error_type,
        "replayed_on_new_tc": replayed_on_new_tc,
        "feedback_overwritten": feedback_overwritten,
        "ce_backfilled": ce_backfilled,
        "ce_truncated": ce_truncated,
        "module_renamed": module_renamed,
        "suspect_hardcode": suspect_hardcode,
    }

    return {
        "status": "keep",
        "rec": new_rec,
        "orig_comment": orig_comment,
        "raw_stderr": fail_res.raw_stderr,
        "orig_tc_in_current": orig_tc_in_current,
        "ac_passed": True,
        "ac_port_width_warn": bool(ac_res.extra.get("port_width_warn")),
    }


def _process_one_mars_record(rec: dict[str, Any]) -> dict[str, Any]:
    """单条 MARS 样本的完整 Stage 2 校验（在 worker 进程中运行，严格保行号不改源码）。"""
    pid = int(rec["problem_id"])
    tcs: list[MarsTestcaseSpec] | None = _WORKER_SPECS.get(pid)
    if not tcs:
        return {
            "status": "drop",
            "drop_reason": "missing_problem_testcases",
            "detail": f"problem_id={pid} 无本地测试点",
            "rec": rec,
        }

    fail_code = rec["fail_code"]
    ac_code = rec["ac_code"]
    orig_tc_id = rec.get("fail_testcase_id")
    orig_err = rec.get("error_type") or CODE_TO_ERROR_TYPE.get(rec.get("fail_tc_result"), "UNKNOWN")
    orig_comment = rec.get("fail_comment") or ""
    current_tc_ids = {tc.tc_id for tc in tcs}
    orig_tc_in_current = orig_tc_id in current_tc_ids

    # 1. 极短空壳初筛
    clean_lines = [ln.strip() for ln in strip_mars_comments(ac_code).splitlines() if ln.strip()]
    if len(clean_lines) < 2:
        return {
            "status": "drop",
            "drop_reason": "trivial_empty_shell",
            "detail": f"valid_lines={len(clean_lines)}",
            "snippet": ac_code[:240],
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
        }

    priority_tc = int(orig_tc_id) if orig_tc_in_current and orig_tc_id is not None else None

    # 2. 核验 ac_code：必须在当前题目全量官方测试点 PASS
    ac_res = judge_all_mars_tcs(ac_code, tcs, priority_tc_id=priority_tc)
    if not ac_res.passed:
        drop_reason = f"ac_fail_{ac_res.error_type.lower()}"
        anomaly = {
            "domain": "mars",
            "anomaly_type": "ac_failed",
            "pair_id": rec["pair_id"],
            "problem_id": pid,
            "raw_problem_id": rec.get("raw_problem_id"),
            "orig_error_type": orig_err,
            "orig_fail_tc_id": orig_tc_id,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_submitted_at": rec.get("ac_submitted_at"),
            "local_result": ac_res.error_type,
            "failed_tc_id": ac_res.tc_id,
            "error_sig": ac_res.error_sig,
            "local_detail": ac_res.comment[:500],
            "orig_fail_comment": orig_comment[:240],
            "fail_file": rec.get("fail_file"),
            "ac_file": rec.get("ac_file"),
        }
        return {
            "status": "drop",
            "drop_reason": drop_reason,
            "detail": f"tc={ac_res.tc_id} sig={ac_res.error_sig} | {ac_res.comment[:160]}",
            "snippet": ac_res.comment[:300],
            "anomaly": anomaly,
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_passed": False,
        }

    # 3. 核验 fail_code：必须在任一当前官方测试点复现 FAIL
    fail_res = judge_all_mars_tcs(fail_code, tcs, priority_tc_id=priority_tc)
    if fail_res.passed:
        anomaly = {
            "domain": "mars",
            "anomaly_type": "fail_passed",
            "pair_id": rec["pair_id"],
            "problem_id": pid,
            "raw_problem_id": rec.get("raw_problem_id"),
            "orig_error_type": orig_err,
            "orig_fail_tc_id": orig_tc_id,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_submitted_at": rec.get("ac_submitted_at"),
            "local_result": "PASS",
            "failed_tc_id": None,
            "error_sig": f"orig_{orig_err.lower()}",
            "local_detail": f"fail_code passed all {fail_res.verified_tcs} current tcs",
            "orig_fail_comment": orig_comment[:300],
            "fail_file": rec.get("fail_file"),
            "ac_file": rec.get("ac_file"),
        }
        return {
            "status": "drop",
            "drop_reason": "fail_passed_all_tcs",
            "detail": f"orig={orig_err} orig_tc_in_cur={orig_tc_in_current} | {orig_comment[:160]}",
            "snippet": orig_comment[:240],
            "anomaly": anomaly,
            "rec": rec,
            "orig_tc_in_current": orig_tc_in_current,
            "ac_passed": True,
        }

    # 4. 反馈同源对齐（MARS 源码严禁修改，保持行号一致）
    new_rec = dict(rec)
    replayed_on_new_tc = not orig_tc_in_current
    feedback_overwritten = False

    if (
        not replayed_on_new_tc
        and fail_res.tc_id == orig_tc_id
        and fail_res.error_type == orig_err
        and orig_comment.strip()
    ):
        new_rec["error_type"] = orig_err
        new_rec["fail_tc_result"] = ERROR_TYPE_TO_CODE.get(orig_err, rec.get("fail_tc_result"))
    else:
        new_rec["fail_testcase_id"] = fail_res.tc_id
        new_rec["fail_tc_result"] = fail_res.tc_result
        new_rec["error_type"] = fail_res.error_type
        new_rec["fail_comment"] = fail_res.comment
        feedback_overwritten = True

    new_rec["s2_meta"] = {
        "verified_tcs": len(tcs),
        "local_fail_tc_id": fail_res.tc_id,
        "local_fail_error_type": fail_res.error_type,
        "replayed_on_new_tc": replayed_on_new_tc,
        "feedback_overwritten": feedback_overwritten,
        "ce_backfilled": False,
        "ce_truncated": fail_res.ce_truncated,
        "module_renamed": None,
        "suspect_hardcode": False,
    }
    return {
        "status": "keep",
        "rec": new_rec,
        "orig_comment": orig_comment,
        "raw_stderr": fail_res.raw_stderr,
        "orig_tc_in_current": orig_tc_in_current,
        "ac_passed": True,
        "ac_port_width_warn": False,
    }


def stratified_sample(
    records: list[dict[str, Any]],
    sample_rate: float,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """按 problem_id 分层抽样（每题至少抽 1 条），用于冒烟测试覆盖全题库。"""
    if sample_rate >= 1.0:
        return records
    rng = random.Random(seed)
    by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pid[int(r["problem_id"])].append(r)

    sampled: list[dict[str, Any]] = []
    for pid in sorted(by_pid):
        items = by_pid[pid]
        k = max(1, int(round(len(items) * sample_rate)))
        k = min(k, len(items))
        sampled.extend(rng.sample(items, k))
    return sampled


def run_domain(
    domain: str,
    records: list[dict[str, Any]],
    *,
    workers: int,
    dialect: str,
    audit: StageAudit,
    anomalies: list[dict[str, Any]],
    kept_records: list[dict[str, Any]],
    assertion_hits: dict[str, int],
    ckpt_path: Path | None = None,
    resume: bool = False,
) -> tuple[float, int]:
    """执行单个领域（verilog 或 mars）的并发回放验证并写入审计统计（支持断点续跑）。"""
    t_dom = time.time()
    target_pids = {int(r["problem_id"]) for r in records}
    if domain == "verilog":
        store: Any = VerilogTestcaseStore(
            problems_json=DATA_DIR / "verilog" / "problems.json",
            testcases_dir=DATA_DIR / "verilog" / "testcases",
            problem_ids=target_pids,
        )
        worker_fn = _process_one_record
    else:
        store = MarsTestcaseStore(
            problems_json=DATA_DIR / "mars" / "problems.json",
            testcases_dir=DATA_DIR / "mars" / "testcases",
            problem_ids=target_pids,
        )
        worker_fn = _process_one_mars_record

    ac_passed_cnt = 0
    ac_fail_sig_cnt: Counter[str] = Counter()
    ac_fail_pid_cnt: Counter[int] = Counter()
    ac_fail_sig_pid_cnt: Counter[str] = Counter()
    fail_passed_by_orig_err: Counter[str] = Counter()
    fail_passed_by_pid: Counter[int] = Counter()
    fail_passed_missing_tc: Counter[str] = Counter()
    kept_err_types: Counter[str] = Counter()
    lost_tc_entered = 0
    lost_tc_kept = 0
    pid24_entered = 0
    pid24_renamed_kept = 0
    ce_backfilled_cnt = 0
    ce_truncated_cnt = 0
    ac_port_width_warn_cnt = 0
    dom_kept_cnt = 0

    # 读取已有断点缓存（仅全量 --resume 模式生效），跳过已完成样本防重启丢进度
    cached_results: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None and resume and ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    pid_key = item.get("rec", {}).get("pair_id")
                    if pid_key:
                        cached_results[pid_key] = item
                except json.JSONDecodeError:
                    continue
        if cached_results:
            print(
                f"[Stage 2:{domain}] 从断点恢复 {len(cached_results):,}/{len(records):,} 条已完成记录",
                flush=True,
            )
    elif ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()

    pending_records = [r for r in records if r["pair_id"] not in cached_results]

    with store as specs_by_pid:
        total_tcs = sum(len(v) for v in specs_by_pid.values())
        print(
            f"[Stage 2:{domain}] 预加载完成：{len(specs_by_pid)} 题 / {total_tcs} 测试点 "
            f"({time.time() - t_dom:.1f}s)，待跑 {len(pending_records):,}/{len(records):,} 对 (workers={workers})...",
            flush=True,
        )
        t_exec = time.time()
        chunk = 16 if domain == "verilog" else 4

        def _consume_result(res: dict[str, Any]) -> None:
            nonlocal ac_passed_cnt, lost_tc_entered, lost_tc_kept, pid24_entered
            nonlocal pid24_renamed_kept, ce_backfilled_cnt, ce_truncated_cnt
            nonlocal ac_port_width_warn_cnt, dom_kept_cnt

            rec = res["rec"]
            pid = int(rec["problem_id"])
            audit.enter(domain)

            if not res.get("orig_tc_in_current", True):
                lost_tc_entered += 1
            if domain == "verilog" and pid == 24:
                pid24_entered += 1
            if res.get("ac_passed"):
                ac_passed_cnt += 1
            if res.get("ac_port_width_warn"):
                ac_port_width_warn_cnt += 1

            if res["status"] == "drop":
                audit.drop(
                    domain,
                    res["drop_reason"],
                    rec,
                    detail=res.get("detail", ""),
                    snippet=res.get("snippet", ""),
                )
                anom = res.get("anomaly")
                if anom:
                    anomalies.append(anom)
                    if anom["anomaly_type"] == "ac_failed":
                        sig = anom["error_sig"]
                        ac_fail_sig_cnt[sig] += 1
                        ac_fail_pid_cnt[pid] += 1
                        ac_fail_sig_pid_cnt[f"{sig}@pid{pid}"] += 1
                    elif anom["anomaly_type"] == "fail_passed":
                        fail_passed_by_orig_err[anom["orig_error_type"]] += 1
                        fail_passed_by_pid[pid] += 1
                        key = "missing_orig_tc" if not anom["orig_tc_in_current"] else "in_current_tc"
                        fail_passed_missing_tc[key] += 1
            else:
                audit.keep(domain)
                kept_records.append(rec)
                dom_kept_cnt += 1
                meta = rec["s2_meta"]
                err_t = rec["error_type"]
                kept_err_types[err_t] += 1

                if meta["replayed_on_new_tc"]:
                    lost_tc_kept += 1
                    audit.modify(
                        domain,
                        "replayed_on_new_tc",
                        rec,
                        before=res.get("orig_comment", ""),
                        after=rec["fail_comment"],
                        detail=f"new_tc={rec['fail_testcase_id']} err={err_t}",
                    )
                elif meta["feedback_overwritten"] and not meta["ce_backfilled"]:
                    audit.modify(
                        domain,
                        "feedback_overwritten_same_problem",
                        rec,
                        before=res.get("orig_comment", ""),
                        after=rec["fail_comment"],
                        detail=f"new_tc={rec['fail_testcase_id']} err={err_t}",
                    )

                if meta["ce_backfilled"]:
                    ce_backfilled_cnt += 1
                    audit.modify(
                        domain,
                        "ce_backfilled",
                        rec,
                        before="(Stage 1 已清空原 CE 报错)",
                        after=rec["fail_comment"],
                        detail=f"tc={rec['fail_testcase_id']} truncated={meta['ce_truncated']}",
                    )
                if meta["ce_truncated"]:
                    ce_truncated_cnt += 1
                    audit.modify(
                        domain,
                        "ce_truncated",
                        rec,
                        before=res.get("raw_stderr", "")[:400],
                        after=rec["fail_comment"],
                        detail=f"tc={rec['fail_testcase_id']}",
                    )
                if meta["module_renamed"]:
                    pid24_renamed_kept += 1
                    audit.modify(
                        domain,
                        "pid24_module_renamed",
                        rec,
                        before="module string",
                        after="module expr",
                        detail=f"replayed={meta['replayed_on_new_tc']}",
                    )
                if meta["suspect_hardcode"]:
                    audit.modify(
                        domain,
                        "suspect_hardcode_flag",
                        rec,
                        before=rec["fail_code"][:220],
                        after=rec["ac_code"][:220],
                        detail="审计标记，未硬剔除",
                    )

                # 逐条硬断言核查
                valid_tc_ids = {t.tc_id for t in specs_by_pid.get(pid, [])}
                if rec.get("fail_testcase_id") not in valid_tc_ids:
                    assertion_hits["bad_tc_id"] += 1
                if not (rec.get("fail_comment") or "").strip():
                    assertion_hits["empty_comment"] += 1
                if _ABS_TMP_PATH_RE.search(rec.get("fail_comment") or ""):
                    assertion_hits["tmp_path_leak"] += 1
                if ERROR_TYPE_TO_CODE.get(err_t) != rec.get("fail_tc_result"):
                    assertion_hits["err_code_mismatch"] += 1
                if domain == "verilog" and pid == 24 and _MOD_STRING_RE.search(
                    _strip_comments_and_strings(rec["ac_code"])
                ):
                    assertion_hits["pid24_string_leak"] += 1

        # 先消费断点中已完成的记录，保证漏斗与断言完全一致
        done = 0
        for r in records:
            cached = cached_results.get(r["pair_id"])
            if cached is not None:
                _consume_result(cached)
                done += 1

        ckpt_file = None
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_file = ckpt_path.open("a", encoding="utf-8")

        try:
            if pending_records:
                new_done = 0
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_worker,
                    initargs=(specs_by_pid, dialect),
                ) as ex:
                    for res in ex.map(worker_fn, pending_records, chunksize=chunk):
                        done += 1
                        new_done += 1
                        if ckpt_file is not None:
                            ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                            if new_done % 50 == 0:
                                ckpt_file.flush()
                        _consume_result(res)

                        if done % 250 == 0 or done == len(records):
                            elapsed = time.time() - t_exec
                            rate = new_done / max(elapsed, 1e-6)
                            print(
                                f"  [{domain}] 进度 {done:,}/{len(records):,} ({done/len(records):.1%}) | "
                                f"kept={dom_kept_cnt:,} | ac_pass={ac_passed_cnt:,} | "
                                f"{rate:.1f} pairs/s | elapsed={elapsed:.1f}s",
                                flush=True,
                            )
        finally:
            if ckpt_file is not None:
                ckpt_file.flush()
                ckpt_file.close()

    n_total = len(records) or 1
    ac_pass_rate = round(ac_passed_cnt / n_total, 4)
    audit.set_extra(
        domain,
        "summary_rates",
        {
            "entered": len(records),
            "ac_passed": ac_passed_cnt,
            "ac_pass_rate": ac_pass_rate,
            "kept": dom_kept_cnt,
            "keep_rate": round(dom_kept_cnt / n_total, 4),
            "fail_repro_given_ac_pass": round(dom_kept_cnt / max(ac_passed_cnt, 1), 4),
            "elapsed_sec": round(time.time() - t_dom, 1),
        },
    )
    audit.set_extra(domain, "kept_error_types", dict(kept_err_types.most_common()))
    audit.set_extra(
        domain,
        "ac_fail_diagnostics",
        {
            "by_error_sig": dict(ac_fail_sig_cnt.most_common(15)),
            "by_problem_id_top15": {str(k): v for k, v in ac_fail_pid_cnt.most_common(15)},
            "by_sig_and_pid_top20": dict(ac_fail_sig_pid_cnt.most_common(20)),
        },
    )
    audit.set_extra(
        domain,
        "fail_passed_breakdown",
        {
            "by_orig_error_type": dict(fail_passed_by_orig_err.most_common()),
            "by_tc_status": dict(fail_passed_missing_tc.most_common()),
            "by_problem_id_top15": {str(k): v for k, v in fail_passed_by_pid.most_common(15)},
        },
    )
    audit.set_extra(
        domain,
        "special_buckets",
        {
            "lost_tc_entered": lost_tc_entered,
            "lost_tc_kept": lost_tc_kept,
            "lost_tc_keep_rate": round(lost_tc_kept / max(lost_tc_entered, 1), 4),
            "pid24_entered": pid24_entered,
            "pid24_renamed_kept": pid24_renamed_kept,
            "ce_backfilled": ce_backfilled_cnt,
            "ce_truncated": ce_truncated_cnt,
            "ac_port_width_warn_on_kept": ac_port_width_warn_cnt,
        },
    )
    return ac_pass_rate, dom_kept_cnt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 本地可执行回放验证（Verilog / MARS）")
    parser.add_argument(
        "--domain",
        default="all",
        choices=["verilog", "mars", "all"],
        help="执行领域：verilog、mars 或 all（默认 all）",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="分层抽样比例（如 0.1 表示 10%% 冒烟测试；1.0 表示全量）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 4),
        help="多进程并发数",
    )
    parser.add_argument(
        "--dialect",
        default="-g2005",
        help="iverilog 语言标准参数（默认 -g2005）",
    )
    parser.add_argument("--seed", type=int, default=42, help="分层抽样随机种子")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="全量模式下启用断点续跑（每 50 条刷盘，重启不丢进度）",
    )
    args = parser.parse_args()

    domains = ["verilog", "mars"] if args.domain == "all" else [args.domain]
    is_smoke = args.sample_rate < 1.0
    if is_smoke:
        stage_id = f"s2_{args.domain}_smoke" if args.domain != "verilog" else "s2_smoke"
        title = f"Stage 2 冒烟测试（{args.sample_rate:.0%} 分层抽样，{args.domain}）"
    else:
        stage_id = "s2"
        title = f"Stage 2：本地可执行回放验证（{'+'.join(domains)}）"

    # 1. 加载 Stage 1 规范化数据并按领域分组
    t0 = time.time()
    records_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with S1_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            dom = rec.get("domain")
            if dom in domains:
                records_by_domain[dom].append(rec)

    audit = StageAudit(stage_id=stage_id, title=title, sample_size=8, seed=args.seed)
    anomalies_path = AUDIT_DIR / f"{stage_id}_anomalies.jsonl"
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    kept_records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    assertion_hits = {
        "bad_tc_id": 0,
        "empty_comment": 0,
        "tmp_path_leak": 0,
        "err_code_mismatch": 0,
        "pid24_string_leak": 0,
    }

    total_selected = 0
    ckpt_paths: list[Path] = []
    for dom in domains:
        dom_all = records_by_domain[dom]
        dom_records = stratified_sample(dom_all, args.sample_rate, seed=args.seed)
        total_selected += len(dom_records)
        ckpt_path = None if is_smoke else (CACHE_DIR / f"s2_ckpt_{dom}.jsonl")
        if ckpt_path is not None:
            ckpt_paths.append(ckpt_path)
        print(
            f"[Stage 2] domain={dom} mode={'SMOKE' if is_smoke else 'FULL'} "
            f"total={len(dom_all):,} selected={len(dom_records):,} workers={args.workers}",
            flush=True,
        )
        ac_rate, dom_kept = run_domain(
            dom,
            dom_records,
            workers=args.workers,
            dialect=args.dialect,
            audit=audit,
            anomalies=anomalies,
            kept_records=kept_records,
            assertion_hits=assertion_hits,
            ckpt_path=ckpt_path,
            resume=args.resume,
        )
        print(
            f"  [{dom} 小结] AC 复现率={ac_rate:.2%} | 留存={dom_kept:,}/{len(dom_records):,} "
            f"({dom_kept / max(len(dom_records), 1):.2%})",
            flush=True,
        )

    # 2. 写入异常明细 JSONL
    with anomalies_path.open("w", encoding="utf-8") as f:
        for item in anomalies:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 3. 全量模式写入 s2_exec_verified.jsonl（冒烟模式不覆盖正式缓存）
    if not is_smoke:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with S2_OUT_JSONL.open("w", encoding="utf-8") as f:
            for rec in kept_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # 正式产物落盘后清理临时断点文件，保持 cache 目录整洁
        for cp in ckpt_paths:
            if cp.exists():
                cp.unlink()

    # 4. 记录验收断言并保存审计日志
    audit.record_assertion(
        "保留样本 fail_testcase_id 100% 属于当前官方测试点",
        assertion_hits["bad_tc_id"] == 0,
        f"hits={assertion_hits['bad_tc_id']}",
    )
    audit.record_assertion(
        "保留样本 fail_comment 100% 非空",
        assertion_hits["empty_comment"] == 0,
        f"hits={assertion_hits['empty_comment']}",
    )
    audit.record_assertion(
        "保留样本 fail_comment 无临时目录/评测机路径残留",
        assertion_hits["tmp_path_leak"] == 0,
        f"hits={assertion_hits['tmp_path_leak']}",
    )
    audit.record_assertion(
        "error_type 与 fail_tc_result 100% 一致",
        assertion_hits["err_code_mismatch"] == 0,
        f"hits={assertion_hits['err_code_mismatch']}",
    )
    if "verilog" in domains:
        audit.record_assertion(
            "pid=24 保留样本无 module string 残留",
            assertion_hits["pid24_string_leak"] == 0,
            f"hits={assertion_hits['pid24_string_leak']}",
        )

    json_path, md_path = audit.save(warn_drop_ratio=0.3, rebuild_funnel=not is_smoke)
    print(
        f"\n[Stage 2 完成] 总耗时 {time.time() - t0:.1f}s | "
        f"最终留存={len(kept_records):,}/{total_selected:,} "
        f"({len(kept_records) / max(total_selected, 1):.2%})",
        flush=True,
    )
    print(f"  审计报告: {md_path}", flush=True)
    print(f"  异常明细: {anomalies_path} ({len(anomalies):,} 条)", flush=True)
    if not is_smoke:
        print(f"  输出缓存: {S2_OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
