#!/usr/bin/env python3
"""V2 流水线第二步：两层补丁清理（静态去噪 + 本地 iverilog 逐块试删裁剪 LOHO）。

输入：
  - data/cleaned/cache/v2_s1_code_eval.jsonl（第一步 E01–E09 初筛留存的纯 Verilog 样本）
  - data/verilog/problems.json 与 data/verilog/testcases/（官方测试点）

输出（全量模式）：
  - data/cleaned/cache/v2_s2_loho_pruned.jsonl（清理裁剪后的留存样本，更新 ac_code 并附带 v2_s2_meta）
  - data/cleaned/audit/v2/step2_loho.json（结构化统计与抽样，不生成 Markdown 报告）

核心处理流程：
  1. 静态清理（Layer 1，按原生行块 gap=0）：
     - 还原“只改了注释、空行或缩进”的整块改动（自动跳过含跨块未闭合 /* */ 的块）；
     - 识别并删除实质改动块中“用 // 注释旧代码行代替删除”的残留注释行；
     - 若产生了代码修改，则用本地 iverilog 跑全量官方测试点验证；通不过时先回退注释化删除行，
       仍不通过则回退整步静态清理并继续进入 LOHO。
  2. 逐块试删裁剪（Layer 2，LOHO 多轮不动点收敛）：
     - 相邻 <=2 行合并后超过 6 块的样本直接丢弃；1 块无需裁剪；
     - 对多块样本按改动行数从大到小多轮试删（默认按原生块 gap=0 试删；仅当原生块 >6 且合并后 <=6
       时按合并块试删），每次撤销前先用 E04–E09 规则拦截会还原脏代码的撤销操作，再用本地 iverilog
       全量测试点确认 100% PASS。
  3. 最终核对：
     - 合并相邻 <=2 行后的最终块数满足 1 <= final_hunks <= 3；
     - 最终实质改动行数满足 1 <= final_sem_changed <= 15 且通过 E04–E09；
     - 默认仅对发生改动的 ac_code 与 LOHO 候选执行仿真（复用 Stage 2 对未改动代码的验证结果），
       传入 --verify-all 时会对全量样本额外复核未改动 ac_code 及 fail_code 在原失败测试点的复现。
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evals.verilog_code_evals import (  # noqa: E402
    build_eval_context,
    check_e04_nonsynth_ops,
    check_e05_seq_blocking,
    check_e06_comb_nonblocking,
    check_e07_multi_driver,
    check_e08_assign_self_loop,
    check_e09_ac_debug_or_hardcode,
    compute_semantic_diff_metrics,
    normalize_semantic_lines,
)
from exec.verilog_judge import (  # noqa: E402
    JudgeResult,
    TestcaseSpec,
    VerilogTestcaseStore,
    judge_all_tcs,
    judge_single_tc,
)

# 默认路径配置
DATA_DIR = REPO_ROOT / "data"
DEFAULT_INPUT = DATA_DIR / "cleaned" / "cache" / "v2_s1_code_eval.jsonl"
DEFAULT_OUTPUT = DATA_DIR / "cleaned" / "cache" / "v2_s2_loho_pruned.jsonl"
DEFAULT_CKPT = DATA_DIR / "cleaned" / "cache" / "v2_s2_loho.ckpt.jsonl"
DEFAULT_AUDIT_JSON = DATA_DIR / "cleaned" / "audit" / "v2" / "step2_loho.json"
DEFAULT_SMOKE_AUDIT_JSON = DATA_DIR / "cleaned" / "audit" / "v2" / "step2_loho_smoke.json"

# 改动块类型：(tag, fail_start, fail_end, ac_start, ac_end)
Hunk = tuple[str, int, int, int, int]
JudgeFn = Callable[[str], JudgeResult]

# 词法匹配：同步识别字符串字面量、单行注释与块注释边界，避免把字符串中的 // 或 /* 误判为注释
_RE_LEX_COMMENT_SCAN = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*|\*/')
_RE_EXTRACT_COMMENTS = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*|/\*[\s\S]*?\*/)')
_RE_LEADING_SLASHES = re.compile(r"^/{2,}")

# LOHO 护栏使用的第一步后半段静态规则（防止撤销某块把 fail_code 里的坏代码还原回来）
_GUARD_RULES = (
    check_e04_nonsynth_ops,
    check_e05_seq_blocking,
    check_e06_comb_nonblocking,
    check_e07_multi_driver,
    check_e08_assign_self_loop,
    check_e09_ac_debug_or_hardcode,
)

# 子进程只读上下文（由 ProcessPoolExecutor initializer 一次性注入）
_WORKER_SPECS: dict[int, list[TestcaseSpec]] = {}
_WORKER_CONFIG: dict[str, Any] = {}


def _init_worker(specs_by_pid: dict[int, list[TestcaseSpec]], config: dict[str, Any]) -> None:
    """初始化多进程 worker 的只读测试点映射与运行参数。"""
    global _WORKER_SPECS, _WORKER_CONFIG
    _WORKER_SPECS = specs_by_pid
    _WORKER_CONFIG = config


# ---------------------------------------------------------------------------
# 行列表、Hunk 切分与词法辅助工具
# ---------------------------------------------------------------------------


def split_code_lines(code: str) -> tuple[list[str], bool]:
    """将代码切分为无换行符的行列表，并记录原文是否以换行符结尾。"""
    return code.splitlines(), code.endswith("\n")


def join_code_lines(lines: list[str], trailing_nl: bool) -> str:
    """按原换行习惯将行列表拼接回源码文本。"""
    if not lines:
        return ""
    text = "\n".join(lines)
    return text + ("\n" if trailing_nl else "")


def extract_raw_hunks(fail_lines: list[str], ac_lines: list[str]) -> list[Hunk]:
    """提取 fail_lines 到 ac_lines 的全部原生非 equal 改动块（gap=0）。"""
    matcher = difflib.SequenceMatcher(None, fail_lines, ac_lines, autojunk=False)
    return [op for op in matcher.get_opcodes() if op[0] != "equal"]


def merge_hunks(hunks: list[Hunk], max_gap: int = 2) -> list[Hunk]:
    """将相隔不超过 max_gap 行的相邻改动块合并为同一逻辑块。"""
    if not hunks:
        return []
    merged: list[list[Any]] = [list(hunks[0])]
    for tag, i1, i2, j1, j2 in hunks[1:]:
        prev = merged[-1]
        if (i1 - prev[2]) <= max_gap and (j1 - prev[4]) <= max_gap:
            prev[0] = "replace"
            prev[2] = i2
            prev[4] = j2
        else:
            merged.append([tag, i1, i2, j1, j2])
    return [(x[0], x[1], x[2], x[3], x[4]) for x in merged]


def apply_revert_hunk(fail_lines: list[str], ac_lines: list[str], hunk: Hunk) -> list[str]:
    """将 ac_lines 中对应单个 hunk 的区域恢复为 fail_lines 版本。"""
    _, i1, i2, j1, j2 = hunk
    return ac_lines[:j1] + fail_lines[i1:i2] + ac_lines[j2:]


def has_unbalanced_block_comment(lines: list[str]) -> bool:
    """判断给定行片段中是否存在未闭合的 /* 或悬空的 */（忽略字符串和单行注释）。"""
    text = "\n".join(lines)
    in_block = False
    for m in _RE_LEX_COMMENT_SCAN.finditer(text):
        tok = m.group(0)
        if tok.startswith('"'):
            continue
        if in_block:
            if tok == "*/":
                in_block = False
            # 块注释内部忽略 // 和再次出现的 /*
        else:
            if tok == "/*":
                in_block = True
            elif tok == "*/":
                # 未开启块注释却出现结束符，属于跨块块注释
                return True
    return in_block


def _extract_comment_tokens(code: str) -> list[str]:
    """按出现顺序提取代码中的所有注释文本（去除多余空白），用于判断是否存在注释变动。"""
    comments: list[str] = []
    for m in _RE_EXTRACT_COMMENTS.finditer(code):
        if m.group(2) is not None:
            comments.append(re.sub(r"\s+", " ", m.group(2)).strip())
    return comments


def has_comment_diff(fail_code: str, ac_code: str) -> bool:
    """判断 fail_code 与 ac_code 之间的注释内容是否发生变化（供第三步消歧排序使用）。"""
    return _extract_comment_tokens(fail_code) != _extract_comment_tokens(ac_code)


def check_e04_to_e09_guard(
    fail_code: str,
    candidate_ac: str,
    base_record: dict[str, Any],
) -> tuple[bool, list[str]]:
    """检查候选代码是否通过第一步的 E04–E09 静态质量规则。"""
    temp_rec = {
        "fail_code": fail_code,
        "ac_code": candidate_ac,
        "s2_meta": base_record.get("s2_meta") or {},
    }
    ctx = build_eval_context(temp_rec)
    failed: list[str] = []
    for fn in _GUARD_RULES:
        ok, rule_id, _ = fn(temp_rec, ctx)
        if not ok:
            failed.append(rule_id)
    return len(failed) == 0, failed


# ---------------------------------------------------------------------------
# Layer 1：静态清理（纯注释/空白块还原 + 块内 // 注释化删除行清理）
# ---------------------------------------------------------------------------


def _normalize_ws(line: str) -> str:
    """压缩连续空白并去除首尾空白。"""
    return re.sub(r"\s+", " ", line).strip()


def _strip_all_ws(line: str) -> str:
    """去除所有空白字符，用于兼容注释旧代码行时顺手增删空格的情形（如 result <= 0; 与 //result<=0;）。"""
    return re.sub(r"\s+", "", line)


def _is_commented_out_deleted_line(
    new_line: str,
    old_code_ws_norms: set[str],
    old_code_sem_norms: set[str],
    old_code_compact_norms: set[str],
    old_raw_ws_norms: set[str],
) -> bool:
    """判断 new_line 是否属于用 // 注释掉 old_block 有效代码行来代替删除的死代码行。"""
    stripped = new_line.lstrip()
    if not stripped.startswith("//"):
        return False

    # 如果旧块里原本就存在完全相同的这行注释，不误删
    if _normalize_ws(stripped) in old_raw_ws_norms:
        return False

    uncommented = _RE_LEADING_SLASHES.sub("", stripped).strip()
    if not uncommented:
        return False

    # 匹配条件 1：去掉 // 后的整行文本与旧块某有效代码行一致（忽略缩进与连续空白差异）
    if _normalize_ws(uncommented) in old_code_ws_norms:
        return True

    # 匹配条件 2：去掉 // 及可能的行尾注释后，与旧块某有效代码行的语义文本一致（含无空白紧凑比对）
    sem = normalize_semantic_lines(uncommented)
    if len(sem) == 1:
        if sem[0] in old_code_sem_norms:
            return True
        compact = _strip_all_ws(sem[0])
        if len(compact) >= 3 and compact in old_code_compact_norms:
            return True

    return False


def build_static_clean_candidates(
    fail_code: str,
    ac_code: str,
) -> dict[str, Any]:
    """构造第一层静态清理的两级候选代码（全量静态清理 vs 仅纯注释/空白清理）。

    返回字典包含：
      - full_clean_code: 同时清理纯噪声块与 // 注释化删除行后的代码
      - pure_only_code: 仅清理纯噪声块（保留 // 注释化删除行）的代码，供仿真失败时分级回退
      - pure_noise_hunks: 被还原的纯注释/空白/缩进改动块数
      - commented_out_lines: 被识别删除的 // 注释化删除行数
      - skipped_block_comment_hunks: 因跨块未闭合 /* */ 而保守跳过的块数
    """
    fail_lines, _ = split_code_lines(fail_code)
    ac_lines, ac_trailing_nl = split_code_lines(ac_code)
    orig_ac_sem = normalize_semantic_lines(ac_code)

    matcher = difflib.SequenceMatcher(None, fail_lines, ac_lines, autojunk=False)
    opcodes = matcher.get_opcodes()

    pure_only_out: list[str] = []
    full_clean_out: list[str] = []
    pure_noise_hunks = 0
    commented_out_lines = 0
    skipped_block_comment_hunks = 0

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            seg = ac_lines[j1:j2]
            pure_only_out.extend(seg)
            full_clean_out.extend(seg)
            continue

        old_block = fail_lines[i1:i2]
        new_block = ac_lines[j1:j2]

        # 安全保护：含跨块未闭合 /* 或悬空 */ 时跳过静态清理，防止破坏外部块注释边界
        if has_unbalanced_block_comment(old_block) or has_unbalanced_block_comment(new_block):
            skipped_block_comment_hunks += 1
            pure_only_out.extend(new_block)
            full_clean_out.extend(new_block)
            continue

        # 动作 1：判断是否为纯注释/空行/缩进改动块
        old_sem = normalize_semantic_lines("\n".join(old_block))
        new_sem = normalize_semantic_lines("\n".join(new_block))
        is_pure_noise = False
        if old_sem == new_sem:
            # 双重验证：把该单块还原后整份代码的语义行必须完全不变（免疫外层跨行块注释陷阱）
            reverted_full = join_code_lines(
                ac_lines[:j1] + old_block + ac_lines[j2:], ac_trailing_nl
            )
            if normalize_semantic_lines(reverted_full) == orig_ac_sem:
                is_pure_noise = True

        if is_pure_noise:
            pure_noise_hunks += 1
            pure_only_out.extend(old_block)
            full_clean_out.extend(old_block)
            continue

        # 非纯噪声块在 pure_only 版本中原样保留
        pure_only_out.extend(new_block)

        # 动作 2：在实质替换块中识别并删除用 // 注释旧代码行代替删除的死代码行
        if old_block and new_block:
            old_raw_ws_norms = {_normalize_ws(ln) for ln in old_block if ln.strip()}
            old_code_ws_norms: set[str] = set()
            old_code_sem_norms: set[str] = set()
            old_code_compact_norms: set[str] = set()
            for old_ln in old_block:
                sem_ln = normalize_semantic_lines(old_ln)
                if sem_ln:
                    old_code_ws_norms.add(_normalize_ws(old_ln))
                    old_code_sem_norms.update(sem_ln)
                    for s in sem_ln:
                        compact = _strip_all_ws(s)
                        if len(compact) >= 3:
                            old_code_compact_norms.add(compact)

            cleaned_new_block: list[str] = []
            removed_here = 0
            for new_ln in new_block:
                if _is_commented_out_deleted_line(
                    new_ln,
                    old_code_ws_norms,
                    old_code_sem_norms,
                    old_code_compact_norms,
                    old_raw_ws_norms,
                ):
                    removed_here += 1
                else:
                    cleaned_new_block.append(new_ln)
            commented_out_lines += removed_here
            full_clean_out.extend(cleaned_new_block)
        else:
            full_clean_out.extend(new_block)

    pure_only_code = (
        ac_code if pure_noise_hunks == 0 else join_code_lines(pure_only_out, ac_trailing_nl)
    )
    full_clean_code = (
        ac_code
        if (pure_noise_hunks == 0 and commented_out_lines == 0)
        else join_code_lines(full_clean_out, ac_trailing_nl)
    )

    return {
        "full_clean_code": full_clean_code,
        "pure_only_code": pure_only_code,
        "pure_noise_hunks": pure_noise_hunks,
        "commented_out_lines": commented_out_lines,
        "skipped_block_comment_hunks": skipped_block_comment_hunks,
    }


def run_static_clean(
    fail_code: str,
    ac_code: str,
    base_record: dict[str, Any],
    judge_fn: JudgeFn,
) -> dict[str, Any]:
    """执行第一层静态清理，并在发生改动时通过 iverilog 校验与分级回退。"""
    cand = build_static_clean_candidates(fail_code, ac_code)
    full_clean_code: str = cand["full_clean_code"]
    pure_only_code: str = cand["pure_only_code"]
    pure_noise_hunks: int = cand["pure_noise_hunks"]
    commented_out_lines: int = cand["commented_out_lines"]
    skipped_bc: int = cand["skipped_block_comment_hunks"]

    if full_clean_code == ac_code:
        return {
            "ac_clean": ac_code,
            "status": "unchanged",
            "pure_noise_hunks_reverted": 0,
            "commented_out_lines_removed": 0,
            "skipped_block_comment_hunks": skipped_bc,
            "sim_runs": 0,
        }

    sim_runs = 0
    # 1. 验证全量静态清理结果（同时做微秒级 E04–E09 护栏复查）
    guard_ok, _ = check_e04_to_e09_guard(fail_code, full_clean_code, base_record)
    full_pass = False
    if guard_ok:
        sim_runs += 1
        full_pass = judge_fn(full_clean_code).passed

    if full_pass:
        return {
            "ac_clean": full_clean_code,
            "status": "applied",
            "pure_noise_hunks_reverted": pure_noise_hunks,
            "commented_out_lines_removed": commented_out_lines,
            "skipped_block_comment_hunks": skipped_bc,
            "sim_runs": sim_runs,
        }

    # 2. 分级回退：若含注释化删除行清理，先回退它、仅保留纯注释/空白块清理再测一次
    if commented_out_lines > 0 and pure_only_code != ac_code and pure_only_code != full_clean_code:
        guard_ok_pure, _ = check_e04_to_e09_guard(fail_code, pure_only_code, base_record)
        pure_pass = False
        if guard_ok_pure:
            sim_runs += 1
            pure_pass = judge_fn(pure_only_code).passed
        if pure_pass:
            return {
                "ac_clean": pure_only_code,
                "status": "fallback_drop_comment_out",
                "pure_noise_hunks_reverted": pure_noise_hunks,
                "commented_out_lines_removed": 0,
                "skipped_block_comment_hunks": skipped_bc,
                "sim_runs": sim_runs,
            }

    # 3. 全部回退至原 ac_code，继续进入第二层 LOHO
    return {
        "ac_clean": ac_code,
        "status": "reverted_all",
        "pure_noise_hunks_reverted": 0,
        "commented_out_lines_removed": 0,
        "skipped_block_comment_hunks": skipped_bc,
        "sim_runs": sim_runs,
    }


# ---------------------------------------------------------------------------
# Layer 2：LOHO 逐块试删（多轮不动点收敛 + E04–E09 防还原护栏）
# ---------------------------------------------------------------------------


def run_loho_prune(
    fail_code: str,
    ac_clean: str,
    base_record: dict[str, Any],
    judge_fn: JudgeFn,
    *,
    merge_gap: int = 2,
    max_input_hunks: int = 6,
    max_rounds: int = 12,
) -> dict[str, Any]:
    """对静态清理后的补丁执行多轮 Leave-One-Hunk-Out 最小化裁剪。"""
    fail_lines, _ = split_code_lines(fail_code)
    cur_code = ac_clean
    cur_lines, ac_trailing_nl = split_code_lines(cur_code)

    raw_hunks = extract_raw_hunks(fail_lines, cur_lines)
    merged_hunks = merge_hunks(raw_hunks, max_gap=merge_gap)

    if len(raw_hunks) == 0:
        return {
            "status": "drop",
            "drop_reason": "zero_hunks_after_static_clean",
            "ac_pruned": cur_code,
            "loho_attempted": False,
            "loho_mode": "none",
            "loho_rounds": 0,
            "loho_removed_hunks": 0,
            "loho_guard_blocked": 0,
            "loho_guard_rules": [],
            "sim_runs": 0,
        }

    # 超过 6 块直接丢弃（按合并相邻 <=2 行口径判定，避免误杀隔 1-2 行的紧密改动）
    if len(merged_hunks) > max_input_hunks:
        return {
            "status": "drop",
            "drop_reason": "too_many_hunks_gt6",
            "ac_pruned": cur_code,
            "loho_attempted": False,
            "loho_mode": "none",
            "loho_rounds": 0,
            "loho_removed_hunks": 0,
            "loho_guard_blocked": 0,
            "loho_guard_rules": [],
            "sim_runs": 0,
        }

    # 仅 1 个原生改动块时无需裁剪
    if len(raw_hunks) == 1:
        return {
            "status": "ok",
            "drop_reason": None,
            "ac_pruned": cur_code,
            "loho_attempted": False,
            "loho_mode": "single_hunk_skip",
            "loho_rounds": 0,
            "loho_removed_hunks": 0,
            "loho_guard_blocked": 0,
            "loho_guard_rules": [],
            "sim_runs": 0,
        }

    # 默认按原生块（gap=0）逐块试删；若原生块 >6 但合并块 <=6，则按合并块试删以控算力上限
    loho_mode = "raw_gap0" if len(raw_hunks) <= max_input_hunks else "merged_gap2_fallback"
    rounds = 0
    removed_hunks = 0
    guard_blocked = 0
    guard_rules_hit: list[str] = []
    sim_runs = 0

    for _ in range(max_rounds):
        cur_raw = extract_raw_hunks(fail_lines, cur_lines)
        if len(cur_raw) <= 1:
            break

        if len(cur_raw) <= max_input_hunks:
            work_hunks = cur_raw
        else:
            work_hunks = merge_hunks(cur_raw, max_gap=merge_gap)
            if len(work_hunks) <= 1:
                break

        rounds += 1
        # 优先试删改动行数最大的块，行数相同时优先试删靠后的块（结果完全确定）
        ordered_hunks = sorted(
            work_hunks,
            key=lambda h: (max(h[2] - h[1], h[4] - h[3]), h[3]),
            reverse=True,
        )

        removed_in_round = False
        for h in ordered_hunks:
            cand_lines = apply_revert_hunk(fail_lines, cur_lines, h)
            cand_code = join_code_lines(cand_lines, ac_trailing_nl)
            if cand_code == fail_code:
                continue

            # 撤销后若语义改动归零，必然退化为 fail_code 等价版本，直接跳过省一次仿真
            cand_metrics = compute_semantic_diff_metrics(fail_code, cand_code)
            if cand_metrics["sem_changed"] == 0:
                continue

            # E04–E09 质量护栏：拦截会把 $display / 阻塞非阻塞混用等坏代码还原回 ac 的撤销
            guard_ok, failed_guard = check_e04_to_e09_guard(fail_code, cand_code, base_record)
            if not guard_ok:
                guard_blocked += 1
                guard_rules_hit.extend(failed_guard)
                continue

            sim_runs += 1
            res = judge_fn(cand_code)
            if res.passed:
                cur_lines = cand_lines
                cur_code = cand_code
                removed_hunks += 1
                removed_in_round = True
                # 接受一次裁剪后立即重新切分 diff，防止行号偏移并触发下一轮联动试删
                break

        if not removed_in_round:
            break

    return {
        "status": "ok",
        "drop_reason": None,
        "ac_pruned": cur_code,
        "loho_attempted": True,
        "loho_mode": loho_mode,
        "loho_rounds": rounds,
        "loho_removed_hunks": removed_hunks,
        "loho_guard_blocked": guard_blocked,
        "loho_guard_rules": sorted(set(guard_rules_hit)),
        "sim_runs": sim_runs,
    }


# ---------------------------------------------------------------------------
# 单条样本完整第二步流水线（纯函数 + 可注入判题器便于单元测试）
# ---------------------------------------------------------------------------


def process_one_record_core(
    rec: dict[str, Any],
    *,
    judge_all_fn: JudgeFn,
    judge_fail_tc_fn: JudgeFn | None = None,
    verify_all: bool = False,
    merge_gap: int = 2,
    max_input_hunks: int = 6,
    max_final_hunks: int = 3,
    max_final_sem_changed: int = 15,
) -> dict[str, Any]:
    """执行单条记录的两层补丁清理与三项最终核对。"""
    fail_code: str = rec["fail_code"]
    orig_ac_code: str = rec["ac_code"]
    fail_lines, _ = split_code_lines(fail_code)
    orig_ac_lines, _ = split_code_lines(orig_ac_code)

    orig_raw_hunks = extract_raw_hunks(fail_lines, orig_ac_lines)
    orig_merged_hunks = merge_hunks(orig_raw_hunks, max_gap=merge_gap)
    orig_metrics = compute_semantic_diff_metrics(fail_code, orig_ac_code)

    # Layer 1：静态清理
    s_res = run_static_clean(fail_code, orig_ac_code, rec, judge_all_fn)
    ac_clean: str = s_res["ac_clean"]
    total_sim_runs: int = s_res["sim_runs"]

    # Layer 2：LOHO 逐块试删
    l_res = run_loho_prune(
        fail_code,
        ac_clean,
        rec,
        judge_all_fn,
        merge_gap=merge_gap,
        max_input_hunks=max_input_hunks,
    )
    total_sim_runs += l_res["sim_runs"]

    ac_pruned: str = l_res["ac_pruned"]
    pruned_lines, _ = split_code_lines(ac_pruned)
    final_raw_hunks = extract_raw_hunks(fail_lines, pruned_lines)
    final_merged_hunks = merge_hunks(final_raw_hunks, max_gap=merge_gap)
    final_metrics = compute_semantic_diff_metrics(fail_code, ac_pruned)
    ac_modified = ac_pruned != orig_ac_code

    meta: dict[str, Any] = {
        "orig_raw_hunks": len(orig_raw_hunks),
        "orig_merged_hunks": len(orig_merged_hunks),
        "orig_sem_changed": orig_metrics["sem_changed"],
        "static_clean_status": s_res["status"],
        "pure_noise_hunks_reverted": s_res["pure_noise_hunks_reverted"],
        "commented_out_lines_removed": s_res["commented_out_lines_removed"],
        "skipped_block_comment_hunks": s_res["skipped_block_comment_hunks"],
        "loho_attempted": l_res["loho_attempted"],
        "loho_mode": l_res["loho_mode"],
        "loho_rounds": l_res["loho_rounds"],
        "loho_removed_hunks": l_res["loho_removed_hunks"],
        "loho_guard_blocked": l_res["loho_guard_blocked"],
        "loho_guard_rules": l_res["loho_guard_rules"],
        "final_raw_hunks": len(final_raw_hunks),
        "final_hunks": len(final_merged_hunks),
        "final_sem_changed": final_metrics["sem_changed"],
        "final_sem_edit_ratio": final_metrics["sem_edit_ratio"],
        "has_comment_diff": has_comment_diff(fail_code, ac_pruned),
        "ac_modified": ac_modified,
        "sim_runs": total_sim_runs,
        "verified_all_mode": verify_all,
    }

    # 若在 Layer 2 入口已被直接淘汰（如 >6 块）
    if l_res["status"] == "drop":
        return {
            "status": "drop",
            "drop_reason": l_res["drop_reason"],
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }

    # 最终核对 1：合并相邻 <=2 行后的改动块数满足 1 <= final_hunks <= 3
    if len(final_merged_hunks) == 0:
        return {
            "status": "drop",
            "drop_reason": "zero_hunks_final",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }
    if len(final_merged_hunks) > max_final_hunks:
        return {
            "status": "drop",
            "drop_reason": "final_hunks_gt3",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }

    # 最终核对 2：实质改动行数满足 1 <= final_sem_changed <= 15 且通过 E04–E09 兜底检查
    if final_metrics["sem_changed"] == 0:
        return {
            "status": "drop",
            "drop_reason": "zero_sem_diff_final",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }
    if final_metrics["sem_changed"] > max_final_sem_changed:
        return {
            "status": "drop",
            "drop_reason": "final_sem_changed_gt15",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }

    final_guard_ok, final_guard_failed = check_e04_to_e09_guard(fail_code, ac_pruned, rec)
    if not final_guard_ok:
        meta["final_guard_failed"] = final_guard_failed
        return {
            "status": "drop",
            "drop_reason": "failed_e04_e09_guard",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": rec.get("problem_id"),
            "error_type": rec.get("error_type"),
            "meta": meta,
        }

    # 最终核对 3（可选 --verify-all）：对未改动的 ac_pruned 与 fail_code 执行双端仿真复核
    if verify_all:
        if not ac_modified:
            meta["sim_runs"] += 1
            ac_check = judge_all_fn(ac_pruned)
            if not ac_check.passed:
                meta["ac_verify_error"] = ac_check.error_type
                return {
                    "status": "drop",
                    "drop_reason": "ac_verify_failed",
                    "pair_id": rec.get("pair_id", ""),
                    "problem_id": rec.get("problem_id"),
                    "error_type": rec.get("error_type"),
                    "meta": meta,
                }
        if judge_fail_tc_fn is not None:
            meta["sim_runs"] += 1
            fail_check = judge_fail_tc_fn(fail_code)
            expected_err = rec.get("error_type")
            if fail_check.passed or (expected_err and fail_check.error_type != expected_err):
                meta["fail_repro_actual"] = fail_check.error_type
                return {
                    "status": "drop",
                    "drop_reason": "fail_repro_mismatch",
                    "pair_id": rec.get("pair_id", ""),
                    "problem_id": rec.get("problem_id"),
                    "error_type": rec.get("error_type"),
                    "meta": meta,
                }

    out_rec = dict(rec)
    out_rec["ac_code"] = ac_pruned
    if ac_modified:
        out_rec["ac_code_orig"] = orig_ac_code
    out_rec["v2_s2_meta"] = meta

    return {
        "status": "keep",
        "drop_reason": None,
        "pair_id": rec.get("pair_id", ""),
        "problem_id": rec.get("problem_id"),
        "error_type": rec.get("error_type"),
        "meta": meta,
        "rec": out_rec,
    }


def _worker_process_record(rec: dict[str, Any]) -> dict[str, Any]:
    """多进程 worker 入口：绑定当前题目的官方测试点后执行第二步处理。"""
    pid = int(rec["problem_id"])
    tcs = _WORKER_SPECS.get(pid)
    if not tcs:
        return {
            "status": "drop",
            "drop_reason": "missing_problem_testcases",
            "pair_id": rec.get("pair_id", ""),
            "problem_id": pid,
            "error_type": rec.get("error_type"),
            "meta": {"sim_runs": 0},
        }

    cfg = _WORKER_CONFIG
    dialect: str = cfg["dialect"]
    compile_timeout: float = cfg["compile_timeout"]
    sim_timeout: float = cfg["sim_timeout"]
    fail_tc_id = rec.get("fail_testcase_id")
    priority_tc = int(fail_tc_id) if fail_tc_id is not None else None

    def _judge_all(code: str) -> JudgeResult:
        return judge_all_tcs(
            code,
            tcs,
            priority_tc_id=priority_tc,
            compile_timeout=compile_timeout,
            sim_timeout=sim_timeout,
            dialect_flag=dialect,
        )

    fail_tc_spec: TestcaseSpec | None = None
    if priority_tc is not None:
        for tc in tcs:
            if tc.tc_id == priority_tc:
                fail_tc_spec = tc
                break

    def _judge_fail_tc(code: str) -> JudgeResult:
        if fail_tc_spec is None:
            return _judge_all(code)
        return judge_single_tc(
            code,
            fail_tc_spec,
            compile_timeout=compile_timeout,
            sim_timeout=sim_timeout,
            dialect_flag=dialect,
        )

    return process_one_record_core(
        rec,
        judge_all_fn=_judge_all,
        judge_fail_tc_fn=_judge_fail_tc,
        verify_all=bool(cfg["verify_all"]),
        merge_gap=int(cfg["merge_gap"]),
        max_input_hunks=int(cfg["max_input_hunks"]),
        max_final_hunks=int(cfg["max_final_hunks"]),
        max_final_sem_changed=int(cfg["max_final_sem_changed"]),
    )


# ---------------------------------------------------------------------------
# 抽样与流水线主驱动
# ---------------------------------------------------------------------------


class _Reservoir:
    """固定容量蓄水池抽样器，用于在 JSON 统计中保留均匀抽样样例。"""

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


def stratified_sample(
    records: list[dict[str, Any]],
    sample_rate: float,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """按 problem_id 分层抽样（每题至少抽 1 条），用于全题库冒烟测试。"""
    if sample_rate >= 1.0:
        return records
    rng = random.Random(seed)
    by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_pid[int(r["problem_id"])].append(r)

    sampled: list[dict[str, Any]] = []
    for pid in sorted(by_pid):
        items = by_pid[pid]
        k = max(1, min(len(items), int(round(len(items) * sample_rate))))
        sampled.extend(rng.sample(items, k))
    return sampled


def _rel_path(path: Path) -> str:
    """将仓库内路径转为相对路径，便于写入结构化统计 JSON。"""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def run_step2_loho(
    *,
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_json_path: Path = DEFAULT_AUDIT_JSON,
    ckpt_path: Path | None = DEFAULT_CKPT,
    problems_json: Path = DATA_DIR / "verilog" / "problems.json",
    testcases_dir: Path = DATA_DIR / "verilog" / "testcases",
    workers: int = min(12, os.cpu_count() or 4),
    dialect: str = "-g2005",
    compile_timeout: float = 10.0,
    sim_timeout: float = 5.0,
    verify_all: bool = False,
    resume: bool = False,
    sample_rate: float = 1.0,
    limit: int | None = None,
    seed: int = 42,
    sample_size: int = 10,
    write_output_jsonl: bool = True,
) -> dict[str, Any]:
    """执行 V2 第二步两层补丁清理主流程，输出 JSONL 与 JSON 统计摘要。"""
    t0 = time.perf_counter()

    # 1. 加载输入样本
    all_records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            all_records.append(json.loads(line))

    records = all_records
    if sample_rate < 1.0:
        records = stratified_sample(records, sample_rate=sample_rate, seed=seed)
    if limit is not None and limit > 0:
        records = records[:limit]

    # 2. 断点续跑恢复（按 pair_id 跳过已完成记录）
    cached_results: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None:
        if resume and ckpt_path.exists():
            with ckpt_path.open("r", encoding="utf-8") as cf:
                for line in cf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    pid_key = item.get("pair_id")
                    if pid_key:
                        cached_results[pid_key] = item
            if cached_results:
                print(
                    f"[V2 Step 2] 从断点恢复 {len(cached_results):,}/{len(records):,} 条已完成记录",
                    flush=True,
                )
        elif not resume and ckpt_path.exists():
            ckpt_path.unlink()

    pending_records = [r for r in records if r["pair_id"] not in cached_results]
    target_pids = {int(r["problem_id"]) for r in pending_records}

    # 3. 统计累加器
    rng = random.Random(seed)
    entered = 0
    kept = 0
    dropped = 0
    drop_reasons: Counter[str] = Counter()
    static_statuses: Counter[str] = Counter()
    loho_modes: Counter[str] = Counter()
    guard_rule_hits: Counter[str] = Counter()
    err_before: Counter[str] = Counter()
    err_after: Counter[str] = Counter()
    orig_merged_hunk_dist: Counter[int] = Counter()
    final_hunk_dist: Counter[int] = Counter()
    problems_before: set[int] = set()
    problems_after: set[int] = set()
    users_before: set[str] = set()
    users_after: set[str] = set()

    total_pure_noise_hunks = 0
    total_commented_out_lines = 0
    total_skipped_bc_hunks = 0
    total_loho_attempted = 0
    total_loho_trimmed_samples = 0
    total_loho_removed_hunks = 0
    total_loho_guard_blocked = 0
    total_ac_modified = 0
    total_sim_runs = 0
    sem_changed_before_sum = 0
    sem_changed_after_sum = 0

    samples_static_cleaned = _Reservoir(sample_size, rng)
    samples_loho_trimmed = _Reservoir(sample_size, rng)
    samples_guard_blocked = _Reservoir(sample_size, rng)
    samples_dropped = _Reservoir(sample_size, rng)

    kept_by_pair_id: dict[str, dict[str, Any]] = {}

    def _consume(res: dict[str, Any], orig_rec: dict[str, Any]) -> None:
        nonlocal entered, kept, dropped
        nonlocal total_pure_noise_hunks, total_commented_out_lines, total_skipped_bc_hunks
        nonlocal total_loho_attempted, total_loho_trimmed_samples, total_loho_removed_hunks
        nonlocal total_loho_guard_blocked, total_ac_modified, total_sim_runs
        nonlocal sem_changed_before_sum, sem_changed_after_sum

        entered += 1
        err_t = str(orig_rec.get("error_type") or "UNKNOWN")
        err_before[err_t] += 1
        if orig_rec.get("problem_id") is not None:
            problems_before.add(int(orig_rec["problem_id"]))
        if orig_rec.get("user_hash"):
            users_before.add(str(orig_rec["user_hash"]))

        meta = res.get("meta") or {}
        total_sim_runs += int(meta.get("sim_runs", 0))
        if "static_clean_status" in meta:
            static_statuses[str(meta["static_clean_status"])] += 1
        if "loho_mode" in meta:
            loho_modes[str(meta["loho_mode"])] += 1
        if "orig_merged_hunks" in meta:
            orig_merged_hunk_dist[int(meta["orig_merged_hunks"])] += 1

        total_pure_noise_hunks += int(meta.get("pure_noise_hunks_reverted", 0))
        total_commented_out_lines += int(meta.get("commented_out_lines_removed", 0))
        total_skipped_bc_hunks += int(meta.get("skipped_block_comment_hunks", 0))

        if meta.get("loho_attempted"):
            total_loho_attempted += 1
        loho_rm = int(meta.get("loho_removed_hunks", 0))
        if loho_rm > 0:
            total_loho_trimmed_samples += 1
            total_loho_removed_hunks += loho_rm
        gb = int(meta.get("loho_guard_blocked", 0))
        if gb > 0:
            total_loho_guard_blocked += gb
            for rid in meta.get("loho_guard_rules") or []:
                guard_rule_hits[rid] += 1
            samples_guard_blocked.add(
                {
                    "pair_id": res.get("pair_id"),
                    "problem_id": res.get("problem_id"),
                    "guard_blocked": gb,
                    "guard_rules": meta.get("loho_guard_rules", []),
                    "status": res["status"],
                }
            )

        if res["status"] == "drop":
            dropped += 1
            reason = str(res.get("drop_reason") or "unknown")
            drop_reasons[reason] += 1
            samples_dropped.add(
                {
                    "pair_id": res.get("pair_id"),
                    "problem_id": res.get("problem_id"),
                    "drop_reason": reason,
                    "orig_raw_hunks": meta.get("orig_raw_hunks"),
                    "orig_merged_hunks": meta.get("orig_merged_hunks"),
                    "final_hunks": meta.get("final_hunks"),
                    "final_sem_changed": meta.get("final_sem_changed"),
                }
            )
            return

        kept += 1
        err_after[err_t] += 1
        if orig_rec.get("problem_id") is not None:
            problems_after.add(int(orig_rec["problem_id"]))
        if orig_rec.get("user_hash"):
            users_after.add(str(orig_rec["user_hash"]))

        final_hunk_dist[int(meta["final_hunks"])] += 1
        sem_changed_before_sum += int(meta.get("orig_sem_changed", 0))
        sem_changed_after_sum += int(meta.get("final_sem_changed", 0))

        if meta.get("ac_modified"):
            total_ac_modified += 1
        if meta.get("static_clean_status") in ("applied", "fallback_drop_comment_out"):
            samples_static_cleaned.add(
                {
                    "pair_id": res.get("pair_id"),
                    "problem_id": res.get("problem_id"),
                    "static_clean_status": meta.get("static_clean_status"),
                    "pure_noise_hunks_reverted": meta.get("pure_noise_hunks_reverted"),
                    "commented_out_lines_removed": meta.get("commented_out_lines_removed"),
                    "orig_raw_hunks": meta.get("orig_raw_hunks"),
                    "final_hunks": meta.get("final_hunks"),
                }
            )
        if loho_rm > 0:
            samples_loho_trimmed.add(
                {
                    "pair_id": res.get("pair_id"),
                    "problem_id": res.get("problem_id"),
                    "orig_raw_hunks": meta.get("orig_raw_hunks"),
                    "loho_removed_hunks": loho_rm,
                    "loho_rounds": meta.get("loho_rounds"),
                    "final_raw_hunks": meta.get("final_raw_hunks"),
                    "final_hunks": meta.get("final_hunks"),
                    "orig_sem_changed": meta.get("orig_sem_changed"),
                    "final_sem_changed": meta.get("final_sem_changed"),
                }
            )

        kept_by_pair_id[str(res["pair_id"])] = res["rec"]

    # 先消费断点中已有记录
    rec_by_id = {str(r["pair_id"]): r for r in records}
    done = 0
    for r in records:
        pid_key = str(r["pair_id"])
        cached = cached_results.get(pid_key)
        if cached is not None:
            _consume(cached, r)
            done += 1

    # 4. 并行执行未完成的样本
    worker_config = {
        "dialect": dialect,
        "compile_timeout": compile_timeout,
        "sim_timeout": sim_timeout,
        "verify_all": verify_all,
        "merge_gap": 2,
        "max_input_hunks": 6,
        "max_final_hunks": 3,
        "max_final_sem_changed": 15,
    }

    ckpt_file = None
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_path.open("a", encoding="utf-8")

    try:
        if pending_records:
            t_load = time.perf_counter()
            store = VerilogTestcaseStore(
                problems_json=problems_json,
                testcases_dir=testcases_dir,
                problem_ids=target_pids,
            )
            with store as specs_by_pid:
                total_tcs = sum(len(v) for v in specs_by_pid.values())
                print(
                    f"[V2 Step 2] 测试点加载完成：{len(specs_by_pid)} 题 / {total_tcs} 测试点 "
                    f"({time.perf_counter() - t_load:.1f}s)，待处理 {len(pending_records):,}/{len(records):,} 条 "
                    f"(workers={workers}, verify_all={verify_all})...",
                    flush=True,
                )
                t_exec = time.perf_counter()
                new_done = 0
                if workers <= 1:
                    _init_worker(specs_by_pid, worker_config)
                    result_iter = (_worker_process_record(r) for r in pending_records)
                    for res in result_iter:
                        done += 1
                        new_done += 1
                        if ckpt_file is not None:
                            ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                            if new_done % 50 == 0:
                                ckpt_file.flush()
                        _consume(res, rec_by_id[str(res["pair_id"])])
                        if done % 250 == 0 or done == len(records):
                            elapsed_exec = time.perf_counter() - t_exec
                            rate = new_done / max(elapsed_exec, 1e-6)
                            print(
                                f"  [V2 Step 2] 进度 {done:,}/{len(records):,} ({done/len(records):.1%}) | "
                                f"kept={kept:,} dropped={dropped:,} trimmed={total_loho_trimmed_samples:,} | "
                                f"sims={total_sim_runs:,} | {rate:.1f} pairs/s | elapsed={elapsed_exec:.1f}s",
                                flush=True,
                            )
                else:
                    with ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=_init_worker,
                        initargs=(specs_by_pid, worker_config),
                    ) as ex:
                        for res in ex.map(_worker_process_record, pending_records, chunksize=8):
                            done += 1
                            new_done += 1
                            if ckpt_file is not None:
                                ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                                if new_done % 50 == 0:
                                    ckpt_file.flush()
                            _consume(res, rec_by_id[str(res["pair_id"])])
                            if done % 250 == 0 or done == len(records):
                                elapsed_exec = time.perf_counter() - t_exec
                                rate = new_done / max(elapsed_exec, 1e-6)
                                print(
                                    f"  [V2 Step 2] 进度 {done:,}/{len(records):,} ({done/len(records):.1%}) | "
                                    f"kept={kept:,} dropped={dropped:,} trimmed={total_loho_trimmed_samples:,} | "
                                    f"sims={total_sim_runs:,} | {rate:.1f} pairs/s | elapsed={elapsed_exec:.1f}s",
                                    flush=True,
                                )
    finally:
        if ckpt_file is not None:
            ckpt_file.flush()
            ckpt_file.close()

    if entered != kept + dropped:
        raise RuntimeError(f"计数不一致：entered={entered} != kept({kept}) + dropped({dropped})")

    # 5. 按输入顺序写出留存 JSONL（确定性输出）
    if write_output_jsonl:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fout:
            for r in records:
                pid_key = str(r["pair_id"])
                out_rec = kept_by_pair_id.get(pid_key)
                if out_rec is not None:
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    elapsed = round(time.perf_counter() - t0, 2)
    avg_sem_before = round(sem_changed_before_sum / kept, 3) if kept else 0.0
    avg_sem_after = round(sem_changed_after_sum / kept, 3) if kept else 0.0

    # 6. 写出结构化统计 JSON（遵守规范：不生成 Markdown 报告）
    report: dict[str, Any] = {
        "step": "v2_step2_loho",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_path": _rel_path(input_path),
        "output_path": _rel_path(output_path) if write_output_jsonl else None,
        "config": {
            "workers": workers,
            "dialect": dialect,
            "verify_all": verify_all,
            "sample_rate": sample_rate,
            "limit": limit,
            "merge_gap": 2,
            "max_input_hunks": 6,
            "max_final_hunks": 3,
            "max_final_sem_changed": 15,
        },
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
            "ac_modified_kept": total_ac_modified,
            "ac_modified_rate": round(total_ac_modified / kept, 4) if kept else 0.0,
            "avg_sem_changed_before_kept": avg_sem_before,
            "avg_sem_changed_after_kept": avg_sem_after,
            "total_sim_runs": total_sim_runs,
            "elapsed_sec": elapsed,
        },
        "static_clean_stats": {
            "status_counts": dict(static_statuses.most_common()),
            "pure_noise_hunks_reverted": total_pure_noise_hunks,
            "commented_out_lines_removed": total_commented_out_lines,
            "skipped_block_comment_hunks": total_skipped_bc_hunks,
        },
        "loho_stats": {
            "mode_counts": dict(loho_modes.most_common()),
            "loho_attempted": total_loho_attempted,
            "loho_trimmed_samples": total_loho_trimmed_samples,
            "loho_removed_hunks_total": total_loho_removed_hunks,
            "loho_guard_blocked_total": total_loho_guard_blocked,
            "loho_guard_rule_hits": dict(guard_rule_hits.most_common()),
        },
        "drop_reasons": dict(drop_reasons.most_common()),
        "error_type_before": dict(err_before.most_common()),
        "error_type_after": dict(err_after.most_common()),
        "orig_merged_hunk_dist": {str(k): v for k, v in sorted(orig_merged_hunk_dist.items())},
        "final_hunk_dist": {str(k): v for k, v in sorted(final_hunk_dist.items())},
        "samples": {
            "static_cleaned": samples_static_cleaned.items,
            "loho_trimmed": samples_loho_trimmed.items,
            "guard_blocked": samples_guard_blocked.items,
            "dropped": samples_dropped.items,
        },
    }

    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    audit_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        **report["summary"],
        "static_clean_stats": report["static_clean_stats"],
        "loho_stats": report["loho_stats"],
        "drop_reasons": report["drop_reasons"],
        "final_hunk_dist": report["final_hunk_dist"],
        "audit_json": str(audit_json_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V2 第二步：两层补丁清理（静态清理纯注释/空白及注释化删除行 + 本地 iverilog LOHO 逐块试删）"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="输入 JSONL 路径（默认 data/cleaned/cache/v2_s1_code_eval.jsonl）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出 JSONL 路径（全量模式默认 v2_s2_loho_pruned.jsonl；冒烟模式默认不写正式输出）",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="结构化统计 JSON 输出路径（全量默认 step2_loho.json，冒烟默认 step2_loho_smoke.json）",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="断点续跑缓存 JSONL 路径（全量默认 v2_s2_loho.ckpt.jsonl；冒烟模式默认关闭）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 4),
        help="并行工作进程数（默认 min(12, CPU 核数)）",
    )
    parser.add_argument(
        "--dialect",
        type=str,
        default="-g2005",
        help="iverilog 方言参数（默认 -g2005）",
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="对全部样本额外执行未改动 ac_code 及 fail_code 原测试点复核（默认仅验证改动与 LOHO 候选）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从断点缓存继续执行，跳过已完成样本",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="按题分层抽样比例（<1.0 进入冒烟模式，不覆盖正式输出）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多处理前 N 条样本（用于快速调试与冒烟验证，不覆盖正式输出）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机抽样种子（默认 42）",
    )
    args = parser.parse_args()

    is_smoke = (args.sample_rate < 1.0) or (args.limit is not None)
    output_path = args.output if args.output is not None else DEFAULT_OUTPUT
    write_output_jsonl = (not is_smoke) or (args.output is not None)
    audit_json_path = (
        args.audit_json
        if args.audit_json is not None
        else (DEFAULT_SMOKE_AUDIT_JSON if is_smoke else DEFAULT_AUDIT_JSON)
    )
    ckpt_path = (
        args.ckpt
        if args.ckpt is not None
        else (None if is_smoke else DEFAULT_CKPT)
    )

    result = run_step2_loho(
        input_path=args.input,
        output_path=output_path,
        audit_json_path=audit_json_path,
        ckpt_path=ckpt_path,
        workers=args.workers,
        dialect=args.dialect,
        verify_all=args.verify_all,
        resume=args.resume,
        sample_rate=args.sample_rate,
        limit=args.limit,
        seed=args.seed,
        write_output_jsonl=write_output_jsonl,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
