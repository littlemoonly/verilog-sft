#!/usr/bin/env python3
"""Search/Replace 补丁生成、应用与最小编辑度指标工具模块。

供 Clean V1 数据打包（scripts/v2_step5_pack_v1.py）与后续基线评测脚本共同复用，
确保训练目标格式与推理还原逻辑完全一致。
"""

from __future__ import annotations

import difflib
import re
from typing import Any

# 统一的纯 Verilog 最小修复系统提示词
SYSTEM_PROMPT = (
    "你是 Verilog 代码最小修复专家。根据题目描述、学生错误代码与评测反馈，"
    "仅输出修复所需的最小 Search/Replace 补丁块，严禁重写无关代码，不要输出多余解释。"
)

_RE_BLOCK = re.compile(
    r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.DOTALL,
)
# 处理空 REPLACE 块（例如纯删行且没有保留行，理论上带上下文不会出现，仅作兜底）
_RE_BLOCK_FLEX = re.compile(
    r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n?(.*?)\r?\n?>>>>>>> REPLACE",
    re.DOTALL,
)
_RE_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\n|\n```$", re.MULTILINE)
_RE_VERILOG_TOK = re.compile(
    r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[bBoOdDhH][0-9a-fA-FxXzZ_]+|\d+|<=|>=|==|!=|&&|\|\||<<|>>|<<<|>>>|\S"
)


def build_user_prompt(
    canonical_desc: str, error_type: str, fail_comment: str, fail_code: str
) -> str:
    """构造标准用户输入文本（题面 + 报错反馈 + 错误代码）。"""
    desc = canonical_desc.strip()
    fb = (fail_comment or "").strip()
    code = fail_code.replace("\r\n", "\n").rstrip("\n")
    return (
        f"## 题目描述\n{desc}\n\n"
        f"## 评测反馈\n{error_type}: {fb}\n\n"
        f"## 学生代码\n```verilog\n{code}\n```"
    )


def _find_line_subseq_matches(haystack: list[str], needle: list[str]) -> list[int]:
    """在行列表中查找所有与 needle 完全相等的起始行索引。"""
    n = len(needle)
    if n == 0 or n > len(haystack):
        return []
    first = needle[0]
    matches: list[int] = []
    limit = len(haystack) - n + 1
    for i in range(limit):
        if haystack[i] == first and haystack[i : i + n] == needle:
            matches.append(i)
    return matches


def _extract_merged_hunks(
    fail_lines: list[str], ac_lines: list[str], max_gap: int = 2
) -> list[tuple[int, int, int, int]]:
    """提取 (i1, i2, j1, j2) 改动块并合并间距 <= max_gap 行的相邻块。"""
    sm = difflib.SequenceMatcher(None, fail_lines, ac_lines, autojunk=False)
    raw = [
        (i1, i2, j1, j2)
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    ]
    if not raw:
        return []
    merged: list[tuple[int, int, int, int]] = [raw[0]]
    for i1, i2, j1, j2 in raw[1:]:
        pi1, pi2, pj1, pj2 = merged[-1]
        if i1 - pi2 <= max_gap and j1 - pj2 <= max_gap:
            merged[-1] = (pi1, i2, pj1, j2)
        else:
            merged.append((i1, i2, j1, j2))
    return merged


def _merge_overlapping_spans(
    spans: list[list[int]],
) -> list[list[int]]:
    """合并在原代码上重叠或紧邻的扩展后补丁区间 [fi1, fi2, aj1, aj2]。"""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: (x[0], x[1]))
    out = [ordered[0][:]]
    for s in ordered[1:]:
        prev = out[-1]
        if s[0] <= prev[1]:
            prev[1] = max(prev[1], s[1])
            prev[3] = max(prev[3], s[3])
        else:
            out.append(s[:])
    return out


def generate_search_replace_patch(
    fail_code: str,
    ac_code: str,
    ctx_levels: tuple[int, ...] = (2, 4, 6, 8, 12, 20),
    max_gap: int = 2,
) -> tuple[str | None, dict[str, Any]]:
    """为 (fail_code, ac_code) 生成可在 fail_code 中唯一匹配的 Search/Replace 补丁文本。

    策略：
      1. 合并相邻 <= max_gap 行的改动块；
      2. 对每个块从默认上下文 2 行起逐级扩展至 4 -> 6 -> 8 -> 12 -> 20 行，
         直到其 SEARCH 片段在 fail_code 中行级精确唯一匹配；
      3. 若相邻块扩展后发生区间重叠，自动合并为一个连续块并复核唯一性；
      4. 用严格模式 apply_search_replace_patch 反向校验必须 100% 精确还原为 ac_code。
    """
    fail_norm = fail_code.replace("\r\n", "\n")
    ac_norm = ac_code.replace("\r\n", "\n")
    fail_lines = fail_norm.split("\n")
    ac_lines = ac_norm.split("\n")

    # 统一剥离末尾单独的空行元素（由尾部 \n 引起），保持行级 diff 干净
    fail_trailing_nl = fail_norm.endswith("\n")
    ac_trailing_nl = ac_norm.endswith("\n")
    if fail_trailing_nl:
        fail_lines = fail_lines[:-1]
    if ac_trailing_nl:
        ac_lines = ac_lines[:-1]

    hunks = _extract_merged_hunks(fail_lines, ac_lines, max_gap=max_gap)
    if not hunks:
        return None, {"status": "no_diff"}

    # 为每个块寻找最小唯一上下文宽度
    n_fail = len(fail_lines)
    n_ac = len(ac_lines)
    spans: list[list[int]] = []
    max_ctx_used = 0
    for i1, i2, j1, j2 in hunks:
        found_span: list[int] | None = None
        for ctx in ctx_levels:
            pre = min(ctx, i1, j1)
            post = min(ctx, n_fail - i2, n_ac - j2)
            fi1, fi2 = i1 - pre, i2 + post
            aj1, aj2 = j1 - pre, j2 + post
            search_lines = fail_lines[fi1:fi2]
            if not search_lines:
                continue
            matches = _find_line_subseq_matches(fail_lines, search_lines)
            if len(matches) == 1 and matches[0] == fi1:
                found_span = [fi1, fi2, aj1, aj2]
                max_ctx_used = max(max_ctx_used, ctx)
                break
        if found_span is None:
            return None, {"status": "non_unique_hunk"}
        spans.append(found_span)

    # 若扩展后出现区间重叠，合并区间并复核唯一性
    spans = _merge_overlapping_spans(spans)
    for idx, (fi1, fi2, aj1, aj2) in enumerate(spans):
        search_lines = fail_lines[fi1:fi2]
        if len(_find_line_subseq_matches(fail_lines, search_lines)) != 1:
            return None, {"status": "non_unique_after_merge"}

    blocks: list[str] = []
    for fi1, fi2, aj1, aj2 in spans:
        search_txt = "\n".join(fail_lines[fi1:fi2])
        replace_txt = "\n".join(ac_lines[aj1:aj2])
        blocks.append(
            f"<<<<<<< SEARCH\n{search_txt}\n=======\n{replace_txt}\n>>>>>>> REPLACE"
        )
    patch_text = "\n\n".join(blocks)

    # 严格反向还原校验（对比去尾部换行后的正文，避免无意义的尾换行差异误拒）
    repaired, err = apply_search_replace_patch(fail_code, patch_text, strict=True)
    if repaired is None:
        return None, {"status": f"apply_failed:{err}"}
    if repaired.rstrip("\n") != ac_norm.rstrip("\n"):
        return None, {"status": "roundtrip_mismatch"}

    return patch_text, {
        "status": "ok",
        "num_blocks": len(blocks),
        "max_ctx_used": max_ctx_used,
    }


def apply_search_replace_patch(
    fail_code: str, patch_text: str, strict: bool = False
) -> tuple[str | None, str]:
    """将 Search/Replace 补丁应用到 fail_code，返回 (repaired_code, reason)。

    strict=True 用于数据打包校验（要求纯补丁块、零多余围栏）；
    strict=False 用于模型推理评测（允许模型外层包裹 ``` 代码块围栏）。
    """
    if not patch_text or not patch_text.strip():
        return None, "empty_patch"

    text = patch_text.replace("\r\n", "\n").strip()
    if not strict:
        # 兼容模型在补丁外层加 ```diff / ```verilog 围栏的情况
        text = _RE_FENCE.sub("", text).strip()

    blocks = _RE_BLOCK.findall(text)
    if not blocks and not strict:
        blocks = _RE_BLOCK_FLEX.findall(text)
    if not blocks:
        return None, "no_valid_block"

    fail_norm = fail_code.replace("\r\n", "\n")
    trailing_nl = fail_norm.endswith("\n")
    cur_lines = fail_norm.split("\n")
    if trailing_nl:
        cur_lines = cur_lines[:-1]

    for b_idx, (search_txt, replace_txt) in enumerate(blocks):
        search_lines = search_txt.split("\n")
        replace_lines = [] if replace_txt == "" else replace_txt.split("\n")
        matches = _find_line_subseq_matches(cur_lines, search_lines)
        if len(matches) == 0:
            # 推理宽松模式下，回退尝试忽略行尾空格匹配
            if not strict:
                cur_r = [l.rstrip() for l in cur_lines]
                s_r = [l.rstrip() for l in search_lines]
                matches = _find_line_subseq_matches(cur_r, s_r)
            if len(matches) == 0:
                return None, f"block_{b_idx}_not_found"
        if len(matches) > 1:
            return None, f"block_{b_idx}_ambiguous"

        pos = matches[0]
        cur_lines = cur_lines[:pos] + replace_lines + cur_lines[pos + len(search_lines) :]

    out = "\n".join(cur_lines)
    if trailing_nl:
        out += "\n"
    return out, "ok"


def compute_edit_metrics(fail_code: str, repaired_code: str) -> dict[str, Any]:
    """计算修复前后的行数改动与词法级相对编辑距离（REdit）。"""
    f_lines = fail_code.replace("\r\n", "\n").splitlines()
    r_lines = repaired_code.replace("\r\n", "\n").splitlines()
    sm_l = difflib.SequenceMatcher(None, f_lines, r_lines, autojunk=False)
    added = 0
    deleted = 0
    for tag, i1, i2, j1, j2 in sm_l.get_opcodes():
        if tag == "replace":
            deleted += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            deleted += i2 - i1
        elif tag == "insert":
            added += j2 - j1

    f_toks = _RE_VERILOG_TOK.findall(fail_code)
    r_toks = _RE_VERILOG_TOK.findall(repaired_code)
    sm_t = difflib.SequenceMatcher(None, f_toks, r_toks, autojunk=False)
    # 词法级相对改动率：1 - 相似度（与编辑比近似一致且大文件计算极快）
    tok_edit_ratio = round(1.0 - sm_t.ratio(), 4) if f_toks else 0.0

    return {
        "lines_added": added,
        "lines_deleted": deleted,
        "lines_changed": added + deleted,
        "tok_edit_ratio": tok_edit_ratio,
    }
