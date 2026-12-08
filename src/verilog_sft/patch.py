"""Search/Replace 补丁生成、分级容错应用与最小编辑度指标工具模块。

供 Clean V1 数据打包与评测模块共同复用，
确保训练目标格式、代码空白规范化与推理还原逻辑完全一致。
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from verilog_sft.prompt import (
    DEFAULT_PROMPT_FILE,
    load_prompt_template,
    render_user_prompt,
)

# 严格模式补丁块正则（用于数据打包校验，要求零多余空格与围栏）
_RE_BLOCK = re.compile(
    r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.DOTALL,
)
# 推理宽松模式补丁块正则（允许标记行尾多余空白及空 REPLACE 块）
_RE_BLOCK_FLEX = re.compile(
    r"<<<<<<< SEARCH[ \t]*\r?\n(.*?)\r?\n=======[ \t]*\r?\n?(.*?)\r?\n?>>>>>>> REPLACE[ \t]*",
    re.DOTALL,
)
_RE_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*[ \t]*\n|\n```[ \t]*$", re.MULTILINE)
_RE_LEADING_WS = re.compile(r"^[ \t]+")
_RE_VERILOG_TOK = re.compile(
    r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[bBoOdDhH][0-9a-fA-FxXzZ_]+|\d+|<=|>=|==|!=|&&|\|\||<<|>>|<<<|>>>|\S"
)

# 匹配级别严格度排序：多块补丁以最宽松的一级作为整份补丁的 match_level
_MATCH_LEVEL_RANK = {
    "exact": 0,
    "rstrip": 1,
    "indent_insensitive": 2,
}


def normalize_verilog_whitespace(code: str, tab_width: int = 4) -> str:
    """对 Verilog 代码执行无损空白规范化（不依赖语法解析，兼容编译错误代码）。

    规则：
      1. 统一换行符为 LF (`\\n`)；
      2. 仅将每行行首缩进区中的 Tab 展开为固定空格数（绝不改动行内字符串常量如 `"\\t"`）；
      3. 清除每行行尾多余的空格与 Tab；
      4. 保留原文本是否带尾部换行符的习惯（若有则归一为单个 `\\n`）。
    """
    norm = code.replace("\r\n", "\n").replace("\r", "\n")
    has_trailing_nl = norm.endswith("\n")
    raw_lines = norm.split("\n")
    if has_trailing_nl:
        raw_lines = raw_lines[:-1]

    spaces = " " * tab_width
    cleaned: list[str] = []
    for line in raw_lines:
        m = _RE_LEADING_WS.match(line)
        if m:
            lead = m.group(0).replace("\t", spaces)
            body = line[m.end() :]
            line = lead + body
        cleaned.append(line.rstrip(" \t"))

    out = "\n".join(cleaned)
    if has_trailing_nl:
        out += "\n"
    return out


def build_user_prompt(
    canonical_desc: str, error_type: str, fail_comment: str, fail_code: str
) -> str:
    """兼容旧调用：使用默认提示词配置文件渲染标准用户输入文本。"""
    tpl = load_prompt_template(DEFAULT_PROMPT_FILE)
    return render_user_prompt(
        tpl,
        canonical_desc=canonical_desc,
        error_type=error_type,
        fail_comment=fail_comment,
        fail_code=fail_code,
    )


def _leading_ws(line: str) -> str:
    """提取单行行首连续空白前缀。"""
    m = _RE_LEADING_WS.match(line)
    return m.group(0) if m else ""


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


def _reindent_replace_lines(
    orig_block: list[str],
    search_lines: list[str],
    replace_lines: list[str],
    tab_width: int = 4,
) -> list[str]:
    """在忽略行首缩进命中时，将替换块按原代码块的缩进基线还原，避免缩进抖动。"""
    if not replace_lines:
        return []

    orig_non_empty = [l for l in orig_block if l.strip()]
    search_non_empty = [l for l in search_lines if l.strip()]
    if not orig_non_empty or not search_non_empty:
        return list(replace_lines)

    orig_base_w = min(len(_leading_ws(l).expandtabs(tab_width)) for l in orig_non_empty)
    search_base_w = min(
        len(_leading_ws(l).expandtabs(tab_width)) for l in search_non_empty
    )
    delta = orig_base_w - search_base_w

    # 识别首尾与原块正文完全一致的上下文锚点行，直接沿用原行缩进以保证最小编辑距离精确
    prefix_keep = 0
    while (
        prefix_keep < len(orig_block)
        and prefix_keep < len(replace_lines)
        and orig_block[prefix_keep].strip() == replace_lines[prefix_keep].strip()
    ):
        prefix_keep += 1

    suffix_keep = 0
    max_suffix = min(len(orig_block) - prefix_keep, len(replace_lines) - prefix_keep)
    while (
        suffix_keep < max_suffix
        and orig_block[len(orig_block) - 1 - suffix_keep].strip()
        == replace_lines[len(replace_lines) - 1 - suffix_keep].strip()
    ):
        suffix_keep += 1

    out: list[str] = []
    n_rep = len(replace_lines)
    for idx, line in enumerate(replace_lines):
        if idx < prefix_keep:
            out.append(orig_block[idx])
        elif suffix_keep > 0 and idx >= n_rep - suffix_keep:
            orig_idx = len(orig_block) - (n_rep - idx)
            out.append(orig_block[orig_idx])
        elif not line.strip():
            out.append("")
        else:
            cur_w = len(_leading_ws(line).expandtabs(tab_width))
            target_w = max(0, cur_w + delta)
            out.append((" " * target_w) + line.lstrip(" \t"))
    return out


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
    """为 (fail_code, ac_code) 生成可在 fail_code 中唯一匹配的 Search/Replace 补丁文本。"""
    fail_norm = fail_code.replace("\r\n", "\n")
    ac_norm = ac_code.replace("\r\n", "\n")
    fail_lines = fail_norm.split("\n")
    ac_lines = ac_norm.split("\n")

    fail_trailing_nl = fail_norm.endswith("\n")
    ac_trailing_nl = ac_norm.endswith("\n")
    if fail_trailing_nl:
        fail_lines = fail_lines[:-1]
    if ac_trailing_nl:
        ac_lines = ac_lines[:-1]

    hunks = _extract_merged_hunks(fail_lines, ac_lines, max_gap=max_gap)
    if not hunks:
        return None, {"status": "no_diff"}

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

    spans = _merge_overlapping_spans(spans)
    for fi1, fi2, aj1, aj2 in spans:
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


def apply_search_replace_patch_detailed(
    fail_code: str, patch_text: str, strict: bool = False
) -> tuple[str | None, str, str | None]:
    """将 Search/Replace 补丁应用到 fail_code，返回 (repaired_code, reason, match_level)。

    匹配分级策略：
      - strict=True（数据打包校验）：仅允许第 1 级精确匹配（exact），要求无多余围栏；
      - strict=False（模型推理评测）：自动剥离外层 Markdown 代码块围栏，并按
        exact -> rstrip（忽略行尾空白） -> indent_insensitive（忽略行首缩进与行尾空白）
        逐级查找；每一级均要求全文件唯一匹配，第 3 级命中时自动按原块缩进基线还原替换块。
    """
    if not patch_text or not patch_text.strip():
        return None, "empty_patch", None

    text = patch_text.replace("\r\n", "\n").strip()
    if not strict:
        # 兼容思考模型（如 Qwen3-Thinking / Qwen3-8B / DeepSeek 思考模式）：
        # 若输出含 </think>，仅截取最后一个 </think> 之后的最终回复；
        # 若仅出现未闭合的 <think>，说明在思考阶段被截断，直接拒判，避免误解析草稿中的示例块。
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1].strip()
        elif "<think>" in text:
            return None, "thinking_unclosed", None
        text = _RE_FENCE.sub("", text).strip()

    blocks = _RE_BLOCK.findall(text)
    if not blocks and not strict:
        blocks = _RE_BLOCK_FLEX.findall(text)
    if not blocks:
        return None, "no_valid_block", None

    fail_norm = fail_code.replace("\r\n", "\n")
    trailing_nl = fail_norm.endswith("\n")
    cur_lines = fail_norm.split("\n")
    if trailing_nl:
        cur_lines = cur_lines[:-1]

    worst_level = "exact"
    for b_idx, (search_txt, replace_txt) in enumerate(blocks):
        search_lines = search_txt.split("\n")
        replace_lines = [] if replace_txt == "" else replace_txt.split("\n")

        level = "exact"
        matches = _find_line_subseq_matches(cur_lines, search_lines)

        if len(matches) == 0 and not strict:
            cur_r = [l.rstrip(" \t") for l in cur_lines]
            s_r = [l.rstrip(" \t") for l in search_lines]
            matches = _find_line_subseq_matches(cur_r, s_r)
            if matches:
                level = "rstrip"

        if len(matches) == 0 and not strict:
            if any(l.strip() for l in search_lines):
                cur_s = [l.strip() for l in cur_lines]
                s_s = [l.strip() for l in search_lines]
                matches = _find_line_subseq_matches(cur_s, s_s)
                if matches:
                    level = "indent_insensitive"

        if len(matches) == 0:
            return None, f"block_{b_idx}_not_found", None
        if len(matches) > 1:
            return None, f"block_{b_idx}_ambiguous", None

        pos = matches[0]
        if level == "indent_insensitive":
            orig_block = cur_lines[pos : pos + len(search_lines)]
            applied_replace = _reindent_replace_lines(
                orig_block, search_lines, replace_lines
            )
        else:
            applied_replace = replace_lines

        cur_lines = (
            cur_lines[:pos] + applied_replace + cur_lines[pos + len(search_lines) :]
        )
        if _MATCH_LEVEL_RANK[level] > _MATCH_LEVEL_RANK[worst_level]:
            worst_level = level

    out = "\n".join(cur_lines)
    if trailing_nl:
        out += "\n"
    return out, "ok", worst_level


def apply_search_replace_patch(
    fail_code: str, patch_text: str, strict: bool = False
) -> tuple[str | None, str]:
    """将 Search/Replace 补丁应用到 fail_code，返回 (repaired_code, reason)。"""
    repaired, reason, _ = apply_search_replace_patch_detailed(
        fail_code, patch_text, strict=strict
    )
    return repaired, reason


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
    tok_edit_ratio = round(1.0 - sm_t.ratio(), 4) if f_toks else 0.0

    return {
        "lines_added": added,
        "lines_deleted": deleted,
        "lines_changed": added + deleted,
        "tok_edit_ratio": tok_edit_ratio,
    }
