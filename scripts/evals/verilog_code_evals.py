#!/usr/bin/env python3
"""纯 Verilog 微调数据第一轮自动过滤规则（E01–E09）。

本模块将前期人工抽检确认的 9 类客观、可精确判定的数据问题实现为独立的二元检查函数：
  - E01_empty_feedback      : 报错信息为空或属于无定位价值的空洞提示
  - E02_zero_sem_diff       : 去注释与空白后修改前后完全一致，无实质代码改动
  - E03_edit_budget         : 实质改动行数超预算（>15 行，或 >6 行且占比 >25%）
  - E04_nonsynth_ops        : 通过后的代码含不可综合语法（===、!==、仿真延时 #delay）
  - E05_seq_blocking        : 时序 always 块内对非 for 循环变量使用阻塞赋值 =
  - E06_comb_nonblocking    : 组合（非边沿触发）always 块内使用非阻塞赋值 <=
  - E07_multi_driver        : 单模块内存在多驱动（无索引区分的 genvar for 包裹 always，
                              或 >=2 个 always 块驱动同一信号）
  - E08_assign_self_loop    : assign 连续赋值语句存在组合逻辑自环（排除互不重叠的常量位选）
  - E09_ac_debug_or_hardcode: 上一步标记疑似硬编码，或通过后的代码含仿真调试/终止系统任务

设计原则：
  1. 每条规则返回统一的 `(passed: bool, rule_id: str, reason: str)` 三元组；
  2. `evaluate_record` 全量运行全部 9 条规则且不短路，便于统计多规则共现与审计分析；
  3. 仅针对客观语法/结构/元数据问题做过滤，刻意保留合法惯用法（如含正常复位的 initial、
     时序块无 default 的 case、行波进位 `assign c[1] = ... c[0]`、模块参数 `#(...)`、
     超过 300 行的长文件、以及短文件 <=6 行的合理修改）。
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

# 单条规则返回类型：(是否通过, 规则编号, 说明原因)
RuleResult = tuple[bool, str, str]

# ---------------------------------------------------------------------------
# 词法与正则常量
# ---------------------------------------------------------------------------

# 同步识别字符串字面量与单/多行注释，确保字符串内部的 // 或 /* 不会被误当成注释
_RE_STR_OR_COMMENT = re.compile(
    r'("(?:\\.|[^"\\])*")|(//[^\n]*|/\*[\s\S]*?\*/)'
)

# 预处理指令 timescale（允许出现 #，不算仿真延时）
_RE_TIMESCALE = re.compile(r"`timescale[^\n]*")

# 不可综合的四值恒等运算符
_RE_CASE_EQ = re.compile(r"===|!==")

# 仿真延时：# 后紧跟数字（如 #1、#10、#0.5），或 always/forever 后紧跟 #(...)
_RE_NUM_DELAY = re.compile(r"#\s*\d+(?:\.\d+)?")
_RE_PROC_PAREN_DELAY = re.compile(r"\b(?:forever|always)\s*#\s*\(")

# 仿真调试或终止系统任务（仅在去注释、去字符串后的有效代码区检查）
_RE_DEBUG_SYS_TASK = re.compile(
    r"\$(?:display|write|monitor|finish|strobe|stop)\b"
)

# 敏感列表中的边沿触发关键字
_RE_EDGE_TRIG = re.compile(r"\b(?:posedge|negedge)\b")

# Verilog 关键字集合：不会作为被赋值信号名出现
_VERILOG_KEYWORDS = frozenset(
    {
        "always",
        "and",
        "assign",
        "begin",
        "buf",
        "case",
        "casex",
        "casez",
        "default",
        "defparam",
        "disable",
        "edge",
        "else",
        "end",
        "endcase",
        "endfunction",
        "endgenerate",
        "endmodule",
        "endspecify",
        "endtask",
        "event",
        "for",
        "force",
        "forever",
        "fork",
        "function",
        "generate",
        "genvar",
        "if",
        "initial",
        "inout",
        "input",
        "integer",
        "join",
        "localparam",
        "module",
        "nand",
        "negedge",
        "nor",
        "not",
        "or",
        "output",
        "parameter",
        "posedge",
        "reg",
        "release",
        "repeat",
        "signed",
        "specify",
        "supply0",
        "supply1",
        "task",
        "time",
        "tri",
        "unsigned",
        "wait",
        "while",
        "wire",
        "xnor",
        "xor",
    }
)

# 语句级词法切分器：用于精确解析 always 块边界、for 头部和过程赋值语句
_RE_TOKEN = re.compile(
    r"""
      (?P<OP>===|!==|<=|>=|==|!=|\+\+|\-\-|<<|>>|<<<|>>>)
    | (?P<WORD>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<NUM>\d+(?:'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+)?)
    | (?P<PUNCT>[(){}\[\];:,=@#?*])
    """,
    re.VERBOSE,
)

# 匹配 Verilog 进制数字字面量（如 1'b0、32'hff）与宏调用（如 `walk_left），防止在 RHS 误匹配信号名
_RE_BASED_LITERAL = re.compile(r"\d*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+")
_RE_MACRO_REF = re.compile(r"`[A-Za-z_][A-Za-z0-9_$]*")

# E01 空洞报错精确黑名单与子串黑名单
_E01_EXACT_BLACKLIST = frozenset({"i give up."})
_E01_SUBSTRING_BLACKLIST = ("could not parse your submission.",)


# ---------------------------------------------------------------------------
# 文本清洗与语义 Diff 工具
# ---------------------------------------------------------------------------


def strip_comments(code: str) -> str:
    """移除 Verilog 单行注释（//）与块注释（/* ... */），保留字符串字面量与换行。"""

    def _repl(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(1)
        comment = match.group(2)
        # 块注释保留其中的换行符，避免把上下两行有效代码拼接到同一行
        if comment.startswith("/*"):
            return "\n" * comment.count("\n")
        return ""

    return _RE_STR_OR_COMMENT.sub(_repl, code)


def strip_comments_and_strings(code: str) -> str:
    """将注释与字符串字面量替换为等行数的空格，仅保留有效 Verilog 语法区。"""

    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        if "\n" in text:
            return "\n" * text.count("\n")
        return " "

    return _RE_STR_OR_COMMENT.sub(_repl, code)


def normalize_semantic_lines(code: str) -> list[str]:
    """提取去注释、压缩空白后的非空代码行列表，用于语义级 Diff 计算。"""
    cleaned = strip_comments(code)
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        normalized = re.sub(r"\s+", " ", raw_line).strip()
        if normalized:
            lines.append(normalized)
    return lines


def compute_semantic_diff_metrics(fail_code: str, ac_code: str) -> dict[str, Any]:
    """计算去注释与空白后的语义改动行数及改动比例。"""
    fl_sem = normalize_semantic_lines(fail_code)
    al_sem = normalize_semantic_lines(ac_code)
    if fl_sem == al_sem:
        sem_changed = 0
    else:
        matcher = difflib.SequenceMatcher(None, fl_sem, al_sem)
        sem_changed = sum(
            max(i2 - i1, j2 - j1)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes()
            if tag != "equal"
        )
    denom = max(len(fl_sem), len(al_sem), 1)
    sem_edit_ratio = round(sem_changed / denom, 4)
    return {
        "fail_sem_lines": len(fl_sem),
        "ac_sem_lines": len(al_sem),
        "sem_changed": sem_changed,
        "sem_edit_ratio": sem_edit_ratio,
    }


# ---------------------------------------------------------------------------
# Verilog 结构解析：模块切分、always 块提取、过程赋值提取
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlwaysBlock:
    """单个 always 块的结构化摘要。"""

    is_sequential: bool  # True 表示含 posedge/negedge 的时序块，False 表示组合/电平块
    sensitivity: str  # 敏感列表文本（如 "(posedge clk)"、"(*)"、"*" 或 ""）
    body: str  # always 块体源码（已去注释与字符串）
    start_pos: int  # 在所属模块文本中的起始字符位置


@dataclass(frozen=True)
class ProcAssignment:
    """过程块（always）内单条赋值语句的左值信息。"""

    operator: str  # "="（阻塞）或 "<="（非阻塞）
    lhs_targets: tuple[tuple[str, str | None], ...]  # ((信号名, 索引文本或 None), ...)
    for_vars: frozenset[str]  # 当前所在 for 循环头声明的循环变量集合
    snippet: str  # 简短源码片段，便于输出可读拦截原因


def split_modules(clean_code: str) -> list[str]:
    """将去注释/字符串后的代码按 `module ... endmodule` 切分为独立模块列表。"""
    modules = re.findall(r"\bmodule\b[\s\S]*?\bendmodule\b", clean_code)
    return modules if modules else [clean_code]


def _tokenize(text: str) -> list[tuple[str, str, int, int]]:
    """将 Verilog 有效代码切分为 (类型, 文本, 起点, 终点) 词法单元列表。"""
    return [
        (m.lastgroup or "", m.group(0), m.start(), m.end())
        for m in _RE_TOKEN.finditer(text)
    ]


def _consume_balanced_parens(
    tokens: list[tuple[str, str, int, int]], idx: int
) -> int:
    """从 '(' 所在下标起跳过整对匹配括号，返回右括号之后的下标。"""
    n = len(tokens)
    if idx >= n or tokens[idx][1] != "(":
        return idx
    depth = 0
    while idx < n:
        if tokens[idx][1] == "(":
            depth += 1
        elif tokens[idx][1] == ")":
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return n


def _consume_statement(
    tokens: list[tuple[str, str, int, int]], idx: int
) -> int:
    """解析一条完整的 Verilog 过程语句（含 begin/end、if/else、case/endcase、for 等），返回结束下标。"""
    n = len(tokens)
    if idx >= n:
        return n

    # 允许语句前带延时控制（如 #10 ...）或事件控制（如 @(posedge clk) ...）
    while idx < n and tokens[idx][1] in {"#", "@"}:
        sym = tokens[idx][1]
        idx += 1
        if idx < n and tokens[idx][1] == "(":
            idx = _consume_balanced_parens(tokens, idx)
        elif idx < n:
            idx += 1
        if sym == "#" and idx < n and tokens[idx][1] == ";":
            return idx + 1

    if idx >= n:
        return n

    kind, val, _, _ = tokens[idx]

    # 1. begin [: block_name] ... end
    if val == "begin":
        idx += 1
        if idx + 1 < n and tokens[idx][1] == ":":
            idx += 2  # 跳过块名（如 begin : loop_name）
        depth = 1
        while idx < n and depth > 0:
            if tokens[idx][1] == "begin":
                depth += 1
            elif tokens[idx][1] == "end":
                depth -= 1
            idx += 1
        return idx

    # 2. if (...) stmt [else stmt]
    if val == "if":
        idx += 1
        if idx < n and tokens[idx][1] == "(":
            idx = _consume_balanced_parens(tokens, idx)
        idx = _consume_statement(tokens, idx)
        if idx < n and tokens[idx][1] == "else":
            idx = _consume_statement(tokens, idx + 1)
        return idx

    # 3. for / while / repeat / forever
    if val in {"for", "while", "repeat"}:
        idx += 1
        if idx < n and tokens[idx][1] == "(":
            idx = _consume_balanced_parens(tokens, idx)
        return _consume_statement(tokens, idx)

    if val == "forever":
        return _consume_statement(tokens, idx + 1)

    # 4. case / casex / casez ... endcase
    if val in {"case", "casex", "casez"}:
        idx += 1
        depth = 1
        while idx < n and depth > 0:
            if tokens[idx][1] in {"case", "casex", "casez"}:
                depth += 1
            elif tokens[idx][1] == "endcase":
                depth -= 1
            idx += 1
        return idx

    # 5. 普通简单语句：扫描至顶层分号 ';'
    paren_depth = 0
    while idx < n:
        tok = tokens[idx][1]
        if tok == "(":
            paren_depth += 1
        elif tok == ")":
            paren_depth = max(0, paren_depth - 1)
        elif tok == ";" and paren_depth == 0:
            return idx + 1
        elif tok in {"end", "endcase", "endmodule"} and paren_depth == 0:
            return idx
        idx += 1
    return n


def extract_always_blocks(mod_code: str) -> list[AlwaysBlock]:
    """从单个模块代码（已去注释和字符串）中提取全部 always 块及其触发类型。"""
    tokens = _tokenize(mod_code)
    n = len(tokens)
    blocks: list[AlwaysBlock] = []
    i = 0
    while i < n:
        if tokens[i][1] != "always":
            i += 1
            continue
        start_pos = tokens[i][2]
        j = i + 1
        sens_text = ""

        # 解析敏感列表：@(...)、@* 或 @sig
        if j < n and tokens[j][1] == "@":
            j += 1
            if j < n and tokens[j][1] == "(":
                sens_start = tokens[j][2]
                j_after = _consume_balanced_parens(tokens, j)
                sens_end = tokens[j_after - 1][3] if j_after > j else sens_start
                sens_text = mod_code[sens_start:sens_end]
                j = j_after
            elif j < n:
                # 处理 always @* 或 always @sig
                sens_text = tokens[j][1]
                j += 1
        elif j < n and tokens[j][1] == "*":
            # 容错极少见空白写法
            sens_text = "*"
            j += 1

        body_start_tok = j
        body_end_tok = _consume_statement(tokens, body_start_tok)
        if body_start_tok < n:
            b_start = tokens[body_start_tok][2]
            b_end = (
                tokens[body_end_tok - 1][3]
                if body_end_tok > body_start_tok
                else b_start
            )
            body_text = mod_code[b_start:b_end]
        else:
            body_text = ""

        is_seq = bool(_RE_EDGE_TRIG.search(sens_text))
        blocks.append(
            AlwaysBlock(
                is_sequential=is_seq,
                sensitivity=sens_text.strip(),
                body=body_text,
                start_pos=start_pos,
            )
        )
        i = max(body_end_tok, i + 1)
    return blocks


def _parse_lhs_targets(lhs_text: str) -> list[tuple[str, str | None]]:
    """解析赋值左值（支持标量、位选/切片及拼接 `{a, b[3:0]}`）为 `(信号名, 索引文本)` 列表。"""
    text = lhs_text.strip()
    if not text:
        return []
    # 剥去最外层拼接花括号
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1]
        parts = _split_top_level_commas(inner)
        targets: list[tuple[str, str | None]] = []
        for part in parts:
            targets.extend(_parse_lhs_targets(part))
        return targets

    # 匹配 `<ident> [ ... ]*`（仅接受合法左值形式，排除表达式、三元运算等）
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_$]*)((?:\s*\[[^\]]*\])*)", text)
    if not m:
        return []
    sig = m.group(1)
    if sig in _VERILOG_KEYWORDS:
        return []
    idx_part = m.group(2).strip()
    if not idx_part:
        return [(sig, None)]
    # 若存在多维索引如 mem[i][3:0]，保留首层维度文本以便多驱动判断
    first_idx = re.search(r"\[\s*([^\]]*)\s*\]", idx_part)
    return [(sig, first_idx.group(1).strip() if first_idx else None)]


def _split_top_level_commas(text: str) -> list[str]:
    """按顶层逗号拆分文本（忽略括号 `()`、方括号 `[]`、花括号 `{}` 内部的逗号）。"""
    parts: list[str] = []
    depth_p = depth_b = depth_c = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_for_loop_var(header_text: str) -> str | None:
    """从 `for (i = 0; ...)` 括号文本中提取循环控制变量名。"""
    m = re.match(r"^\(\s*(?:integer\s+|genvar\s+)?([A-Za-z_][A-Za-z0-9_$]*)\s*=", header_text)
    if m and m.group(1) not in _VERILOG_KEYWORDS:
        return m.group(1)
    return None


def extract_procedural_assignments(body: str) -> list[ProcAssignment]:
    """递归遍历 always 块体，精确提取全部过程赋值语句（严格区分赋值 `=`/`<=` 与比较运算）。"""
    tokens = _tokenize(body)
    n = len(tokens)
    results: list[ProcAssignment] = []

    def _walk_stmt(idx: int, for_vars: frozenset[str]) -> int:
        if idx >= n:
            return n

        # 跳过语句前缀的延时或事件控制
        while idx < n and tokens[idx][1] in {"#", "@"}:
            idx += 1
            if idx < n and tokens[idx][1] == "(":
                idx = _consume_balanced_parens(tokens, idx)
            elif idx < n:
                idx += 1
            if idx < n and tokens[idx][1] == ";":
                return idx + 1

        if idx >= n:
            return n

        val = tokens[idx][1]

        # 1. begin [: name] ... end
        if val == "begin":
            idx += 1
            if idx + 1 < n and tokens[idx][1] == ":":
                idx += 2
            while idx < n and tokens[idx][1] != "end":
                next_idx = _walk_stmt(idx, for_vars)
                idx = next_idx if next_idx > idx else idx + 1
            return idx + 1 if idx < n and tokens[idx][1] == "end" else idx

        # 2. if (...) stmt [else stmt]
        if val == "if":
            idx += 1
            if idx < n and tokens[idx][1] == "(":
                idx = _consume_balanced_parens(tokens, idx)
            idx = _walk_stmt(idx, for_vars)
            if idx < n and tokens[idx][1] == "else":
                idx = _walk_stmt(idx + 1, for_vars)
            return idx

        # 3. for (init; cond; step) stmt：记录循环变量供循环体豁免检查
        if val == "for":
            idx += 1
            loop_var = None
            if idx < n and tokens[idx][1] == "(":
                h_start = tokens[idx][2]
                idx_after = _consume_balanced_parens(tokens, idx)
                h_end = tokens[idx_after - 1][3] if idx_after > idx else h_start
                loop_var = _extract_for_loop_var(body[h_start:h_end])
                idx = idx_after
            inner_vars = for_vars | ({loop_var} if loop_var else set())
            return _walk_stmt(idx, inner_vars)

        # 4. while / repeat / forever
        if val in {"while", "repeat"}:
            idx += 1
            if idx < n and tokens[idx][1] == "(":
                idx = _consume_balanced_parens(tokens, idx)
            return _walk_stmt(idx, for_vars)

        if val == "forever":
            return _walk_stmt(idx + 1, for_vars)

        # 5. case / casex / casez (...) items endcase
        if val in {"case", "casex", "casez"}:
            idx += 1
            if idx < n and tokens[idx][1] == "(":
                idx = _consume_balanced_parens(tokens, idx)
            while idx < n and tokens[idx][1] != "endcase":
                # 跳过每个分支的标签直到冒号 ':'（例如 `3'b001, 3'b010:` 或 `default:`）
                if tokens[idx][1] == "default":
                    idx += 1
                    if idx < n and tokens[idx][1] == ":":
                        idx += 1
                else:
                    p_depth = b_depth = c_depth = 0
                    found_colon = False
                    scan = idx
                    while scan < n and tokens[scan][1] != "endcase":
                        t = tokens[scan][1]
                        if t == "(":
                            p_depth += 1
                        elif t == ")":
                            p_depth = max(0, p_depth - 1)
                        elif t == "[":
                            b_depth += 1
                        elif t == "]":
                            b_depth = max(0, b_depth - 1)
                        elif t == "{":
                            c_depth += 1
                        elif t == "}":
                            c_depth = max(0, c_depth - 1)
                        elif t == ":" and p_depth == 0 and b_depth == 0 and c_depth == 0:
                            idx = scan + 1
                            found_colon = True
                            break
                        elif t == ";" and p_depth == 0:
                            break
                        scan += 1
                    if not found_colon:
                        idx = scan + 1
                        continue
                next_idx = _walk_stmt(idx, for_vars)
                idx = next_idx if next_idx > idx else idx + 1
            return idx + 1 if idx < n and tokens[idx][1] == "endcase" else idx

        # 6. 局部声明语句（integer/reg/parameter/localparam 等）直接跳过至 ';'
        if val in {"integer", "reg", "wire", "parameter", "localparam", "genvar"}:
            while idx < n and tokens[idx][1] != ";":
                idx += 1
            return idx + 1 if idx < n else n

        # 7. 空语句或意外的闭合关键字
        if val == ";":
            return idx + 1
        if val in {"end", "endcase", "else"}:
            return idx

        # 8. 普通简单语句：扫描至顶层 ';'，查找首个顶层赋值运算符 '=' 或 '<='
        stmt_start_tok = idx
        p_depth = b_depth = c_depth = 0
        op_tok_idx: int | None = None
        while idx < n:
            t = tokens[idx][1]
            if t == "(":
                p_depth += 1
            elif t == ")":
                p_depth = max(0, p_depth - 1)
            elif t == "[":
                b_depth += 1
            elif t == "]":
                b_depth = max(0, b_depth - 1)
            elif t == "{":
                c_depth += 1
            elif t == "}":
                c_depth = max(0, c_depth - 1)
            elif t in {"=", "<="} and p_depth == 0 and b_depth == 0 and c_depth == 0:
                if op_tok_idx is None:
                    op_tok_idx = idx
            elif t == ";" and p_depth == 0:
                stmt_end_tok = idx
                if op_tok_idx is not None:
                    lhs_text = body[tokens[stmt_start_tok][2] : tokens[op_tok_idx][2]]
                    lhs_targets = _parse_lhs_targets(lhs_text)
                    if lhs_targets:
                        snippet = re.sub(
                            r"\s+",
                            " ",
                            body[tokens[stmt_start_tok][2] : tokens[stmt_end_tok][3]],
                        ).strip()
                        results.append(
                            ProcAssignment(
                                operator=tokens[op_tok_idx][1],
                                lhs_targets=tuple(lhs_targets),
                                for_vars=for_vars,
                                snippet=snippet[:120],
                            )
                        )
                return idx + 1
            elif t in {"end", "endcase"} and p_depth == 0:
                return idx
            idx += 1
        return n

    pos = 0
    while pos < n:
        nxt = _walk_stmt(pos, frozenset())
        pos = nxt if nxt > pos else pos + 1
    return results


# ---------------------------------------------------------------------------
# 共享预计算上下文（避免单条样本被重复解析 9 次）
# ---------------------------------------------------------------------------


@dataclass
class EvalContext:
    """单条样本的预解析上下文，供 E01–E09 规则共享。"""

    fail_code: str
    ac_code: str
    ac_clean: str  # ac_code 去除注释与字符串后的有效代码
    metrics: dict[str, Any]
    modules: list[str]
    module_always: list[list[AlwaysBlock]]
    module_always_assigns: list[list[list[ProcAssignment]]]


def build_eval_context(record: dict[str, Any]) -> EvalContext:
    """构造单条样本的共享预解析上下文。"""
    fail_code = record.get("fail_code") or ""
    ac_code = record.get("ac_code") or ""
    ac_clean = strip_comments_and_strings(ac_code)
    metrics = compute_semantic_diff_metrics(fail_code, ac_code)
    modules = split_modules(ac_clean)
    module_always: list[list[AlwaysBlock]] = []
    module_always_assigns: list[list[list[ProcAssignment]]] = []
    for mod in modules:
        blks = extract_always_blocks(mod)
        module_always.append(blks)
        module_always_assigns.append(
            [extract_procedural_assignments(b.body) for b in blks]
        )
    return EvalContext(
        fail_code=fail_code,
        ac_code=ac_code,
        ac_clean=ac_clean,
        metrics=metrics,
        modules=modules,
        module_always=module_always,
        module_always_assigns=module_always_assigns,
    )


def _ensure_ctx(record: dict[str, Any], ctx: EvalContext | None) -> EvalContext:
    return ctx if ctx is not None else build_eval_context(record)


# ---------------------------------------------------------------------------
# 9 条独立自动过滤规则（E01–E09）
# ---------------------------------------------------------------------------


def check_e01_empty_feedback(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E01：筛除空报错或无定位信息的空洞反馈（保留 'We got no valid output.' 与 TLE）。"""
    rule_id = "E01_empty_feedback"
    comment = (record.get("fail_comment") or "").strip()
    if not comment:
        return False, rule_id, "报错信息为空"
    lowered = comment.lower()
    if lowered in _E01_EXACT_BLACKLIST:
        return False, rule_id, f"空洞报错：{comment}"
    for bad in _E01_SUBSTRING_BLACKLIST:
        if bad in lowered:
            return False, rule_id, f"空洞报错包含黑名单提示：{comment[:100]}"
    return True, rule_id, ""


def check_e02_zero_sem_diff(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E02：筛除仅修改注释/空白、无实质代码改动的样本（sem_changed == 0）。"""
    rule_id = "E02_zero_sem_diff"
    c = _ensure_ctx(record, ctx)
    if c.metrics["sem_changed"] == 0:
        return False, rule_id, "去注释与空白后修改前后完全一致（sem_changed=0）"
    return True, rule_id, ""


def check_e03_edit_budget(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E03：筛除超出小补丁预算的大改/重写样本（>15 行，或 >6 行且改动占比 >25%）。"""
    rule_id = "E03_edit_budget"
    c = _ensure_ctx(record, ctx)
    sem_changed = c.metrics["sem_changed"]
    sem_ratio = c.metrics["sem_edit_ratio"]
    if sem_changed > 15:
        return (
            False,
            rule_id,
            f"实质改动行数超上限：sem_changed={sem_changed} > 15（占比 {sem_ratio:.1%}）",
        )
    if sem_changed > 6 and sem_ratio > 0.25:
        return (
            False,
            rule_id,
            f"实质改动占比超上限：sem_changed={sem_changed} > 6 且 sem_edit_ratio={sem_ratio:.1%} > 25%",
        )
    return True, rule_id, ""


def check_e04_nonsynth_ops(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E04：筛除通过后的代码中含不可综合语法（===、!==、仿真延时 #delay）的样本。"""
    rule_id = "E04_nonsynth_ops"
    c = _ensure_ctx(record, ctx)
    # 剔除 `timescale 1ns / 1ps` 等编译指令后再检查
    code = _RE_TIMESCALE.sub("", c.ac_clean)
    m_eq = _RE_CASE_EQ.search(code)
    if m_eq:
        return False, rule_id, f"含不可综合四值比较运算符：{m_eq.group(0)}"
    m_delay = _RE_NUM_DELAY.search(code)
    if m_delay:
        return False, rule_id, f"含不可综合仿真延时语句：{m_delay.group(0)}"
    m_pdelay = _RE_PROC_PAREN_DELAY.search(code)
    if m_pdelay:
        return False, rule_id, f"含不可综合仿真延时控制：{m_pdelay.group(0)}"
    return True, rule_id, ""


def check_e05_seq_blocking(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E05：筛除时序 always @(posedge/negedge ...) 中对非 for 循环变量使用阻塞赋值 `=` 的样本。"""
    rule_id = "E05_seq_blocking"
    c = _ensure_ctx(record, ctx)
    for blks, assigns_per_blk in zip(c.module_always, c.module_always_assigns):
        for blk, assigns in zip(blks, assigns_per_blk):
            if not blk.is_sequential:
                continue
            for asgn in assigns:
                if asgn.operator != "=":
                    continue
                # 排除仅给当前所在 for 循环变量赋值的合法情况
                non_loop_sigs = [
                    sig for sig, _ in asgn.lhs_targets if sig not in asgn.for_vars
                ]
                if non_loop_sigs:
                    return (
                        False,
                        rule_id,
                        f"时序块 always @{blk.sensitivity} 使用阻塞赋值：{asgn.snippet}",
                    )
    return True, rule_id, ""


def check_e06_comb_nonblocking(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E06：筛除所有非边沿触发 always 块（@(*)、@*、显式敏感列表）中使用非阻塞赋值 `<=` 的样本。"""
    rule_id = "E06_comb_nonblocking"
    c = _ensure_ctx(record, ctx)
    for blks, assigns_per_blk in zip(c.module_always, c.module_always_assigns):
        for blk, assigns in zip(blks, assigns_per_blk):
            if blk.is_sequential:
                continue
            for asgn in assigns:
                if asgn.operator == "<=":
                    sens_disp = f"@{blk.sensitivity}" if blk.sensitivity else "(无敏感列表)"
                    return (
                        False,
                        rule_id,
                        f"组合/非边沿块 always {sens_disp} 误用非阻塞赋值：{asgn.snippet}",
                    )
    return True, rule_id, ""


def _parse_const_bit_range(idx_text: str | None) -> tuple[int, int] | None:
    """将常量位选（如 '0'、'3:0'）解析为闭区间 (lo, hi)；若为整信号或动态索引则返回 None。"""
    if idx_text is None:
        return None
    s = idx_text.strip()
    if s.isdigit():
        v = int(s)
        return (v, v)
    m = re.fullmatch(r"(\d+)\s*:\s*(\d+)", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return (min(a, b), max(a, b))
    return None


def _slices_may_overlap(slices_a: set[str | None], slices_b: set[str | None]) -> bool:
    """判断两个 always 块对同一信号的位选集合是否存在重叠风险。"""
    for sa in slices_a:
        ra = _parse_const_bit_range(sa)
        for sb in slices_b:
            rb = _parse_const_bit_range(sb)
            # 只要有一侧是整信号赋值或非常量动态索引（如 [i]、[A3]），即视为可能重叠
            if ra is None or rb is None:
                return True
            if not (ra[1] < rb[0] or rb[1] < ra[0]):
                return True
    return False


def _has_unsafe_genvar_always(mod_code: str) -> str | None:
    """检测单个模块中是否用 genvar for 循环包裹 always 块且重复驱动未按循环变量索引的信号。"""
    genvars: set[str] = set()
    for m in re.finditer(r"\bgenvar\s+([^;]+);", mod_code):
        for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_$]*\b", m.group(1)):
            if ident not in _VERILOG_KEYWORDS:
                genvars.add(ident)
    if not genvars:
        return None

    tokens = _tokenize(mod_code)
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i][1] != "for":
            i += 1
            continue
        j = i + 1
        if j < n and tokens[j][1] == "(":
            h_start = tokens[j][2]
            j_after = _consume_balanced_parens(tokens, j)
            h_end = tokens[j_after - 1][3] if j_after > j else h_start
            loop_var = _extract_for_loop_var(mod_code[h_start:h_end])
            if loop_var in genvars:
                body_end = _consume_statement(tokens, j_after)
                if j_after < n and body_end > j_after:
                    loop_body = mod_code[tokens[j_after][2] : tokens[body_end - 1][3]]
                    inner_always = extract_always_blocks(loop_body)
                    if inner_always:
                        # 检查该 generate-for 内 always 驱动的信号是否全部按 loop_var 隔离索引
                        for blk in inner_always:
                            for asgn in extract_procedural_assignments(blk.body):
                                for sig, idx_txt in asgn.lhs_targets:
                                    if sig in asgn.for_vars or sig == loop_var:
                                        continue
                                    # 若未按 genvar 索引，则多次展开必造成多驱动
                                    if idx_txt is None or not re.search(
                                        rf"\b{re.escape(loop_var)}\b", idx_txt
                                    ):
                                        return (
                                            f"genvar 循环 for({loop_var}) 包裹 always 块重复驱动同一信号 '{sig}'"
                                        )
                i = max(body_end, i + 1)
                continue
        i += 1
    return None


def check_e07_multi_driver(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E07：筛除单模块内多驱动样本（genvar for 包裹 always 重复驱动，或 >=2 个 always 块驱动同一信号）。"""
    rule_id = "E07_multi_driver"
    c = _ensure_ctx(record, ctx)
    for mod, blks, assigns_per_blk in zip(
        c.modules, c.module_always, c.module_always_assigns
    ):
        # 1. 检查 genvar for 包裹 always 导致的多路并发驱动
        gen_reason = _has_unsafe_genvar_always(mod)
        if gen_reason:
            return False, rule_id, gen_reason

        # 2. 检查同一模块内多个 always 块驱动同一信号（不含 initial 块）
        if len(blks) < 2:
            continue
        # sig -> {block_idx -> set of slice strings (None 表示整信号)}
        drivers: dict[str, dict[int, set[str | None]]] = defaultdict(
            lambda: defaultdict(set)
        )
        for blk_idx, assigns in enumerate(assigns_per_blk):
            for asgn in assigns:
                for sig, idx_txt in asgn.lhs_targets:
                    if sig in asgn.for_vars:
                        continue
                    drivers[sig][blk_idx].add(idx_txt)

        for sig, blk_map in drivers.items():
            if len(blk_map) < 2:
                continue
            blk_indices = sorted(blk_map.keys())
            for a_pos in range(len(blk_indices)):
                for b_pos in range(a_pos + 1, len(blk_indices)):
                    bi, bj = blk_indices[a_pos], blk_indices[b_pos]
                    if _slices_may_overlap(blk_map[bi], blk_map[bj]):
                        return (
                            False,
                            rule_id,
                            f"单模块内 {len(blk_map)} 个 always 块同时驱动信号 '{sig}'",
                        )
    return True, rule_id, ""


def _split_assign_items(assign_body: str) -> list[tuple[str, str]]:
    """拆分单条 `assign a = expr1, b = expr2;` 中的多个连续赋值项，返回 `(lhs, rhs)` 列表。"""
    items: list[tuple[str, str]] = []
    for chunk in _split_top_level_commas(assign_body):
        # 找到首个顶层单等号 '='（非 == / === / != / !== / <= / >=）
        p_d = b_d = c_d = 0
        eq_pos = -1
        i = 0
        while i < len(chunk):
            ch = chunk[i]
            if ch == "(":
                p_d += 1
            elif ch == ")":
                p_d = max(0, p_d - 1)
            elif ch == "[":
                b_d += 1
            elif ch == "]":
                b_d = max(0, b_d - 1)
            elif ch == "{":
                c_d += 1
            elif ch == "}":
                c_d = max(0, c_d - 1)
            elif ch == "=" and p_d == 0 and b_d == 0 and c_d == 0:
                prev_ch = chunk[i - 1] if i > 0 else ""
                next_ch = chunk[i + 1] if i + 1 < len(chunk) else ""
                if prev_ch not in {"=", "!", "<", ">"} and next_ch != "=":
                    eq_pos = i
                    break
            i += 1
        if eq_pos != -1:
            items.append((chunk[:eq_pos].strip(), chunk[eq_pos + 1 :].strip()))
    return items


def _parse_affine_index(idx_text: str | None) -> tuple[str, int] | None:
    """将简单线性下标（如 'i'、'i + 1'、'stage - 1'）解析为 (变量名, 偏移量)，用于识别递推链。"""
    if idx_text is None:
        return None
    s = re.sub(r"\s+", "", idx_text)
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_$]*)(?:([+-])(\d+))?", s)
    if not m:
        return None
    var = m.group(1)
    if m.group(2) is None:
        return (var, 0)
    offset = int(m.group(3))
    return (var, offset if m.group(2) == "+" else -offset)


def _indices_are_disjoint(lidx: str | None, ridx: str | None) -> bool:
    """判断左右两侧的数组/位选下标是否确定互不重叠（如常量位选 c[1]/c[0] 或递推链 sum[i]/sum[i-1]）。"""
    # 1. 互不重叠的常量位选/切片（如 c[1] 与 c[0]、c[3:2] 与 c[1:0]）
    lr = _parse_const_bit_range(lidx)
    rr = _parse_const_bit_range(ridx)
    if lr is not None and rr is not None and (lr[1] < rr[0] or rr[1] < lr[0]):
        return True
    # 2. 同变量不同常量偏移的线性递推下标（如 sum[i] 与 sum[i-1]、reachable[stage+1] 与 reachable[stage]）
    la = _parse_affine_index(lidx)
    ra = _parse_affine_index(ridx)
    if la is not None and ra is not None and la[0] == ra[0] and la[1] != ra[1]:
        return True
    return False


def check_e08_assign_self_loop(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E08：筛除 assign 连续赋值中的组合逻辑自环（排除行波进位、递推链、数字字面量及同名宏）。"""
    rule_id = "E08_assign_self_loop"
    c = _ensure_ctx(record, ctx)
    # 匹配 `assign [delay/strength] ...;`
    for m in re.finditer(r"\bassign\b([^;]+);", c.ac_clean):
        assign_body = m.group(1).strip()
        # 若 assign 后带延时（如 assign #5 a = b;），去掉前缀延时再解析
        assign_body = re.sub(r"^#\s*(?:\([^)]*\)|\d+(?:\.\d+)?)\s*", "", assign_body)
        for lhs, rhs in _split_assign_items(assign_body):
            lhs_targets = _parse_lhs_targets(lhs)
            # 先剔除 RHS 中的进制字面量（如 1'b0）和宏引用（如 `walk_left），避免误匹配同名信号
            rhs_masked = _RE_MACRO_REF.sub(" ", _RE_BASED_LITERAL.sub(" ", rhs))
            for sig, lidx in lhs_targets:
                # 在右侧查找同名完整标识符及其可能跟随的位选
                for rm in re.finditer(
                    rf"\b{re.escape(sig)}\b(?:\s*\[\s*([^\]]+)\s*\])?", rhs_masked
                ):
                    ridx = rm.group(1).strip() if rm.group(1) else None
                    if _indices_are_disjoint(lidx, ridx):
                        continue
                    snippet = re.sub(r"\s+", " ", f"assign {lhs} = {rhs};")
                    return (
                        False,
                        rule_id,
                        f"assign 组合逻辑自环（信号 '{sig}' 同时出现在左右两侧）：{snippet[:110]}",
                    )
    return True, rule_id, ""


def check_e09_ac_debug_or_hardcode(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E09：筛除上一步标记的疑似硬编码样本，以及通过后代码含仿真调试/终止系统任务的样本。"""
    rule_id = "E09_ac_debug_or_hardcode"
    s2_meta = record.get("s2_meta") or {}
    if s2_meta.get("suspect_hardcode") is True:
        return False, rule_id, "上一步元数据已标记疑似硬编码（suspect_hardcode=True）"
    c = _ensure_ctx(record, ctx)
    m = _RE_DEBUG_SYS_TASK.search(c.ac_clean)
    if m:
        return False, rule_id, f"通过后的代码含仿真调试或终止系统任务：{m.group(0)}"
    return True, rule_id, ""


# ---------------------------------------------------------------------------
# 第四步人工审查后新增的 4 条自动过滤规则（E10–E13）与报错净化
# ---------------------------------------------------------------------------

# 匹配带空格容错的进制字面量（如 3'b 000、4'sd8）与十进制字面量溢出检查
_RE_BASED_LIT_LOOSE = re.compile(r"\d*\s*'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]+")
_RE_DEC_LITERAL = re.compile(r"(?<![A-Za-z0-9_])(\d+)\s*'[sS]?[dD]\s*([0-9][0-9_]*)")
_RE_SV_INC_DEC = re.compile(r"\+\+|--")
_RE_INITIAL_KW = re.compile(r"\binitial\b")
_RE_PARAM_DECL = re.compile(r"\b(?:parameter|localparam)\b([^;]+);")
_RE_DEFINE_MACRO = re.compile(r"`define\s+([A-Za-z_][A-Za-z0-9_$]*)")
_RE_FUNC_DECL = re.compile(r"\bfunction\b[^;]*\b([A-Za-z_][A-Za-z0-9_$]*)\s*[;(]")
_RE_IDENT = re.compile(r"\b([A-Za-z_][A-Za-z0-9_$]*)\b")
_RE_OJ_HINT_TAIL = re.compile(r"\r?\n\s*Hint:[\s\S]*$")


def strip_oj_hint(comment: str) -> tuple[str, bool]:
    """剥离报错文本尾部夹带的 OJ 额外 Hint 评分提示，返回 (清洗后文本, 是否发生剥离)。"""
    if not comment or "Hint:" not in comment:
        return comment, False
    cleaned, count = _RE_OJ_HINT_TAIL.subn("", comment)
    if count > 0:
        return cleaned.rstrip(), True
    return comment, False


def check_e10_comb_initial(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E10：筛除纯组合电路（无任何边沿触发 always 块）中使用不可综合 initial 块的样本。

    注意：时序电路（含 posedge/negedge）使用 initial 属于合法 FPGA 上电初值习惯，本规则放行。
    """
    rule_id = "E10_comb_initial"
    c = _ensure_ctx(record, ctx)
    if not _RE_INITIAL_KW.search(c.ac_clean):
        return True, rule_id, ""
    has_seq = any(
        blk.is_sequential for blks in c.module_always for blk in blks
    )
    if not has_seq:
        return False, rule_id, "纯组合电路（无边沿触发时序块）包含不可综合的 initial 块"
    return True, rule_id, ""


def check_e11_sv_nonstandard_ops(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E11：筛除通过后代码包含 SystemVerilog 非标准 Verilog-2005 运算符（++ / --）的样本。"""
    rule_id = "E11_sv_nonstandard_ops"
    c = _ensure_ctx(record, ctx)
    m = _RE_SV_INC_DEC.search(c.ac_clean)
    if m:
        return (
            False,
            rule_id,
            f"包含 SystemVerilog 非标准自增/自减运算符（{m.group(0)}），不兼容纯 Verilog-2005",
        )
    return True, rule_id, ""


def check_e12_literal_overflow(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E12：筛除十进制字面量超出声明位宽的进制错写巧合截断（如把 2'b10 错写成 2'd10）。"""
    rule_id = "E12_literal_overflow"
    c = _ensure_ctx(record, ctx)
    for m in _RE_DEC_LITERAL.finditer(c.ac_clean):
        width = int(m.group(1))
        val_str = m.group(2).replace("_", "")
        if not val_str:
            continue
        val = int(val_str)
        if 0 < width <= 64 and val >= (1 << width):
            return (
                False,
                rule_id,
                f"十进制字面量位宽溢出（疑似二进制误写为十进制）：{m.group(0)}（{width} 位最大无符号值为 {(1 << width) - 1}）",
            )
    return True, rule_id, ""


def check_e13_incomplete_comb_sens(
    record: dict[str, Any], ctx: EvalContext | None = None
) -> RuleResult:
    """E13：筛除显式组合敏感列表漏掉块内读取信号的样本（如 always @(cur) 却读取 pre/isValid）。

    完整覆盖块内读取信号的显式敏感列表（如 always @(state) 仅读 state）会被放行。
    """
    rule_id = "E13_incomplete_comb_sens"
    c = _ensure_ctx(record, ctx)
    macros = set(_RE_DEFINE_MACRO.findall(c.ac_code))

    for mod_idx, mod in enumerate(c.modules):
        # 收集当前模块内的常量（parameter/localparam）、宏名与 function 名，避免误判为信号
        const_names = set(macros)
        for m in _RE_PARAM_DECL.finditer(mod):
            for part in m.group(1).split(","):
                if "=" in part:
                    lhs = part.split("=")[0].strip()
                    toks = _RE_IDENT.findall(lhs)
                    if toks:
                        const_names.add(toks[-1])
        const_names.update(_RE_FUNC_DECL.findall(mod))

        blks = c.module_always[mod_idx]
        blks_assigns = c.module_always_assigns[mod_idx]
        for blk, assigns in zip(blks, blks_assigns):
            if blk.is_sequential:
                continue
            sens = blk.sensitivity.strip()
            if not sens or "*" in sens:
                continue

            sens_clean = _RE_BASED_LIT_LOOSE.sub(" ", _RE_MACRO_REF.sub(" ", sens))
            sens_vars = {
                w
                for w in _RE_IDENT.findall(sens_clean)
                if w not in _VERILOG_KEYWORDS and w != "or"
            }

            lhs_vars: set[str] = set()
            for_vars: set[str] = set()
            for a in assigns:
                for_vars.update(a.for_vars)
                for tgt in a.lhs_targets:
                    lhs_vars.add(tgt[0] if isinstance(tgt, tuple) else tgt)

            body_masked = _RE_BASED_LIT_LOOSE.sub(" ", _RE_MACRO_REF.sub(" ", blk.body))
            body_masked = re.sub(r"\$[A-Za-z_][A-Za-z0-9_$]*", " ", body_masked)
            # 识别过程连续赋值 `assign lhs = rhs;` 中的 lhs，避免将其误算为读取信号
            for am in re.finditer(
                r"\bassign\s+([A-Za-z_][A-Za-z0-9_$]*)\s*=", body_masked
            ):
                lhs_vars.add(am.group(1))

            read_vars: set[str] = set()
            for ln in body_masked.splitlines():
                s = ln.strip()
                if not s:
                    continue
                # 若整行为简单赋值语句，仅扫描右值及左值下标表达式
                m_simple = re.match(
                    r"^(?:assign\s+)?([A-Za-z_][A-Za-z0-9_$]*(?:\s*\[[^\]]+\])?)\s*=(?!=)([\s\S]*)$",
                    s,
                )
                if m_simple:
                    lhs_part, rhs_part = m_simple.group(1), m_simple.group(2)
                    scan_str = rhs_part + " " + " ".join(re.findall(r"\[([^\]]+)\]", lhs_part))
                else:
                    scan_str = s
                for w in _RE_IDENT.findall(scan_str):
                    if w in _VERILOG_KEYWORDS or w in const_names or w in for_vars:
                        continue
                    read_vars.add(w)

            # 保守策略：仅要求块内纯外部读取信号（非本块赋值目标）必须出现在敏感列表中
            external_reads = read_vars - lhs_vars
            missing = sorted(external_reads - sens_vars)
            if missing:
                return (
                    False,
                    rule_id,
                    f"显式组合敏感列表 always @{sens} 漏掉块内读取信号：{', '.join(missing[:6])}",
                )
    return True, rule_id, ""


# ---------------------------------------------------------------------------
# 规则注册表与全量评估入口
# ---------------------------------------------------------------------------

RuleFunc = Callable[[dict[str, Any], EvalContext | None], RuleResult]

ALL_RULES: tuple[tuple[str, RuleFunc], ...] = (
    ("E01_empty_feedback", check_e01_empty_feedback),
    ("E02_zero_sem_diff", check_e02_zero_sem_diff),
    ("E03_edit_budget", check_e03_edit_budget),
    ("E04_nonsynth_ops", check_e04_nonsynth_ops),
    ("E05_seq_blocking", check_e05_seq_blocking),
    ("E06_comb_nonblocking", check_e06_comb_nonblocking),
    ("E07_multi_driver", check_e07_multi_driver),
    ("E08_assign_self_loop", check_e08_assign_self_loop),
    ("E09_ac_debug_or_hardcode", check_e09_ac_debug_or_hardcode),
)

POST_AUDIT_RULES: tuple[tuple[str, RuleFunc], ...] = (
    ("E10_comb_initial", check_e10_comb_initial),
    ("E11_sv_nonstandard_ops", check_e11_sv_nonstandard_ops),
    ("E12_literal_overflow", check_e12_literal_overflow),
    ("E13_incomplete_comb_sens", check_e13_incomplete_comb_sens),
)

ALL_RULES_V2: tuple[tuple[str, RuleFunc], ...] = ALL_RULES + POST_AUDIT_RULES


def _run_rule_set(
    record: dict[str, Any], rules: tuple[tuple[str, RuleFunc], ...]
) -> dict[str, Any]:
    """对单条样本不短路地运行指定规则集合，返回统一结构。"""
    ctx = build_eval_context(record)
    results: list[RuleResult] = []
    failed_rules: list[str] = []
    reasons: dict[str, str] = {}

    for _, fn in rules:
        passed, rule_id, reason = fn(record, ctx)
        results.append((passed, rule_id, reason))
        if not passed:
            failed_rules.append(rule_id)
            reasons[rule_id] = reason

    return {
        "passed": len(failed_rules) == 0,
        "failed_rules": failed_rules,
        "reasons": reasons,
        "results": results,
        "metrics": ctx.metrics,
    }


def evaluate_record(record: dict[str, Any]) -> dict[str, Any]:
    """对单条样本全量执行第一轮 E01–E09 共 9 条规则（不短路），保持向后兼容。"""
    return _run_rule_set(record, ALL_RULES)


def evaluate_post_audit_rules(record: dict[str, Any]) -> dict[str, Any]:
    """对单条样本全量执行第四步人工审查后新增的 E10–E13 共 4 条规则（不短路）。"""
    return _run_rule_set(record, POST_AUDIT_RULES)


def evaluate_record_v2(record: dict[str, Any]) -> dict[str, Any]:
    """对单条样本全量执行 E01–E13 共 13 条完整代码规则（不短路）。"""
    return _run_rule_set(record, ALL_RULES_V2)
