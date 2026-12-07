#!/usr/bin/env python3
"""Verilog 本地可执行评测内核（Execute Pipeline）。

设计目标：
  1. 无状态、可复用的单测试点与全测试点判题接口，供 Stage 2、Stage 2.5、
     Stage 4（Leave-One-Hunk-Out）与最终 SFT 评测共用；
  2. 测试点一次性预解压与预解析缓存，支持多进程并发且零拷贝、零学生文件污染；
  3. 与北航计组 OJ 线上判定口径对齐：语法禁令预检 -> iverilog 编译 -> vvp 仿真
     -> output_regex 提取比对 -> 线上同源 WA/CE 报错生成。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 判题结果语义与数字码双向映射（与 Stage 1 及原始 OJ 一致）
ERROR_TYPE_TO_CODE: dict[str, int] = {
    "PASS": 0,
    "WA": 1,
    "RE": 2,
    "TLE": 4,
    "CONSTRAINT": 5,
    "CE": 6,
    "PARSE": 7,
}
CODE_TO_ERROR_TYPE: dict[int, str] = {v: k for k, v in ERROR_TYPE_TO_CODE.items()}

# Verilog 关键字集合，用于从 tb.v 中准确识别 UUT 模块例化名
_VERILOG_KEYWORDS = {
    "module", "endmodule", "input", "output", "inout", "wire", "reg", "integer",
    "parameter", "localparam", "assign", "always", "initial", "begin", "end",
    "if", "else", "case", "casex", "casez", "endcase", "for", "while", "repeat",
    "forever", "function", "endfunction", "task", "endtask", "generate",
    "endgenerate", "genvar", "and", "or", "not", "nand", "nor", "xor", "xnor",
    "buf", "bufif0", "bufif1", "notif0", "notif1", "posedge", "negedge", "real",
    "realtime", "time", "signed", "unsigned", "wait", "fork", "join", "disable",
    "defparam", "specify", "endspecify", "event", "supply0", "supply1", "tri",
}

# 用于规范化输出空白、识别 X/Z 不定态与清理临时路径
_WS_RE = re.compile(r"\s+")
_XZ_RE = re.compile(r"(?:^|[^0-9a-zA-Z_])[xXzZ]+(?:$|[^0-9a-zA-Z_])")
_ABS_FILE_RE = re.compile(r"(?:/[^\s:'\"`]+/)*(solution\.v|tb\.v|_stop\.v)")
_TMP_DIR_RE = re.compile(r"(?:/var/folders|/tmp|/private/tmp)/[^\s:'\"`]+/")
_PORT_WIDTH_WARN_RE = re.compile(r"tb\.v:\d+:\s*warning:\s*Port\s+\d+\s+\([^)]+\)\s+of\s+module\s+\S+\s+expects\s+\d+\s+bit\(s\),\s+given\s+\d+")


@dataclass(frozen=True)
class TestcaseSpec:
    """单个官方 Verilog 测试点的只读运行规格。"""

    problem_id: int
    tc_id: int
    tc_name: str
    tc_dir: str
    tb_path: str
    stop_path: str
    top_module: str
    uut_module: str
    sim_ns: int
    output_regex_str: str
    expected_outputs: tuple[str, ...]
    match_regexes: tuple[tuple[str, str], ...] = ()
    forbidden_tokens: tuple[str, ...] = ()


@dataclass
class JudgeResult:
    """单次（或全量）测试点判定结果。"""

    passed: bool
    error_type: str  # PASS / WA / CE / TLE / RE / CONSTRAINT
    tc_result: int
    tc_id: int
    comment: str = ""
    raw_stderr: str = ""
    ce_truncated: bool = False
    error_sig: str = ""
    verified_tcs: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def strip_verilog_comments(code: str) -> str:
    """移除 Verilog 块注释与行注释（仅用于结构分析，不修改原代码）。"""
    no_blk = re.sub(r"/\*[\s\S]*?\*/", " ", code)
    return re.sub(r"//[^\n]*", "", no_blk)


def extract_declared_modules(code: str) -> list[str]:
    """提取源码（去注释后）中声明的全部 module 名称。"""
    clean = strip_verilog_comments(code)
    return re.findall(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)\b", clean)


def parse_uut_module_from_tb(tb_code: str, top_module: str = "") -> str:
    """从官方 tb.v 解析被测顶层模块名（UUT）。"""
    clean = strip_verilog_comments(tb_code)
    # 优先在 top_module 定义体内查找例化，避免多模块 tb 干扰
    body = clean
    if top_module:
        m = re.search(
            rf"\bmodule\s+{re.escape(top_module)}\b[\s\S]*?\bendmodule\b",
            clean,
        )
        if m:
            body = m.group(0)

    # 匹配 `<mod_name> [#(...)] <inst_name> (` 形式的模块例化：
    # 要求模块名与实例名之间必须有空白或 #(...)，且模块名前不能紧跟 $（排除 $display 等系统任务）
    inst_re = re.compile(
        r"(?<![\$\w.])([A-Za-z_][A-Za-z0-9_$]*)\s*(?:#\s*\([^;]*?\)\s*|\s+)([A-Za-z_][A-Za-z0-9_$]*)\s*\("
    )
    for m in inst_re.finditer(body):
        mod_name, inst_name = m.group(1), m.group(2)
        if mod_name.lower() in _VERILOG_KEYWORDS or inst_name.lower() in _VERILOG_KEYWORDS:
            continue
        if mod_name == top_module:
            continue
        return mod_name
    return ""


def parse_sim_time_ns(sim_time_str: Any, default_ns: int = 10000) -> int:
    """将 judge_parameter.universal.simulating_time（如 '1000ns'）解析为纳秒整数。"""
    if not sim_time_str:
        return default_ns
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$", str(sim_time_str))
    if not m:
        return default_ns
    val = float(m.group(1))
    unit = (m.group(2) or "ns").lower()
    scale = {"ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}.get(unit, 1.0)
    ns = int(round(val * scale))
    return max(1, ns)


def _patch_tb_decl_order(tb_text: str) -> str:
    """修正极少数官方 tb.v（如 pid=400/401）中 wire 声明晚于 always 引用的顺序问题。

    Xilinx ISim 允许模块内先引用后声明，而 iverilog -g2005 严格要求先声明后引用。
    本函数仅在临时解压目录的 tb.v 副本上将此类 wire 声明提前至首个 always 之前，
    不改动任何原始测试点 zip，也不改变仿真语义。
    """
    m_always = re.search(r"(?m)^[ \t]*always\b", tb_text)
    if not m_always:
        return tb_text
    after = tb_text[m_always.start() :]
    moved: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        decl_line = m.group(0)
        names = re.findall(r"\b([A-Za-z_]\w*)\b", re.sub(r"\[[^\]]+\]", "", decl_line))
        names = [n for n in names if n not in ("wire", "signed")]
        before_decl = after[: m.start()]
        if any(re.search(rf"\b{re.escape(n)}\b", before_decl) for n in names):
            moved.append(decl_line)
            return ""
        return decl_line

    new_after = re.sub(r"(?m)^[ \t]*wire\b[^\n;]+;[ \t]*\r?\n?", _collect, after)
    if not moved:
        return tb_text
    return tb_text[: m_always.start()] + "".join(moved) + new_after


def normalize_output_items(text: str, regex: re.Pattern[str]) -> list[str]:
    """按官方 output_regex 提取有效输出片段并归一化内部与首尾空白。"""
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [_WS_RE.sub(" ", item.strip()) for item in regex.findall(norm_text)]


def format_wa_comment(actual: list[str], expected: list[str]) -> tuple[str, str]:
    """按北航计组 OJ 线上原生模板生成 WA 反馈与简短诊断签名。"""
    n_act = len(actual)
    n_exp = len(expected)
    if n_act == 0:
        return "We got no valid output.", "wa_no_output"

    for a, e in zip(actual, expected):
        if a != e:
            msg = f"Wrong answer:We got '{a}' when we expected '{e}'. Total valid output(s): {n_act}."
            sig = "wa_has_xz" if _XZ_RE.search(a) else "wa_value_mismatch"
            return msg, sig

    if n_act < n_exp:
        exp_next = expected[n_act]
        msg = (
            f"Wrong answer:We got '' when we expected '{exp_next}'. "
            f"Your outputs are fewer than the standard answer. Total valid output(s): {n_act}."
        )
        return msg, "wa_fewer_outputs"

    msg = f"Your outputs are more than the standard answer. Total valid output(s): {n_act}."
    return msg, "wa_more_outputs"


def format_ce_stderr(
    raw_stderr: str,
    max_lines: int = 10,
    max_chars: int = 800,
) -> tuple[str, bool]:
    """清洗、提纯并截断 iverilog 编译错误，供 SFT 训练与审计使用。

    处理顺序：
      1. 规范化临时绝对路径为 solution.v / tb.v，清理其余临时目录前缀并屏蔽内部 _stop.v；
      2. 过滤编译失败时的无关 warning 行及其延续行（含 `     :` 与 `...:`）与无信息汇总尾行；
      3. 按 max_lines / max_chars 截断并标记是否发生截断。
    """
    text = raw_stderr.replace("\r\n", "\n").replace("\r", "\n")
    norm_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _ABS_FILE_RE.sub(r"\1", raw_line)
        line = _TMP_DIR_RE.sub("", line).rstrip()
        if not line or "_stop.v" in line:
            continue
        norm_lines.append(line)

    # 先提纯：剔除 warning 及其缩进/省略延续行，以及纯计数汇总尾行
    error_lines: list[str] = []
    skip_continuation = False
    for line in norm_lines:
        low = line.lower()
        is_continuation = bool(re.match(r"^(?:[^:]+:\d+:)?(?:\s+|\s*\.\.\.):\s", line))
        if "warning:" in low:
            skip_continuation = True
            continue
        if is_continuation and skip_continuation:
            continue
        skip_continuation = False
        if re.match(r"^\d+\s+error\(s\)\s+during\s+elaboration\.?$", low):
            continue
        error_lines.append(line)

    # 若提纯后为空（极少见），回退为路径规范化后的原始行
    chosen = error_lines if error_lines else norm_lines
    if not chosen:
        return "Compilation error.", False

    truncated = False
    if len(chosen) > max_lines:
        chosen = chosen[:max_lines]
        truncated = True

    joined = "\n".join(chosen)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip()
        truncated = True

    if truncated:
        joined = joined + "\n... (truncated)"
    return joined, truncated


def classify_ce_signature(ce_text: str) -> str:
    """将 iverilog 编译错误归纳为粗粒度错误签名，便于仿真器一致性审计。"""
    low = ce_text.lower()
    if "has already been declared in this scope" in low:
        return "ce_redeclared_in_scope"
    if "unknown module type" in low or "unable to bind" in low:
        return "ce_unknown_module_or_signal"
    if "unable to find the root module" in low:
        return "ce_missing_top_module"
    if "is not a valid l-value" in low or "cannot be driven by primitives or continuous assignment" in low:
        return "ce_invalid_lvalue_reg_wire"
    if "syntax error" in low:
        return "ce_syntax_error"
    if "was not declared" in low or "not declared" in low:
        return "ce_undeclared_identifier"
    if "port" in low and ("does not exist" in low or "too many" in low or "mismatch" in low):
        return "ce_port_mismatch"
    if "timescale" in low:
        return "ce_timescale_error"
    if "sorry:" in low:
        return "ce_iverilog_unsupported_sorry"
    if "timeout" in low:
        return "ce_compile_timeout"
    return "ce_other"


def check_constraints(code: str, tc: TestcaseSpec) -> tuple[bool, str]:
    """对源码全文检查 match_regexes 与 forbidden.txt 约束禁令。

    返回 (violated, suggestion_msg)。
    """
    for pat_str, suggestion in tc.match_regexes:
        if re.search(pat_str, code):
            return True, suggestion or f"Forbidden pattern matched: {pat_str}"
    for tok in tc.forbidden_tokens:
        if tok and tok in code:
            return True, f"Please do NOT use forbidden token: {tok}"
    return False, ""


def judge_single_tc(
    code: str,
    tc: TestcaseSpec,
    compile_timeout: float = 10.0,
    sim_timeout: float = 5.0,
    dialect_flag: str = "-g2005",
) -> JudgeResult:
    """在单个官方测试点上完整执行：约束检查 -> 编译 -> 仿真 -> 输出比对。"""
    # 1. 语法禁令预检（CONSTRAINT）
    violated, suggestion = check_constraints(code, tc)
    if violated:
        return JudgeResult(
            passed=False,
            error_type="CONSTRAINT",
            tc_result=ERROR_TYPE_TO_CODE["CONSTRAINT"],
            tc_id=tc.tc_id,
            comment=suggestion,
            error_sig="constraint_violation",
            verified_tcs=1,
        )

    # 2. 独立临时目录仅写入学生代码 solution.v，与官方只读测试点目录物理隔离
    with tempfile.TemporaryDirectory(prefix="vjudge_") as tmp_str:
        sol_path = os.path.join(tmp_str, "solution.v")
        out_path = os.path.join(tmp_str, "sim.out")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code)

        # 文件顺序：tb.v -> solution.v -> _stop.v，防止学生 `default_nettype / `timescale 污染 tb.v
        cmd_compile = [
            "iverilog",
            dialect_flag,
            "-Wall",
            "-s",
            tc.top_module,
            "-s",
            "__sim_stop__",
            "-o",
            out_path,
            tc.tb_path,
            sol_path,
            tc.stop_path,
        ]
        try:
            comp = subprocess.run(
                cmd_compile,
                capture_output=True,
                text=True,
                timeout=compile_timeout,
            )
        except subprocess.TimeoutExpired:
            return JudgeResult(
                passed=False,
                error_type="CE",
                tc_result=ERROR_TYPE_TO_CODE["CE"],
                tc_id=tc.tc_id,
                comment="Compilation timeout.",
                error_sig="ce_compile_timeout",
                verified_tcs=1,
            )

        if comp.returncode != 0:
            raw_err = (comp.stderr or "") + ("\n" + comp.stdout if comp.stdout else "")
            ce_msg, ce_trunc = format_ce_stderr(raw_err)
            return JudgeResult(
                passed=False,
                error_type="CE",
                tc_result=ERROR_TYPE_TO_CODE["CE"],
                tc_id=tc.tc_id,
                comment=ce_msg,
                raw_stderr=raw_err[:2000],
                ce_truncated=ce_trunc,
                error_sig=classify_ce_signature(ce_msg),
                verified_tcs=1,
            )

        # 捕获 tb.v 与 UUT 端口位宽不匹配告警（用于审计 ISim 与 iverilog 端口填充差异）
        comp_stderr_norm = _ABS_FILE_RE.sub(r"\1", comp.stderr or "")
        has_port_width_warn = bool(_PORT_WIDTH_WARN_RE.search(comp_stderr_norm))

        # 3. 执行仿真：cwd 切至官方只读测试点目录以支持 $readmem / $fopen 读取 code.txt 等
        try:
            sim = subprocess.run(
                ["vvp", out_path],
                cwd=tc.tc_dir,
                capture_output=True,
                text=True,
                timeout=sim_timeout,
            )
        except subprocess.TimeoutExpired:
            return JudgeResult(
                passed=False,
                error_type="TLE",
                tc_result=ERROR_TYPE_TO_CODE["TLE"],
                tc_id=tc.tc_id,
                comment="Time limit exceeded.",
                error_sig="tle_wall_clock",
                verified_tcs=1,
            )

        if sim.returncode != 0:
            return JudgeResult(
                passed=False,
                error_type="RE",
                tc_result=ERROR_TYPE_TO_CODE["RE"],
                tc_id=tc.tc_id,
                comment="Runtime error.",
                raw_stderr=(sim.stderr or "")[:1000],
                error_sig="re_nonzero_exit",
                verified_tcs=1,
            )

        # 4. 正则提取与归一化输出比对（启用 re.MULTILINE 兼容如 pid=396 的 '^[0-9]\n'）
        # 同时兼容 ISim 与 iverilog 对 4-bit 有符号 %d 前导空格差异（如 pid=326 的 '[ ]+[-]?[0-9]+\n'）
        vvp_rx_str = tc.output_regex_str
        if vvp_rx_str.startswith("[ ]+"):
            vvp_rx_str = "[ ]*" + vvp_rx_str[4:]
        rx = re.compile(vvp_rx_str, re.MULTILINE)
        actual = normalize_output_items(sim.stdout or "", rx)
        expected = list(tc.expected_outputs)
        if actual == expected:
            return JudgeResult(
                passed=True,
                error_type="PASS",
                tc_result=ERROR_TYPE_TO_CODE["PASS"],
                tc_id=tc.tc_id,
                verified_tcs=1,
                extra={"port_width_warn": has_port_width_warn},
            )

        wa_msg, wa_sig = format_wa_comment(actual, expected)
        return JudgeResult(
            passed=False,
            error_type="WA",
            tc_result=ERROR_TYPE_TO_CODE["WA"],
            tc_id=tc.tc_id,
            comment=wa_msg,
            error_sig=wa_sig,
            verified_tcs=1,
            extra={
                "actual_count": len(actual),
                "expected_count": len(expected),
            },
        )


def judge_all_tcs(
    code: str,
    tcs: list[TestcaseSpec],
    priority_tc_id: int | None = None,
    compile_timeout: float = 10.0,
    sim_timeout: float = 5.0,
    dialect_flag: str = "-g2005",
) -> JudgeResult:
    """在题目全量官方测试点上顺序回放，命中首个 FAIL 即早停返回。"""
    if not tcs:
        return JudgeResult(
            passed=False,
            error_type="RE",
            tc_result=ERROR_TYPE_TO_CODE["RE"],
            tc_id=-1,
            comment="No official testcases found.",
            error_sig="no_testcases",
            verified_tcs=0,
        )

    ordered = list(tcs)
    if priority_tc_id is not None:
        ordered.sort(key=lambda t: (0 if t.tc_id == priority_tc_id else 1, t.tc_id))

    checked = 0
    any_port_width_warn = False
    for tc in ordered:
        res = judge_single_tc(
            code,
            tc,
            compile_timeout=compile_timeout,
            sim_timeout=sim_timeout,
            dialect_flag=dialect_flag,
        )
        checked += 1
        if res.extra.get("port_width_warn"):
            any_port_width_warn = True
        if not res.passed:
            res.verified_tcs = checked
            return res

    return JudgeResult(
        passed=True,
        error_type="PASS",
        tc_result=ERROR_TYPE_TO_CODE["PASS"],
        tc_id=ordered[-1].tc_id,
        verified_tcs=checked,
        extra={"port_width_warn": any_port_width_warn},
    )


class VerilogTestcaseStore:
    """官方 Verilog 测试点预解压与规格缓存管理器（支持 with 上下文自动清理）。"""

    def __init__(
        self,
        problems_json: Path,
        testcases_dir: Path,
        problem_ids: set[int] | None = None,
    ) -> None:
        self.problems_json = problems_json
        self.testcases_dir = testcases_dir
        self.problem_ids = problem_ids
        self.root_dir: Path | None = None
        self.specs_by_pid: dict[int, list[TestcaseSpec]] = {}

    def build(self) -> dict[int, list[TestcaseSpec]]:
        """一次性解压并解析所有目标题目的官方测试点。"""
        self.root_dir = Path(tempfile.mkdtemp(prefix="verilog_tc_cache_"))
        problems = json.loads(self.problems_json.read_text(encoding="utf-8"))

        for prob in problems:
            pid = int(prob.get("id") or prob.get("problem_id"))
            if self.problem_ids is not None and pid not in self.problem_ids:
                continue

            specs: list[TestcaseSpec] = []
            for tc in prob.get("testcases", []):
                tc_id = int(tc.get("id") or tc.get("testcase_id"))
                tc_name = str(tc.get("name", ""))
                jp = tc.get("judge_parameter") or {}
                if isinstance(jp, str):
                    jp = json.loads(jp)
                univ = jp.get("universal") or {}

                # 定位测试点 zip
                pid_dir = self.testcases_dir / str(pid)
                zips = sorted(pid_dir.glob(f"{tc_id}_*.zip"))
                if not zips:
                    continue

                tc_dir = self.root_dir / str(pid) / str(tc_id)
                tc_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zips[0]) as zf:
                    for name in zf.namelist():
                        if name.startswith("__MACOSX/") or name.endswith("/"):
                            continue
                        bn = os.path.basename(name)
                        if not bn:
                            continue
                        (tc_dir / bn).write_bytes(zf.read(name))

                tb_path = tc_dir / "tb.v"
                std_path = tc_dir / "standard.txt"
                if not tb_path.exists() or not std_path.exists():
                    continue

                tb_text = tb_path.read_text(encoding="utf-8", errors="ignore")
                patched_tb = _patch_tb_decl_order(tb_text)
                if patched_tb != tb_text:
                    tb_path.write_text(patched_tb, encoding="utf-8")
                    tb_text = patched_tb
                std_text = std_path.read_text(encoding="utf-8", errors="ignore")

                top_module = str(univ.get("top_module") or "tb").strip()
                uut_module = parse_uut_module_from_tb(tb_text, top_module)
                sim_ns = parse_sim_time_ns(univ.get("simulating_time"), default_ns=10000)

                # 预生成定时停止辅助模块 _stop.v（显式恢复 default_nettype 与 timescale）
                stop_path = tc_dir / "_stop.v"
                stop_path.write_text(
                    "`default_nettype wire\n"
                    "`timescale 1ns / 1ps\n"
                    "module __sim_stop__;\n"
                    f"    initial begin #{sim_ns}; #0; $finish(0); end\n"
                    "endmodule\n",
                    encoding="utf-8",
                )

                output_regex_str = str(univ.get("output_regex") or "")
                rx = re.compile(output_regex_str, re.MULTILINE)
                expected_outputs = tuple(normalize_output_items(std_text, rx))

                # 读取 match_regexes + suggestions
                raw_pats = univ.get("match_regexes") or []
                raw_sugs = univ.get("suggestions") or []
                match_regexes = tuple(
                    (str(pat), str(raw_sugs[i]) if i < len(raw_sugs) else "")
                    for i, pat in enumerate(raw_pats)
                )

                # 读取 forbidden.txt（若存在且未被 match_regexes 覆盖则兜底）
                forbidden_tokens: list[str] = []
                forb_path = tc_dir / "forbidden.txt"
                if forb_path.exists() and not match_regexes:
                    for ln in forb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        tok = ln.strip()
                        if tok:
                            forbidden_tokens.append(tok)

                specs.append(
                    TestcaseSpec(
                        problem_id=pid,
                        tc_id=tc_id,
                        tc_name=tc_name,
                        tc_dir=str(tc_dir),
                        tb_path=str(tb_path),
                        stop_path=str(stop_path),
                        top_module=top_module,
                        uut_module=uut_module,
                        sim_ns=sim_ns,
                        output_regex_str=output_regex_str,
                        expected_outputs=expected_outputs,
                        match_regexes=match_regexes,
                        forbidden_tokens=tuple(forbidden_tokens),
                    )
                )

            if specs:
                self.specs_by_pid[pid] = specs

        return self.specs_by_pid

    def cleanup(self) -> None:
        """清理预解压临时目录。"""
        if self.root_dir and self.root_dir.exists():
            shutil.rmtree(self.root_dir, ignore_errors=True)
            self.root_dir = None

    def __enter__(self) -> dict[int, list[TestcaseSpec]]:
        return self.build()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()
