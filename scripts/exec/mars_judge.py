#!/usr/bin/env python3
"""MARS (MIPS 汇编) 本地可执行评测内核（Execute Pipeline）。

设计目标：
  1. 与 `verilog_judge.py` 保持一致的无状态接口（`MarsTestcaseStore` + `judge_single_tc` + `judge_all_tcs`），
     供 Stage 2、后续评测脚本直接复用；
  2. 严格对齐北航计组 OJ 线上 MARS 判题口径：
     - 内存模型：`mc CompactDataAtZero`（无延迟槽，无 `sm` 入口跳转）；
     - 汇编错与运行错统一归类为 `RE`（`tc_result=2`），指令数超限归类为 `TLE`（`tc_result=4`）；
     - 输出比对统一做 `\r\n -> \n` 归一化、逐行行尾 `rstrip()` 并忽略文末空行。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exec.verilog_judge import CODE_TO_ERROR_TYPE, ERROR_TYPE_TO_CODE, JudgeResult

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARS_JAR = REPO_ROOT / "evaluate" / "Mars" / "Mars.jar"

# 路径清洗与不可见控制字符转义（与 Stage 1 规范一致）
_ABS_ASM_PATH_RE = re.compile(r"(?:/[^\s:'\"`]+/)*solution\.asm")
_TMP_DIR_RE = re.compile(r"(?:/var/folders|/tmp|/private/tmp)/[^\s:'\"`]+/")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

MAX_FEEDBACK_LINES = 10
MAX_FEEDBACK_CHARS = 800


@dataclass(frozen=True)
class MarsTestcaseSpec:
    """单个官方 MARS 测试点的只读运行规格（内存缓存输入与标答）。"""

    problem_id: int
    tc_id: int
    tc_name: str
    input_text: str
    expected_text: str
    instr_limit: int = 100000
    timeout_sec: int = 8


def normalize_mars_output(text: str) -> str:
    """规范化 MARS 标准输出：统一换行符、剥离每行尾随空白与文末空行。"""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in norm.splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _escape_ctrl(text: str) -> str:
    """将不可见 ASCII 控制符转义为可读 `\\xHH`，避免破坏反馈线索。"""
    return _CTRL_CHAR_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", text)


def _clean_mars_stderr(raw_stderr: str) -> tuple[str, bool]:
    """清洗 MARS 汇编/运行报错：剥离临时目录路径并按前 10 行 / 800 字符截断。"""
    text = raw_stderr.replace("\r\n", "\n").replace("\r", "\n")
    text = _ABS_ASM_PATH_RE.sub("solution.asm", text)
    text = _TMP_DIR_RE.sub("", text)
    text = _escape_ctrl(text)

    # 过滤无诊断价值的固定收尾提示行
    lines: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("Processing terminated due to errors"):
            continue
        lines.append(ln.rstrip())

    if not lines:
        return "Runtime or assemble error.", False

    truncated = False
    if len(lines) > MAX_FEEDBACK_LINES:
        lines = lines[:MAX_FEEDBACK_LINES]
        truncated = True
    out = "\n".join(lines)
    if len(out) > MAX_FEEDBACK_CHARS:
        out = out[: MAX_FEEDBACK_CHARS - 16].rstrip()
        # 避免切碎末尾的 \xHH 转义序列
        out = re.sub(r"\\x[0-9a-fA-F]?$", "", out)
        out = out + " ... (truncated)"
        truncated = True
    elif truncated:
        out = out + "\n... (truncated)"
    return out, truncated


def _format_wa_comment(actual: str, expected: str) -> tuple[str, str]:
    """生成与北航计组 OJ 同源的 MARS WA 报错模板与错误签名。"""
    if not actual:
        return "We got no valid output.", "wa_no_output"

    act_lines = actual.split("\n")
    exp_lines = expected.split("\n")
    n_min = min(len(act_lines), len(exp_lines))
    for i in range(n_min):
        if act_lines[i] != exp_lines[i]:
            a = _escape_ctrl(act_lines[i])[:120]
            e = _escape_ctrl(exp_lines[i])[:120]
            return f"Wrong answer:We got '{a}' when we expected '{e}'.", "wa_value_mismatch"

    if len(act_lines) < len(exp_lines):
        e = _escape_ctrl(exp_lines[n_min])[:120]
        return (
            f"Wrong answer:We got '' when we expected '{e}'. Your outputs are fewer than the standard answer.",
            "wa_too_few",
        )
    a = _escape_ctrl(act_lines[n_min])[:120]
    return (
        f"Wrong answer:We got '{a}' when we expected ''. Your outputs are more than the standard answer.",
        "wa_too_many",
    )


def _decode_bytes(data: bytes) -> str:
    """容错解码测试点内文本文件。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_zip_text(zf: zipfile.ZipFile, suffix: str) -> str:
    """从测试点 zip 中读取指定后缀的文本文件内容（跳过 __MACOSX）。"""
    for name in zf.namelist():
        if "__MACOSX" in name or name.endswith("/"):
            continue
        if Path(name).name.lower() == suffix:
            return _decode_bytes(zf.read(name))
    return ""


class MarsTestcaseStore:
    """一次性加载全部目标 MARS 官方测试点到内存（支持上下文管理器，兼容多进程只读共享）。"""

    def __init__(
        self,
        problems_json: Path,
        testcases_dir: Path,
        problem_ids: set[int] | None = None,
    ) -> None:
        self.problems_json = problems_json
        self.testcases_dir = testcases_dir
        self.problem_ids = problem_ids
        self.specs_by_pid: dict[int, list[MarsTestcaseSpec]] = {}

    def __enter__(self) -> dict[int, list[MarsTestcaseSpec]]:
        problems = json.loads(self.problems_json.read_text(encoding="utf-8"))
        for prob in problems:
            pid = int(prob["id"])
            if self.problem_ids is not None and pid not in self.problem_ids:
                continue
            tc_dir = self.testcases_dir / str(pid)
            if not tc_dir.exists():
                continue

            specs: list[MarsTestcaseSpec] = []
            for tc in prob.get("testcases", []):
                tc_id = int(tc["id"])
                zips = sorted(tc_dir.glob(f"{tc_id}_*.zip"))
                if not zips:
                    continue

                jp = tc.get("judge_parameter") or {}
                if isinstance(jp, str):
                    try:
                        jp = json.loads(jp)
                    except json.JSONDecodeError:
                        jp = {}
                uni = jp.get("universal", {}) if isinstance(jp, dict) else {}
                instr_limit = int(uni.get("instr_limit") or 100000)
                # Mars.jar 已原生强制 instr_limit 步数上限，墙钟超时仅作防卡死兜底（放宽至 12–25s 防负载/休眠假超时）
                timeout_sec = min(25, max(12, instr_limit // 2_000_000 + 10))

                with zipfile.ZipFile(zips[0], "r") as zf:
                    inp_text = _extract_zip_text(zf, "input.txt")
                    std_raw = _extract_zip_text(zf, "standard.txt")

                specs.append(
                    MarsTestcaseSpec(
                        problem_id=pid,
                        tc_id=tc_id,
                        tc_name=str(tc.get("name") or f"tc_{tc_id}"),
                        input_text=inp_text.replace("\r\n", "\n").replace("\r", "\n"),
                        expected_text=normalize_mars_output(std_raw),
                        instr_limit=instr_limit,
                        timeout_sec=timeout_sec,
                    )
                )
            if specs:
                self.specs_by_pid[pid] = specs
        return self.specs_by_pid

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.specs_by_pid.clear()


def judge_single_tc(
    code: str,
    tc: MarsTestcaseSpec,
    *,
    mars_jar: Path = DEFAULT_MARS_JAR,
) -> JudgeResult:
    """使用课程版 Mars.jar 在单个官方测试点上执行 MIPS 汇编并比对输出。"""
    with tempfile.TemporaryDirectory(prefix="mjudge_") as td:
        asm_path = os.path.join(td, "solution.asm")
        with open(asm_path, "w", encoding="utf-8") as f:
            f.write(code)

        cmd = [
            "java",
            "-jar",
            str(mars_jar),
            "nc",
            "me",
            "ae1",
            "se2",
            "mc",
            "CompactDataAtZero",
            str(tc.instr_limit),
            asm_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=tc.input_text,
                text=True,
                capture_output=True,
                timeout=tc.timeout_sec,
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return JudgeResult(
                passed=False,
                error_type="TLE",
                tc_result=ERROR_TYPE_TO_CODE["TLE"],
                tc_id=tc.tc_id,
                comment="Maximum step limit reached. Please check the requirements again.",
                error_sig="tle_wall_clock",
                verified_tcs=1,
            )

        stderr = proc.stderr or ""
        stdout = proc.stdout or ""

        # 1. 指令步数超限（Mars.jar 在步数超限时退出码仍可能为 0，须优先检测 stderr）
        if "maximum step limit" in stderr.lower():
            return JudgeResult(
                passed=False,
                error_type="TLE",
                tc_result=ERROR_TYPE_TO_CODE["TLE"],
                tc_id=tc.tc_id,
                comment="Maximum step limit reached. Please check the requirements again.",
                raw_stderr=stderr,
                error_sig="tle_step_limit",
                verified_tcs=1,
            )

        # 2. 汇编错误（ae1）或运行期异常（se2），统一按 OJ 口径归为 RE (code=2)
        if proc.returncode != 0:
            clean_err, truncated = _clean_mars_stderr(stderr)
            sig = "re_assemble" if proc.returncode == 1 else "re_runtime"
            return JudgeResult(
                passed=False,
                error_type="RE",
                tc_result=ERROR_TYPE_TO_CODE["RE"],
                tc_id=tc.tc_id,
                comment=clean_err,
                raw_stderr=stderr,
                ce_truncated=truncated,
                error_sig=sig,
                verified_tcs=1,
            )

        # 3. 空白容错输出比对
        actual = normalize_mars_output(stdout)
        if actual == tc.expected_text:
            return JudgeResult(
                passed=True,
                error_type="PASS",
                tc_result=ERROR_TYPE_TO_CODE["PASS"],
                tc_id=tc.tc_id,
                verified_tcs=1,
            )

        comment, sig = _format_wa_comment(actual, tc.expected_text)
        return JudgeResult(
            passed=False,
            error_type="WA",
            tc_result=ERROR_TYPE_TO_CODE["WA"],
            tc_id=tc.tc_id,
            comment=comment,
            raw_stderr=stderr,
            error_sig=sig,
            verified_tcs=1,
        )


def judge_all_tcs(
    code: str,
    problem_tcs: list[MarsTestcaseSpec],
    *,
    priority_tc_id: int | None = None,
    mars_jar: Path = DEFAULT_MARS_JAR,
) -> JudgeResult:
    """在题目全部官方 MARS 测试点上依次判题，遇首个失败立即短路返回。"""
    ordered = list(problem_tcs)
    if priority_tc_id is not None:
        ordered.sort(key=lambda t: (0 if t.tc_id == priority_tc_id else 1, t.tc_id))

    verified = 0
    for tc in ordered:
        res = judge_single_tc(code, tc, mars_jar=mars_jar)
        verified += 1
        if not res.passed:
            res.verified_tcs = verified
            return res

    return JudgeResult(
        passed=True,
        error_type="PASS",
        tc_result=ERROR_TYPE_TO_CODE["PASS"],
        tc_id=ordered[-1].tc_id if ordered else -1,
        verified_tcs=verified,
    )


def strip_mars_comments(code: str) -> str:
    """移除 MARS 行注释（#...），仅用于极短空壳初筛。"""
    return re.sub(r"#[^\n]*", "", code)
