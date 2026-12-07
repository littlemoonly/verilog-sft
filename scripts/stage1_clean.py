#!/usr/bin/env python3
"""Stage 1 数据清洗脚本：编码统一、模板头剥离、文本规范化与 PII 脱敏。

输入：
  data/verilog/{pairs.jsonl, files/...}
  data/mars/{pairs.jsonl, files/...}

输出：
  data/cleaned/cache/s1_normalized.jsonl
  data/cleaned/audit/s1_audit.{json,md}
  data/cleaned/cleaning_report.{json,md}
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path

from audit_utils import StageAudit

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "cleaned" / "cache"
OUT_JSONL = CACHE_DIR / "s1_normalized.jsonl"
DEDUP_MAP_PATH = DATA_DIR / "cleaned" / "problem_dedup_map.json"


def load_problem_dedup_map() -> dict[str, dict[str, str]]:
    """加载重复题物理归并映射表，返回 `{domain: {raw_pid_str: canonical_pid_str}}`。"""
    if not DEDUP_MAP_PATH.exists():
        return {"verilog": {}, "mars": {}}
    raw = json.loads(DEDUP_MAP_PATH.read_text(encoding="utf-8"))
    alias_map = raw.get("alias_to_canonical", {})
    return {
        "verilog": {str(k): str(v) for k, v in alias_map.get("verilog", {}).items()},
        "mars": {str(k): str(v) for k, v in alias_map.get("mars", {}).items()},
    }

# 判题结果码映射（8 与 None 为无效样本，直接过滤）
ERROR_TYPE_MAP = {
    1: "WA",
    2: "RE",
    4: "TLE",
    5: "CONSTRAINT",
    6: "CE",
    7: "PARSE",
}

# ISE 模板头典型字段特征（兼容学生删掉冒号的变体）
ISE_FIELD_RE = re.compile(
    r"^\s*//\s*(?:Company|Engineer|Create Date|Design Name|Module Name|"
    r"Project Name|Target Devices|Tool versions|Description|Dependencies|"
    r"Revision|Additional Comments)(?:\s*:|\s*$|\s+\S)|"
    r"^\s*//\s*Revision\s+0\.01\s*-\s*File Created",
    re.IGNORECASE,
)
# ISE 分隔线：行内包含连续 10 个及以上斜杠（兼容学生误敲 1-2 个字符的情况）
ISE_SEP_RE = re.compile(r"^\s*//.*[/]{10,}.*$")

# 评测机绝对路径与用户名脱敏规则（同时兼容反斜杠转义路径 \/opt\/...）
ESCAPED_GRADER_RE = re.compile(r"\\(?=[/.])")
GRADER_TESTFILE_RE = re.compile(r"/opt/application/Grader/testfiles/[^/\s'\"]+/[^/\s'\":]+")
GRADER_TESTCASE_RE = re.compile(r"/opt/application/Grader/testcases/[^/\s'\"]+/([^/\s'\":]+)")
GRADER_ANY_RE = re.compile(r"/opt/application/Grader[^\s'\":]*")
GENERIC_ABS_PATH_RE = re.compile(r"(?:/tmp|/home|/var|/root|/opt)/[^\s'\":]+")

# 线上 Hint 模块异常拼接的单字换行无效提示（"Problem ID not supported"）
BROKEN_HINT_RE = re.compile(r"\n?Hint:\s*(?:[^\n]\n){5,}[^\n]?\s*$")
# 反馈中的不可见控制字符（保留 \n 与 \t）；清洗时转义为可见 \xHH 占位以保留诊断线索
CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# PII 脱敏规则：邮箱与带明确身份语境锚点的 8 位学号（仅用于注释区）
# 裸 8 位数字在 Verilog 注释中会 100% 误杀技术常数（如 2^24=16777216）、URL ID 与 CPU 8 位样例值；
# 评测机路径中的学号已由 GRADER_TESTFILE_RE 精准覆盖，此处仅拦截显式身份语境下的学号
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
STUDENT_ID_CTX_RE = re.compile(
    r"((?:学号|student[\s_-]*id|stu[\s_-]*id|author|engineer)\s*[:：=]?\s*|(?<![A-Za-z0-9_])id\s*[:：=]\s*)"
    r"((?:1\d|2\d|4\d)\d{6})(?![0-9a-fA-F_])",
    re.IGNORECASE,
)

# Verilog / MARS 词法切片：跳过字符串字面量，仅对注释区做 PII 脱敏
VERILOG_TOKEN_RE = re.compile(r'("(?:\\.|[^"\\])*")|(//[^\n]*)|(/\*[\s\S]*?\*/)')
MARS_TOKEN_RE = re.compile(r'("(?:\\.|[^"\\])*")|(#[^\n]*)')

# 验收检查用：检测残留 HTML 实体与可疑路径
HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|lt|gt|quot|amp|apos);")


def decode_and_normalize(raw: bytes) -> tuple[str | None, str]:
    """按 utf-8-sig -> utf-8 -> gb18030 顺序解码，统一换行为 \\n，含空字节则丢弃。"""
    if b"\x00" in raw:
        return None, "binary_nul"
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            return text.replace("\r\n", "\n").replace("\r", "\n"), enc
        except UnicodeDecodeError:
            continue
    return None, "decode_failed"


def strip_ise_headers(code: str) -> tuple[str, int]:
    """精准剥离 Verilog 中的 Xilinx ISE 自动生成文件头注释块，保留学生注释与 `timescale。"""
    lines = code.split("\n")
    n = len(lines)
    remove_mask = [False] * n
    removed_blocks = 0

    i = 0
    while i < n:
        if not lines[i].lstrip().startswith("//"):
            i += 1
            continue
        start = i
        while i < n and lines[i].lstrip().startswith("//"):
            i += 1
        end = i

        field_idxs = [k for k in range(start, end) if ISE_FIELD_RE.match(lines[k])]
        sep_idxs = [k for k in range(start, end) if ISE_SEP_RE.match(lines[k])]
        # 常规情况需命中 >= 2 个模板字段；若被上下分隔线夹住，命中 1 个字段（如仅留 // Engineer: xxx）也视为模板头
        is_wrapped_single = (
            len(field_idxs) == 1
            and len(sep_idxs) >= 2
            and sep_idxs[0] < field_idxs[0] < sep_idxs[-1]
        )
        if len(field_idxs) < 2 and not is_wrapped_single:
            continue

        # 确定模板头起止边界，避免误删紧贴在模板头前/后的学生注释
        first_field, last_field = field_idxs[0], field_idxs[-1]
        block_start = first_field
        for k in range(first_field - 1, start - 1, -1):
            if ISE_SEP_RE.match(lines[k]):
                block_start = k
                break
            if lines[k].strip() == "//":
                block_start = k
            else:
                break

        block_end = last_field + 1
        for k in range(last_field + 1, end):
            if ISE_SEP_RE.match(lines[k]):
                block_end = k + 1
                break
            if lines[k].strip() == "//":
                block_end = k + 1
            else:
                break

        for k in range(block_start, block_end):
            remove_mask[k] = True
        removed_blocks += 1

    if removed_blocks == 0:
        return code, 0

    out_lines: list[str] = []
    idx = 0
    while idx < n:
        if remove_mask[idx]:
            while idx < n and remove_mask[idx]:
                idx += 1
            while idx < n and lines[idx].strip() == "":
                idx += 1
            if out_lines and out_lines[-1].strip() != "" and idx < n:
                if not out_lines[-1].lstrip().startswith("`timescale"):
                    out_lines.append("")
            continue
        out_lines.append(lines[idx])
        idx += 1

    while out_lines and out_lines[0].strip() == "":
        out_lines.pop(0)

    return "\n".join(out_lines), removed_blocks


def escape_ctrl_chars(text: str) -> tuple[str, int]:
    """将不可见 ASCII 控制字符转义为可见 \\xHH 字面量，避免静默删除导致报错诊断线索丢失。"""
    return CTRL_CHAR_RE.subn(lambda m: f"\\x{ord(m.group(0)):02x}", text)


def mask_pii_in_text(text: str, sol_name: str) -> tuple[str, int]:
    """对单段注释文本执行评测机路径、邮箱与显式身份语境学号脱敏（不增删换行符）。"""
    hits = 0
    text, n0 = GRADER_TESTFILE_RE.subn(sol_name, text)
    hits += n0
    text, n1 = EMAIL_RE.subn("<EMAIL>", text)
    hits += n1
    text, n2 = STUDENT_ID_CTX_RE.subn(r"\1<ID>", text)
    hits += n2
    return text, hits


def desensitize_comments(code: str, domain: str) -> tuple[str, int, tuple[str, str]]:
    """仅对代码注释区做 PII 脱敏，返回脱敏后代码、命中数与首处命中的前后对比。"""
    total_hits = 0
    first_diff: tuple[str, str] = ("", "")
    sol_name = "solution.v" if domain == "verilog" else "solution.asm"

    def handle_comment(comment: str) -> str:
        nonlocal total_hits, first_diff
        cleaned, h = mask_pii_in_text(comment, sol_name)
        if h > 0:
            total_hits += h
            if not first_diff[0]:
                first_diff = (comment.strip(), cleaned.strip())
        return cleaned

    if domain == "verilog":
        def repl_v(m: re.Match[str]) -> str:
            if m.group(1) is not None:
                return m.group(1)
            return handle_comment(m.group(2) if m.group(2) is not None else m.group(3))

        return VERILOG_TOKEN_RE.sub(repl_v, code), total_hits, first_diff

    def repl_m(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            return m.group(1)
        return handle_comment(m.group(2))

    return MARS_TOKEN_RE.sub(repl_m, code), total_hits, first_diff


def clean_fail_comment(comment: str, domain: str, tc_result: int) -> tuple[str, bool, int]:
    """清洗并脱敏 fail_comment；Verilog CE 直接清空待 Stage 2 本地复现回填。"""
    if domain == "verilog" and tc_result == 6:
        return "", False, 0

    text = html.unescape(comment or "").replace("\r\n", "\n").replace("\r", "\n")
    # 将不可见控制符转义为可读 \xHH，保留学生错打 ASCII 控制码（如 syscall 11 错参）的诊断信息
    text, ctrl_escaped = escape_ctrl_chars(text)
    text = BROKEN_HINT_RE.sub("", text).strip()

    sol_name = "solution.v" if domain == "verilog" else "solution.asm"
    if "\\/opt\\/" in text:
        text = ESCAPED_GRADER_RE.sub("", text)

    text = GRADER_TESTFILE_RE.sub(sol_name, text)
    text = GRADER_TESTCASE_RE.sub(r"\1", text)
    text = GRADER_ANY_RE.sub(sol_name, text)
    text = GENERIC_ABS_PATH_RE.sub(sol_name, text)

    truncated = False
    lines = text.split("\n")
    if len(lines) > 10:
        text = "\n".join(lines[:10])
        truncated = True
    if len(text) > 800:
        # 截断时避免切碎末尾的 \xHH 转义序列
        text = re.sub(r"\\(?:x[0-9a-fA-F]?)?$", "", text[:800]).rstrip()
        truncated = True
    if truncated:
        text = text + "\n... (truncated)"

    return text, truncated, ctrl_escaped


def process_domain(
    domain: str,
    out_f,
    audit: StageAudit,
    check_counts: Counter[str],
    alias_map: dict[str, str],
) -> None:
    """逐条处理单个领域（verilog 或 mars）的数据对并同步记录审计日志。"""
    domain_dir = DATA_DIR / domain
    pairs_path = domain_dir / "pairs.jsonl"

    enc_stats: Counter[str] = Counter()
    err_type_stats: Counter[str] = Counter()
    merged_pairs = 0
    unique_pids: set[int | str] = set()

    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            audit.enter(domain)
            tc_res = rec.get("fail_tc_result")

            # 1. 硬过滤无效状态码（8=系统异常，None=缺失反馈）
            if tc_res not in ERROR_TYPE_MAP:
                audit.drop(
                    domain,
                    f"invalid_tc_result_{tc_res}",
                    rec,
                    detail=f"fail_tc_result={tc_res}",
                    snippet=rec.get("fail_comment", ""),
                )
                continue

            # 2. 检查文件存在且非空
            fail_path = domain_dir / rec["fail_file"]
            ac_path = domain_dir / rec["ac_file"]
            fail_size = fail_path.stat().st_size if fail_path.exists() else -1
            ac_size = ac_path.stat().st_size if ac_path.exists() else -1
            if fail_size <= 0 or ac_size <= 0:
                audit.drop(
                    domain,
                    "missing_or_empty_file",
                    rec,
                    detail=f"fail_size={fail_size}, ac_size={ac_size}",
                )
                continue

            # 3. 统一解码与换行规范化
            fail_raw = fail_path.read_bytes()
            ac_raw = ac_path.read_bytes()
            fail_code, fail_enc = decode_and_normalize(fail_raw)
            ac_code, ac_enc = decode_and_normalize(ac_raw)
            if fail_code is None or ac_code is None:
                bad_raw = fail_raw if fail_code is None else ac_raw
                audit.drop(
                    domain,
                    "decode_or_binary",
                    rec,
                    detail=f"fail={fail_enc}, ac={ac_enc}",
                    snippet=repr(bad_raw[:120]),
                )
                continue
            enc_stats[fail_enc] += 1
            enc_stats[ac_enc] += 1

            orig_fail_lines = len(fail_code.split("\n"))
            orig_ac_lines = len(ac_code.split("\n"))

            # 4. 分领域模板头清洗
            ise_rm_fail = ise_rm_ac = 0
            if domain == "verilog":
                before_fail_head = fail_code[:240]
                fail_code, ise_rm_fail = strip_ise_headers(fail_code)
                ac_code, ise_rm_ac = strip_ise_headers(ac_code)
                if ise_rm_fail > 0 or ise_rm_ac > 0:
                    audit.modify(
                        domain,
                        "ise_header_stripped",
                        rec,
                        before=before_fail_head,
                        after=fail_code[:240],
                        detail=f"removed_blocks(fail={ise_rm_fail}, ac={ise_rm_ac})",
                    )

            # 统一过滤纯空白文件（含仅 1 字节换行符或剥离模板后变空白的文件）
            if not fail_code.strip() or not ac_code.strip():
                audit.drop(domain, "whitespace_only", rec, detail="strip后源码为空")
                continue

            # 5. 源码注释区 PII 脱敏
            fail_code, pii_fail, diff_f = desensitize_comments(fail_code, domain)
            ac_code, pii_ac, diff_a = desensitize_comments(ac_code, domain)
            if pii_fail > 0 or pii_ac > 0:
                sample_diff = diff_f if diff_f[0] else diff_a
                audit.modify(
                    domain,
                    "comment_pii_masked",
                    rec,
                    before=sample_diff[0],
                    after=sample_diff[1],
                    detail=f"pii_hits={pii_fail + pii_ac}",
                )

            # 6. fail_comment 清洗与脱敏（Verilog CE 直接清空）
            raw_comment = rec.get("fail_comment", "")
            fail_comment, was_truncated, ctrl_escaped = clean_fail_comment(raw_comment, domain, tc_res)
            if ctrl_escaped > 0:
                audit.modify(
                    domain,
                    "fail_comment_ctrl_escaped",
                    rec,
                    before=repr(raw_comment[:160]),
                    after=fail_comment[:160],
                    detail=f"ctrl_escaped={ctrl_escaped}",
                )
            if domain == "verilog" and tc_res == 6:
                audit.modify(
                    domain,
                    "verilog_ce_cleared",
                    rec,
                    before=raw_comment,
                    after="",
                    detail="等待 Stage 2 本地 iverilog 复现回填",
                )
            elif was_truncated:
                audit.modify(
                    domain,
                    "fail_comment_truncated",
                    rec,
                    before=raw_comment,
                    after=fail_comment,
                    detail=f"len {len(raw_comment)} -> {len(fail_comment)}",
                )
            elif fail_comment != raw_comment.strip():
                audit.modify(
                    domain,
                    "fail_comment_cleaned",
                    rec,
                    before=raw_comment,
                    after=fail_comment,
                )

            # 7. 验收自检统计
            if domain == "mars":
                if len(fail_code.split("\n")) != orig_fail_lines or len(ac_code.split("\n")) != orig_ac_lines:
                    check_counts["mars_line_mismatch"] += 1
            if domain == "verilog" and tc_res == 6 and fail_comment != "":
                check_counts["verilog_ce_non_empty"] += 1
            if "/opt/application/Grader" in fail_comment or "\\/opt\\/" in fail_comment:
                check_counts["residual_grader_path"] += 1
            if HTML_ENTITY_RE.search(fail_comment):
                check_counts["residual_html_entity"] += 1
            if CTRL_CHAR_RE.search(fail_comment) or CTRL_CHAR_RE.search(fail_code) or CTRL_CHAR_RE.search(ac_code):
                check_counts["residual_ctrl_char"] += 1

            error_type = ERROR_TYPE_MAP[tc_res]
            err_type_stats[error_type] += 1

            # 8. 按去重映射表将重复题 problem_id 归并至主代表，同时保留 raw_problem_id 供溯源
            raw_pid = rec["problem_id"]
            mapped_str = alias_map.get(str(raw_pid))
            if mapped_str is not None:
                canonical_pid = int(mapped_str) if isinstance(raw_pid, int) else mapped_str
                merged_pairs += 1
                audit.modify(
                    domain,
                    "problem_id_merged",
                    rec,
                    before=str(raw_pid),
                    after=str(canonical_pid),
                    detail=f"归并重复题 {raw_pid} -> {canonical_pid}",
                )
            else:
                canonical_pid = raw_pid
            if str(canonical_pid) in alias_map:
                check_counts["residual_alias_pid"] += 1
            unique_pids.add(canonical_pid)
            audit.keep(domain)

            out_rec = {
                "pair_id": rec["pair_id"],
                "domain": domain,
                "problem_id": canonical_pid,
                "raw_problem_id": raw_pid,
                "user_hash": rec["user_hash"],
                "fail_record_id": rec["fail_record_id"],
                "ac_record_id": rec["ac_record_id"],
                "fail_file": rec["fail_file"],
                "ac_file": rec["ac_file"],
                "fail_submitted_at": rec.get("fail_submitted_at"),
                "ac_submitted_at": rec.get("ac_submitted_at"),
                "fail_tc_result": tc_res,
                "error_type": error_type,
                "fail_testcase_id": rec.get("fail_testcase_id"),
                "fail_testcase_name": rec.get("fail_testcase_name", ""),
                "fail_comment": fail_comment,
                "fail_code": fail_code,
                "ac_code": ac_code,
                "s1_meta": {
                    "fail_enc": fail_enc,
                    "ac_enc": ac_enc,
                    "ise_removed_fail": ise_rm_fail,
                    "ise_removed_ac": ise_rm_ac,
                    "pii_hits": pii_fail + pii_ac,
                },
            }
            out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    audit.set_extra(domain, "encodings", dict(enc_stats))
    audit.set_extra(domain, "error_types", dict(err_type_stats))
    audit.set_extra(domain, "merged_pairs", merged_pairs)
    audit.set_extra(domain, "unique_canonical_problems_with_pairs", len(unique_pids))


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dedup_map = load_problem_dedup_map()
    audit = StageAudit(
        stage_id="s1",
        title="Stage 1：编码统一、模板头剥离、文本规范化、PII 脱敏与重复题归并",
        sample_size=5,
        seed=42,
    )
    check_counts: Counter[str] = Counter()

    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        for domain in ("verilog", "mars"):
            print(f"[Stage 1] 正在清洗 {domain}（重复题映射={len(dedup_map[domain])} 条）...", flush=True)
            process_domain(domain, out_f, audit, check_counts, dedup_map[domain])

    # 注册 Stage 1 硬验收断言
    audit.record_assertion("无评测机路径残留", check_counts["residual_grader_path"] == 0, f"hits={check_counts['residual_grader_path']}")
    audit.record_assertion("无 HTML 实体残留", check_counts["residual_html_entity"] == 0, f"hits={check_counts['residual_html_entity']}")
    audit.record_assertion("无不可见控制字符残留", check_counts["residual_ctrl_char"] == 0, f"hits={check_counts['residual_ctrl_char']}")
    audit.record_assertion("Verilog CE 原始报错已全部清空", check_counts["verilog_ce_non_empty"] == 0, f"hits={check_counts['verilog_ce_non_empty']}")
    audit.record_assertion("MARS 源码行数严格不变", check_counts["mars_line_mismatch"] == 0, f"hits={check_counts['mars_line_mismatch']}")
    audit.record_assertion("无已合并旧 problem_id 残留", check_counts["residual_alias_pid"] == 0, f"hits={check_counts['residual_alias_pid']}")

    json_path, md_path = audit.save(warn_drop_ratio=0.4, rebuild_funnel=True)
    print(f"\n=== Stage 1 完成 ===")
    print(f"清洗输出: {OUT_JSONL}")
    print(f"单阶段审计: {md_path} ({json_path.name})")
    print(f"全局漏斗报告: {REPO_ROOT / 'data' / 'cleaned' / 'cleaning_report.md'}")


if __name__ == "__main__":
    main()
