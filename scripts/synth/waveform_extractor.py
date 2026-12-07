"""本地测试点证据与 Verilog 仿真波形真值表提取模块。

功能说明：
1. Verilog 领域：
   - 剥离 `tb.v` 中 Xilinx ISE 冗长模板注释头，精确解析顶层模块名、端口绑定与位宽；
   - 读取 `forbidden.txt`、`argv.txt`、`code.txt` 及跳过仿真器 banner 后的 `standard.txt`；
   - 对有参考 AC 代码的题目，利用本机 `iverilog + vvp` 注入轻量探针运行一次短时仿真，
     生成 100% 物理精确的周期级/向量级 Markdown 真值表，彻底替代离线死链波形图。
2. MARS 领域：
   - 遍历该题全部测试点 `.zip`，统计数据规模（测试点数、行数、整数范围、字符特征）；
   - 自动挑选最短且最具代表性的 1-2 组真实 `input.txt` / `standard.txt` 作为样例素材。

可单独运行全库本地自测（不消耗 Codex 额度）：
  python3 scripts/synth/waveform_extractor.py --self-test
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

# 允许直接作为脚本运行
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.synth.codex_runner import DATA_DIR, iter_s1_records, load_problems

# 视为 ASCII 字符输入的常见端口名关键字（仅对 8 位信号生效）
ASCII_PORT_HINTS = ("char", "in", "ascii", "ch", "c", "din", "data_in", "str")

# Verilog 关键字集合，防止误把关键字当成模块实例化名
VERILOG_KEYWORDS = {
    "module",
    "endmodule",
    "input",
    "output",
    "inout",
    "wire",
    "reg",
    "integer",
    "parameter",
    "localparam",
    "assign",
    "always",
    "initial",
    "begin",
    "end",
    "if",
    "else",
    "case",
    "casex",
    "casez",
    "endcase",
    "for",
    "while",
    "repeat",
    "forever",
    "function",
    "endfunction",
    "task",
    "endtask",
    "generate",
    "endgenerate",
    "genvar",
    "and",
    "or",
    "not",
    "nand",
    "nor",
    "xor",
    "xnor",
    "buf",
    "posedge",
    "negedge",
    "real",
    "time",
    "signed",
}


def decode_bytes(raw: bytes) -> str:
    """按常见编码顺序容错解码测试点文件内容。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip_verilog_ise_header(code: str) -> str:
    """剥离 Xilinx ISE 自动生成的冗长文件头注释块，保留有效代码与 `timescale。"""
    text = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        # 识别 /////// 包裹且包含 ISE 典型字段的头部注释块
        if re.match(r"^\s*/{10,}\s*$", lines[i]):
            j = i + 1
            block = [lines[i]]
            while j < n and (lines[j].lstrip().startswith("//") or not lines[j].strip()):
                block.append(lines[j])
                if re.match(r"^\s*/{10,}\s*$", lines[j]) and j > i + 2:
                    j += 1
                    break
                j += 1
            joined = "\n".join(block)
            if any(
                tag in joined
                for tag in ("// Company:", "// Create Date:", "Verilog Test Fixture", "// Target Device:")
            ):
                i = j
                continue
        out.append(lines[i])
        i += 1
    # 压缩开头连续空行
    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _strip_comments_for_parse(code: str) -> str:
    """移除 Verilog 块注释与行注释（仅用于结构解析，不修改原代码）。"""
    no_block = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    no_line = re.sub(r"//[^\n]*", "", no_block)
    return no_line


def _width_from_range(range_str: str | None) -> tuple[str, int]:
    """将 `[msb:lsb]` 位宽声明解析为 `(显示位宽字符串, 整数位宽)`。"""
    if not range_str:
        return "1", 1
    m = re.match(r"\[\s*(\d+)\s*:\s*(\d+)\s*\]", range_str.strip())
    if m:
        msb, lsb = int(m.group(1)), int(m.group(2))
        w = abs(msb - lsb) + 1
        return str(w), w
    return range_str.strip(), 0


def parse_ac_module_header(ac_code: str, target_module: str = "") -> dict[str, Any]:
    """从参考 AC 代码中解析顶层模块名与端口定义，作为 `tb.v` 解析的交叉校验与兜底。"""
    if not ac_code:
        return {"module_name": "", "ports": []}
    clean = _strip_comments_for_parse(ac_code)
    # 提取全部模块定义
    mod_matches = list(
        re.finditer(r"\bmodule\s+(\w+)\s*(?:#\s*\([^)]*\)\s*)?\(([^;]*?)\)\s*;", clean, flags=re.S)
    )
    if not mod_matches:
        return {"module_name": "", "ports": []}

    chosen = mod_matches[0]
    if target_module:
        for mm in mod_matches:
            if mm.group(1) == target_module:
                chosen = mm
                break

    mod_name = chosen.group(1)
    header_body = chosen.group(2)
    # 截取该模块体用于处理 Verilog-1995 分离式 input/output 声明
    start_pos = chosen.end()
    end_match = re.search(r"\bendmodule\b", clean[start_pos:])
    mod_body = clean[start_pos : start_pos + end_match.start()] if end_match else clean[start_pos:]

    ports: list[dict[str, Any]] = []
    # 情况 1：ANSI 风格（端口表内含 input/output）
    if re.search(r"\b(input|output|inout)\b", header_body):
        cur_dir = "I"
        cur_width = "1"
        cur_bits = 1
        for seg in header_body.split(","):
            seg = seg.strip()
            if not seg:
                continue
            dm = re.search(r"\b(input|output|inout)\b", seg)
            if dm:
                d_word = dm.group(1)
                cur_dir = "I" if d_word == "input" else ("O" if d_word == "output" else "IO")
                # 声明新方向若未显式带位宽，重置为 1 位
                rm = re.search(r"(\[[^\]]+\])", seg)
                if rm:
                    cur_width, cur_bits = _width_from_range(rm.group(1))
                else:
                    cur_width, cur_bits = "1", 1
            else:
                rm = re.search(r"(\[[^\]]+\])", seg)
                if rm:
                    cur_width, cur_bits = _width_from_range(rm.group(1))
            # 取最后一个合法标识符作为端口名
            tokens = re.findall(r"\b([A-Za-z_]\w*)\b", re.sub(r"\[[^\]]+\]", " ", seg))
            tokens = [t for t in tokens if t not in ("input", "output", "inout", "wire", "reg", "signed")]
            if tokens:
                ports.append(
                    {
                        "name": tokens[-1],
                        "direction": cur_dir,
                        "width": cur_width,
                        "bits": cur_bits,
                    }
                )
    else:
        # 情况 2：非 ANSI 风格，先拿端口名顺序，再在模块体内匹配方向与位宽
        ordered_names = [t.strip() for t in header_body.split(",") if t.strip()]
        decl_map: dict[str, tuple[str, str, int]] = {}
        for dm in re.finditer(
            r"\b(input|output|inout)\b\s*(?:wire|reg)?\s*(?:signed)?\s*(\[[^\]]+\])?\s*([^;]+);",
            mod_body,
        ):
            d_word = dm.group(1)
            d_code = "I" if d_word == "input" else ("O" if d_word == "output" else "IO")
            w_str, bits = _width_from_range(dm.group(2))
            for raw_n in dm.group(3).split(","):
                nm = raw_n.strip().split("=")[0].strip()
                nm = re.sub(r"\[[^\]]+\]", "", nm).strip()
                if nm:
                    decl_map[nm] = (d_code, w_str, bits)
        for nm in ordered_names:
            d_code, w_str, bits = decl_map.get(nm, ("I", "1", 1))
            ports.append({"name": nm, "direction": d_code, "width": w_str, "bits": bits})

    return {"module_name": mod_name, "ports": ports}


def parse_tb_interface(tb_code: str, ac_code: str = "") -> dict[str, Any]:
    """解析 `tb.v` 获取顶层模块名、例化名、端口绑定、位宽与时钟信号。"""
    clean = _strip_comments_for_parse(tb_code)

    # 1. 解析 testbench 中的 reg / wire 信号声明（含位宽与数组过滤）
    sig_info: dict[str, dict[str, Any]] = {}
    for m in re.finditer(
        r"\b(reg|wire)\b\s*(?:signed)?\s*(\[[^\]]+\])?\s*([^;]+);",
        clean,
    ):
        kind = m.group(1)  # reg -> 驱动 DUT 输入；wire -> 接收 DUT 输出
        w_str, bits = _width_from_range(m.group(2))
        decl_list = m.group(3)
        for item in decl_list.split(","):
            # 跳过存储器数组如 reg [7:0] mem [0:1023]
            if re.search(r"\w+\s*\[", item):
                continue
            nm = item.split("=")[0].strip()
            if re.match(r"^[A-Za-z_]\w*$", nm):
                sig_info[nm] = {
                    "kind": kind,
                    "direction": "I" if kind == "reg" else "O",
                    "width": w_str,
                    "bits": bits,
                }

    # 2. 解析 UUT 例化语句（支持命名端口 `.port(sig)` 与位置端口兜底）
    top_module = ""
    inst_name = ""
    bindings: list[dict[str, Any]] = []

    # 优先匹配命名端口例化：mod_name [#(...)] inst_name ( .p1(s1), ... );
    inst_pat = re.compile(
        r"\b([A-Za-z_]\w*)\s*(?:#\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(([^;]*?)\)\s*;",
        flags=re.S,
    )
    for m in inst_pat.finditer(clean):
        mod_cand = m.group(1)
        inst_cand = m.group(2)
        body = m.group(3)
        if mod_cand in VERILOG_KEYWORDS or inst_cand in VERILOG_KEYWORDS:
            continue
        named = re.findall(r"\.(\w+)\s*\(\s*([^)]*?)\s*\)", body)
        if named:
            top_module = mod_cand
            inst_name = inst_cand
            for port_nm, tb_expr in named:
                tb_sig = tb_expr.strip()
                info = sig_info.get(tb_sig, {"direction": "I", "width": "1", "bits": 1})
                bindings.append(
                    {
                        "name": port_nm,
                        "tb_signal": tb_sig,
                        "direction": info["direction"],
                        "width": info["width"],
                        "bits": info["bits"],
                    }
                )
            break

    # 若未匹配到命名例化（如 pid=323 的位置例化），尝试匹配位置例化并结合 AC 模块头补齐端口名
    if not top_module:
        for m in inst_pat.finditer(clean):
            mod_cand = m.group(1)
            inst_cand = m.group(2)
            body = m.group(3).strip()
            if mod_cand in VERILOG_KEYWORDS or inst_cand in VERILOG_KEYWORDS:
                continue
            if mod_cand.startswith("$") or not body:
                continue
            pos_sigs = [s.strip() for s in body.split(",") if s.strip()]
            if pos_sigs and all(re.match(r"^[A-Za-z_]\w*(\[\d+(:\d+)?\])?$", s) for s in pos_sigs):
                top_module = mod_cand
                inst_name = inst_cand
                ac_hdr = parse_ac_module_header(ac_code, target_module=top_module)
                ac_ports = ac_hdr.get("ports", [])
                for idx, tb_sig in enumerate(pos_sigs):
                    base_sig = tb_sig.split("[")[0]
                    info = sig_info.get(base_sig, {"direction": "I", "width": "1", "bits": 1})
                    p_name = ac_ports[idx]["name"] if idx < len(ac_ports) else base_sig
                    p_dir = ac_ports[idx]["direction"] if idx < len(ac_ports) else info["direction"]
                    p_w = ac_ports[idx]["width"] if idx < len(ac_ports) else info["width"]
                    p_b = ac_ports[idx]["bits"] if idx < len(ac_ports) else info["bits"]
                    bindings.append(
                        {
                            "name": p_name,
                            "tb_signal": tb_sig,
                            "direction": p_dir,
                            "width": p_w,
                            "bits": p_b,
                        }
                    )
                break

    # 若有参考 AC，用 AC 端口方向/位宽校正（防止 tb 中将输出或未接端口声明异常）
    if ac_code and top_module:
        ac_hdr = parse_ac_module_header(ac_code, target_module=top_module)
        ac_map = {p["name"]: p for p in ac_hdr.get("ports", [])}
        for b in bindings:
            if b["name"] in ac_map:
                b["direction"] = ac_map[b["name"]]["direction"]
                b["width"] = ac_map[b["name"]]["width"]
                b["bits"] = ac_map[b["name"]]["bits"]

    # 3. 识别时钟信号与是否时序电路
    clk_tb_sig = ""
    clk_port_name = ""
    # 优先找在 always #N 中翻转的信号
    m_clk_always = re.search(r"always\s*#\s*\d+\s+(\w+)\s*=\s*~\s*\1\s*;", clean)
    if m_clk_always:
        clk_tb_sig = m_clk_always.group(1)
    for b in bindings:
        if clk_tb_sig and b["tb_signal"] == clk_tb_sig:
            clk_port_name = b["name"]
            break
    if not clk_tb_sig:
        for b in bindings:
            if b["direction"] == "I" and b["bits"] == 1 and re.search(r"^(clk|clock)$", b["name"], re.I):
                clk_tb_sig = b["tb_signal"]
                clk_port_name = b["name"]
                break
    is_sequential = bool(clk_tb_sig) or bool(re.search(r"\b(posedge|negedge)\b", clean))

    return {
        "top_module_name": top_module,
        "inst_name": inst_name,
        "ports": bindings,
        "clk_tb_signal": clk_tb_sig,
        "clk_port_name": clk_port_name,
        "is_sequential": is_sequential,
    }


def _format_signal_value(port_name: str, bits: int, raw_hex: str) -> str:
    """将仿真器打印的信号值格式化为紧凑易读字符串（8 位字符端口自动附加 ASCII 字符）。"""
    val = raw_hex.strip().lower()
    if not val:
        return "?"
    if "x" in val or "z" in val:
        return f"`{val}`"
    try:
        ival = int(val, 16)
    except ValueError:
        return f"`{val}`"

    if bits == 1:
        return str(ival)
    if bits == 8 and any(h in port_name.lower() for h in ASCII_PORT_HINTS):
        if 32 <= ival <= 126:
            ch = chr(ival)
            # 转义 Markdown 表格竖线与反引号
            if ch == "|":
                ch = "\\|"
            elif ch == "`":
                ch = "\\`"
            return f"`'{ch}'` (0x{ival:02x})"
        return f"`0x{ival:02x}`"
    if bits <= 4:
        return f"`{bits}'b{ival:0{bits}b}` ({ival})"
    if bits <= 8:
        return f"`0x{ival:02x}` ({ival})"
    hex_digits = max(1, (bits + 3) // 4)
    return f"`0x{ival:0{hex_digits}x}`"


def simulate_verilog_waveform_table(
    pid: str,
    ac_code: str,
    iface: dict[str, Any],
    max_rows: int = 12,
    timeout_sec: int = 4,
) -> dict[str, Any]:
    """用本地 `iverilog + vvp` 跑一次短时探针仿真，生成物理精确的 Markdown 时序/样例表。"""
    if not ac_code or not iface.get("ports"):
        return {"ok": False, "table_md": "", "num_rows": 0, "error": "missing_ac_or_ports"}

    tc_dir = DATA_DIR / "verilog" / "testcases" / str(pid)
    zips = sorted(tc_dir.glob("*.zip"))
    if not zips:
        return {"ok": False, "table_md": "", "num_rows": 0, "error": "no_testcases"}

    # 筛选具有合法 testbench 标识符的端口（过滤掉常量连接如 1'b0）
    valid_ports = [
        p
        for p in iface["ports"]
        if re.match(r"^[A-Za-z_]\w*(\[\d+(:\d+)?\])?$", p.get("tb_signal", ""))
    ]
    if not valid_ports:
        return {"ok": False, "table_md": "", "num_rows": 0, "error": "no_valid_tb_signals"}

    clk_sig = iface.get("clk_tb_signal", "")
    # 表格展示列：去掉纯时钟列（用“周期”隐含上升沿），保留其他全部输入与输出
    display_ports = [p for p in valid_ports if p["tb_signal"] != clk_sig]
    if not display_ports:
        display_ports = valid_ports

    # 构造探针 $display 格式：__WAVE__|%0t|%x|%x|...
    fmt_parts = ["__WAVE__", "%0t"] + ["%x"] * len(display_ports)
    sig_args = ", ".join(["$time"] + [p["tb_signal"] for p in display_ports])
    disp_stmt = f'$display("{"|".join(fmt_parts)}", {sig_args});'

    if iface.get("is_sequential") and clk_sig:
        probe_block = f"""
// === 自动波形采样探针（仅用于生成物理精确真值表） ===
integer __wave_cnt;
initial begin
    __wave_cnt = 0;
    #1;
    {disp_stmt}
    #3000;
    $finish;
end
always @(posedge {clk_sig}) begin
    #1;
    __wave_cnt = __wave_cnt + 1;
    {disp_stmt}
    if (__wave_cnt >= 45) $finish;
end
"""
    else:
        # 纯组合逻辑：在每次输入变化后延迟 #1 采样
        in_sigs = [p["tb_signal"] for p in display_ports if p["direction"] == "I"]
        sens = " or ".join(in_sigs) if in_sigs else "*"
        probe_block = f"""
// === 自动组合向量采样探针 ===
integer __wave_cnt;
initial begin
    __wave_cnt = 0;
    #1;
    {disp_stmt}
    #2000;
    $finish;
end
always @({sens}) begin
    #1;
    __wave_cnt = __wave_cnt + 1;
    {disp_stmt}
    if (__wave_cnt >= 30) $finish;
end
"""

    with tempfile.TemporaryDirectory(prefix=f"wave_{pid}_") as td:
        td_path = Path(td)
        # 解压第 1 个测试点的全部文件（包含 code.txt 等供 $readmem 使用）
        with zipfile.ZipFile(zips[0]) as zf:
            for member in zf.namelist():
                if "__MACOSX" in member or member.endswith("/"):
                    continue
                target = td_path / Path(member).name
                target.write_bytes(zf.read(member))

        tb_path = td_path / "tb.v"
        if not tb_path.exists():
            return {"ok": False, "table_md": "", "num_rows": 0, "error": "tb_missing"}

        tb_raw = decode_bytes(tb_path.read_bytes()).replace("\r\n", "\n")
        # 将 $stop 替换为 $finish，避免 vvp 挂起进入交互调试器
        tb_patched = re.sub(r"\$stop\b", "$finish", tb_raw)
        # 在最后一个 endmodule 之前插入探针
        last_end = tb_patched.rfind("endmodule")
        if last_end == -1:
            return {"ok": False, "table_md": "", "num_rows": 0, "error": "no_endmodule"}
        tb_probe = tb_patched[:last_end] + "\n" + probe_block + "\n" + tb_patched[last_end:]

        probe_tb_path = td_path / "tb_probe.v"
        sol_path = td_path / "solution.v"
        vvp_path = td_path / "sim.vvp"
        probe_tb_path.write_text(tb_probe, encoding="utf-8")
        sol_path.write_text(ac_code.replace("\r\n", "\n"), encoding="utf-8")

        # 编译：优先 -g2012（兼容现代/SV 写法），失败则回退 -g2005
        compiled = False
        compile_err = ""
        for flags in (["-g2012"], ["-g2005"]):
            cmd = ["iverilog", *flags, "-o", str(vvp_path), str(probe_tb_path), str(sol_path)]
            try:
                cp = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                compile_err = "iverilog_timeout"
                continue
            if cp.returncode == 0 and vvp_path.exists():
                compiled = True
                break
            compile_err = (cp.stderr or cp.stdout or "")[-300:].strip()

        if not compiled:
            return {"ok": False, "table_md": "", "num_rows": 0, "error": f"compile_fail: {compile_err}"}

        try:
            rp = subprocess.run(["vvp", str(vvp_path)], cwd=td, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return {"ok": False, "table_md": "", "num_rows": 0, "error": "vvp_timeout"}

        raw_rows: list[tuple[str, list[str]]] = []
        for line in (rp.stdout or "").splitlines():
            if line.startswith("__WAVE__|"):
                parts = line.split("|")
                if len(parts) == 2 + len(display_ports):
                    raw_rows.append((parts[1].strip(), parts[2:]))

    if not raw_rows:
        return {"ok": False, "table_md": "", "num_rows": 0, "error": "empty_wave_output"}

    # 去重连续完全相同的行，挑选最具信息量的前 max_rows 行
    dedup_rows: list[tuple[int, str, list[str]]] = []
    prev_vals: list[str] | None = None
    for idx, (ts, vals) in enumerate(raw_rows):
        # 始终保留首行（初始态）以及与上一行相比发生信号变化的行
        if idx == 0 or vals != prev_vals:
            dedup_rows.append((idx, ts, vals))
            prev_vals = vals
        if len(dedup_rows) >= max_rows:
            break

    # 渲染为标准 Markdown 表格
    is_seq = bool(iface.get("is_sequential") and clk_sig)
    col_headers = ["周期" if is_seq else "样例"] + [
        f"`{p['name']}` ({p['direction']})" for p in display_ports
    ]
    md_lines = [
        "| " + " | ".join(col_headers) + " |",
        "| " + " | ".join([":---:"] * len(col_headers)) + " |",
    ]
    for row_i, (orig_idx, ts, vals) in enumerate(dedup_rows):
        label = ("初始" if orig_idx == 0 else f"T{orig_idx}") if is_seq else f"#{row_i + 1}"
        fmt_vals = [
            _format_signal_value(p["name"], p["bits"], v) for p, v in zip(display_ports, vals)
        ]
        md_lines.append("| " + " | ".join([label] + fmt_vals) + " |")

    return {
        "ok": True,
        "table_md": "\n".join(md_lines),
        "num_rows": len(dedup_rows),
        "error": "",
    }


def _clean_isim_standard(std_text: str, max_lines: int = 20) -> str:
    """跳过 Xilinx ISim 启动头，提取前 `max_lines` 行有效标准输出。"""
    lines = [ln.rstrip() for ln in std_text.replace("\r\n", "\n").splitlines()]
    out: list[str] = []
    skip_prefixes = (
        "ISim ",
        "This is a Full version",
        "# run ",
        "Simulator is doing",
        "Finished circuit",
    )
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if any(s.startswith(pref) for pref in skip_prefixes):
            continue
        out.append(s)
        if len(out) >= max_lines:
            break
    return "\n".join(out)


def extract_verilog_evidence(
    pid: str,
    ac_samples: list[str] | None = None,
    run_sim: bool = True,
) -> dict[str, Any]:
    """聚合某道 Verilog 题目的全部本地结构化证据（含端口解析、禁令、仿真真值表与去头 `tb.v`）。"""
    ac_samples = ac_samples or []
    tc_dir = DATA_DIR / "verilog" / "testcases" / str(pid)
    zips = sorted(tc_dir.glob("*.zip"))
    if not zips:
        return {"ok": False, "evidence_text": "(无本地测试点)", "ports": [], "forbidden_tokens": []}

    tb_raw = ""
    std_raw = ""
    argv_raw = ""
    forbidden_tokens: list[str] = []
    code_txt_excerpt = ""

    # 从第 1 个 zip 提取主测试信息，同时遍历全部 zip 收集 forbidden.txt（防止仅部分 zip 存在）
    for idx, zp in enumerate(zips):
        try:
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                if "forbidden.txt" in names:
                    ft = decode_bytes(zf.read("forbidden.txt"))
                    for tok in ft.replace("\r\n", "\n").splitlines():
                        tok = tok.strip()
                        if tok and tok not in forbidden_tokens:
                            forbidden_tokens.append(tok)
                if idx == 0:
                    if "tb.v" in names:
                        tb_raw = decode_bytes(zf.read("tb.v"))
                    if "standard.txt" in names:
                        std_raw = decode_bytes(zf.read("standard.txt"))
                    if "argv.txt" in names:
                        argv_raw = decode_bytes(zf.read("argv.txt")).replace("\r\n", "\n").strip()
                    if "code.txt" in names:
                        ct = decode_bytes(zf.read("code.txt")).replace("\r\n", "\n")
                        code_txt_excerpt = "\n".join(ct.splitlines()[:12])
        except Exception:
            continue

    # 优先挑选与 tb.v 顶层模块名一致的参考 AC（过滤早年旧模块名提交）
    raw_iface = parse_tb_interface(tb_raw, ac_code="")
    target_mod = raw_iface.get("top_module_name", "")
    ordered_acs = list(ac_samples)
    if target_mod:
        mod_re = re.compile(rf"\bmodule\s+{re.escape(target_mod)}\b")
        ordered_acs.sort(key=lambda c: (0 if mod_re.search(c) else 1, len(c)))

    first_ac = ordered_acs[0] if ordered_acs else ""
    iface = parse_tb_interface(tb_raw, ac_code=first_ac)

    sim_res = {"ok": False, "table_md": "", "num_rows": 0, "error": "skipped"}
    if run_sim and ordered_acs:
        # 最多尝试前 5 份参考 AC（优先匹配模块名的）
        for cand_ac in ordered_acs[:5]:
            sim_res = simulate_verilog_waveform_table(pid, cand_ac, iface)
            if sim_res["ok"]:
                break

    tb_clean = strip_verilog_ise_header(tb_raw)
    tb_lines = tb_clean.splitlines()
    tb_excerpt = "\n".join(tb_lines[:110])
    if len(tb_lines) > 110:
        tb_excerpt += f"\n// ... (共 {len(tb_lines)} 行，已截断)"

    std_excerpt = _clean_isim_standard(std_raw, max_lines=18)

    # 拼装紧凑、高密度的证据文本供 Codex 参考
    sections: list[str] = [
        f"- 本地测试点总数：{len(zips)}",
        f"- 推断顶层模块名：`{iface.get('top_module_name') or '未知'}`",
        f"- 电路类型：{'时序逻辑（含时钟）' if iface.get('is_sequential') else '纯组合逻辑'}",
    ]
    if iface.get("ports"):
        port_lines = [
            f"  - `{p['name']}` | 方向={p['direction']} | 位宽={p['width']}" for p in iface["ports"]
        ]
        sections.append("- 从 `tb.v` 解析出的精确端口列表：\n" + "\n".join(port_lines))
    if forbidden_tokens:
        sections.append(f"- **官方 `forbidden.txt` 硬性禁用符号**：{forbidden_tokens}")
    if argv_raw:
        sections.append(f"- `argv.txt`：\n```json\n{argv_raw[:400]}\n```")
    if sim_res["ok"]:
        sections.append(
            "- **本地 `iverilog` 实测真值/时序表（物理精确，可直接筛选代表性行用于示例表）**：\n"
            + sim_res["table_md"]
        )
    if tb_excerpt:
        sections.append(f"- 官方 `tb.v`（已去除 ISE 注释头）：\n```verilog\n{tb_excerpt}\n```")
    if std_excerpt:
        sections.append(f"- 官方 `standard.txt` 有效输出前段：\n```text\n{std_excerpt}\n```")
    if code_txt_excerpt:
        sections.append(f"- 测试点附带 `code.txt` 前 12 行：\n```text\n{code_txt_excerpt}\n```")

    return {
        "ok": True,
        "num_testcases": len(zips),
        "top_module_name": iface.get("top_module_name", ""),
        "ports": [
            {"name": p["name"], "direction": p["direction"], "width": p["width"]}
            for p in iface.get("ports", [])
        ],
        "is_sequential": iface.get("is_sequential", False),
        "forbidden_tokens": forbidden_tokens,
        "sim_ok": sim_res["ok"],
        "sim_rows": sim_res["num_rows"],
        "sim_error": sim_res["error"],
        "waveform_table_md": sim_res["table_md"],
        "evidence_text": "\n\n".join(sections),
    }


def extract_mars_evidence(pid: str) -> dict[str, Any]:
    """遍历某道 MARS 题目的全部测试点，统计数据规模并挑选 1-2 组精简真实样例。"""
    tc_dir = DATA_DIR / "mars" / "testcases" / str(pid)
    zips = sorted(tc_dir.glob("*.zip"))
    if not zips:
        return {"ok": False, "evidence_text": "(无本地测试点)", "num_testcases": 0}

    first_ints: list[int] = []
    all_ints: list[int] = []
    in_line_counts: list[int] = []
    out_line_counts: list[int] = []
    has_alpha = False
    has_negative = False
    samples: list[tuple[int, str, str, str]] = []

    for zp in zips:
        try:
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                inp = decode_bytes(zf.read("input.txt")).replace("\r\n", "\n") if "input.txt" in names else ""
                std = (
                    decode_bytes(zf.read("standard.txt")).replace("\r\n", "\n")
                    if "standard.txt" in names
                    else ""
                )
        except Exception:
            continue

        in_lines = [ln.strip() for ln in inp.splitlines() if ln.strip()]
        out_lines = [ln.strip() for ln in std.splitlines() if ln.strip()]
        in_line_counts.append(len(in_lines))
        out_line_counts.append(len(out_lines))

        if in_lines and re.match(r"^-?\d+$", in_lines[0]):
            first_ints.append(int(in_lines[0]))
        if re.search(r"[A-Za-z]", inp):
            has_alpha = True

        # 抽样扫描前 300 个整数以统计值域特征
        for tok in re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", inp[:4000]):
            v = int(tok)
            if v < 0:
                has_negative = True
            if len(all_ints) < 2000:
                all_ints.append(v)

        samples.append((len(inp) + len(std), zp.name, inp.strip(), std.strip()))

    samples.sort(key=lambda t: t[0])
    chosen_samples = samples[:2]

    stat_lines = [
        f"- 本地测试点总数：{len(zips)}",
        f"- 输入非空行数范围：{min(in_line_counts) if in_line_counts else 0} ~ {max(in_line_counts) if in_line_counts else 0}",
        f"- 输出非空行数范围：{min(out_line_counts) if out_line_counts else 0} ~ {max(out_line_counts) if out_line_counts else 0}",
    ]
    if first_ints:
        stat_lines.append(f"- 首行整数范围：{min(first_ints)} ~ {max(first_ints)}")
    if all_ints:
        stat_lines.append(
            f"- 抽样整数值域：{min(all_ints)} ~ {max(all_ints)}（{'包含负数' if has_negative else '均非负'}）"
        )
    stat_lines.append(f"- 输入是否含英文字母：{'是' if has_alpha else '否'}")

    sample_blocks: list[str] = []
    for idx, (_, zname, inp, std) in enumerate(chosen_samples, 1):
        inp_cut = inp[:550] + ("\n... (truncated)" if len(inp) > 550 else "")
        std_cut = std[:450] + ("\n... (truncated)" if len(std) > 450 else "")
        sample_blocks.append(
            f"### 精简测试点 {idx} ({zname})\n"
            f"**输入**\n```text\n{inp_cut}\n```\n"
            f"**标准输出**\n```text\n{std_cut}\n```"
        )

    evidence_text = "\n".join(stat_lines) + "\n\n" + "\n\n".join(sample_blocks)
    return {
        "ok": True,
        "num_testcases": len(zips),
        "evidence_text": evidence_text,
    }


def _collect_first_acs(max_per_prob: int = 8) -> dict[tuple[str, str], list[str]]:
    """从 Stage 1 缓存为每道题快速抽取最多 `max_per_prob` 份短 AC 代码用于本地仿真自测。"""
    buckets: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for rec in iter_s1_records():
        key = (rec["domain"], str(rec["problem_id"]))
        if len(buckets[key]) >= max_per_prob:
            continue
        ac = (rec.get("ac_code") or "").strip()
        if ac and len(ac) <= 6000:
            buckets[key].append(ac)
    return buckets


def run_self_test() -> None:
    """对全库 246 道题执行本地证据提取与 Verilog 仿真真值表自测，打印覆盖率统计。"""
    t0 = time.time()
    problems = load_problems()
    ac_map = _collect_first_acs(max_per_prob=2)

    v_total = len(problems["verilog"])
    v_mod_ok = 0
    v_port_ok = 0
    v_sim_ok = 0
    v_has_ac = 0
    v_sim_fails: list[tuple[str, str, str]] = []

    for pid, p in sorted(problems["verilog"].items(), key=lambda kv: int(kv[0])):
        acs = ac_map.get(("verilog", pid), [])
        if acs:
            v_has_ac += 1
        ev = extract_verilog_evidence(pid, ac_samples=acs, run_sim=True)
        if ev.get("top_module_name"):
            v_mod_ok += 1
        if ev.get("ports"):
            v_port_ok += 1
        if ev.get("sim_ok"):
            v_sim_ok += 1
        elif acs:
            v_sim_fails.append((pid, p.get("name", ""), ev.get("sim_error", "")))

    m_total = len(problems["mars"])
    m_ok = 0
    for pid in sorted(problems["mars"].keys(), key=int):
        ev = extract_mars_evidence(pid)
        if ev.get("ok"):
            m_ok += 1

    dt = time.time() - t0
    print(f"=== 全库本地证据与波形表提取自测完成（耗时 {dt:.1f}s） ===")
    print(
        f"Verilog ({v_total}题): 顶层模块解析={v_mod_ok}/{v_total}, "
        f"端口表解析={v_port_ok}/{v_total}, "
        f"iverilog真值表={v_sim_ok}/{v_has_ac} (有AC题)"
    )
    if v_sim_fails:
        print(f"Verilog 仿真未成功列表 ({len(v_sim_fails)}题，将自动回退静态 tb.v 摘要):")
        for pid, nm, err in v_sim_fails[:15]:
            print(f"  pid={pid} ({nm}): {err[:120]}")
    print(f"MARS ({m_total}题): 全量测试点证据提取={m_ok}/{m_total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本地测试点证据与 Verilog 仿真真值表提取工具")
    parser.add_argument("--self-test", action="store_true", help="对全库 246 题运行本地提取自测")
    parser.add_argument("--preview", help="预览指定题目的证据文本，格式如 verilog_24 或 mars_38")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
    elif args.preview:
        dom, pid = args.preview.split("_", 1)
        if dom == "verilog":
            ac_map = _collect_first_acs(max_per_prob=2)
            ev = extract_verilog_evidence(pid, ac_samples=ac_map.get(("verilog", pid), []), run_sim=True)
            print(ev["evidence_text"])
        else:
            ev = extract_mars_evidence(pid)
            print(ev["evidence_text"])
    else:
        parser.print_help()
