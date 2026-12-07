"""P0.0 全量 246 题 SFT 规范化题目描述重写 + P0.1 北航真实学生高频错因表提炼。

升级说明（见 data/problem_description_plan.md）：
- P0.0 覆盖全部 246 道题（Verilog 138 题 + MARS 108 题），按 Tier A/B1/B2/C 分层：
  - 彻底清除 84 道原生题中的 111 处离线死链图片、HTML 标签与教学杂音；
  - 对 Verilog 题结合本机 `iverilog` 实测真值表与去头 `tb.v`，将波形图/端口图转为精确 Markdown 表格；
  - 对缺失/残缺题（<60 字，共 80 题）与原生题使用完全统一的 Canonical Template，消除训练分布割裂；
  - 内置 5 项确定性门控校验（含 1 次针对性自动修复重试）。

运行方式示例：
  python3 scripts/synth/p0_specs_and_taxonomy.py --only spec --smoke --workers 4
  python3 scripts/synth/p0_specs_and_taxonomy.py --only spec --workers 6
  python3 scripts/synth/p0_specs_and_taxonomy.py --only all --workers 6
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

# 允许直接作为脚本运行
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.synth.codex_runner import (
    SYNTH_DIR,
    CodexConfig,
    call_codex_json,
    compute_line_diff_stats,
    iter_s1_records,
    load_problems,
    run_parallel_jobs,
)
from scripts.synth.schemas import CANONICAL_PROBLEM_SCHEMA, TAXONOMY_SCHEMA
from scripts.synth.waveform_extractor import extract_mars_evidence, extract_verilog_evidence

# 新版全量规范化题面落盘路径（保持 SPEC_OUT 导出名以兼容 run_all.py）
CANONICAL_OUT = SYNTH_DIR / "p0_canonical_problems.jsonl"
SPEC_OUT = CANONICAL_OUT
TAXONOMY_OUT = SYNTH_DIR / "p0_bug_taxonomy.json"

# 禁用正文中出现的视觉死指代词与逆向元叙述短语
VISUAL_DEAD_REFS = (
    "见下图",
    "如下图所示",
    "如图所示",
    "左图",
    "右图",
    "下图给出",
    "以波形图所示为准",
    "请认真阅读波形图",
    "参考波形如下",
    "波形图如下",
    "示范波形",
)
META_NARRATION_PATTERNS = (
    "测试材料",
    "公开测试",
    "参考代码显示",
    "参考代码表明",
    "通过评测的程序",
    "已通过评测",
    "两份通过",
    "据推定",
    "据此推定",
    "无法从材料中确认",
    "未获确认",
    "材料未明确",
    "从测试点推断",
    "根据提交代码",
)

VERILOG_TEMPLATE_SPEC = """## 题目描述

（1-2 段简洁、直接面向解题者的功能说明，不留图片链接或“见下图”，严禁逆向元叙述。）

## 模块规格

- 顶层模块名：`module_name`

| 信号名 | 方向 | 位宽 | 描述 |
| :--- | :---: | :---: | :--- |
| `clk` | I | 1 | 时钟信号（上升沿有效） |
| `clr` | I | 1 | 异步复位信号（高电平有效） |
| `in` | I | 8 | 输入 ASCII 字符（`in[7:0]`） |
| `out` | O | 1 | 输出结果（1 表示合法，0 表示非法） |

## 功能要求

1. **核心逻辑**：分条精确描述运算规则、符号性/补码/溢出截断规则，或状态机转移定义（复杂状态机/编码可附紧凑 Markdown 状态转移表或真值表）。
2. **时序与复位**：时序题必须明确时钟边沿、同步/异步复位、有效电平、复位与使能优先级、初始态以及输出拍延迟；纯组合题写明“本题为纯组合逻辑，输出随输入即时更新”。
3. **边界条件**：列出 2-5 条关键边界与易错规格要求。

## 输入输出示例

- 若为时序/状态机/流水线题：给出 5-10 行周期级 Markdown 时序表（`| 周期 | ...输入... | ...输出... | 说明 |`），**严格使用实测真值表中的真实数值**，不得杜撰拍延迟或错误结果。
- 若为纯组合逻辑/ALU/比较器/编码器：给出 4-8 行输入输出样例 Markdown 表（`| 输入... | 输出... | 说明 |`）。

## 提交要求

- 严格遵守顶层模块名与端口定义（名称、方向、位宽完全一致）。
- 模块内不要包含 `$display` 等调试输出语句。
- （若 `forbidden.txt` 或原题明确禁止特定运算符/语句，如 `>`、`<`、`<=`，必须逐条明确写出。）"""

MARS_TEMPLATE_SPEC = """## 题目描述

（简洁准确地说明待实现的 MIPS 汇编任务与核心算法要求；若原题含矩阵/迷宫/图结构图片，改为纯文本 LaTeX 公式、二维 ASCII 矩阵或点边文字说明，不留死链。）

## 输入格式

（精确描述输入行结构、数据类型、读取顺序，以及对应 MARS syscall 约定，如 `syscall 5` 读整数、`syscall 12` 读单字符无换行 / `syscall 8` 读字符串等。）

## 输出格式

（精确描述输出格式：进制、空格/换行分隔、末行换行或尾随空格说明、禁止输出多余提示或 `\\0` 等。）

## 数据范围与约定

- 明确列出变量上下界、数组规模、32 位整数符号性等约束；
- 若原题有指令条数限制（如最大运行指令数 ≤ 100,000），明确保留；
- 列出 2-4 条关键边界条件（如 `n = 1`、重复值、负数、空结果等）。

## 输入输出样例

### 样例 1

**输入**
```text
（精简且真实的合法输入样例）
```

**输出**
```text
（对应标准输出）
```

（若原题给出多组代表性样例，可保留 1-2 组。）

## 参考逻辑（C 语言）

（**可选章节**：仅当原题明确提供 C 语言参考代码或图形式伪代码时保留此节并用 ` ```c ` 代码块呈现；原题未提供参考代码时省略此节，严禁泄露 MIPS 解题代码。）

## 提交要求

- 请勿使用 `.globl main`。
- 不考虑延迟槽（Delay Slot）。
- 使用 `syscall` 结束程序：
```mips
li $v0, 10
syscall
```
- 内存布局设置为 `Compact, Data at Address 0`。"""


def classify_problem_tier(domain: str, raw_desc: str) -> str:
    """按原始题面完整度与死链图片情况将题目划入 Tier A / B1 / B2 / C。"""
    text = (raw_desc or "").strip()
    if len(text) < 60:
        return "A"
    has_img = bool(re.search(r"!\[[^\]]*\]\([^)]+\)|<img\b", text, flags=re.I))
    if has_img:
        if domain == "verilog" and not re.search(r"\|[\s:-]+\|", text):
            return "B1"
        return "B2"
    return "C"


def _collect_ac_pool_all_problems(
    max_raw_per_problem: int = 12,
    max_selected: int = 3,
) -> dict[tuple[str, str], list[str]]:
    """从 Stage 1 缓存为全库所有题目收集最多 `max_selected` 份长度有差异的参考 AC 代码。"""
    buckets: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    seen_hashes: set[tuple[str, str, int]] = set()

    for rec in iter_s1_records():
        key = (rec["domain"], str(rec["problem_id"]))
        if len(buckets[key]) >= max_raw_per_problem:
            continue
        ac = (rec.get("ac_code") or "").strip()
        if not ac or len(ac.splitlines()) > 220 or len(ac) > 7000:
            continue
        sig = (key[0], key[1], hash(ac))
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        buckets[key].append(ac)

    selected: dict[tuple[str, str], list[str]] = {}
    for key, codes in buckets.items():
        codes.sort(key=len)
        if len(codes) <= max_selected:
            selected[key] = codes
        else:
            # 保留多份供仿真筛选，同时在拼入 Prompt 时按需切片
            idxs = [0, len(codes) // 2, len(codes) - 1]
            # 额外保留其它候选供 Verilog 模块名匹配使用
            picked = [codes[i] for i in idxs]
            for c in codes:
                if c not in picked and len(picked) < 6:
                    picked.append(c)
            selected[key] = picked
    return selected


def _has_c_reference_in_raw(raw_desc: str) -> bool:
    """判断原始 MARS 题面是否自带 C 语言参考代码。"""
    if not raw_desc:
        return False
    return bool(re.search(r"##\s*参考代码|```(c|clike)\b", raw_desc, flags=re.I))


def _build_verilog_prompt(
    job: dict[str, Any],
    ev: dict[str, Any],
    ac_for_prompt: list[str],
    repair_feedback: str = "",
) -> str:
    """构造 Verilog 题面规范化/重建的专用 Prompt。"""
    tier = job["tier"]
    tier_guide = {
        "A": "本题原题面缺失或极短（Tier A）。请完全依据下方官方测试点、`tb.v`、仿真真值表与真实 AC 代码，逆向还原出一份与北航原题风格完全一致的考题。",
        "B1": "本题原题面存在死链图片且正文缺失端口定义表（Tier B1）。请保留原题全部正确业务逻辑，并依据 `tb.v` 与仿真真值表补齐精确的 Markdown 端口表和周期级/样例表，彻底移除图片死链。",
        "B2": "本题原题面含死链图片（多为波形图/状态图，Tier B2）。请忠实保留原题所有规格与约束，将死链波形图替换为下方实测真值表（精选 5-10 行并补全“说明”列），将状态图/框图转为清晰的文字或状态转移表。",
        "C": "本题为纯文本原生题面（Tier C）。请忠实保留原题全部功能规格、数值与禁令，仅按下方规范模板统一标题结构、端口表、样例表，并清理残留 HTML 与教学杂音。",
    }[tier]

    ac_blocks = []
    for idx, code in enumerate(ac_for_prompt, 1):
        ac_blocks.append(f"### 参考 AC 实现 {idx}（仅供核对逻辑与边界，严禁泄露进题面）\n```verilog\n{code}\n```")
    ac_text = "\n\n".join(ac_blocks) if ac_blocks else "(无参考 AC，请严格依据原题面与官方测试点)"

    repair_block = ""
    if repair_feedback:
        repair_block = (
            "\n## 上一次输出的质检未通过项（本次必须逐条修复！）\n"
            f"{repair_feedback}\n"
        )

    return f"""你是北京航空航天大学《计算机组成原理》课程资深助教，正在整理一套高质量、纯文本、格式统一的 SFT 标准 Verilog 题库。
请不要执行任何 shell 命令、不要读取任何外部文件，仅依据下方材料直接输出严格符合 JSON Schema 的结果。

## 当前任务分层
- 题目 ID：`{job['problem_id']}` | 原题名：`{job['name']}` | 分层：`Tier {tier}`
- 策略说明：{tier_guide}

## 目标题面模板（`canonical_description` 必须严格采用以下 Markdown 五节骨架）
{VERILOG_TEMPLATE_SPEC}

## 必须遵守的硬性红线
1. **零死链图片与视觉指代**：`canonical_description` 中严禁出现 `![...](...)`、`<img`、`/assets/`、`10.212.`、`http://` 以及“见下图”“如下图所示”“左图”“以波形图所示为准”“示范波形”等措辞。
2. **零 HTML 标签**：不得出现 `<br/>`、`</br>`、`<sub>`、`<sup>`、`<p>`、`<div>`，改用规范 Markdown 或 `$...$`。
3. **零逆向元叙述**：`canonical_description` 必须 100% 是直接面向做题学生的命题口吻，严禁出现“测试材料”“公开测试”“参考代码显示”“通过评测的程序”“据推定”“无法从材料中确认”等字眼；任何推断依据或存疑备注只写进 `audit_notes` 字段。
4. **物理接口 100% 精确**：`top_module_name` 和 `ports` 必须与下方 `tb.v` 解析结果逐字一致；若存在 `forbidden.txt` 禁用符号，必须在 `canonical_description` 的 `## 提交要求` 和 `forbidden_tokens` 中显式列出。
5. **零实现代码泄露**：`canonical_description` 中严禁出现完整 Verilog 模块实现（如 `always @(...)`、`endmodule` 等）。
6. **简洁紧凑**：`canonical_description` 控制在 400–1,400 中文字符，信息完整无废话。
{repair_block}
## 原始题面（可能为空、残缺或含死链图片）
{job['raw_desc'] or '(空)'}

## 本地测试点与仿真物理证据
{ev['evidence_text']}

## 参考 AC 代码
{ac_text}
"""


def _build_mars_prompt(
    job: dict[str, Any],
    ev: dict[str, Any],
    ac_for_prompt: list[str],
    has_c_ref: bool,
    repair_feedback: str = "",
) -> str:
    """构造 MARS (MIPS) 题面规范化/重建的专用 Prompt。"""
    tier = job["tier"]
    tier_guide = {
        "A": "本题原题面缺失或极短（Tier A）。请完全依据下方全部测试点统计、真实样例与参考 AC 代码，逆向还原出一份与北航 P2 原题风格完全一致的考题。",
        "B2": "本题原题面含死链图片（Tier B2）。请忠实保留原题全部规格，将死链图片转化为清晰的纯文本 LaTeX 公式、二维 ASCII 矩阵、点边文字描述或 C 伪代码（视原图语义而定），彻底移除图片标签。",
        "C": "本题为纯文本原生题面（Tier C）。请忠实保留原题全部算法规格、数据范围、指令数限制与 C 参考代码，仅按下方规范模板统一标题、将样例代码块统一为 ```text、清理 HTML 与 MARS 手动输入等杂音。",
    }[tier]

    c_ref_note = (
        "原题**包含 C 语言参考代码**：请在 `## 参考逻辑（C 语言）` 中使用 ```` ```c ```` 代码块完整、准确地保留该 C 语言逻辑。"
        if has_c_ref
        else "原题不含 C 语言参考代码：除非替换原本以图片形式给出的伪代码图，否则不要凭空编造代码；严禁泄露任何 MIPS 汇编解题代码。"
    )

    ac_blocks = []
    for idx, code in enumerate(ac_for_prompt, 1):
        ac_blocks.append(f"### 参考 AC 实现 {idx}（仅供核对 IO 与边界，严禁泄露进题面）\n```mips\n{code}\n```")
    ac_text = "\n\n".join(ac_blocks) if ac_blocks else "(无参考 AC，请严格依据原题面与官方测试点)"

    repair_block = ""
    if repair_feedback:
        repair_block = (
            "\n## 上一次输出的质检未通过项（本次必须逐条修复！）\n"
            f"{repair_feedback}\n"
        )

    return f"""你是北京航空航天大学《计算机组成原理》课程资深助教，正在整理一套高质量、纯文本、格式统一的 SFT 标准 MARS (MIPS) 题库。
请不要执行任何 shell 命令、不要读取任何外部文件，仅依据下方材料直接输出严格符合 JSON Schema 的结果。

## 当前任务分层
- 题目 ID：`{job['problem_id']}` | 原题名：`{job['name']}` | 分层：`Tier {tier}`
- 策略说明：{tier_guide}
- C 参考代码说明：{c_ref_note}

## 目标题面模板（`canonical_description` 必须严格采用以下 Markdown 骨架）
{MARS_TEMPLATE_SPEC}

## 必须遵守的硬性红线
1. **零死链图片与视觉指代**：严禁出现 `![...](...)`、`<img`、`/assets/`、`http://` 以及“见下图”“如下图所示”“左图”“右图”等措辞。
2. **零 HTML 标签与非标准围栏**：不得出现 `<br/>`、`<sub>`、`<sup>`、`<p>`、`<div>` 及 ```` ```none ````；输入输出样例统一使用 ```` ```text ````，退出 syscall 使用 ```` ```mips ````，C 参考逻辑使用 ```` ```c ````。
3. **零逆向元叙述**：`canonical_description` 必须 100% 是直接面向做题学生的命题口吻，严禁出现“测试材料”“公开测试”“参考代码显示”“通过评测的程序”“据推定”“无法从材料中确认”等字眼；任何推断依据或存疑备注只写进 `audit_notes` 字段。
4. **字段约定**：MARS 题 `top_module_name` 必须为空字符串 `""`，`ports` 必须为空数组 `[]`，`forbidden_tokens` 至少包含 `[".globl main"]`。
5. **零 MIPS 解题代码泄露**：除 `## 提交要求` 中固定的两行退出代码（`li $v0, 10` / `syscall`）外，严禁在正文中输出 MIPS 解题代码。
6. **简洁紧凑**：`canonical_description` 控制在 350–1,500 中文字符（含 C 参考代码时可适当放宽至 2,200 字符），信息完整无废话。
{repair_block}
## 原始题面（可能为空、残缺或含死链图片）
{job['raw_desc'] or '(空)'}

## 本地全量测试点统计与精简样例
{ev['evidence_text']}

## 参考 AC 代码
{ac_text}
"""


def validate_canonical_problem(
    res: dict[str, Any],
    domain: str,
    ev: dict[str, Any],
    has_c_ref: bool,
) -> list[str]:
    """对生成的规范化题面执行 5 项确定性门控校验，返回失败原因列表（空列表表示全部通过）。"""
    issues: list[str] = []
    desc = (res.get("canonical_description") or "").strip()

    if len(desc) < 180:
        issues.append(f"正文过短（仅 {len(desc)} 字，需 >= 180 字）")

    # 门控 1：死链图片、HTML 标签与非标准围栏（检查 HTML 时先剥离代码块避免 C 语言 j<p 误报）
    if re.search(r"!\[[^\]]*\]\([^)]+\)|<img\b|/assets/cscore-image|10\.212\.|https?://", desc, re.I):
        issues.append("正文仍残留图片链接或 HTTP URL")
    desc_no_code = re.sub(r"```.*?```", "", desc, flags=re.S)
    if re.search(r"<\s*/?\s*(br|sub|sup|p|div|font|span|table|tr|td)\b[^>]*>", desc_no_code, re.I):
        issues.append("正文仍残留 HTML 标签（如 <br/> / <sub> / <p> 等）")
    if "```none" in desc:
        issues.append("正文仍残留非标准 ```none 代码块，请改为 ```text")

    # 门控 2：视觉死指代与逆向元叙述
    for phrase in VISUAL_DEAD_REFS:
        if phrase in desc:
            issues.append(f"正文包含指向已删图片的视觉死指代词：'{phrase}'")
    for phrase in META_NARRATION_PATTERNS:
        if phrase in desc:
            issues.append(f"正文混入逆向元叙述短语：'{phrase}'（此类说明只能放进 audit_notes）")

    # 门控 3：必需模板章节结构
    if domain == "verilog":
        req_secs = ("## 题目描述", "## 模块规格", "## 功能要求", "## 输入输出示例", "## 提交要求")
        for sec in req_secs:
            if sec not in desc:
                issues.append(f"缺少必需章节标题：{sec}")
        if not re.search(r"\|[\s:-]+\|", desc):
            issues.append("缺少 Markdown 端口/示例表格")

        # 门控 4：Verilog 物理事实交叉校验（模块名、端口、forbidden.txt）
        expected_mod = ev.get("top_module_name") or ""
        got_mod = (res.get("top_module_name") or "").strip()
        if expected_mod and got_mod != expected_mod:
            issues.append(f"top_module_name 不匹配：期望 `{expected_mod}`，实际 `{got_mod}`")
        if expected_mod and expected_mod not in desc:
            issues.append(f"正文中未写明顶层模块名 `{expected_mod}`")

        expected_ports = [p["name"] for p in ev.get("ports", [])]
        got_ports = {p.get("name", "") for p in res.get("ports", [])}
        missing_in_json = [pn for pn in expected_ports if pn not in got_ports]
        if missing_in_json:
            issues.append(f"ports 字段缺失 tb.v 中的端口：{missing_in_json}")
        missing_in_desc = [pn for pn in expected_ports if not re.search(rf"\b{re.escape(pn)}\b", desc)]
        if missing_in_desc:
            issues.append(f"正文中遗漏端口名：{missing_in_desc}")

        for ftok in ev.get("forbidden_tokens", []):
            if ftok not in desc:
                issues.append(f"正文中遗漏官方 forbidden.txt 禁用符号 `{ftok}`")

        # 防 Verilog 代码泄露
        if re.search(r"\bendmodule\b|\balways\s*@\s*\([^)]+\)\s*begin", desc):
            issues.append("正文疑似泄露 Verilog 实现代码（包含 endmodule 或 always @(...) begin）")
    else:
        req_secs = (
            "## 题目描述",
            "## 输入格式",
            "## 输出格式",
            "## 数据范围与约定",
            "## 输入输出样例",
            "## 提交要求",
        )
        for sec in req_secs:
            if sec not in desc:
                issues.append(f"缺少必需章节标题：{sec}")

        # 门控 5：MARS C 参考代码保真 + 防 MIPS 代码泄露
        if has_c_ref and "```c" not in desc.lower():
            issues.append("原题带有 C 语言参考代码，但重写后遗漏了 ```c 参考逻辑代码块")

        # 剔除标准的退出 syscall 片段后再检测 MIPS 汇编泄露
        desc_no_exit = re.sub(
            r"```mips\s*\n\s*li\s+\$v0\s*,\s*10\s*\n\s*syscall\s*\n```",
            "",
            desc,
            flags=re.I,
        )
        if re.search(r"\b(lw|sw|beq|bne|jal|addiu|sll|slt)\s+\$\w+\s*,", desc_no_exit):
            issues.append("正文疑似泄露 MIPS 汇编解题代码（除退出 syscall 外不应含 MIPS 指令）")

    return issues


def _select_smoke_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """挑选覆盖 Tier A/B1/B2/C × Verilog/MARS 的 8 道代表性冒烟题。"""
    by_id = {j["job_id"]: j for j in jobs}
    preferred = [
        # Verilog：A（缺题面时序状态机）、B1（无端口表+图）、B2（有端口表+波形图）、C（纯文本）
        "verilog_25",
        "verilog_6",
        "verilog_145",
        "verilog_202",
        # MARS：A（缺题面）、B2（迷宫图）、C（带 C 参考代码）、C（纯文本标准题）
        "mars_39",
        "mars_38",
        "mars_513",
        "mars_3",
    ]
    picked: list[dict[str, Any]] = []
    for jid in preferred:
        if jid in by_id:
            picked.append(by_id[jid])

    # 若偏好列表有缺失则按分层自动补齐
    if len(picked) < 8:
        used = {j["job_id"] for j in picked}
        for dom, tier in (
            ("verilog", "A"),
            ("verilog", "B1"),
            ("verilog", "B2"),
            ("verilog", "C"),
            ("mars", "A"),
            ("mars", "B2"),
            ("mars", "C"),
        ):
            for j in jobs:
                if j["job_id"] not in used and j["domain"] == dom and j["tier"] == tier:
                    picked.append(j)
                    used.add(j["job_id"])
                    break
    return picked[:8]


def run_p0_reconstruct_specs(
    cfg: CodexConfig,
    smoke: bool = False,
    tier_filter: str = "all",
) -> dict[str, int]:
    """执行 P0.0：全量 246 题 SFT 规范化题目描述重写（兼容旧函数名）。"""
    problems = load_problems()
    ac_map = _collect_ac_pool_all_problems()

    jobs: list[dict[str, Any]] = []
    tier_counter: collections.Counter[str] = collections.Counter()
    for domain in ("verilog", "mars"):
        for pid, p in sorted(problems[domain].items(), key=lambda kv: int(kv[0])):
            raw_desc = (p.get("description") or "").strip()
            tier = classify_problem_tier(domain, raw_desc)
            if tier_filter != "all" and tier != tier_filter:
                continue
            tier_counter[f"{domain}:{tier}"] += 1
            jobs.append(
                {
                    "job_id": f"{domain}_{pid}",
                    "domain": domain,
                    "problem_id": pid,
                    "name": p.get("name", ""),
                    "raw_desc": raw_desc,
                    "tier": tier,
                    "ac_samples": ac_map.get((domain, pid), []),
                }
            )

    print(f"[P0.0-题面规范化] 分层分布: {dict(sorted(tier_counter.items()))}")

    if smoke:
        jobs = _select_smoke_jobs(jobs)
        print(f"[P0.0-题面规范化] Smoke 模式精选 8 题: {[j['job_id'] + '(' + j['tier'] + ')' for j in jobs]}")

    def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
        domain = job["domain"]
        pid = job["problem_id"]
        tier = job["tier"]
        ac_samples = job["ac_samples"]

        if domain == "verilog":
            ev = extract_verilog_evidence(pid, ac_samples=ac_samples, run_sim=True)
            # 按分层控制喂给 Prompt 的参考 AC 数量，兼顾准确性与 Token 效率
            target_mod = ev.get("top_module_name", "")
            ordered_acs = list(ac_samples)
            if target_mod:
                mod_re = re.compile(rf"\bmodule\s+{re.escape(target_mod)}\b")
                ordered_acs.sort(key=lambda c: (0 if mod_re.search(c) else 1, len(c)))
            ac_limit = 3 if tier in ("A", "B1") else (1 if tier == "B2" else 0)
            ac_for_prompt = ordered_acs[:ac_limit]
            has_c_ref = False
            prompt = _build_verilog_prompt(job, ev, ac_for_prompt)
        else:
            ev = extract_mars_evidence(pid)
            ac_limit = 3 if tier == "A" else (1 if tier == "B2" else 0)
            ac_for_prompt = ac_samples[:ac_limit]
            has_c_ref = _has_c_reference_in_raw(job["raw_desc"])
            prompt = _build_mars_prompt(job, ev, ac_for_prompt, has_c_ref=has_c_ref)

        res = call_codex_json(prompt, CANONICAL_PROBLEM_SCHEMA, cfg, tag=f"p0_canon:{domain}_{pid}")
        issues = validate_canonical_problem(res, domain=domain, ev=ev, has_c_ref=has_c_ref)
        repaired = False

        # 若首次输出触发任意硬门控，立即执行 1 次针对性修复重试
        if issues:
            repair_msg = (
                "以下门控检查项未通过，请逐条修正后重新输出完整 JSON：\n"
                + "\n".join(f"- {iss}" for iss in issues)
                + "\n\n你上一次输出的 canonical_description 如下（供局部修正）：\n"
                + (res.get("canonical_description") or "")[:2500]
            )
            if domain == "verilog":
                prompt2 = _build_verilog_prompt(job, ev, ac_for_prompt, repair_feedback=repair_msg)
            else:
                prompt2 = _build_mars_prompt(
                    job, ev, ac_for_prompt, has_c_ref=has_c_ref, repair_feedback=repair_msg
                )
            res = call_codex_json(
                prompt2, CANONICAL_PROBLEM_SCHEMA, cfg, tag=f"p0_canon_fix:{domain}_{pid}"
            )
            issues = validate_canonical_problem(res, domain=domain, ev=ev, has_c_ref=has_c_ref)
            repaired = True

        # 补充系统元信息便于追溯与看板汇总
        res["job_id"] = job["job_id"]
        res["problem_id"] = str(pid)
        res["domain"] = domain
        res["tier"] = tier
        res["orig_name"] = job["name"]
        res["orig_desc_len"] = len(job["raw_desc"])
        res["num_ac_refs"] = len(ac_for_prompt)
        res["sim_table_used"] = bool(ev.get("sim_ok", False)) if domain == "verilog" else False
        res["gate_ok"] = len(issues) == 0
        res["gate_issues"] = issues
        res["repaired_once"] = repaired
        return [res]

    return run_parallel_jobs(
        stage_name="P0.0-全量题面规范化",
        jobs=jobs,
        worker_fn=_worker,
        output_jsonl=CANONICAL_OUT,
        key_field="job_id",
        max_workers=cfg.workers,
    )


def run_p0_extract_taxonomy(cfg: CodexConfig, smoke: bool = False) -> dict[str, Any]:
    """执行 P0.1：从真实学生小 diff 提交对中提炼北航 Verilog / MARS 专属高频错因分类表。"""
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    if TAXONOMY_OUT.exists() and not smoke:
        existing = json.loads(TAXONOMY_OUT.read_text(encoding="utf-8"))
        if "verilog" in existing and "mars" in existing:
            print(f"[P0.1-错因表提炼] 已存在 {TAXONOMY_OUT}，跳过。")
            return existing

    # 为每个领域收集分散在不同题目的真实小 diff 样本（每题最多 2 条）
    rng = random.Random(42)
    candidates: dict[str, list[dict[str, Any]]] = {"verilog": [], "mars": []}
    per_prob_count: dict[tuple[str, str], int] = collections.Counter()

    for rec in iter_s1_records():
        d = rec["domain"]
        pid = str(rec["problem_id"])
        if per_prob_count[(d, pid)] >= 2:
            continue
        fc = rec.get("fail_code") or ""
        ac = rec.get("ac_code") or ""
        if len(fc) > 3500 or len(ac) > 3500:
            continue
        diff = compute_line_diff_stats(fc, ac)
        if 1 <= diff["changed_lines"] <= 8 and diff["unified_diff"]:
            per_prob_count[(d, pid)] += 1
            candidates[d].append(
                {
                    "problem_id": pid,
                    "error_type": rec.get("error_type", ""),
                    "fail_comment": (rec.get("fail_comment") or "")[:200],
                    "unified_diff": diff["unified_diff"][:900],
                }
            )

    out_tax: dict[str, Any] = {}
    sample_n = 25 if smoke else 60
    for domain in ("verilog", "mars"):
        pool = candidates[domain]
        rng.shuffle(pool)
        picked = pool[:sample_n]

        snippets = []
        for idx, item in enumerate(picked, 1):
            snippets.append(
                f"--- 样例 {idx} (pid={item['problem_id']}, err={item['error_type']}) ---\n"
                f"反馈: {item['fail_comment']}\n"
                f"{item['unified_diff']}"
            )
        joined = "\n\n".join(snippets)

        prompt = f"""你是资深硬件与计算机组成原理教学专家（精通北航 CO 课程 Verilog 与 MIPS/MARS 作业）。
请不要执行任何 shell 命令、不要读取任何外部文件，直接根据下方 {len(picked)} 条真实学生 `Fail -> AC` 最小修复 diff，归纳一份**系统化、高覆盖度的真实学生高频错因分类表（Bug Taxonomy）**。

要求：
1. 针对 `{domain}` 领域输出 **12 到 16 个**彼此互斥、颗粒度适中的高频错因类别；
2. 类别既要覆盖真实逻辑/语义误区（WA 占主体），也要覆盖常见语法/编译/运行时/死循环错误（CE/RE/TLE），不要只停留在“少写分号”这类浅层手滑；
3. 每个类别必须给出具体的 `cognitive_misconception`（为什么学生会这么写错）和可操作的 `injection_recipe`（后续如何对任意正确代码做 1-2 处最小改动来高保真注入该类错误）。

## 真实学生最小修复 Diff 抽样（共 {len(picked)} 条）
{joined}
"""
        res = call_codex_json(prompt, TAXONOMY_SCHEMA, cfg, tag=f"p0_tax:{domain}")
        out_tax[domain] = res
        print(
            f"[P0.1-错因表提炼] {domain} 完成：提炼出 {len(res.get('categories', []))} 类真实错因。"
        )

    TAXONOMY_OUT.write_text(json.dumps(out_tax, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_tax


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 P0.0 全量题面规范化与 P0.1 真实错因表提炼")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--service-tier", default="priority")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=120, help="单次 Codex 调用超时秒数（快速重试防代理卡死）")
    parser.add_argument("--smoke", action="store_true", help="仅跑覆盖 4 个分层的 8 题冒烟集")
    parser.add_argument("--tier", choices=["all", "A", "B1", "B2", "C"], default="all")
    parser.add_argument("--only", choices=["all", "spec", "tax"], default="all")
    args = parser.parse_args()

    cfg = CodexConfig(
        model=args.model,
        effort=args.effort,
        service_tier=args.service_tier,
        timeout_sec=args.timeout,
        workers=args.workers,
    )
    if args.only in ("all", "spec"):
        run_p0_reconstruct_specs(cfg, smoke=args.smoke, tier_filter=args.tier)
    if args.only in ("all", "tax"):
        run_p0_extract_taxonomy(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()
