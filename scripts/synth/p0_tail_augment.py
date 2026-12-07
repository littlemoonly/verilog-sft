"""P0.2 长尾稀疏题多样化参考 AC 生成 + P0.3 真实错因引导的语义级 Bug 注入。

核心设计：
1. 针对真实样本量低于阈值（默认 < 30 条）的长尾题（约 105-120 道，100% 带官方测试点），
   先生成 4-5 份不同实现风格的参考 AC 代码，避免所有注入 bug 雷同于同一模板；
2. 随后结合真实学生 AC（若有）与合成多样化 AC，按 P0.1 真实错因表定向注入 5-6 个语义 bug；
3. Bug 注入采用 `inject_blocks` 增量替换块而非重写整文件，既节省 5x 输出 token，又从结构上
   保证最小 diff，反向直接确定性还原出 100% 可 apply 的 Search/Replace 最小修复补丁。
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.synth.codex_runner import (
    SYNTH_DIR,
    CodexConfig,
    apply_patch_blocks,
    call_codex_json,
    check_hint_leakage,
    compute_line_diff_stats,
    extract_testcase_summary,
    format_search_replace_blocks,
    iter_s1_records,
    load_effective_descriptions,
    load_problems,
    run_parallel_jobs,
)
from scripts.synth.schemas import TAIL_AC_SCHEMA, TAIL_BUGS_SCHEMA

TAIL_AC_OUT = SYNTH_DIR / "p0_tail_ac.jsonl"
TAIL_BUGS_OUT = SYNTH_DIR / "p0_tail_bugs.jsonl"
TAXONOMY_PATH = SYNTH_DIR / "p0_bug_taxonomy.json"


def _count_s1_by_problem() -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[str]]]:
    """统计每题在 S1 中的真实对数，并顺便为长尾题收集最多 3 份风格迥异的真实 AC 源码。"""
    counts: dict[tuple[str, str], int] = collections.Counter()
    ac_pool: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    seen: set[tuple[str, str, int]] = set()

    for rec in iter_s1_records():
        key = (rec["domain"], str(rec["problem_id"]))
        counts[key] += 1
        if len(ac_pool[key]) < 12:
            ac = (rec.get("ac_code") or "").strip()
            if ac and 5 <= len(ac.splitlines()) <= 200 and len(ac) <= 6500:
                sig = (key[0], key[1], hash(ac))
                if sig not in seen:
                    seen.add(sig)
                    ac_pool[key].append(ac)

    # 每题按代码长度均匀挑选最多 3 份真实 AC
    picked_ac: dict[tuple[str, str], list[str]] = {}
    for key, codes in ac_pool.items():
        codes.sort(key=len)
        if len(codes) <= 3:
            picked_ac[key] = codes
        else:
            picked_ac[key] = [codes[0], codes[len(codes) // 2], codes[-1]]
    return counts, picked_ac


def _load_taxonomy_text() -> dict[str, list[dict[str, Any]]]:
    """读取 P0.1 产出的错因表；若尚未生成则回退到内置北航 CO 经典错因清单。"""
    if TAXONOMY_PATH.exists():
        raw = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
        out = {}
        for d in ("verilog", "mars"):
            cats = raw.get(d, {}).get("categories", [])
            if cats:
                out[d] = cats
        if "verilog" in out and "mars" in out:
            return out

    # 兜底内置错因表，确保即使单独运行 P0.3 也能保证语义注入质量
    return {
        "verilog": [
            {
                "id": "blocking_nonblocking_misuse",
                "name_cn": "时序/组合逻辑阻塞与非阻塞赋值混用",
                "error_mode": "WA",
                "cognitive_misconception": "在 posedge clk 时序块误用阻塞赋值导致流水/交换顺序错乱，或在组合块误用非阻塞赋值",
                "injection_recipe": "将时序 always 块中存在读写依赖的 <= 改为 = 或交换两行赋值顺序",
            },
            {
                "id": "bitwidth_truncation_or_signed",
                "name_cn": "位宽不匹配、截断或有/无符号扩展错误",
                "error_mode": "WA",
                "cognitive_misconception": "忽略进位扩展位宽、拼接顺序颠倒或未声明 $signed 导致算术右移/比较出错",
                "injection_recipe": "去掉关键 $signed 包装、将 >>> 改为 >>、或把位宽声明/切片边界偏移 1 位",
            },
            {
                "id": "reset_or_init_missing",
                "name_cn": "复位条件/极性错误或寄存器未初始化",
                "error_mode": "WA",
                "cognitive_misconception": "同步/异步复位写反、遗漏部分寄存器清零、或缺少 initial 清零导致仿真输出 X 态",
                "injection_recipe": "在 reset 分支漏清零一个状态/输出寄存器，或将异步复位敏感边沿/有效电平写错",
            },
            {
                "id": "fsm_transition_or_latch",
                "name_cn": "状态机跳转条件漏分支或意外产生锁存器",
                "error_mode": "WA",
                "cognitive_misconception": "组合逻辑 if/case 缺少 default/else 分支，或状态跳转边界条件漏判重入前缀",
                "injection_recipe": "删除 case 中的 default 分支，或将某状态在失配时的回退目标状态错写为初始态",
            },
            {
                "id": "sensitivity_or_wire_reg_ce",
                "name_cn": "wire/reg 类型声明错误或敏感列表遗漏信号",
                "error_mode": "MIXED",
                "cognitive_misconception": "在 always 块中对 wire 赋值触发 CE，或手动写敏感列表漏掉输入信号导致仿真不更新",
                "injection_recipe": "删去输出端口的 reg 声明（CE），或将 always @(*) 改为漏信号的手动敏感列表（WA）",
            },
            {
                "id": "operator_precedence_or_off_by_one",
                "name_cn": "运算符优先级误解或循环/计数边界差一",
                "error_mode": "WA",
                "cognitive_misconception": "比较运算符与位运算符混用未加括号，或计数器上限 >= 与 > 混用差 1 周期",
                "injection_recipe": "修改计数/循环终止条件（如 < 改为 <= 或减 1）或去掉影响优先级的括号",
            },
        ],
        "mars": [
            {
                "id": "stack_frame_ra_save_restore",
                "name_cn": "递归/函数调用未正确保存或恢复 $ra 与 $sp",
                "error_mode": "RE",
                "cognitive_misconception": "jal 调用子过程覆盖 $ra，或出栈时 $sp 恢复偏移量与入栈不一致",
                "injection_recipe": "删除一次 $ra 的压栈/出栈，或使函数返回前 $sp 增量与入口减量不匹配",
            },
            {
                "id": "byte_word_offset_misuse",
                "name_cn": "数组按字访问忘记左移 2 位（乘 4）或未对齐",
                "error_mode": "RE",
                "cognitive_misconception": "把元素下标直接当作字节偏移传给 lw/sw 导致地址不对齐异常或越界",
                "injection_recipe": "去掉数组下标的 sll $t, $t, 2 或将基址步长 4 误改为 1",
            },
            {
                "id": "loop_bound_or_branch_cond",
                "name_cn": "循环边界差一或分支条件指令用反",
                "error_mode": "WA",
                "cognitive_misconception": "beq/bne、bge/bgt、slt 寄存器顺序写反导致多循环一次或提前跳出",
                "injection_recipe": "将 beq 与 bne、或 blt 与 ble、或 slt 两个源操作数对调",
            },
            {
                "id": "caller_callee_reg_clobber",
                "name_cn": "临时寄存器跨函数调用被覆盖或未初始化",
                "error_mode": "WA",
                "cognitive_misconception": "在 jal 前将循环变量存入被子函数修改的 $t 寄存器且未入栈保存",
                "injection_recipe": "在子函数/内层循环中复用并覆盖外层正在使用的寄存器，或漏写寄存器清零",
            },
            {
                "id": "signed_unsigned_or_syscall",
                "name_cn": "syscall 服务号/参数寄存器错误或有/无符号加载混用",
                "error_mode": "WA",
                "cognitive_misconception": "打印字符(11)/整数(1)/字符串(4) 编号混用，或未将待输出值放入 $a0",
                "injection_recipe": "错用 syscall 编号、遗漏换行符输出，或将 lb 与 lbu 混用",
            },
            {
                "id": "infinite_loop_tle",
                "name_cn": "循环变量忘记递增或跳转标签写错导致死循环",
                "error_mode": "TLE",
                "cognitive_misconception": "分支跳转跳过循环递增语句，或 j 目标标签指向初始化之前",
                "injection_recipe": "将 continue 分支直接跳回循环头而跳过 addi 递增，或跳回初始化标签",
            },
        ],
    }


def run_p0_tail_ac(
    cfg: CodexConfig,
    tail_threshold: int = 30,
    solutions_per_problem: int = 4,
    smoke: bool = False,
) -> dict[str, int]:
    """执行 P0.2：为所有样本数 < tail_threshold 的长尾题生成多样化参考 AC 代码。"""
    problems = load_problems()
    eff_desc = load_effective_descriptions(problems)
    counts, real_ac_map = _count_s1_by_problem()

    jobs: list[dict[str, Any]] = []
    for domain in ("verilog", "mars"):
        for pid, p in sorted(problems[domain].items(), key=lambda kv: int(kv[0])):
            cnt = counts.get((domain, pid), 0)
            if cnt >= tail_threshold:
                continue
            jobs.append(
                {
                    "job_id": f"{domain}_{pid}",
                    "domain": domain,
                    "problem_id": pid,
                    "real_count": cnt,
                    "description": eff_desc[(domain, pid)],
                    "real_ac_hint": real_ac_map.get((domain, pid), [])[:1],
                }
            )

    if smoke:
        v_jobs = [j for j in jobs if j["domain"] == "verilog"][:2]
        m_jobs = [j for j in jobs if j["domain"] == "mars"][:2]
        jobs = v_jobs + m_jobs

    def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
        domain = job["domain"]
        pid = job["problem_id"]
        tc_summary = extract_testcase_summary(domain, pid, max_zips=2, max_chars=2000)
        lang_req = (
            "严格兼容 Verilog-2005 (`iverilog -g2005`)，顶层模块名与端口名/位宽必须与测试点 `tb.v` 完全一致，严禁包含 testbench 或多余 `$display`。"
            if domain == "verilog"
            else "严格兼容课程版 MARS 4.5 MIPS 汇编（注意不含延迟槽或按标准 MARS 顺序执行，必须以 syscall 10 正常结束，输入输出格式与测试点 `input.txt`/`standard.txt` 完全一致）。"
        )
        style_hint = (
            "风格差异化示例：一段式 vs 三段式状态机、assign 数据流 vs always 行为级、for 循环 vs 显式展开、case vs if-else 层次结构等。"
            if domain == "verilog"
            else "风格差异化示例：迭代 vs 递归、不同寄存器与栈帧组织、指针步进 vs 下标偏移计算、内联逻辑 vs 清晰子函数封装等。"
        )
        ref_sec = ""
        if job["real_ac_hint"]:
            ref_sec = f"\n## 已有真实参考实现（仅用于核对接口与输出格式，请务必写出不同风格的新实现）\n```\n{job['real_ac_hint'][0]}\n```\n"

        prompt = f"""你是北航计算机组成原理课程金牌助教。
请不要执行任何 shell 命令、不要读取任何外部文件，直接返回符合 JSON Schema 的结构化结果。

任务：为下方长尾题目一次性编写 **{solutions_per_problem} 份架构与代码风格明显不同、但均严格正确**的参考 AC 实现，供后续构造多样化教学调试样本使用。

硬性要求：
1. {lang_req}
2. {style_hint}
3. 每份 `code` 字段只放纯源代码（不要包裹 ``` 围栏），注释精简或适度贴近真实学生风格，代码长度控制在 180 行以内。

- 领域：{domain}
- 题目 ID：{pid}

## 题目描述
{job['description']}

## 官方测试点摘要（务必核对模块名/端口/输入输出格式）
{tc_summary}
{ref_sec}
"""
        res = call_codex_json(prompt, TAIL_AC_SCHEMA, cfg, tag=f"p0_ac:{domain}_{pid}")
        rows: list[dict[str, Any]] = []
        for idx, sol in enumerate(res.get("solutions", []), 1):
            code = (sol.get("code") or "").strip()
            if not code:
                continue
            rows.append(
                {
                    "job_id": job["job_id"],
                    "seed_id": f"syn_{domain}_{pid}_{idx}",
                    "domain": domain,
                    "problem_id": str(pid),
                    "source": "synthetic_ac",
                    "style_tag": sol.get("style_tag", f"style_{idx}"),
                    "design_notes": sol.get("design_notes", ""),
                    "ac_code": code,
                    "_codex_meta": res.get("_codex_meta", {}),
                }
            )
        return rows

    return run_parallel_jobs(
        stage_name="P0.2-长尾多样化AC",
        jobs=jobs,
        worker_fn=_worker,
        output_jsonl=TAIL_AC_OUT,
        key_field="job_id",
        max_workers=cfg.workers,
    )


def run_p0_tail_bugs(
    cfg: CodexConfig,
    tail_threshold: int = 30,
    max_seeds_per_problem: int = 5,
    bugs_per_seed: int = 5,
    smoke: bool = False,
) -> dict[str, int]:
    """执行 P0.3：针对长尾题的每个参考 AC 种子，按真实错因表注入语义 Bug 并反向构造最小修复对。"""
    problems = load_problems()
    eff_desc = load_effective_descriptions(problems)
    counts, real_ac_map = _count_s1_by_problem()
    taxonomy = _load_taxonomy_text()

    # 加载 P0.2 已生成的合成多样化 AC
    syn_ac_map: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    if TAIL_AC_OUT.exists():
        with open(TAIL_AC_OUT, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                syn_ac_map[(obj["domain"], str(obj["problem_id"]))].append(obj)

    jobs: list[dict[str, Any]] = []
    for domain in ("verilog", "mars"):
        for pid in sorted(problems[domain].keys(), key=int):
            cnt = counts.get((domain, pid), 0)
            if cnt >= tail_threshold:
                continue

            # 混合真实学生 AC（最多 2 份）与 P0.2 合成 AC（补足到 max_seeds_per_problem）
            seeds: list[dict[str, Any]] = []
            for r_idx, rac in enumerate(real_ac_map.get((domain, pid), [])[:2], 1):
                seeds.append(
                    {
                        "seed_id": f"real_{domain}_{pid}_{r_idx}",
                        "source": "real_ac",
                        "style_tag": f"real_student_{r_idx}",
                        "ac_code": rac,
                    }
                )
            for s_obj in syn_ac_map.get((domain, pid), []):
                if len(seeds) >= max_seeds_per_problem:
                    break
                seeds.append(
                    {
                        "seed_id": s_obj["seed_id"],
                        "source": "synthetic_ac",
                        "style_tag": s_obj.get("style_tag", "syn"),
                        "ac_code": s_obj["ac_code"],
                    }
                )

            for sd in seeds:
                jobs.append(
                    {
                        "job_id": sd["seed_id"],
                        "domain": domain,
                        "problem_id": str(pid),
                        "seed_source": sd["source"],
                        "style_tag": sd["style_tag"],
                        "ac_code": sd["ac_code"],
                        "description": eff_desc[(domain, pid)],
                    }
                )

    if smoke:
        v_jobs = [j for j in jobs if j["domain"] == "verilog"][:2]
        m_jobs = [j for j in jobs if j["domain"] == "mars"][:2]
        jobs = v_jobs + m_jobs

    rng = random.Random(2026)

    def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
        domain = job["domain"]
        pid = job["problem_id"]
        cats = list(taxonomy[domain])
        rng.shuffle(cats)
        chosen_cats = cats[: min(len(cats), max(bugs_per_seed + 3, 8))]
        tax_lines = "\n".join(
            f"- `{c['id']}` ({c['name_cn']}, 常见结果={c['error_mode']}): {c['cognitive_misconception']} | 注入手法: {c['injection_recipe']}"
            for c in chosen_cats
        )

        lang_tag = "verilog" if domain == "verilog" else "mips"
        prompt = f"""你是北航计算机组成原理资深教学与自动程序修复专家。
请不要执行任何 shell 命令、不要读取任何外部文件，直接输出符合 JSON Schema 的结构化结果。

任务：基于下方通过测试的参考代码 `AC Code`，定向注入 **{bugs_per_seed} 个彼此不同、高度逼真的学生常见错误**，并为每个错误同步撰写修复推理链与不泄题教学提示。

严格要求：
1. **真实语义错误优先**：从下方真实错因列表中挑选 {bugs_per_seed} 个最贴合本题结构的不同 `bug_category`（优先覆盖逻辑/时序/边界/寄存器/栈帧等 WA/RE/TLE 语义错，最多包含 1 个 CE 编译错），禁止做无意义注释修改或等价变形（注入后代码必须**真正无法通过题目测试**！）；
2. **精确增量注入块 (`inject_blocks`)**：
   - 每个错误用 **1-2 个** `{{search, replace}}` 块描述如何把 `AC Code` 改成有 bug 的学生代码；
   - `search` 必须与下方 `AC Code` 中的连续若干行**逐字符完全一致**（包含 2-3 行上下文以确保在 `AC Code` 中唯一出现 1 次）；
   - `replace` 是注入错误后的片段，改动要克制（总计 1-8 行），保持其余代码原封不动；
3. **修复推理 (`short_cot`)**：站在“看到学生错误代码并做最小修复”的视角，用 80-180 字中文简洁说明错因定位与最小修改理由；
4. **分级教学提示 (`hint_l1`, `hint_l2`)**：严格禁止泄题！严禁包含代码块、寄存器完整指令或直接说出修改后的代码行。

- 领域：{domain}
- 题目 ID：{pid}

## 题目描述
{job['description']}

## 可选真实学生错因列表
{tax_lines}

## 参考 AC 代码（`search` 必须从此代码中逐字截取）
```{lang_tag}
{job['ac_code']}
```
"""
        res = call_codex_json(prompt, TAIL_BUGS_SCHEMA, cfg, tag=f"p0_bug:{job['job_id']}")
        rows: list[dict[str, Any]] = []
        for idx, bug in enumerate(res.get("injected_bugs", []), 1):
            inject_blocks = bug.get("inject_blocks", [])
            ok, buggy_code, status = apply_patch_blocks(job["ac_code"], inject_blocks)
            # 反向构造最小修复补丁（buggy_code -> ac_code）并二次校验往返 100% 精确还原
            repair_blocks = [
                {"search": b["replace"], "replace": b["search"]}
                for b in reversed(inject_blocks)
            ]
            if ok:
                rt_ok, restored_ac, rt_status = apply_patch_blocks(buggy_code, repair_blocks)
                roundtrip_exact = rt_ok and (
                    restored_ac.strip() == job["ac_code"].replace("\r\n", "\n").strip()
                )
            else:
                rt_ok, rt_status, roundtrip_exact = False, f"inject_failed:{status}", False

            diff_stat = compute_line_diff_stats(buggy_code, job["ac_code"]) if ok else {}
            rows.append(
                {
                    "job_id": job["job_id"],
                    "synth_id": f"{job['job_id']}_bug{idx}",
                    "domain": domain,
                    "problem_id": str(pid),
                    "seed_source": job["seed_source"],
                    "style_tag": job["style_tag"],
                    "bug_category": bug.get("bug_category", ""),
                    "expected_error_type": bug.get("expected_error_type", "WA"),
                    "simulated_feedback": bug.get("simulated_feedback", ""),
                    "inject_apply_ok": ok,
                    "inject_status": status,
                    "roundtrip_exact": roundtrip_exact,
                    "roundtrip_status": rt_status,
                    "fail_code": buggy_code if ok else "",
                    "ac_code": job["ac_code"],
                    "repair_blocks": repair_blocks if roundtrip_exact else [],
                    "repair_patch_text": format_search_replace_blocks(repair_blocks)
                    if roundtrip_exact
                    else "",
                    "changed_lines": diff_stat.get("changed_lines", -1),
                    "line_edit_ratio": diff_stat.get("line_edit_ratio", -1.0),
                    "short_cot": bug.get("short_cot", ""),
                    "hint_l1": bug.get("hint_l1", ""),
                    "hint_l2": bug.get("hint_l2", ""),
                    "hint_l1_clean": check_hint_leakage(bug.get("hint_l1", "")),
                    "hint_l2_clean": check_hint_leakage(bug.get("hint_l2", "")),
                    "_codex_meta": res.get("_codex_meta", {}),
                }
            )
        return rows

    return run_parallel_jobs(
        stage_name="P0.3-长尾语义Bug注入",
        jobs=jobs,
        worker_fn=_worker,
        output_jsonl=TAIL_BUGS_OUT,
        key_field="job_id",
        max_workers=cfg.workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 P0.2 长尾多样化 AC 与 P0.3 语义 Bug 注入")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--service-tier", default="priority")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tail-threshold", type=int, default=30, help="样本数小于该阈值的题视为长尾题")
    parser.add_argument("--solutions-per-problem", type=int, default=4)
    parser.add_argument("--max-seeds-per-problem", type=int, default=5)
    parser.add_argument("--bugs-per-seed", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", choices=["all", "ac", "bug"], default="all")
    args = parser.parse_args()

    cfg = CodexConfig(
        model=args.model,
        effort=args.effort,
        service_tier=args.service_tier,
        workers=args.workers,
    )
    if args.only in ("all", "ac"):
        run_p0_tail_ac(
            cfg,
            tail_threshold=args.tail_threshold,
            solutions_per_problem=args.solutions_per_problem,
            smoke=args.smoke,
        )
    if args.only in ("all", "bug"):
        run_p0_tail_bugs(
            cfg,
            tail_threshold=args.tail_threshold,
            max_seeds_per_problem=args.max_seeds_per_problem,
            bugs_per_seed=args.bugs_per_seed,
            smoke=args.smoke,
        )


if __name__ == "__main__":
    main()
