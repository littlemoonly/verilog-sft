"""P1 救活大 Diff 真实学生错误代码：生成沿学生原思路的优质最小修复 Patch + 短 CoT + 教学提示。

核心设计：
1. 从 `s1_normalized.jsonl` 筛选原本会被 Stage 3 丢弃的大 diff（>15 行）真实学生失败代码；
2. 按题目均衡封顶抽样（默认 Verilog ~2,400 + MARS ~1,600，按 1.5:1 配比，优先保中尾题）；
3. 同题微批打包（每批 3 条共享同一份题面描述，大幅压缩输入 token）；
4. 刻意不给学生最终重写后的 `ac_code`，强制模型沿学生原始思路给出 <=15 行的 Search/Replace 最小补丁，
   并在落盘时立即校验 `apply_patch_blocks` 与粗略编辑比（明天再由本地官方测试点做免费真值验真）。
"""

from __future__ import annotations

import argparse
import collections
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
    format_search_replace_blocks,
    iter_s1_records,
    load_effective_descriptions,
    load_problems,
    run_parallel_jobs,
)
from scripts.synth.schemas import RESCUE_MINIMAL_BATCH_SCHEMA

P1_OUT = SYNTH_DIR / "p1_rescued_minimal.jsonl"


def _select_big_diff_pool(
    target_verilog: int,
    target_mars: int,
    max_per_problem: int,
) -> list[dict[str, Any]]:
    """按题目均衡抽取大 Diff 真实学生失败代码池（优先保留完整、非空壳且未重复的失败代码）。"""
    by_dom_pid: dict[str, dict[str, list[dict[str, Any]]]] = {
        "verilog": collections.defaultdict(list),
        "mars": collections.defaultdict(list),
    }
    seen_user_prob: set[tuple[str, str, str]] = set()
    seen_code_hash: set[tuple[str, str, int]] = set()

    for rec in iter_s1_records():
        d = rec["domain"]
        pid = str(rec["problem_id"])
        fc = (rec.get("fail_code") or "").strip()
        ac = (rec.get("ac_code") or "").strip()
        lines = fc.splitlines()
        # 过滤极短空壳（<8 行，难以最小修复）或超长文件（>220 行）
        if len(lines) < 8 or len(lines) > 220 or len(fc) > 6500:
            continue

        diff = compute_line_diff_stats(fc, ac)
        if diff["changed_lines"] <= 15:
            continue

        # 单人单题与完全相同 fail_code 去重
        ukey = (d, pid, str(rec.get("user_hash", "")))
        ckey = (d, pid, hash(fc))
        if ukey in seen_user_prob or ckey in seen_code_hash:
            continue
        seen_user_prob.add(ukey)
        seen_code_hash.add(ckey)

        by_dom_pid[d][pid].append(
            {
                "pair_id": rec["pair_id"],
                "domain": d,
                "problem_id": pid,
                "user_hash": rec.get("user_hash", ""),
                "error_type": rec.get("error_type", ""),
                "fail_comment": (rec.get("fail_comment") or "").strip(),
                "fail_code": fc,
                "orig_changed_lines": diff["changed_lines"],
            }
        )

    # 轮询均衡抽取：按题内样本量从小到大排序，优先拿满中尾题，再限制头部题封顶
    rng = random.Random(202601)
    selected: list[dict[str, Any]] = []
    targets = {"verilog": target_verilog, "mars": target_mars}

    for d in ("verilog", "mars"):
        cap_total = targets[d]
        pid_lists = []
        for pid, items in by_dom_pid[d].items():
            rng.shuffle(items)
            pid_lists.append((pid, items[:max_per_problem]))
        # 优先保证稀疏题全部被选到，随后轮询各题
        pid_lists.sort(key=lambda x: len(x[1]))

        picked_d: list[dict[str, Any]] = []
        round_idx = 0
        while len(picked_d) < cap_total:
            progressed = False
            for _, items in pid_lists:
                if round_idx < len(items):
                    picked_d.append(items[round_idx])
                    progressed = True
                    if len(picked_d) >= cap_total:
                        break
            if not progressed:
                break
            round_idx += 1

        print(f"[P1-选样] {d}: 选中 {len(picked_d)} 条大 Diff 样本（覆盖 {len(pid_lists)} 题）")
        selected.extend(picked_d)

    return selected


def _pack_same_problem_batches(
    records: list[dict[str, Any]],
    batch_size: int = 3,
) -> list[dict[str, Any]]:
    """尽量将同一 `(domain, problem_id)` 的记录打进同一微批，共享一份题面描述省 token。"""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        grouped[(r["domain"], r["problem_id"])].append(r)

    jobs: list[dict[str, Any]] = []
    # 先把每题满 batch_size 的切成同题微批，余数按同领域合并
    leftovers: dict[str, list[dict[str, Any]]] = {"verilog": [], "mars": []}

    for (d, pid), items in sorted(grouped.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        idx = 0
        while idx + batch_size <= len(items):
            chunk = items[idx : idx + batch_size]
            jobs.append(
                {
                    "job_id": f"p1_{d}_{pid}_b{idx // batch_size}",
                    "domain": d,
                    "shared_pid": pid,
                    "items": chunk,
                }
            )
            idx += batch_size
        if idx < len(items):
            leftovers[d].extend(items[idx:])

    for d in ("verilog", "mars"):
        rem = leftovers[d]
        for i in range(0, len(rem), batch_size):
            chunk = rem[i : i + batch_size]
            pids_tag = "_".join(sorted({c["problem_id"] for c in chunk}))
            jobs.append(
                {
                    "job_id": f"p1_{d}_mix_{i // batch_size}_{pids_tag[:24]}",
                    "domain": d,
                    "shared_pid": None,
                    "items": chunk,
                }
            )
    return jobs


def run_p1_rescue(
    cfg: CodexConfig,
    target_verilog: int = 2400,
    target_mars: int = 1600,
    max_per_problem: int = 45,
    batch_size: int = 3,
    smoke: bool = False,
) -> dict[str, int]:
    """执行 P1 救活大 Diff 真实学生错误代码批跑任务。"""
    problems = load_problems()
    eff_desc = load_effective_descriptions(problems)

    if smoke:
        target_verilog, target_mars = 6, 6
    pool = _select_big_diff_pool(target_verilog, target_mars, max_per_problem)
    jobs = _pack_same_problem_batches(pool, batch_size=batch_size)
    if smoke:
        v_jobs = [j for j in jobs if j["domain"] == "verilog"][:1]
        m_jobs = [j for j in jobs if j["domain"] == "mars"][:1]
        jobs = v_jobs + m_jobs

    def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
        domain = job["domain"]
        lang_tag = "verilog" if domain == "verilog" else "mips"
        items = job["items"]

        if job["shared_pid"] is not None:
            shared_header = (
                f"## 共享题目描述 (domain={domain}, problem_id={job['shared_pid']})\n"
                f"{eff_desc[(domain, job['shared_pid'])]}\n"
            )
        else:
            shared_header = ""

        case_texts: list[str] = []
        for idx, it in enumerate(items, 1):
            desc_line = (
                ""
                if job["shared_pid"] is not None
                else f"### 题目描述 (problem_id={it['problem_id']})\n{eff_desc[(domain, it['problem_id'])]}\n"
            )
            fb = it["fail_comment"] or "(未提供详细报错，请结合题面静态排查逻辑/语法错误)"
            case_texts.append(
                f"========== 样本 {idx} | pair_id={it['pair_id']} | error_type={it['error_type']} ==========\n"
                f"{desc_line}"
                f"### 评测反馈\n{fb}\n\n"
                f"### 学生错误代码\n```{lang_tag}\n{it['fail_code']}\n```"
            )

        prompt = f"""你是北航计算机组成原理课程 Verilog 与 MIPS (MARS) 代码最小修复专家与助教。
请不要执行任何 shell 命令、不要读取任何外部文件，严格按照 JSON Schema 为下方 {len(items)} 条真实学生错误代码逐条输出结构化结果。

核心硬性要求：
1. **严格防过度编辑（Minimal Repair）**：必须**尊重并保留学生原有变量名、代码结构与算法思路**，仅输出修复 bug 所需的 **1-3 个最小 Search/Replace 补丁块**（总实质改动尽量控制在 1-15 行以内），严禁整段重写或顺手美化无关代码；
2. **精确匹配**：每个 `patch_blocks[i].search` 必须是对应学生错误代码中**逐字符完全一致**的连续片段，带 2-3 行上下文确保在原代码中唯一出现 1 次；
3. **诚实拒修**：若某份学生代码明显是空壳、完全未写核心逻辑或必须整篇重写（超过 15 行才修得通），请将 `can_minimal_fix` 设为 `false` 且 `patch_blocks` 返回空数组 `[]`；
4. **短 CoT (`short_cot`)**：用 80-200 字中文简明写出“定位报错/异常 → 指出根因 → 最小改动方案”；
5. **不泄题教学提示 (`hint_l1`, `hint_l2`)**：纯中文引导，**严禁贴出代码片段、寄存器指令或直接给出答案**；
6. 返回 `items` 数组长度必须等于 {len(items)}，且 `pair_id` 与输入严格一一对应。

{shared_header}
{chr(10).join(case_texts)}
"""
        res = call_codex_json(prompt, RESCUE_MINIMAL_BATCH_SCHEMA, cfg, tag=job["job_id"])
        src_map = {it["pair_id"]: it for it in items}
        rows: list[dict[str, Any]] = []

        for out_item in res.get("items", []):
            pid_key = str(out_item.get("pair_id", ""))
            src = src_map.get(pid_key)
            if src is None:
                continue
            can_fix = bool(out_item.get("can_minimal_fix", False))
            blocks = out_item.get("patch_blocks") or []
            if can_fix and blocks:
                ok, repaired_code, status = apply_patch_blocks(src["fail_code"], blocks)
                diff_stat = compute_line_diff_stats(src["fail_code"], repaired_code) if ok else {}
            else:
                ok, repaired_code, status, diff_stat = False, "", "marked_unfixable", {}

            rows.append(
                {
                    "job_id": job["job_id"],
                    "pair_id": src["pair_id"],
                    "domain": src["domain"],
                    "problem_id": src["problem_id"],
                    "user_hash": src["user_hash"],
                    "error_type": src["error_type"],
                    "fail_comment": src["fail_comment"],
                    "orig_changed_lines": src["orig_changed_lines"],
                    "can_minimal_fix": can_fix,
                    "root_cause_category": out_item.get("root_cause_category", ""),
                    "patch_apply_ok": ok,
                    "patch_status": status,
                    "patch_blocks": blocks if ok else [],
                    "repair_patch_text": format_search_replace_blocks(blocks) if ok else "",
                    "fail_code": src["fail_code"],
                    "repaired_code": repaired_code if ok else "",
                    "new_changed_lines": diff_stat.get("changed_lines", -1),
                    "new_line_edit_ratio": diff_stat.get("line_edit_ratio", -1.0),
                    "short_cot": out_item.get("short_cot", ""),
                    "hint_l1": out_item.get("hint_l1", ""),
                    "hint_l2": out_item.get("hint_l2", ""),
                    "hint_l1_clean": check_hint_leakage(out_item.get("hint_l1", "")),
                    "hint_l2_clean": check_hint_leakage(out_item.get("hint_l2", "")),
                    "_codex_meta": res.get("_codex_meta", {}),
                }
            )
        return rows

    return run_parallel_jobs(
        stage_name="P1-大Diff最小修复救活",
        jobs=jobs,
        worker_fn=_worker,
        output_jsonl=P1_OUT,
        key_field="job_id",
        max_workers=cfg.workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 P1 大 Diff 真实学生代码最小修复救活")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--service-tier", default="priority")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--target-verilog", type=int, default=2400)
    parser.add_argument("--target-mars", type=int, default=1600)
    parser.add_argument("--max-per-problem", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = CodexConfig(
        model=args.model,
        effort=args.effort,
        service_tier=args.service_tier,
        workers=args.workers,
    )
    run_p1_rescue(
        cfg,
        target_verilog=args.target_verilog,
        target_mars=args.target_mars,
        max_per_problem=args.max_per_problem,
        batch_size=args.batch_size,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
