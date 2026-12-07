"""P2 已有真实小 Diff 样本联合蒸馏：一次调用同时产出短 CoT + 分级不泄题提示 + DPO 负例。

核心设计：
1. 从 `s1_normalized.jsonl` 按题均衡封顶（默认 Verilog ~3,000 + MARS ~2,000，单题封顶 45）抽取
   真实小 diff 样本（1 <= changed_lines <= 15，行编辑比 <= 0.30）；
2. 同题 4 条打包成一次 `codex exec` 微批，共享一份题面描述，并用紧凑 unified diff 代替重复贴整份 AC 代码，
   极大幅度节省输入 token；
3. 为 Stage 1 进阶消融提前锁住 `short_cot`，同时为 Stage 2 锁住分级教学提示（`hint_l1`/`hint_l2`）与
   `negative_hint`（泄题/过编辑负样本，可直接用于 DPO 偏好对齐）。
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
    call_codex_json,
    check_hint_leakage,
    compute_line_diff_stats,
    iter_s1_records,
    load_effective_descriptions,
    load_problems,
    run_parallel_jobs,
)
from scripts.synth.schemas import DISTILL_BATCH_SCHEMA

P2_OUT = SYNTH_DIR / "p2_distilled_cot_hints.jsonl"


def _select_small_diff_pool(
    target_verilog: int,
    target_mars: int,
    max_per_problem: int,
) -> list[dict[str, Any]]:
    """按题均衡 + 错误类型多样化抽取真实小 Diff 样本池。"""
    by_dom_pid: dict[str, dict[str, list[dict[str, Any]]]] = {
        "verilog": collections.defaultdict(list),
        "mars": collections.defaultdict(list),
    }
    seen_user_prob: set[tuple[str, str, str]] = set()
    seen_fail_hash: set[tuple[str, str, int]] = set()

    for rec in iter_s1_records():
        d = rec["domain"]
        pid = str(rec["problem_id"])
        fc = (rec.get("fail_code") or "").strip()
        ac = (rec.get("ac_code") or "").strip()
        if not fc or not ac or len(fc.splitlines()) > 220 or len(fc) > 6500:
            continue

        diff = compute_line_diff_stats(fc, ac)
        if not (1 <= diff["changed_lines"] <= 15 and diff["line_edit_ratio"] <= 0.30):
            continue
        if not diff["unified_diff"]:
            continue

        ukey = (d, pid, str(rec.get("user_hash", "")))
        fkey = (d, pid, hash(fc))
        if ukey in seen_user_prob or fkey in seen_fail_hash:
            continue
        seen_user_prob.add(ukey)
        seen_fail_hash.add(fkey)

        by_dom_pid[d][pid].append(
            {
                "pair_id": rec["pair_id"],
                "domain": d,
                "problem_id": pid,
                "user_hash": rec.get("user_hash", ""),
                "error_type": rec.get("error_type", ""),
                "fail_comment": (rec.get("fail_comment") or "").strip(),
                "fail_code": fc,
                "unified_diff": diff["unified_diff"][:2200],
                "changed_lines": diff["changed_lines"],
                "line_edit_ratio": diff["line_edit_ratio"],
            }
        )

    rng = random.Random(202602)
    selected: list[dict[str, Any]] = []
    targets = {"verilog": target_verilog, "mars": target_mars}

    for d in ("verilog", "mars"):
        cap_total = targets[d]
        pid_lists = []
        for pid, items in by_dom_pid[d].items():
            # 在单题内部按错误类型交错排序，保证 WA / CE / RE / TLE 均被采样到
            by_err: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for it in items:
                by_err[it["error_type"]].append(it)
            for lst in by_err.values():
                rng.shuffle(lst)
            interleaved: list[dict[str, Any]] = []
            err_keys = sorted(by_err.keys())
            i = 0
            while len(interleaved) < max_per_problem:
                progressed = False
                for ek in err_keys:
                    if i < len(by_err[ek]):
                        interleaved.append(by_err[ek][i])
                        progressed = True
                        if len(interleaved) >= max_per_problem:
                            break
                if not progressed:
                    break
                i += 1
            pid_lists.append((pid, interleaved))

        # 优先拿满中尾题，再轮询拉平头部题
        pid_lists.sort(key=lambda x: len(x[1]))
        picked_d: list[dict[str, Any]] = []
        r_idx = 0
        while len(picked_d) < cap_total:
            progressed = False
            for _, items in pid_lists:
                if r_idx < len(items):
                    picked_d.append(items[r_idx])
                    progressed = True
                    if len(picked_d) >= cap_total:
                        break
            if not progressed:
                break
            r_idx += 1

        print(f"[P2-选样] {d}: 选中 {len(picked_d)} 条小 Diff 样本（覆盖 {len(pid_lists)} 题）")
        selected.extend(picked_d)

    return selected


def _pack_same_problem_batches(
    records: list[dict[str, Any]],
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """尽量将同题样本打包成 4 条一组的微批，共享一份题面描述。"""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        grouped[(r["domain"], r["problem_id"])].append(r)

    jobs: list[dict[str, Any]] = []
    leftovers: dict[str, list[dict[str, Any]]] = {"verilog": [], "mars": []}

    for (d, pid), items in sorted(grouped.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        idx = 0
        while idx + batch_size <= len(items):
            jobs.append(
                {
                    "job_id": f"p2_{d}_{pid}_b{idx // batch_size}",
                    "domain": d,
                    "shared_pid": pid,
                    "items": items[idx : idx + batch_size],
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
                    "job_id": f"p2_{d}_mix_{i // batch_size}_{pids_tag[:24]}",
                    "domain": d,
                    "shared_pid": None,
                    "items": chunk,
                }
            )
    return jobs


def run_p2_distill(
    cfg: CodexConfig,
    target_verilog: int = 3000,
    target_mars: int = 2000,
    max_per_problem: int = 45,
    batch_size: int = 4,
    smoke: bool = False,
) -> dict[str, int]:
    """执行 P2 联合蒸馏（短 CoT + 分级教学提示 + DPO 负例）。"""
    problems = load_problems()
    eff_desc = load_effective_descriptions(problems)

    if smoke:
        target_verilog, target_mars = 8, 8
    pool = _select_small_diff_pool(target_verilog, target_mars, max_per_problem)
    jobs = _pack_same_problem_batches(pool, batch_size=batch_size)
    if smoke:
        v_jobs = [j for j in jobs if j["domain"] == "verilog"][:1]
        m_jobs = [j for j in jobs if j["domain"] == "mars"][:1]
        jobs = v_jobs + m_jobs

    def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
        domain = job["domain"]
        lang_tag = "verilog" if domain == "verilog" else "mips"
        items = job["items"]

        shared_header = (
            f"## 共享题目描述 (domain={domain}, problem_id={job['shared_pid']})\n"
            f"{eff_desc[(domain, job['shared_pid'])]}\n"
            if job["shared_pid"] is not None
            else ""
        )

        case_texts: list[str] = []
        for idx, it in enumerate(items, 1):
            desc_line = (
                ""
                if job["shared_pid"] is not None
                else f"### 题目描述 (problem_id={it['problem_id']})\n{eff_desc[(domain, it['problem_id'])]}\n"
            )
            fb = it["fail_comment"] or "(未提供详细报错)"
            case_texts.append(
                f"========== 样本 {idx} | pair_id={it['pair_id']} | error_type={it['error_type']} ==========\n"
                f"{desc_line}"
                f"### 评测反馈\n{fb}\n\n"
                f"### 学生错误代码\n```{lang_tag}\n{it['fail_code']}\n```\n\n"
                f"### 真实最小修复 Diff（仅供你作为教师参考，严禁在教学提示中直接泄露！）\n```diff\n{it['unified_diff']}\n```"
            )

        prompt = f"""你是北航计算机组成原理课程首席助教与程序修复专家。
请不要执行任何 shell 命令、不要读取任何外部文件，严格按照 JSON Schema 为下方 {len(items)} 条真实 `Fail -> AC` 样本逐条输出联合教学与推理标注。

严格要求：
1. **`is_valid_minimal_pair`**：若 diff 仅修改空行/注释或完全无教学意义，标 `false`，否则标 `true`；
2. **`short_cot`（用于小模型短推理链蒸馏）**：站在“只能看到题面、错误代码和报错，尚未看到参考 diff”的视角，用 80-180 字中文写出连贯的 3-5 步定位与最小修复分析（不要说“根据参考 diff”）；
3. **`hint_l1`（概念启发级）**：苏格拉底式提问或指出核心概念误区（如时序赋值语义、位宽/符号扩展、栈帧保存规律），纯中文 1-3 句，**严禁泄露任何代码、变量替换结果或直接答案**；
4. **`hint_l2`（局部排查级）**：缩小范围到具体逻辑分支、循环边界或信号/寄存器流向，指导学生自查，仍**严禁给出修改后的代码行或直接答案**；
5. **`negative_hint`（偏好对齐负例）**：故意构造一条“糟糕的助教回复”（例如直接贴出修正代码泄题，或盲目建议学生推翻重写的过度干预回复），供后续 DPO 负样本训练；
6. 返回 `items` 数组长度必须等于 {len(items)}，且 `pair_id` 与输入严格一一对应。

{shared_header}
{chr(10).join(case_texts)}
"""
        res = call_codex_json(prompt, DISTILL_BATCH_SCHEMA, cfg, tag=job["job_id"])
        src_map = {it["pair_id"]: it for it in items}
        rows: list[dict[str, Any]] = []

        for out_item in res.get("items", []):
            pid_key = str(out_item.get("pair_id", ""))
            src = src_map.get(pid_key)
            if src is None:
                continue
            h1 = out_item.get("hint_l1", "")
            h2 = out_item.get("hint_l2", "")
            rows.append(
                {
                    "job_id": job["job_id"],
                    "pair_id": src["pair_id"],
                    "domain": src["domain"],
                    "problem_id": src["problem_id"],
                    "user_hash": src["user_hash"],
                    "error_type": src["error_type"],
                    "changed_lines": src["changed_lines"],
                    "line_edit_ratio": src["line_edit_ratio"],
                    "root_cause_category": out_item.get("root_cause_category", ""),
                    "difficulty": out_item.get("difficulty", "medium"),
                    "is_valid_minimal_pair": bool(out_item.get("is_valid_minimal_pair", True)),
                    "short_cot": out_item.get("short_cot", ""),
                    "hint_l1": h1,
                    "hint_l2": h2,
                    "negative_hint": out_item.get("negative_hint", ""),
                    "hint_l1_clean": check_hint_leakage(h1),
                    "hint_l2_clean": check_hint_leakage(h2),
                    "_codex_meta": res.get("_codex_meta", {}),
                }
            )
        return rows

    return run_parallel_jobs(
        stage_name="P2-短CoT与防泄题提示联合蒸馏",
        jobs=jobs,
        worker_fn=_worker,
        output_jsonl=P2_OUT,
        key_field="job_id",
        max_workers=cfg.workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 P2 真实小 Diff 样本联合蒸馏")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--service-tier", default="priority")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--target-verilog", type=int, default=3000)
    parser.add_argument("--target-mars", type=int, default=2000)
    parser.add_argument("--max-per-problem", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = CodexConfig(
        model=args.model,
        effort=args.effort,
        service_tier=args.service_tier,
        workers=args.workers,
    )
    run_p2_distill(
        cfg,
        target_verilog=args.target_verilog,
        target_mars=args.target_mars,
        max_per_problem=args.max_per_problem,
        batch_size=args.batch_size,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
