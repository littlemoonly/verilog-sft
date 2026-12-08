#!/usr/bin/env python3
"""两轮编译/仿真反馈推理评测脚本（Turn-1 -> iverilog 实时反馈 -> Turn-2 修复）。

用途：
  1. 在零额外训练成本下，检验不同模型（Zero-shot / SFT / GRPO）利用新一轮编译器与仿真器
     错误反馈进行自我纠错的能力；
  2. 为防口径漂移，第 2 轮要求模型针对原始学生代码输出修正后的最小 Search/Replace 补丁，
     因此第 2 轮的改动行数与过度编辑率仍严格按相对原始 fail_code 统计。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from verilog_sft.config import SPLIT_FILE_MAP, validate_eval_splits  # noqa: E402
from verilog_sft.infer import build_prompt_messages_for_row  # noqa: E402
from verilog_sft.judge import TestcaseSpec, VerilogTestcaseStore, judge_all_tcs  # noqa: E402
from verilog_sft.patch import (  # noqa: E402
    apply_search_replace_patch_detailed,
    compute_edit_metrics,
)
from verilog_sft.prompt import DEFAULT_PROMPT_FILE, load_prompt_template  # noqa: E402

_MT_SPECS: dict[int, list[TestcaseSpec]] = {}


def _init_mt_worker(specs: dict[int, list[TestcaseSpec]]) -> None:
    global _MT_SPECS
    _MT_SPECS = specs


def _judge_one_pred(item: tuple[int, str, str]) -> dict[str, Any]:
    """对单条补丁预测执行还原与 iverilog 判题，返回完整失败反馈供第 2 轮使用。"""
    pid, fail_code, pred = item
    repaired, apply_err, match_level = apply_search_replace_patch_detailed(
        fail_code, pred, strict=False
    )
    if repaired is None:
        return {
            "applied": False,
            "apply_err": apply_err,
            "match_level": None,
            "compiled": False,
            "passed": False,
            "error_type": "APPLY_FAIL",
            "comment": f"Patch apply failed ({apply_err}).",
            "edit_metrics": None,
        }
    edit_m = compute_edit_metrics(fail_code, repaired)
    jres = judge_all_tcs(repaired, _MT_SPECS.get(pid, []))
    return {
        "applied": True,
        "apply_err": "ok",
        "match_level": match_level,
        "compiled": jres.error_type != "CE",
        "passed": bool(jres.passed),
        "error_type": jres.error_type,
        "comment": jres.comment,
        "edit_metrics": edit_m,
    }


def build_turn2_feedback_message(turn1_res: dict[str, Any]) -> str:
    """根据第 1 轮仿真/应用结果构造简洁精准的第 2 轮反馈提示。"""
    if not turn1_res["applied"]:
        return (
            f"你的上一个补丁未能成功应用（原因：{turn1_res['apply_err']}）。\n"
            "请仔细核对原学生代码的逐行文本与上下文，确保每个 SEARCH 块与原学生代码完全一致且唯一匹配，"
            "直接重新输出修复原学生代码所需的最小 Search/Replace 补丁块（不要输出额外解释）。"
        )
    et = turn1_res["error_type"]
    comment = (turn1_res.get("comment") or "").strip()
    return (
        "应用你的补丁后，重新运行官方评测仍未通过：\n"
        f"{et}: {comment}\n\n"
        "请根据上述新的评测反馈修正你的修复方案，直接输出针对【原始学生代码】的完整最小 Search/Replace 补丁块（不要输出额外解释）。"
    )


def _render_prompts(
    msg_lists: list[list[dict[str, str]]],
    tokenizer: Any,
    enable_thinking: bool | None,
) -> list[str]:
    out: list[str] = []
    for msgs in msg_lists:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        try:
            out.append(tokenizer.apply_chat_template(msgs, **kw))
        except TypeError:
            kw.pop("enable_thinking", None)
            out.append(tokenizer.apply_chat_template(msgs, **kw))
    return out


def _summarize_turn(results: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    applied = sum(1 for r in results if r["applied"])
    compiled = sum(1 for r in results if r["compiled"])
    passed = [r for r in results if r["passed"]]
    seen_p = [r for r, row in zip(results, rows) if row.get("eval_subset") == "seen"]
    unseen_p = [r for r, row in zip(results, rows) if row.get("eval_subset") == "unseen"]
    over_ed = sum(
        1
        for r in passed
        if r["edit_metrics"]
        and (
            r["edit_metrics"]["lines_changed"] > 15
            or r["edit_metrics"]["tok_edit_ratio"] > 0.25
        )
    )
    med_lines = (
        round(statistics.median(r["edit_metrics"]["lines_changed"] for r in passed if r["edit_metrics"]), 2)
        if passed
        else None
    )
    return {
        "count": n,
        "apply_rate": round(applied / n, 4) if n else 0.0,
        "compile_rate": round(compiled / n, 4) if n else 0.0,
        "pass_rate": round(len(passed) / n, 4) if n else 0.0,
        "seen_pass_rate": round(sum(1 for r in seen_p if r["passed"]) / len(seen_p), 4) if seen_p else None,
        "unseen_pass_rate": round(sum(1 for r in unseen_p if r["passed"]) / len(unseen_p), 4) if unseen_p else None,
        "over_edit_rate_passed": round(over_ed / len(passed), 4) if passed else None,
        "median_lines_passed": med_lines,
        "result_breakdown": dict(Counter(r["error_type"] for r in results).most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verilog 两轮编译反馈修复评测（Turn-1 -> Turn-2）")
    parser.add_argument("--model-name-or-path", type=str, required=True)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--eval-assets-dir", type=Path, default=REPO_ROOT / "data/verilog")
    parser.add_argument("--split", type=str, default="dev_fast")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--details-jsonl", type=Path, default=None)
    parser.add_argument("--enable-thinking", type=str, default="false", choices=["true", "false", "auto"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-workers", type=int, default=12)
    parser.add_argument("--allow-test-eval", action="store_true")
    args = parser.parse_args()

    valid_split = validate_eval_splits([args.split], allow_test_eval=args.allow_test_eval)[0]
    prompt_tpl = load_prompt_template(args.prompt_file)
    eval_file = args.dataset_dir / SPLIT_FILE_MAP[valid_split]
    rows = [json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    et_flag: bool | None = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    is_lora = bool(args.adapter_path is not None and (args.adapter_path / "adapter_config.json").exists())
    load_model = args.model_name_or_path if (args.adapter_path is None or is_lora) else str(args.adapter_path)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(load_model, trust_remote_code=True)
    llm = LLM(
        model=load_model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        disable_log_stats=True,
        enable_lora=is_lora,
        **({"max_lora_rank": 64} if is_lora else {}),
    )
    lora_req = LoRARequest("adapter", 1, str(args.adapter_path)) if is_lora else None
    sp = SamplingParams(
        temperature=args.temperature,
        top_p=1.0 if args.temperature <= 0 else 0.8,
        top_k=-1 if args.temperature <= 0 else 20,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    # Turn 1 推理与 iverilog 仿真判题
    t1_msgs = [build_prompt_messages_for_row(r, i, prompt_tpl) for i, r in enumerate(rows)]
    t1_prompts = _render_prompts(t1_msgs, tokenizer, et_flag)
    t1_outs = llm.generate(t1_prompts, sp, lora_request=lora_req)
    t1_preds = [o.outputs[0].text for o in t1_outs]

    target_pids = {int(r["problem_id"]) for r in rows}
    with VerilogTestcaseStore(
        args.eval_assets_dir / "problems.json",
        args.eval_assets_dir / "testcases",
        problem_ids=target_pids,
    ) as specs_by_pid:
        with ProcessPoolExecutor(
            max_workers=args.eval_workers,
            initializer=_init_mt_worker,
            initargs=(specs_by_pid,),
        ) as ex:
            t1_items = [(int(r["problem_id"]), r["fail_code"], p) for r, p in zip(rows, t1_preds)]
            t1_res = list(ex.map(_judge_one_pred, t1_items, chunksize=8))

            # 仅对第 1 轮未通过的样本构造第 2 轮编译/仿真反馈并推理
            failed_indices = [i for i, res in enumerate(t1_res) if not res["passed"]]
            t2_msgs = [
                [
                    *t1_msgs[i],
                    {"role": "assistant", "content": t1_preds[i]},
                    {"role": "user", "content": build_turn2_feedback_message(t1_res[i])},
                ]
                for i in failed_indices
            ]
            t2_prompts = _render_prompts(t2_msgs, tokenizer, et_flag)
            t2_outs = llm.generate(t2_prompts, sp, lora_request=lora_req) if t2_prompts else []
            t2_preds = [o.outputs[0].text for o in t2_outs]

            t2_items = [
                (int(rows[i]["problem_id"]), rows[i]["fail_code"], p)
                for i, p in zip(failed_indices, t2_preds)
            ]
            t2_only_res = list(ex.map(_judge_one_pred, t2_items, chunksize=8)) if t2_items else []

    # 合并为最终两轮结果（第 1 轮通过的直接保留，未通过的采用第 2 轮结果）
    final_res = list(t1_res)
    recovered_by_orig_err: Counter[str] = Counter()
    failed_by_orig_err: Counter[str] = Counter()
    t2_map: dict[int, tuple[str, dict[str, Any]]] = {}
    for idx, pred2, res2 in zip(failed_indices, t2_preds, t2_only_res):
        orig_t1_err = t1_res[idx]["error_type"]
        failed_by_orig_err[orig_t1_err] += 1
        t2_map[idx] = (pred2, res2)
        if res2["passed"]:
            recovered_by_orig_err[orig_t1_err] += 1
            final_res[idx] = res2

    s1 = _summarize_turn(t1_res, rows)
    s2 = _summarize_turn(final_res, rows)
    summary = {
        "model": load_model,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "split": valid_split,
        "temperature": args.temperature,
        "elapsed_sec": round(time.time() - t0, 2),
        "turn1": s1,
        "turn2_cumulative": s2,
        "turn2_gain": round(s2["pass_rate"] - s1["pass_rate"], 4),
        "turn2_attempts": len(failed_indices),
        "turn2_recovered": sum(recovered_by_orig_err.values()),
        "recovery_by_turn1_error": {
            k: {
                "attempted": failed_by_orig_err[k],
                "recovered": recovered_by_orig_err[k],
                "rate": round(recovered_by_orig_err[k] / failed_by_orig_err[k], 4),
            }
            for k in sorted(failed_by_orig_err.keys())
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.details_jsonl is not None:
        args.details_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(args.details_jsonl, "w", encoding="utf-8") as wf:
            for i, row in enumerate(rows):
                rec = {
                    "pair_id": row["pair_id"],
                    "problem_id": row["problem_id"],
                    "eval_subset": row.get("eval_subset", "all"),
                    "error_type": row.get("error_type", "UNKNOWN"),
                    "turn1": t1_res[i],
                    "turn2": t2_map[i][1] if i in t2_map else None,
                    "final_passed": final_res[i]["passed"],
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
