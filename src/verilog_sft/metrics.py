"""Verilog Search/Replace 补丁仿真评测与多样本 Pass@k 指标汇总模块。

复用 `verilog_sft.judge`（iverilog 仿真判题器）与 `verilog_sft.patch`（补丁还原与编辑距离），
计算 Apply@k、ExactApply@k、Compile@k、Pass@k（micro 与按题 macro）、
Seen/Unseen 泛化拆解、按原错因（WA/CE/TLE）拆解、失败原因分布以及最小编辑度统计。
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from verilog_sft import REPO_ROOT
from verilog_sft.judge import (
    TestcaseSpec,
    VerilogTestcaseStore,
    judge_all_tcs,
)
from verilog_sft.patch import (
    apply_search_replace_patch_detailed,
    compute_edit_metrics,
)
from verilog_sft.prompt import PromptTemplate
from verilog_sft.runtime import CheckpointTarget, utc_now_iso

DEFAULT_PROBLEMS_JSON = REPO_ROOT / "data/verilog/problems.json"
DEFAULT_TESTCASES_DIR = REPO_ROOT / "data/verilog/testcases"

# 子进程全局只读测试点映射（避免每条样本重复序列化）
_WORKER_SPECS: dict[int, list[TestcaseSpec]] = {}


def _init_worker(specs_by_pid: dict[int, list[TestcaseSpec]]) -> None:
    global _WORKER_SPECS
    _WORKER_SPECS = specs_by_pid


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """计算单个样本的无偏 pass@k（Chen et al., 2021）。

    当总采样数 n < k 时退化为 k = n；当失败次数 n - c < k 时必中，返回 1.0。
    """
    if n <= 0 or k <= 0:
        return 0.0
    eff_k = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < eff_k:
        return 1.0
    return 1.0 - (math.comb(n - c, eff_k) / math.comb(n, eff_k))


def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
    """评测单条样本的 1 个或多个候选补丁：先还原，再对去重后的代码跑全量官方测试点。"""
    pair_id = task["pair_id"]
    pid = int(task["problem_id"])
    fail_code = task["fail_code"]
    predictions: list[str] = task["predictions"]
    finish_reasons: list[str | None] = task["finish_reasons"]
    strict = bool(task["strict"])
    tcs = _WORKER_SPECS.get(pid, [])

    sim_cache: dict[str, tuple[bool, bool, str]] = {}
    edit_cache: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    dedup_hits = 0

    for idx, pred_patch in enumerate(predictions):
        fr = finish_reasons[idx] if idx < len(finish_reasons) else None
        repaired, apply_err, match_level = apply_search_replace_patch_detailed(
            fail_code, pred_patch, strict=strict
        )
        if repaired is None:
            candidates.append(
                {
                    "sample_idx": idx,
                    "applied": False,
                    "apply_err": apply_err,
                    "match_level": None,
                    "compiled": False,
                    "passed": False,
                    "judge_result": "APPLY_FAIL",
                    "edit_metrics": None,
                    "finish_reason": fr,
                }
            )
            continue

        if repaired in sim_cache:
            dedup_hits += 1
            compiled, passed, judge_result = sim_cache[repaired]
            edit_m = edit_cache[repaired]
        else:
            edit_m = compute_edit_metrics(fail_code, repaired)
            jres = judge_all_tcs(repaired, tcs)
            compiled = jres.error_type != "CE"
            passed = bool(jres.passed)
            judge_result = jres.error_type
            sim_cache[repaired] = (compiled, passed, judge_result)
            edit_cache[repaired] = edit_m

        candidates.append(
            {
                "sample_idx": idx,
                "applied": True,
                "apply_err": "ok",
                "match_level": match_level,
                "compiled": compiled,
                "passed": passed,
                "judge_result": judge_result,
                "edit_metrics": edit_m,
                "finish_reason": fr,
            }
        )

    n_samples = len(candidates)
    n_applied = sum(1 for c in candidates if c["applied"])
    n_exact_applied = sum(1 for c in candidates if c.get("match_level") == "exact")
    n_compiled = sum(1 for c in candidates if c["compiled"])
    n_passed = sum(1 for c in candidates if c["passed"])
    n_truncated = sum(1 for c in candidates if c["finish_reason"] == "length")

    first = (
        candidates[0]
        if candidates
        else {
            "applied": False,
            "apply_err": "empty",
            "match_level": None,
            "compiled": False,
            "passed": False,
            "judge_result": "APPLY_FAIL",
            "edit_metrics": None,
        }
    )

    return {
        "pair_id": pair_id,
        "problem_id": pid,
        "eval_subset": task["eval_subset"],
        "error_type": task["error_type"],
        "n_samples": n_samples,
        "n_applied": n_applied,
        "n_exact_applied": n_exact_applied,
        "n_compiled": n_compiled,
        "n_passed": n_passed,
        "n_truncated": n_truncated,
        "dedup_hits": dedup_hits,
        "applied": first["applied"],
        "apply_err": first["apply_err"],
        "match_level": first.get("match_level"),
        "compiled": first["compiled"],
        "passed": first["passed"],
        "judge_result": first["judge_result"],
        "edit_metrics": first["edit_metrics"],
        "gold_lines_changed": task["gold_lines_changed"],
        "candidates": candidates,
    }


def aggregate_group(rows: list[dict[str, Any]], pass_ks: list[int]) -> dict[str, Any]:
    """汇总一组评测结果的 micro / macro Apply@k、Compile@k、Pass@k 与最小编辑指标。"""
    n_rows = len(rows)
    if n_rows == 0:
        return {"count": 0}

    by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_p[r["problem_id"]].append(r)

    max_n = max(r["n_samples"] for r in rows)
    valid_ks = [k for k in pass_ks if 1 <= k <= max_n]
    if 1 not in valid_ks and max_n >= 1:
        valid_ks = [1] + valid_ks

    apply_at_k: dict[str, float] = {}
    exact_apply_at_k: dict[str, float] = {}
    compile_at_k: dict[str, float] = {}
    pass_at_k_micro: dict[str, float] = {}
    pass_at_k_macro: dict[str, float] = {}

    for k in valid_ks:
        key = f"@{k}"
        apply_at_k[key] = round(
            statistics.mean(
                estimate_pass_at_k(r["n_samples"], r["n_applied"], k) for r in rows
            ),
            4,
        )
        exact_apply_at_k[key] = round(
            statistics.mean(
                estimate_pass_at_k(
                    r["n_samples"],
                    r.get("n_exact_applied", r["n_applied"]),
                    k,
                )
                for r in rows
            ),
            4,
        )
        compile_at_k[key] = round(
            statistics.mean(
                estimate_pass_at_k(r["n_samples"], r["n_compiled"], k) for r in rows
            ),
            4,
        )
        pass_at_k_micro[key] = round(
            statistics.mean(
                estimate_pass_at_k(r["n_samples"], r["n_passed"], k) for r in rows
            ),
            4,
        )
        pass_at_k_macro[key] = round(
            statistics.mean(
                statistics.mean(
                    estimate_pass_at_k(x["n_samples"], x["n_passed"], k) for x in grp
                )
                for grp in by_p.values()
            ),
            4,
        )

    all_cands: list[tuple[dict[str, Any], int]] = []
    for r in rows:
        glc = r["gold_lines_changed"]
        for cand in r["candidates"]:
            all_cands.append((cand, glc))

    total_cands = len(all_cands)
    applied_cands = [(c, glc) for c, glc in all_cands if c["applied"]]
    passed_cands = [(c, glc) for c, glc in all_cands if c["passed"]]
    known_fr = [c for c, _ in all_cands if c.get("finish_reason") is not None]
    trunc_rate = (
        round(
            sum(1 for c in known_fr if c.get("finish_reason") == "length")
            / len(known_fr),
            4,
        )
        if known_fr
        else None
    )

    def _edit_stats(sub: list[tuple[dict[str, Any], int]]) -> dict[str, Any]:
        if not sub:
            return {"count": 0}
        lc = [c["edit_metrics"]["lines_changed"] for c, _ in sub]
        tr = [c["edit_metrics"]["tok_edit_ratio"] for c, _ in sub]
        glc = [g for _, g in sub]
        over = sum(
            1
            for c, _ in sub
            if c["edit_metrics"]["lines_changed"] > 15
            or c["edit_metrics"]["tok_edit_ratio"] > 0.25
        )
        return {
            "count": len(sub),
            "median_lines_changed": round(statistics.median(lc), 2),
            "mean_lines_changed": round(statistics.mean(lc), 2),
            "gold_median_lines_changed": round(statistics.median(glc), 2),
            "median_tok_edit_ratio": round(statistics.median(tr), 4),
            "mean_tok_edit_ratio": round(statistics.mean(tr), 4),
            "over_edit_rate": round(over / len(sub), 4),
        }

    return {
        "count": n_rows,
        "unique_problems": len(by_p),
        "samples_per_item": max_n,
        "total_generations": total_cands,
        "apply_rate": apply_at_k.get("@1", 0.0),
        "exact_apply_rate": exact_apply_at_k.get("@1", 0.0),
        "compile_rate": compile_at_k.get("@1", 0.0),
        "pass_rate_micro": pass_at_k_micro.get("@1", 0.0),
        "pass_rate_macro": pass_at_k_macro.get("@1", 0.0),
        "apply_at_k": apply_at_k,
        "exact_apply_at_k": exact_apply_at_k,
        "compile_at_k": compile_at_k,
        "pass_at_k_micro": pass_at_k_micro,
        "pass_at_k_macro": pass_at_k_macro,
        "truncation_rate": trunc_rate,
        "result_breakdown": dict(
            Counter(c["judge_result"] for c, _ in all_cands).most_common()
        ),
        "apply_err_breakdown": dict(
            Counter(
                c.get("apply_err")
                for c, _ in all_cands
                if not c["applied"] and c.get("apply_err")
            ).most_common()
        ),
        "match_level_breakdown": dict(
            Counter(
                c.get("match_level") for c, _ in applied_cands if c.get("match_level")
            ).most_common()
        ),
        "edit_on_applied": _edit_stats(applied_cands),
        "edit_on_passed": _edit_stats(passed_cands),
    }


def _load_predictions(
    eval_rows: list[dict[str, Any]],
    preds_file: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str | None]]]:
    """解析预测文件，兼容多样本列表（predictions）与单样本字符串格式。"""
    pred_rows = [
        json.loads(line) for line in open(preds_file, encoding="utf-8") if line.strip()
    ]
    preds_by_pid: dict[str, list[str]] = {}
    reasons_by_pid: dict[str, list[str | None]] = {}

    if pred_rows and "pair_id" in pred_rows[0]:
        for p in pred_rows:
            pid = p["pair_id"]
            if "predictions" in p and isinstance(p["predictions"], list):
                plist = [str(x) for x in p["predictions"]]
            else:
                plist = [str(p.get("prediction", p.get("predict", "")))]
            fr_raw = p.get("finish_reasons")
            if isinstance(fr_raw, list):
                flist: list[str | None] = [
                    str(x) if x is not None else None for x in fr_raw
                ]
            else:
                single_fr = p.get("finish_reason")
                flist = [str(single_fr) if single_fr is not None else None] * len(plist)
            preds_by_pid[pid] = plist
            reasons_by_pid[pid] = flist
    else:
        assert len(pred_rows) == len(eval_rows), (
            f"无 pair_id 按行对齐时行数不匹配: preds={len(pred_rows)} vs eval={len(eval_rows)}"
        )
        for check_idx in (0, len(eval_rows) - 1):
            lbl = (pred_rows[check_idx].get("label") or "").strip()
            gold = eval_rows[check_idx]["messages"][-1]["content"].strip()
            if lbl and lbl != gold:
                raise ValueError(
                    f"第 {check_idx} 行 label 与评测集不匹配，请确认预测文件与 eval_file 对应！"
                )
        for r, p in zip(eval_rows, pred_rows):
            preds_by_pid[r["pair_id"]] = [
                str(p.get("predict", p.get("prediction", "")))
            ]
            reasons_by_pid[r["pair_id"]] = [None]

    return preds_by_pid, reasons_by_pid


def run_patch_eval(
    eval_file: Path,
    preds_file: Path | None,
    use_gold: bool,
    output_json: Path | None,
    details_jsonl: Path | None,
    workers: int,
    problems_json: Path = DEFAULT_PROBLEMS_JSON,
    testcases_dir: Path = DEFAULT_TESTCASES_DIR,
    pass_ks: list[int] | None = None,
) -> dict[str, Any]:
    """执行端到端补丁还原与 iverilog 仿真评测，返回结构化指标摘要。"""
    t0 = time.time()
    eval_rows = [json.loads(l) for l in open(eval_file, encoding="utf-8") if l.strip()]
    preds_by_pid: dict[str, list[str]] = {}
    reasons_by_pid: dict[str, list[str | None]] = {}

    if not use_gold:
        assert preds_file is not None, "未开启 --gold 时必须提供 --preds-file"
        preds_by_pid, reasons_by_pid = _load_predictions(eval_rows, preds_file)

    tasks: list[dict[str, Any]] = []
    target_pids: set[int] = set()
    max_n = 1
    for r in eval_rows:
        pid = int(r["problem_id"])
        target_pids.add(pid)
        if use_gold:
            plist = [r["messages"][-1]["content"]]
            flist: list[str | None] = ["stop"]
        else:
            plist = preds_by_pid.get(r["pair_id"], [""])
            flist = reasons_by_pid.get(r["pair_id"], [None] * len(plist))
        max_n = max(max_n, len(plist))
        tasks.append(
            {
                "pair_id": r["pair_id"],
                "problem_id": pid,
                "eval_subset": r.get("eval_subset", "all"),
                "error_type": r.get("error_type", "UNKNOWN"),
                "fail_code": r["fail_code"],
                "predictions": plist,
                "finish_reasons": flist,
                "strict": use_gold,
                "gold_lines_changed": int(
                    r.get("gold_edit_metrics", {}).get("lines_changed", 0)
                ),
            }
        )

    if pass_ks is None:
        ks = [1] if max_n <= 1 else sorted({1, max_n})
    else:
        ks = sorted({k for k in pass_ks if k >= 1})

    total_gens = sum(len(t["predictions"]) for t in tasks)
    print(
        f"[eval] 待评测样本: {len(tasks)} 条（每条 {max_n} 采样，共 {total_gens} 份生成，涉及 {len(target_pids)} 题），进程数: {workers}"
    )

    results: list[dict[str, Any]] = []
    with VerilogTestcaseStore(
        problems_json, testcases_dir, problem_ids=target_pids
    ) as specs_by_pid:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(specs_by_pid,),
        ) as ex:
            for idx, res in enumerate(ex.map(_eval_one, tasks, chunksize=8), 1):
                results.append(res)
                if idx % 200 == 0 or idx == len(tasks):
                    print(f"[eval] 进度 {idx}/{len(tasks)} ({time.time() - t0:.1f}s)")

    if details_jsonl is not None:
        details_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_details = details_jsonl.with_suffix(".jsonl.tmp")
        with open(tmp_details, "w", encoding="utf-8") as wf:
            for r in results:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_details.replace(details_jsonl)

    total_dedup_hits = sum(r["dedup_hits"] for r in results)
    summary = {
        "eval_file": str(eval_file),
        "preds_file": "GOLD" if use_gold else str(preds_file),
        "elapsed_sec": round(time.time() - t0, 2),
        "dedup_sim_saved": total_dedup_hits,
        "overall": aggregate_group(results, ks),
        "by_eval_subset": {
            sub: aggregate_group(
                [r for r in results if r["eval_subset"] == sub], ks
            )
            for sub in sorted({r["eval_subset"] for r in results})
        },
        "by_error_type": {
            et: aggregate_group(
                [r for r in results if r["error_type"] == et], ks
            )
            for et in sorted({r["error_type"] for r in results})
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_json.with_suffix(".json.tmp")
        tmp_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_out.replace(output_json)

    ov = summary["overall"]
    pass_str = " | ".join(
        f"Pass{k}(micro/macro)={ov['pass_at_k_micro'][k]*100:.2f}%/{ov['pass_at_k_macro'][k]*100:.2f}%"
        for k in ov["pass_at_k_micro"]
    )
    trunc_str = (
        f" | Trunc={ov['truncation_rate']*100:.2f}%"
        if ov.get("truncation_rate") is not None
        else ""
    )
    print(
        f"[eval] 完成 ({summary['elapsed_sec']}s, 去重省去 {total_dedup_hits} 次仿真) | "
        f"Apply@1={ov['apply_rate']*100:.2f}% (Exact={ov['exact_apply_rate']*100:.2f}%) | "
        f"Compile@1={ov['compile_rate']*100:.2f}% | "
        f"{pass_str}{trunc_str}"
    )
    for sub, st in summary["by_eval_subset"].items():
        sub_pass = " | ".join(
            f"Pass{k}={st['pass_at_k_micro'][k]*100:.2f}%(macro={st['pass_at_k_macro'][k]*100:.2f}%)"
            for k in st["pass_at_k_micro"]
        )
        print(
            f"  [{sub:6s}] n={st['count']:4d} | Apply@1={st['apply_rate']*100:.2f}% | "
            f"Compile@1={st['compile_rate']*100:.2f}% | {sub_pass}"
        )
    return summary


def build_registry_row(
    *,
    cfg: dict[str, Any],
    eval_tag: str,
    target: CheckpointTarget,
    split: str,
    summary: dict[str, Any],
    eval_dir: Path,
    wandb_run_id: str,
    prompt_tpl: PromptTemplate | None = None,
    infer_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从单次评测摘要与推理元信息提取结构化指标，组成全局总表的一行记录。"""
    ov = summary["overall"]
    by_sub = summary.get("by_eval_subset", {})
    by_err = summary.get("by_error_type", {})
    seen = by_sub.get("seen", {})
    unseen = by_sub.get("unseen", {})
    train_cfg = cfg.get("train", {})
    infer_cfg = cfg.get("infer", {})

    eff_bs = (
        int(train_cfg.get("per_device_train_batch_size", 0))
        * int(train_cfg.get("gradient_accumulation_steps", 0))
        if cfg.get("mode") == "sft"
        else None
    )

    return {
        "ts": utc_now_iso(),
        "exp_id": cfg["exp_id"],
        "eval_tag": eval_tag,
        "mode": cfg["mode"],
        "description": cfg.get("description", ""),
        "model": train_cfg.get("model_name_or_path"),
        "dataset": train_cfg.get("dataset") if cfg.get("mode") == "sft" else "NONE",
        "prompt_id": prompt_tpl.prompt_id if prompt_tpl is not None else None,
        "prompt_sha256": prompt_tpl.sha256 if prompt_tpl is not None else None,
        "lora_rank": (
            train_cfg.get("lora_rank")
            if cfg.get("mode") == "sft" and train_cfg.get("finetuning_type", "lora") == "lora"
            else ("full" if cfg.get("mode") == "sft" and train_cfg.get("finetuning_type") == "full" else None)
        ),
        "effective_bs": eff_bs,
        "learning_rate": train_cfg.get("learning_rate")
        if cfg.get("mode") == "sft"
        else None,
        "checkpoint": target.tag,
        "step": target.step,
        "epoch": target.epoch,
        "split": split,
        "n_samples": infer_cfg.get("n"),
        "temperature": infer_cfg.get("temperature"),
        "apply_at_1": ov.get("apply_at_k", {}).get("@1"),
        "exact_apply_at_1": ov.get("exact_apply_at_k", {}).get("@1"),
        "compile_at_1": ov.get("compile_at_k", {}).get("@1"),
        "pass_at_1_micro": ov.get("pass_at_k_micro", {}).get("@1"),
        "pass_at_5_micro": ov.get("pass_at_k_micro", {}).get("@5"),
        "pass_at_1_macro": ov.get("pass_at_k_macro", {}).get("@1"),
        "pass_at_5_macro": ov.get("pass_at_k_macro", {}).get("@5"),
        "seen_pass_at_1": seen.get("pass_at_k_micro", {}).get("@1"),
        "seen_pass_at_5": seen.get("pass_at_k_micro", {}).get("@5"),
        "unseen_pass_at_1": unseen.get("pass_at_k_micro", {}).get("@1"),
        "unseen_pass_at_5": unseen.get("pass_at_k_micro", {}).get("@5"),
        "wa_pass_at_1": by_err.get("WA", {}).get("pass_at_k_micro", {}).get("@1"),
        "ce_pass_at_1": by_err.get("CE", {}).get("pass_at_k_micro", {}).get("@1"),
        "tle_pass_at_1": by_err.get("TLE", {}).get("pass_at_k_micro", {}).get("@1"),
        "truncation_rate": ov.get("truncation_rate"),
        "over_edit_rate_passed": ov.get("edit_on_passed", {}).get("over_edit_rate"),
        "median_lines_passed": ov.get("edit_on_passed", {}).get("median_lines_changed"),
        "tokens_per_sec": infer_meta.get("tokens_per_sec") if infer_meta else None,
        "infer_elapsed_sec": infer_meta.get("elapsed_sec") if infer_meta else None,
        "eval_elapsed_sec": summary.get("elapsed_sec"),
        "wandb_run_id": wandb_run_id,
        "eval_dir": str(eval_dir),
    }
