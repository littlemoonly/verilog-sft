"""Weights & Biases 结构化实验上报模块。

采用 `group=exp_id` + 拆分 `job_type` 的组织规范：
  1. 训练阶段：`job_type="train"`，name=`{exp_id}/train`，由 LLaMA-Factory 按 global_step
     记录训练损失、学习率、梯度范数与验证损失；训练结束后补写最终训练摘要与数据指纹；
  2. 评测阶段：`job_type="eval"`，name=`{exp_id}/eval/{eval_tag}`，每次不同提示词、采样温度
     或分片的评测各自生成一条独立 Run，与训练彻底解耦、无 step 轴冲突；
  3. 评测 Run 完整写入：
     - 独立横轴（`define_metric("eval_<split>/*", step_metric="eval_<split>/epoch")`）；
     - 总体 / Seen & Unseen / 按原错因（WA/CE/TLE）拆解指标；
     - 失败原因分布（PASS / APPLY_FAIL / CE / WA / TLE 的数量与占比）；
     - 推理吞吐（tokens/s、平均输出 token、推理与仿真耗时、去重省去的仿真次数）；
     - Checkpoint × Split 汇总表（`eval/summary_table`）；
     - 分层抽样案例表（`eval/{split}_samples`，默认 30 条，覆盖各类失败与通过样例）。
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 分层抽样优先级顺序：优先展示失败样本，便于一眼排查模型卡在什么地方
_SAMPLE_CATEGORY_ORDER: tuple[str, ...] = (
    "APPLY_FAIL",
    "CE",
    "WA",
    "TLE",
    "PASS",
)

# 失败分布固定追踪的关键结果类型（即使某类为 0 也写 0.0，方便跨实验统一作图对比）
_BREAKDOWN_RESULTS: tuple[str, ...] = (
    "PASS",
    "APPLY_FAIL",
    "CE",
    "WA",
    "TLE",
)


@dataclass
class EvalArtifactBundle:
    """单个 (checkpoint, split) 评测结果集合，供 W&B 统一提取指标与抽样案例。"""

    row: dict[str, Any]
    summary: dict[str, Any]
    infer_meta: dict[str, Any] | None = None
    details_jsonl: Path | None = None
    preds_jsonl: Path | None = None


def build_train_wandb_env(
    base_env: dict[str, str],
    cfg: dict[str, Any],
    wandb_run_id: str,
    *,
    disabled: bool = False,
) -> dict[str, str]:
    """构造传给 LLaMA-Factory 子进程的 W&B 环境变量字典。"""
    env = dict(base_env)
    if disabled:
        env["WANDB_DISABLED"] = "true"
        env["WANDB_MODE"] = "disabled"
        return env

    tracking_cfg = cfg.get("tracking", {})
    exp_id = cfg["exp_id"]
    tags = list(tracking_cfg.get("wandb_tags", []))
    if "train" not in tags:
        tags.append("train")

    env["WANDB_PROJECT"] = tracking_cfg.get("wandb_project", "verilog-sft")
    env["WANDB_RUN_GROUP"] = exp_id
    env["WANDB_JOB_TYPE"] = "train"
    env["WANDB_NAME"] = f"{exp_id}/train"
    env["WANDB_RUN_ID"] = wandb_run_id
    env["WANDB_RESUME"] = "allow"
    if tags:
        env["WANDB_TAGS"] = ",".join(tags)
    return env


def sample_eval_cases(
    details_jsonl: Path | None,
    preds_jsonl: Path | None,
    *,
    limit: int = 30,
    max_preview_chars: int = 1200,
) -> list[dict[str, Any]]:
    """从单次评测明细与预测文件中分层抽取代表性案例，供写入 W&B Table 查看。

    分层策略：按 APPLY_FAIL / CE / WA / TLE / PASS 及其他结果分桶，轮询抽取直到凑满 limit 条，
    确保全 0 实验或高分实验都能看到最具代表性的失败与成功样例。
    """
    if limit <= 0 or details_jsonl is None or not details_jsonl.exists():
        return []

    details = [
        json.loads(line)
        for line in details_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not details:
        return []

    preds_by_pid: dict[str, list[str]] = {}
    if preds_jsonl is not None and preds_jsonl.exists():
        for line in preds_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec.get("pair_id")
            if pid is None:
                continue
            if isinstance(rec.get("predictions"), list):
                preds_by_pid[pid] = [str(x) for x in rec["predictions"]]
            else:
                preds_by_pid[pid] = [str(rec.get("prediction", rec.get("predict", "")))]

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        res = str(row.get("judge_result") or "UNKNOWN")
        buckets[res].append(row)

    ordered_cats = list(_SAMPLE_CATEGORY_ORDER) + sorted(
        k for k in buckets.keys() if k not in _SAMPLE_CATEGORY_ORDER
    )
    active_cats = [c for c in ordered_cats if buckets.get(c)]

    picked: list[dict[str, Any]] = []
    cursors = {c: 0 for c in active_cats}
    while len(picked) < limit and active_cats:
        next_active: list[str] = []
        for c in active_cats:
            if len(picked) >= limit:
                break
            idx = cursors[c]
            if idx < len(buckets[c]):
                picked.append(buckets[c][idx])
                cursors[c] = idx + 1
                if cursors[c] < len(buckets[c]):
                    next_active.append(c)
        active_cats = next_active

    records: list[dict[str, Any]] = []
    for row in picked:
        pid = row["pair_id"]
        cands = row.get("candidates") or []
        first_cand = cands[0] if cands else {}
        pred_list = preds_by_pid.get(pid, [])
        raw_pred = pred_list[0] if pred_list else ""
        if len(raw_pred) > max_preview_chars:
            preview = raw_pred[:max_preview_chars] + "\n...[已截断]"
        else:
            preview = raw_pred

        edit_m = first_cand.get("edit_metrics") or {}
        records.append(
            {
                "pair_id": pid,
                "problem_id": row.get("problem_id"),
                "eval_subset": row.get("eval_subset"),
                "orig_error_type": row.get("error_type"),
                "n_passed": f"{row.get('n_passed', 0)}/{row.get('n_samples', 0)}",
                "judge_result": row.get("judge_result"),
                "apply_err": row.get("apply_err"),
                "match_level": row.get("match_level") or "-",
                "finish_reason": first_cand.get("finish_reason") or "-",
                "lines_changed": edit_m.get("lines_changed"),
                "prediction_preview": preview,
            }
        )
    return records


def build_eval_step_payload(bundle: EvalArtifactBundle, ckpt_idx: int) -> dict[str, Any]:
    """为单个 (checkpoint, split) 构造扁平的 W&B 标量字典（便于绘制曲线与横向对比）。"""
    r = bundle.row
    ov = bundle.summary.get("overall", {})
    by_err = bundle.summary.get("by_error_type", {})
    sp = r["split"]
    prefix = f"eval_{sp}"

    payload: dict[str, Any] = {
        f"{prefix}/checkpoint_idx": ckpt_idx,
        f"{prefix}/epoch": float(r["epoch"]) if r.get("epoch") is not None else 0.0,
        f"{prefix}/step": int(r["step"]) if r.get("step") is not None else 0,
        f"{prefix}/apply_at_1": r.get("apply_at_1"),
        f"{prefix}/exact_apply_at_1": r.get("exact_apply_at_1"),
        f"{prefix}/compile_at_1": r.get("compile_at_1"),
        f"{prefix}/pass_at_1_micro": r.get("pass_at_1_micro"),
        f"{prefix}/pass_at_5_micro": r.get("pass_at_5_micro"),
        f"{prefix}/pass_at_1_macro": r.get("pass_at_1_macro"),
        f"{prefix}/pass_at_5_macro": r.get("pass_at_5_macro"),
        f"{prefix}/seen_pass_at_1": r.get("seen_pass_at_1"),
        f"{prefix}/seen_pass_at_5": r.get("seen_pass_at_5"),
        f"{prefix}/unseen_pass_at_1": r.get("unseen_pass_at_1"),
        f"{prefix}/unseen_pass_at_5": r.get("unseen_pass_at_5"),
        f"{prefix}/truncation_rate": r.get("truncation_rate"),
        f"{prefix}/over_edit_rate_passed": r.get("over_edit_rate_passed"),
        f"{prefix}/median_lines_passed": r.get("median_lines_passed"),
        f"{prefix}/eval_elapsed_sec": bundle.summary.get("elapsed_sec"),
        f"{prefix}/dedup_sim_saved": bundle.summary.get("dedup_sim_saved"),
    }

    # 按原始题目错误类型（WA / CE / TLE）拆解 Pass@1
    for et in ("WA", "CE", "TLE"):
        et_stats = by_err.get(et)
        if et_stats and et_stats.get("count", 0) > 0:
            payload[f"{prefix}/by_error_type/{et}_pass_at_1"] = et_stats.get(
                "pass_at_k_micro", {}
            ).get("@1")

    # 失败与通过结果分布（占比与绝对条数）
    total_gens = int(ov.get("total_generations") or 0)
    breakdown = ov.get("result_breakdown") or {}
    if total_gens > 0:
        for res_key in _BREAKDOWN_RESULTS:
            cnt = int(breakdown.get(res_key, 0))
            payload[f"{prefix}/breakdown/{res_key}_count"] = cnt
            payload[f"{prefix}/breakdown/{res_key}_rate"] = round(cnt / total_gens, 4)

    # 推理效率指标（来自 infer_vllm 写出的 *.meta.json）
    if bundle.infer_meta:
        for mk, wk in (
            ("tokens_per_sec", "infer_tokens_per_sec"),
            ("elapsed_sec", "infer_elapsed_sec"),
            ("avg_output_tokens", "infer_avg_output_tokens"),
            ("truncation_count", "infer_truncation_count"),
        ):
            if bundle.infer_meta.get(mk) is not None:
                payload[f"{prefix}/{wk}"] = bundle.infer_meta[mk]

    return {k: v for k, v in payload.items() if v is not None}


def log_train_summary_to_wandb(
    cfg: dict[str, Any],
    wandb_run_id: str,
    *,
    train_summary: dict[str, Any],
    checkpoints: list[str],
    dataset_hashes: dict[str, Any],
    elapsed_sec: float,
) -> None:
    """训练结束后向同一个训练 Run 补充写入汇总信息、checkpoint 列表与数据指纹。"""
    try:
        import wandb
    except ImportError:
        print("[wandb] 未安装 wandb，跳过补充训练汇总。")
        return

    tracking_cfg = cfg.get("tracking", {})
    exp_id = cfg["exp_id"]
    tags = list(tracking_cfg.get("wandb_tags", []))
    if "train" not in tags:
        tags.append("train")

    run = wandb.init(
        project=tracking_cfg.get("wandb_project", "verilog-sft"),
        group=exp_id,
        job_type="train",
        id=wandb_run_id,
        name=f"{exp_id}/train",
        resume="allow",
        tags=tags,
        config={
            "exp_id": exp_id,
            "mode": cfg.get("mode"),
            "prompt": cfg.get("prompt", {}),
            "train": cfg.get("train", {}),
            "dataset_hashes": {
                k: v.get("sha256", "")[:12] for k, v in dataset_hashes.items()
            },
        },
        reinit=True,
    )
    run.summary["train/total_wall_sec"] = round(elapsed_sec, 2)
    run.summary["train/checkpoints_saved"] = checkpoints
    run.summary["train/num_checkpoints"] = len(checkpoints)
    for k, v in train_summary.items():
        if v is not None:
            run.summary[f"train/{k}"] = v
    run.finish()


def log_eval_to_wandb(
    cfg: dict[str, Any],
    *,
    eval_tag: str,
    wandb_run_id: str,
    bundles: list[EvalArtifactBundle],
    dataset_hashes: dict[str, Any] | None = None,
    sample_cases_limit: int = 30,
) -> None:
    """以独立 `job_type="eval"` Run 向 W&B 上报本次评测的全部指标、汇总表与分层抽样案例。"""
    if not bundles:
        return
    try:
        import wandb
    except ImportError:
        print("[wandb] 未安装 wandb，跳过上报评测指标。")
        return

    tracking_cfg = cfg.get("tracking", {})
    exp_id = cfg["exp_id"]
    project = tracking_cfg.get("wandb_project", "verilog-sft")
    tags = list(tracking_cfg.get("wandb_tags", []))
    for extra in ("eval", eval_tag):
        if extra not in tags:
            tags.append(extra)

    run = wandb.init(
        project=project,
        group=exp_id,
        job_type="eval",
        id=wandb_run_id,
        name=f"{exp_id}/eval/{eval_tag}",
        resume="allow",
        tags=tags,
        config={
            "exp_id": exp_id,
            "eval_tag": eval_tag,
            "mode": cfg.get("mode"),
            "prompt": cfg.get("prompt", {}),
            "train": {
                k: cfg.get("train", {}).get(k)
                for k in (
                    "model_name_or_path",
                    "dataset",
                    "lora_rank",
                    "lora_alpha",
                    "learning_rate",
                    "per_device_train_batch_size",
                    "gradient_accumulation_steps",
                    "num_train_epochs",
                )
            },
            "infer": cfg.get("infer", {}),
            "eval": cfg.get("eval", {}),
            "dataset_hashes": {
                k: v.get("sha256", "")[:12]
                for k, v in (dataset_hashes or {}).items()
            },
        },
        reinit=True,
    )

    # 按 split 声明独立横轴，确保多 epoch 趋势图清晰且不互相干扰
    splits_seen = sorted({b.row["split"] for b in bundles})
    for sp in splits_seen:
        run.define_metric(f"eval_{sp}/epoch")
        run.define_metric(f"eval_{sp}/*", step_metric=f"eval_{sp}/epoch")

    # 1. 上报所有 checkpoint × split 的标量指标
    ckpt_counter_by_split: dict[str, int] = defaultdict(int)
    for b in bundles:
        sp = b.row["split"]
        ckpt_counter_by_split[sp] += 1
        payload = build_eval_step_payload(b, ckpt_counter_by_split[sp])
        run.log(payload)

    # 2. 上报 Checkpoint × Split 完整汇总表
    summary_cols = [
        "checkpoint",
        "epoch",
        "step",
        "split",
        "eval_tag",
        "prompt_id",
        "apply_at_1",
        "exact_apply_at_1",
        "compile_at_1",
        "pass_at_1_micro",
        "pass_at_5_micro",
        "pass_at_1_macro",
        "seen_pass_at_1",
        "unseen_pass_at_1",
        "wa_pass_at_1",
        "ce_pass_at_1",
        "tle_pass_at_1",
        "truncation_rate",
        "over_edit_rate_passed",
        "tokens_per_sec",
    ]
    summary_data = [[b.row.get(c) for c in summary_cols] for b in bundles]
    run.log({"eval/summary_table": wandb.Table(columns=summary_cols, data=summary_data)})

    # 3. 为每个 split 挑出最优 checkpoint，写入 run.summary 与分层抽样案例表
    sample_cols = [
        "pair_id",
        "problem_id",
        "eval_subset",
        "orig_error_type",
        "n_passed",
        "judge_result",
        "apply_err",
        "match_level",
        "finish_reason",
        "lines_changed",
        "prediction_preview",
    ]
    best_by_split: dict[str, EvalArtifactBundle] = {}
    for sp in splits_seen:
        sp_bundles = [b for b in bundles if b.row["split"] == sp]
        best_b = max(
            sp_bundles,
            key=lambda x: float(x.row.get("pass_at_1_micro") or -1.0),
        )
        best_by_split[sp] = best_b

        if sample_cases_limit > 0:
            samples = sample_eval_cases(
                best_b.details_jsonl,
                best_b.preds_jsonl,
                limit=sample_cases_limit,
            )
            if samples:
                sample_data = [[s.get(c) for c in sample_cols] for s in samples]
                run.log(
                    {
                        f"eval/{sp}_samples": wandb.Table(
                            columns=sample_cols, data=sample_data
                        )
                    }
                )

    # 优先用 dev 集写入顶层 best/* 便于跨实验一键排序；若本次没跑 dev 则回退首个 split
    primary_split = "dev" if "dev" in best_by_split else splits_seen[0]
    primary_best = best_by_split[primary_split]
    pb_row = primary_best.row
    pb_ov = primary_best.summary.get("overall", {})
    pb_total = int(pb_ov.get("total_generations") or 0)
    pb_breakdown = pb_ov.get("result_breakdown") or {}

    run.summary["best/primary_split"] = primary_split
    run.summary["best/eval_tag"] = eval_tag
    run.summary["best/checkpoint"] = pb_row.get("checkpoint")
    run.summary["best/epoch"] = pb_row.get("epoch")
    for metric_key in (
        "apply_at_1",
        "exact_apply_at_1",
        "compile_at_1",
        "pass_at_1_micro",
        "pass_at_5_micro",
        "pass_at_1_macro",
        "pass_at_5_macro",
        "seen_pass_at_1",
        "unseen_pass_at_1",
        "wa_pass_at_1",
        "ce_pass_at_1",
        "tle_pass_at_1",
        "truncation_rate",
        "over_edit_rate_passed",
        "tokens_per_sec",
    ):
        if pb_row.get(metric_key) is not None:
            run.summary[f"best/{metric_key}"] = pb_row[metric_key]
    if pb_total > 0:
        for res_key in _BREAKDOWN_RESULTS:
            run.summary[f"best/breakdown_{res_key}_rate"] = round(
                int(pb_breakdown.get(res_key, 0)) / pb_total, 4
            )

    run.finish()
