"""基于 vLLM 的单次加载多 Checkpoint 批量推理引擎模块。

核心特性：
  1. 同一轮推理只加载一次基座模型，通过 vLLM 原生 LoRARequest 连续切换并推理多个
     epoch checkpoint（以及零样本基座），避免反复重载模型权重；
  2. 支持直接从合并后的实验配置（config_resolved.yaml）读取全部推理与采样参数，
     无需在调用侧手动拼接十几个命令行参数；
  3. 输出 JSONL 完整保留 pair_id、problem_id、eval_subset、error_type、predictions 列表
     与 finish_reasons 列表，并写入同前缀的 `.meta.json`（含吞吐、耗时、截断率等）；
  4. 写入采用临时文件原子替换，且已完整生成且提示词版本一致的预测文件自动跳过。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from verilog_sft.config import SPLIT_FILE_MAP, validate_eval_splits
from verilog_sft.prompt import (
    PromptTemplate,
    load_prompt_template,
    render_prompt_messages,
)
from verilog_sft.runtime import utc_now_iso


def parse_target_spec(spec: str) -> tuple[str, Path | None]:
    """解析 --target 参数：'tag' 表示零样本基座，'tag=/path/to/adapter' 表示 LoRA 适配器。"""
    if "=" in spec:
        tag, path_str = spec.split("=", 1)
        tag = tag.strip()
        path = Path(path_str.strip())
        if not tag:
            raise ValueError(f"无效的 --target 标签: {spec}")
        if not path.exists():
            raise FileNotFoundError(f"未找到 LoRA 适配器目录: {path}")
        return tag, path
    tag = spec.strip()
    if not tag:
        raise ValueError(f"无效的 --target 参数: {spec}")
    return tag, None


def is_output_complete(
    out_jsonl: Path,
    expected_rows: int,
    expected_n: int,
    expected_prompt_sha: str | None = None,
) -> bool:
    """检查已有预测文件是否行数完整、候选数齐备且提示词版本一致。"""
    if not out_jsonl.exists():
        return False
    try:
        if expected_prompt_sha is not None:
            meta_path = out_jsonl.with_suffix(".meta.json")
            if not meta_path.exists():
                return False
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("prompt_sha256") != expected_prompt_sha:
                return False
        lines = [
            line
            for line in out_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(lines) != expected_rows:
            return False
        if expected_rows == 0:
            return True
        first = json.loads(lines[0])
        last = json.loads(lines[-1])
        return (
            len(first.get("predictions", [])) == expected_n
            and len(last.get("predictions", [])) == expected_n
        )
    except Exception:
        return False


def build_prompt_messages_for_row(
    row: dict[str, Any],
    idx: int,
    prompt_template: PromptTemplate | None = None,
) -> list[dict[str, str]]:
    """构造单条评测样本的 [system, user] 消息列表；传入模板时支持动态重渲染。"""
    if prompt_template is not None:
        if "canonical_description" in row and "fail_code" in row:
            return render_prompt_messages(
                prompt_template,
                canonical_desc=str(row["canonical_description"]),
                error_type=str(row.get("error_type", "")),
                fail_comment=str(row.get("fail_comment", "")),
                fail_code=str(row["fail_code"]),
            )
        # 兼容不含原始题面字段的旧版评测集：仅替换 system 提示词
        messages = row.get("messages", [])
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(
                f"第 {idx} 条样本缺少 canonical_description 且 messages 结构异常: pair_id={row.get('pair_id')}"
            )
        prompt_msgs = [dict(m) for m in messages[:-1]]
        if prompt_msgs and prompt_msgs[0].get("role") == "system":
            prompt_msgs[0]["content"] = prompt_template.system_template
        else:
            prompt_msgs.insert(
                0, {"role": "system", "content": prompt_template.system_template}
            )
        return prompt_msgs

    messages = row["messages"]
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError(
            f"第 {idx} 条样本 messages 结构异常（末尾应为 assistant 真值）: pair_id={row.get('pair_id')}"
        )
    return messages[:-1]


def build_prompts(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    prompt_template: PromptTemplate | None = None,
    enable_thinking: bool | None = None,
) -> list[str]:
    """将每条评测样本的 system + user 消息渲染为与训练模板一致的推理输入文本。"""
    prompts: list[str] = []
    for idx, row in enumerate(rows):
        prompt_msgs = build_prompt_messages_for_row(row, idx, prompt_template)
        tpl_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = enable_thinking
        try:
            text = tokenizer.apply_chat_template(prompt_msgs, **tpl_kwargs)
        except TypeError:
            # 兼容不支持 enable_thinking 参数的旧版分词器模板（如 Qwen2.5-Coder）
            tpl_kwargs.pop("enable_thinking", None)
            text = tokenizer.apply_chat_template(prompt_msgs, **tpl_kwargs)
        prompts.append(text)
    return prompts


def infer_kwargs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """从合并后的实验配置字典提取 run_vllm_batch_inference 所需的推理参数字典。"""
    infer_cfg = cfg["infer"]
    prompt_ref = cfg.get("prompt", {}).get("prompt_file")
    raw_et = infer_cfg.get("enable_thinking")
    return {
        "model_name_or_path": cfg["train"]["model_name_or_path"],
        "splits": list(infer_cfg["eval_splits"]),
        "max_model_len": int(infer_cfg["max_model_len"]),
        "max_new_tokens": int(infer_cfg["max_new_tokens"]),
        "max_lora_rank": int(infer_cfg["max_lora_rank"]),
        "gpu_memory_utilization": float(infer_cfg["gpu_memory_utilization"]),
        "temperature": float(infer_cfg["temperature"]),
        "top_p": float(infer_cfg["top_p"]),
        "top_k": int(infer_cfg["top_k"]),
        "min_p": float(infer_cfg["min_p"]),
        "n": int(infer_cfg["n"]),
        "seed": int(infer_cfg["seed"]),
        "batch_size": int(infer_cfg["batch_size"]),
        "prompt_file": Path(prompt_ref) if prompt_ref else None,
        "enable_thinking": bool(raw_et) if raw_et is not None else None,
    }


def run_vllm_batch_inference(
    model_name_or_path: str,
    dataset_dir: Path,
    splits: list[str],
    targets: list[tuple[str, Path | None]],
    output_dir: Path,
    *,
    allow_test_eval: bool = False,
    max_model_len: int = 5632,
    max_new_tokens: int = 1536,
    max_lora_rank: int = 64,
    gpu_memory_utilization: float = 0.88,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    min_p: float = 0.0,
    n: int = 5,
    seed: int = 42,
    batch_size: int = 256,
    overwrite: bool = False,
    prompt_file: Path | None = None,
    enable_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    """一次性加载 vLLM 引擎，按顺序完成全部 targets × splits 的批量推理。"""
    valid_splits = validate_eval_splits(splits, allow_test_eval=allow_test_eval)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_tpl: PromptTemplate | None = (
        load_prompt_template(prompt_file) if prompt_file is not None else None
    )
    pack_meta_path = dataset_dir / "pack_meta.json"
    pack_meta = (
        json.loads(pack_meta_path.read_text(encoding="utf-8"))
        if pack_meta_path.exists()
        else {}
    )
    eff_prompt_id = (
        prompt_tpl.prompt_id if prompt_tpl is not None else pack_meta.get("prompt_id")
    )
    eff_prompt_sha = (
        prompt_tpl.sha256 if prompt_tpl is not None else pack_meta.get("prompt_sha256")
    )
    eff_prompt_file = (
        str(prompt_tpl.source_path)
        if prompt_tpl is not None
        else pack_meta.get("prompt_file")
    )
    if prompt_tpl is not None:
        print(
            f"[infer] 启用外部提示词模板动态渲染: {prompt_tpl.prompt_id} "
            f"(sha256={prompt_tpl.sha256[:12]})"
        )

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    pending_jobs: list[tuple[int, str, Path | None, str, Path]] = []
    for sp in valid_splits:
        data_file = dataset_dir / SPLIT_FILE_MAP[sp]
        if not data_file.exists():
            raise FileNotFoundError(f"未找到评测数据文件: {data_file}")
        rows = [
            json.loads(line)
            for line in open(data_file, encoding="utf-8")
            if line.strip()
        ]
        rows_by_split[sp] = rows

    for t_idx, (tag, adapter_path) in enumerate(targets, 1):
        for sp in valid_splits:
            out_jsonl = output_dir / f"{tag}_{sp}.jsonl"
            if not overwrite and is_output_complete(
                out_jsonl,
                len(rows_by_split[sp]),
                n,
                expected_prompt_sha=prompt_tpl.sha256 if prompt_tpl is not None else None,
            ):
                print(
                    f"[infer] 跳过已完成预测: {out_jsonl.name} "
                    f"({len(rows_by_split[sp])} 条 x n={n})"
                )
                continue
            pending_jobs.append((t_idx, tag, adapter_path, sp, out_jsonl))

    if not pending_jobs:
        print("[infer] 所有目标预测文件均已存在且完整，无需启动 vLLM。")
        return []

    if temperature <= 0.0 and n > 1:
        raise ValueError(
            "temperature=0（贪心解码）时 n 必须为 1；计算 Pass@k 请使用 temperature > 0。"
        )

    # 延迟导入重型依赖，确保本模块辅助函数可在无 GPU 环境被自动化测试导入
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print(f"[infer] 加载分词器: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True
    )

    prompts_by_split: dict[str, list[str]] = {}
    for sp, rows in rows_by_split.items():
        prompts_by_split[sp] = build_prompts(
            rows,
            tokenizer,
            prompt_template=prompt_tpl,
            enable_thinking=enable_thinking,
        )
        if prompts_by_split[sp]:
            tail = prompts_by_split[sp][0][-80:].replace("\n", "\\n")
            print(
                f"[infer] 分片 {sp} ({len(rows)} 条, enable_thinking={enable_thinking}) 输入末尾预览: ...{tail}"
            )

    # 按物理加载模型分组：LoRA 与零样本共享同一基座模型仅加载一次；
    # 全参微调 checkpoint（不含 adapter_config.json）各自作为独立完整模型加载推理。
    import gc
    import torch

    def _is_lora_dir(p: Path | None) -> bool:
        return bool(p is not None and (p / "adapter_config.json").exists())

    grouped_jobs: list[tuple[str, bool, list[tuple[int, str, Path | None, str, Path]]]] = []
    base_group: list[tuple[int, str, Path | None, str, Path]] = []
    full_groups: dict[str, list[tuple[int, str, Path | None, str, Path]]] = {}

    for job in pending_jobs:
        _, _, adapter_path, _, _ = job
        if adapter_path is None or _is_lora_dir(adapter_path):
            base_group.append(job)
        else:
            full_groups.setdefault(str(adapter_path), []).append(job)

    if base_group:
        has_lora_in_base = any(_is_lora_dir(j[2]) for j in base_group)
        grouped_jobs.append((model_name_or_path, has_lora_in_base, base_group))
    for full_path, fjobs in full_groups.items():
        grouped_jobs.append((full_path, False, fjobs))

    sp_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p if temperature > 0 else 1.0,
        "top_k": top_k if temperature > 0 else -1,
        "min_p": min_p if temperature > 0 else 0.0,
        "n": n,
        "max_tokens": max_new_tokens,
        "seed": seed,
    }
    sampling_params = SamplingParams(**sp_kwargs)

    completed_meta: list[dict[str, Any]] = []
    for load_model_path, has_lora, group_jobs in grouped_jobs:
        engine_kwargs: dict[str, Any] = {
            "model": load_model_path,
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "disable_log_stats": True,
            "enable_lora": has_lora,
        }
        if has_lora:
            engine_kwargs["max_lora_rank"] = max_lora_rank

        t_load0 = time.time()
        print(
            f"[infer] 初始化 vLLM 引擎（model={load_model_path}, enable_lora={has_lora}, "
            f"max_lora_rank={max_lora_rank}, max_model_len={max_model_len}）..."
        )
        llm = LLM(**engine_kwargs)
        load_sec = round(time.time() - t_load0, 2)
        print(f"[infer] vLLM 加载完成 ({load_sec}s)，本组待执行任务数: {len(group_jobs)}")

        try:
            for t_idx, tag, adapter_path, sp, out_jsonl in group_jobs:
                rows = rows_by_split[sp]
                prompts = prompts_by_split[sp]
                lora_req = (
                    LoRARequest(lora_name=tag, lora_int_id=t_idx, lora_path=str(adapter_path))
                    if (has_lora and _is_lora_dir(adapter_path))
                    else None
                )

                print(
                    f"[infer] 开始推理: target={tag} | split={sp} ({len(rows)} 条 x n={n}) | "
                    f"source={adapter_path or 'BASE'}"
                )
                t0 = time.time()
                all_records: list[dict[str, Any]] = []
                trunc_count = 0
                total_out_tokens = 0

                for start in range(0, len(prompts), batch_size):
                    end = min(start + batch_size, len(prompts))
                    batch_prompts = prompts[start:end]
                    batch_rows = rows[start:end]
                    outputs = llm.generate(
                        batch_prompts,
                        sampling_params,
                        lora_request=lora_req,
                    )
                    for row, out in zip(batch_rows, outputs):
                        preds = [cand.text for cand in out.outputs]
                        reasons = [cand.finish_reason for cand in out.outputs]
                        trunc_count += sum(1 for r in reasons if r == "length")
                        total_out_tokens += sum(len(cand.token_ids) for cand in out.outputs)
                        all_records.append(
                            {
                                "pair_id": row["pair_id"],
                                "problem_id": int(row["problem_id"]),
                                "eval_subset": row.get("eval_subset", "all"),
                                "error_type": row.get("error_type", "UNKNOWN"),
                                "checkpoint": tag,
                                "predictions": preds,
                                "finish_reasons": reasons,
                            }
                        )

                elapsed = round(time.time() - t0, 2)
                tmp_path = out_jsonl.with_suffix(".jsonl.tmp")
                with open(tmp_path, "w", encoding="utf-8") as wf:
                    for rec in all_records:
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tmp_path.replace(out_jsonl)

                total_gens = len(all_records) * n
                meta = {
                    "ts": utc_now_iso(),
                    "model_name_or_path": load_model_path,
                    "checkpoint": tag,
                    "adapter_path": str(adapter_path) if adapter_path else None,
                    "split": sp,
                    "prompt_id": eff_prompt_id,
                    "prompt_file": eff_prompt_file,
                    "prompt_sha256": eff_prompt_sha,
                    "enable_thinking": enable_thinking,
                    "num_items": len(all_records),
                    "n_samples": n,
                    "total_generations": total_gens,
                    "truncation_count": trunc_count,
                    "truncation_rate": round(trunc_count / total_gens, 4) if total_gens else 0.0,
                    "total_output_tokens": total_out_tokens,
                    "avg_output_tokens": round(total_out_tokens / total_gens, 1)
                    if total_gens
                    else 0.0,
                    "elapsed_sec": elapsed,
                    "tokens_per_sec": round(total_out_tokens / elapsed, 1)
                    if elapsed > 0
                    else 0.0,
                    "sampling_params": sp_kwargs,
                    "output_file": str(out_jsonl),
                }
                meta_path = out_jsonl.with_suffix(".meta.json")
                meta_path.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                completed_meta.append(meta)

                print(
                    f"[infer] 完成: {out_jsonl.name} ({elapsed}s, {meta['tokens_per_sec']} tok/s, "
                    f"平均输出={meta['avg_output_tokens']} tok, 截断={trunc_count}/{total_gens})"
                )
                if sp == "smoke" and all_records:
                    print("--- Smoke 第 1 条样本候选[0]预览 ---")
                    print(all_records[0]["predictions"][0][:400])
                    print("------------------------------------")
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return completed_meta
