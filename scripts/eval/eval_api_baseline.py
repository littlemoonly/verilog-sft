#!/usr/bin/env python3
"""外部强模型（DeepSeek API / Codex CLI）零样本天花板评测脚本。

功能特点：
  1. 与开源基座严格共享同一份 prompts/verilog_repair_v2.yaml 提示词、同一份评测分片
     （如 dev_fast.jsonl）与同一套 iverilog 仿真判题引擎；
  2. 严格遵守 GEMINI.md，所有外部 API / Codex 调用均通过 scripts/llm_tracer.py
     完整记录到 logs/llm_traces/（自动脱敏敏感凭据，Codex 启用 --ephemeral --json）；
  3. 支持多线程并发、逐条原子追加保存与 --resume 断点续跑；
  4. 推理完成后自动运行 iverilog 评测并将结果写入 runs/<exp_id>/ 与 registry/experiments.jsonl。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.llm_tracer import LLMTraceRun, parse_codex_jsonl_events  # noqa: E402
from verilog_sft.config import SPLIT_FILE_MAP, validate_eval_splits  # noqa: E402
from verilog_sft.infer import build_prompt_messages_for_row  # noqa: E402
from verilog_sft.metrics import (  # noqa: E402
    DEFAULT_PROBLEMS_JSON,
    DEFAULT_TESTCASES_DIR,
    build_registry_row,
    run_patch_eval,
)
from verilog_sft.prompt import DEFAULT_PROMPT_FILE, load_prompt_template  # noqa: E402
from verilog_sft.registry import append_registry_row  # noqa: E402
from verilog_sft.runtime import CheckpointTarget, utc_now_iso  # noqa: E402

RETRYABLE_HINTS = (
    "429",
    "rate limit",
    "too many requests",
    "overloaded",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection reset",
    "broken pipe",
    "eof",
    "502",
    "503",
    "504",
)


def _call_deepseek_once(
    *,
    messages: list[dict[str, str]],
    model: str,
    api_key: str,
    base_url: str,
    temperature: float | None,
    max_tokens: int,
    timeout_sec: int,
    max_retries: int,
    trace_run: LLMTraceRun,
    job_id: str,
) -> tuple[str, str | None, dict[str, Any]]:
    """调用 DeepSeek OpenAI 兼容接口并记录完整调用轨迹。"""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature

    call_params = {
        "base_url": base_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout_sec": timeout_sec,
    }
    prompt_str = json.dumps(messages, ensure_ascii=False)
    last_err = ""

    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
            elapsed = time.time() - t0
            data = json.loads(raw_text)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = msg.get("reasoning_content")
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage") or {}

            trace_run.log_call(
                job_id=job_id,
                tag=f"deepseek:{job_id}",
                model=model,
                params=call_params,
                prompt=prompt_str,
                raw_response=data,
                parsed_output={
                    "content": content,
                    "has_reasoning_content": bool(reasoning),
                    "finish_reason": finish_reason,
                },
                usage=usage,
                elapsed_sec=elapsed,
                attempt=attempt,
                status="ok",
            )
            return content, str(finish_reason) if finish_reason else None, usage
        except urllib.error.HTTPError as exc:
            elapsed = time.time() - t0
            err_body = exc.read().decode("utf-8", errors="replace")[:1000]
            last_err = f"HTTP {exc.code}: {err_body}"
            # 某些推理模型不接受 temperature 参数，若首次报 400 且含 temperature 则自动剥离后重试
            if exc.code == 400 and "temperature" in payload and "temperature" in err_body.lower():
                payload.pop("temperature", None)
                call_params["temperature"] = None
            trace_run.log_call(
                job_id=job_id,
                tag=f"deepseek:{job_id}",
                model=model,
                params=call_params,
                prompt=prompt_str,
                raw_response={"http_code": exc.code, "body": err_body},
                parsed_output=None,
                elapsed_sec=elapsed,
                attempt=attempt,
                status="error",
                error=last_err,
            )
        except Exception as exc:
            elapsed = time.time() - t0
            last_err = f"{type(exc).__name__}: {exc}"
            trace_run.log_call(
                job_id=job_id,
                tag=f"deepseek:{job_id}",
                model=model,
                params=call_params,
                prompt=prompt_str,
                raw_response={"exception": last_err},
                parsed_output=None,
                elapsed_sec=elapsed,
                attempt=attempt,
                status="error",
                error=last_err,
            )

        if attempt < max_retries:
            is_retryable = any(h in last_err.lower() for h in RETRYABLE_HINTS)
            wait_s = min(45.0, (2.0**attempt) * (2.5 if is_retryable else 1.0) + random.uniform(0.3, 1.5))
            time.sleep(wait_s)

    raise RuntimeError(f"DeepSeek 调用失败 ({job_id}): {last_err}")


def _call_codex_once(
    *,
    messages: list[dict[str, str]],
    model: str,
    effort: str,
    service_tier: str,
    timeout_sec: int,
    max_retries: int,
    trace_run: LLMTraceRun,
    job_id: str,
) -> tuple[str, str | None, dict[str, Any]]:
    """调用本地 `codex exec --ephemeral --json` 并记录完整轨迹。"""
    empty_dir = REPO_ROOT / "data/synthetic/.empty_workdir"
    empty_dir.mkdir(parents=True, exist_ok=True)

    # 将 system 与 user 拼接为清晰的纯文本提示，禁止 Codex 访问工作区文件
    sys_msg = "\n".join(m["content"] for m in messages if m["role"] == "system").strip()
    usr_msg = "\n".join(m["content"] for m in messages if m["role"] == "user").strip()
    prompt_str = (
        f"{sys_msg}\n\n"
        "注意：不要运行任何工具、命令或读取文件，直接根据下方题目描述、评测反馈与学生代码输出补丁。\n\n"
        f"{usr_msg}"
    )
    call_params = {
        "effort": effort,
        "service_tier": service_tier,
        "timeout_sec": timeout_sec,
        "sandbox": "read-only",
        "ephemeral": True,
    }
    last_err = ""

    for attempt in range(1, max_retries + 1):
        with tempfile.TemporaryDirectory(prefix="codex_eval_") as td:
            out_path = os.path.join(td, "out.txt")
            cmd = [
                "codex",
                "exec",
                "--ignore-user-config",
                "-c",
                "features.respect_system_proxy=true",
                "-c",
                "features.system_proxy_fallback=true",
                "-m",
                model,
                "-c",
                f'model_reasoning_effort="{effort}"',
            ]
            if service_tier:
                cmd.extend(["-c", f'service_tier="{service_tier}"'])
            cmd.extend(
                [
                    "--ephemeral",
                    "--json",
                    "-s",
                    "read-only",
                    "--skip-git-repo-check",
                    "-C",
                    str(empty_dir),
                    "-o",
                    out_path,
                    "-",
                ]
            )
            t0 = time.time()
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt_str,
                    text=True,
                    capture_output=True,
                    timeout=timeout_sec,
                )
                elapsed = time.time() - t0
                events, usage = parse_codex_jsonl_events(proc.stdout or "")
                content = (
                    Path(out_path).read_text(encoding="utf-8", errors="replace").strip()
                    if os.path.exists(out_path)
                    else ""
                )
                if proc.returncode == 0 and content:
                    trace_run.log_call(
                        job_id=job_id,
                        tag=f"codex:{job_id}",
                        model=model,
                        params=call_params,
                        prompt=prompt_str,
                        raw_response={"events": events, "stderr": proc.stderr or ""},
                        parsed_output={"content": content},
                        usage=usage,
                        elapsed_sec=elapsed,
                        attempt=attempt,
                        status="ok",
                    )
                    return content, "stop", usage

                last_err = f"rc={proc.returncode}, content_len={len(content)}, stderr={(proc.stderr or '')[:300]}"
                trace_run.log_call(
                    job_id=job_id,
                    tag=f"codex:{job_id}",
                    model=model,
                    params=call_params,
                    prompt=prompt_str,
                    raw_response={"events": events, "stderr": proc.stderr or ""},
                    parsed_output={"content": content},
                    usage=usage,
                    elapsed_sec=elapsed,
                    attempt=attempt,
                    status="error",
                    error=last_err,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.time() - t0
                last_err = f"timeout after {timeout_sec}s"
                out_p = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                err_p = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                events, usage = parse_codex_jsonl_events(out_p)
                trace_run.log_call(
                    job_id=job_id,
                    tag=f"codex:{job_id}",
                    model=model,
                    params=call_params,
                    prompt=prompt_str,
                    raw_response={"events": events, "stderr": err_p, "timeout": True},
                    parsed_output=None,
                    usage=usage,
                    elapsed_sec=elapsed,
                    attempt=attempt,
                    status="timeout",
                    error=last_err,
                )

        if attempt < max_retries:
            wait_s = min(45.0, (2.0**attempt) * 2.5 + random.uniform(0.5, 2.0))
            time.sleep(wait_s)

    raise RuntimeError(f"Codex 调用失败 ({job_id}): {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="外部强模型（DeepSeek / Codex）天花板零样本评测")
    parser.add_argument("--provider", choices=["deepseek", "codex"], required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--exp-id", type=str, required=True)
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data/cleaned/v2_clean_v1")
    parser.add_argument("--split", type=str, default="dev_fast")
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--registry-file", type=Path, default=REPO_ROOT / "registry/experiments.jsonl")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--effort", type=str, default="medium")
    parser.add_argument("--service-tier", type=str, default="priority")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--eval-workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="仅跑前 N 条（用于冒烟验证）")
    parser.add_argument("--resume", action="store_true", help="跳过预测文件中已完成的 pair_id")
    parser.add_argument("--allow-test-eval", action="store_true")
    parser.add_argument("--skip-registry", action="store_true")
    args = parser.parse_args()

    valid_split = validate_eval_splits([args.split], allow_test_eval=args.allow_test_eval)[0]
    prompt_tpl = load_prompt_template(args.prompt_file)
    eval_file = args.dataset_dir / SPLIT_FILE_MAP[valid_split]
    rows = [
        json.loads(line)
        for line in eval_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]

    api_key = ""
    if args.provider == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("未检测到环境变量 DEEPSEEK_API_KEY。")

    temp_label = "default" if args.temperature is None else f"{args.temperature:g}"
    eval_tag = f"{prompt_tpl.prompt_id}_t{temp_label}_n{args.n}"
    eval_root = args.runs_root / args.exp_id / "evals" / eval_tag
    preds_dir = eval_root / "preds"
    reports_dir = eval_root / "reports"
    preds_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pred_file = preds_dir / f"zeroshot_{valid_split}.jsonl"
    meta_file = pred_file.with_suffix(".meta.json")
    out_json = reports_dir / f"zeroshot_{valid_split}.json"
    details_jsonl = reports_dir / f"zeroshot_{valid_split}_details.jsonl"

    done_map: dict[str, dict[str, Any]] = {}
    if args.resume and pred_file.exists():
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if len(rec.get("predictions", [])) >= args.n:
                done_map[rec["pair_id"]] = rec
        print(f"[api-eval] 断点续跑：已加载 {len(done_map)}/{len(rows)} 条既有预测。")

    pending = [r for r in rows if r["pair_id"] not in done_map]
    print(
        f"[api-eval] provider={args.provider} | model={args.model} | split={valid_split} | "
        f"总数={len(rows)} | 待跑={len(pending)} | n={args.n} | workers={args.workers}"
    )

    t0 = time.time()
    write_lock = threading.Lock()
    failed_ids: list[str] = []

    if pending:
        trace_run = LLMTraceRun(
            stage=f"eval_{args.exp_id}_{valid_split}",
            provider=args.provider,
            model=args.model,
            purpose=args.description or f"{args.provider}/{args.model} 在 {valid_split} 上零样本天花板评测",
            params={
                "split": valid_split,
                "prompt_id": prompt_tpl.prompt_id,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "effort": args.effort if args.provider == "codex" else None,
                "n": args.n,
                "workers": args.workers,
            },
        )
        try:
            def _worker(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
                idx, row = idx_row
                msgs = build_prompt_messages_for_row(row, idx, prompt_tpl)
                preds: list[str] = []
                reasons: list[str | None] = []
                usages: list[dict[str, Any]] = []
                for s_i in range(args.n):
                    jid = f"{row['pair_id']}#s{s_i}" if args.n > 1 else str(row["pair_id"])
                    if args.provider == "deepseek":
                        text, fr, u = _call_deepseek_once(
                            messages=msgs,
                            model=args.model,
                            api_key=api_key,
                            base_url=args.base_url,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            timeout_sec=args.timeout,
                            max_retries=args.max_retries,
                            trace_run=trace_run,
                            job_id=jid,
                        )
                    else:
                        text, fr, u = _call_codex_once(
                            messages=msgs,
                            model=args.model,
                            effort=args.effort,
                            service_tier=args.service_tier,
                            timeout_sec=args.timeout,
                            max_retries=args.max_retries,
                            trace_run=trace_run,
                            job_id=jid,
                        )
                    preds.append(text)
                    reasons.append(fr)
                    usages.append(u)
                return {
                    "pair_id": row["pair_id"],
                    "problem_id": int(row["problem_id"]),
                    "eval_subset": row.get("eval_subset", "all"),
                    "error_type": row.get("error_type", "UNKNOWN"),
                    "checkpoint": "zeroshot",
                    "predictions": preds,
                    "finish_reasons": reasons,
                }

            completed = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {
                    ex.submit(_worker, (i, r)): r["pair_id"]
                    for i, r in enumerate(pending)
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    pid = fut_map[fut]
                    try:
                        rec = fut.result()
                        with write_lock:
                            done_map[pid] = rec
                            with open(pred_file, "a", encoding="utf-8") as wf:
                                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                wf.flush()
                            completed += 1
                            if completed % 25 == 0 or completed == len(pending):
                                print(
                                    f"[api-eval] 推理进度 {len(done_map)}/{len(rows)} "
                                    f"(本次 {completed}/{len(pending)}, {time.time() - t0:.1f}s)"
                                )
                    except Exception as exc:
                        with write_lock:
                            failed_ids.append(pid)
                            print(f"[api-eval][ERROR] {pid}: {exc}", file=sys.stderr)
        finally:
            trace_run.finalize(status="completed" if not failed_ids else "partial_failed")

    # 按评测集原始顺序重写去重后的完整预测文件
    ordered_recs = [done_map[r["pair_id"]] for r in rows if r["pair_id"] in done_map]
    tmp_pred = pred_file.with_suffix(".jsonl.tmp")
    with open(tmp_pred, "w", encoding="utf-8") as wf:
        for rec in ordered_recs:
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_pred.replace(pred_file)

    infer_elapsed = round(time.time() - t0, 2)
    infer_meta = {
        "ts": utc_now_iso(),
        "provider": args.provider,
        "model_name_or_path": f"{args.provider}/{args.model}",
        "checkpoint": "zeroshot",
        "split": valid_split,
        "prompt_id": prompt_tpl.prompt_id,
        "prompt_sha256": prompt_tpl.sha256,
        "num_items": len(ordered_recs),
        "n_samples": args.n,
        "failed_count": len(failed_ids),
        "elapsed_sec": infer_elapsed,
    }
    meta_file.write_text(json.dumps(infer_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.limit is not None:
        # 冒烟模式下将子集写入临时文件评测
        smoke_eval_file = reports_dir / f"_subset_{valid_split}.jsonl"
        with open(smoke_eval_file, "w", encoding="utf-8") as wf:
            for r in rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        target_eval_file = smoke_eval_file
    else:
        target_eval_file = eval_file

    summary = run_patch_eval(
        eval_file=target_eval_file,
        preds_file=pred_file,
        use_gold=False,
        output_json=out_json,
        details_jsonl=details_jsonl,
        workers=args.eval_workers,
        problems_json=DEFAULT_PROBLEMS_JSON,
        testcases_dir=DEFAULT_TESTCASES_DIR,
        pass_ks=[1] if args.n == 1 else sorted({1, args.n}),
    )

    if not args.skip_registry and args.limit is None and not failed_ids:
        cfg_stub = {
            "exp_id": args.exp_id,
            "mode": "zeroshot",
            "description": args.description or f"{args.provider}/{args.model} 零样本天花板评测",
            "train": {"model_name_or_path": f"{args.provider}/{args.model}"},
            "infer": {"n": args.n, "temperature": args.temperature},
        }
        reg_row = build_registry_row(
            cfg=cfg_stub,
            eval_tag=eval_tag,
            target=CheckpointTarget(tag="zeroshot", adapter_path=None, step=0, epoch=0.0),
            split=valid_split,
            summary=summary,
            eval_dir=eval_root,
            wandb_run_id="api_local",
            prompt_tpl=prompt_tpl,
            infer_meta=infer_meta,
        )
        append_registry_row(args.registry_file, reg_row)
        print(f"[api-eval] 已写入实验总表: {args.registry_file}")


if __name__ == "__main__":
    main()
