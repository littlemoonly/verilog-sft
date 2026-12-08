#!/usr/bin/env python3
"""使用 Codex CLI 为 Clean V1 训练集蒸馏极简硬件根因分析（Short Root-Cause CoT）。

核心思路：
  1. 以已通过 iverilog + LOHO + Verilator/Yosys 验证的 Clean V1 训练集（train.jsonl）
     为基底，保留 100% 原始最小真值补丁（保证零过度编辑、100% 可精确还原并通过仿真）；
  2. 调用本地 `codex exec --ephemeral --json`（gpt-6.2-sol, effort=low）根据题面、报错、
     错代码与真值最小补丁，逆向提炼出 2–4 行“纯正向排查口吻”的极简根因诊断；
  3. 自动质量检查（长度 30–480 字符、<=6 行、零元叙述泄漏、无补丁分隔符/代码围栏），
     未通过则自动携带具体原因执行 1 次修复重试；
  4. 全部调用严格通过 scripts/llm_tracer.py 记录到 logs/llm_traces/；
  5. 产出缓存 data/synthetic/short_cot_v1.jsonl（支持 --resume 断点续跑），并自动打包为
     LLaMA-Factory 训练集（如 train_s4_cot500.jsonl / train_s4_cot.jsonl）写入 dataset_info.json。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.llm_tracer import LLMTraceRun, parse_codex_jsonl_events  # noqa: E402
from verilog_sft.prompt import load_prompt_template  # noqa: E402

DEFAULT_TRAIN = REPO_ROOT / "data/cleaned/v2_clean_v1/train.jsonl"
DEFAULT_CACHE = REPO_ROOT / "data/synthetic/short_cot_v1.jsonl"
DEFAULT_PROMPT_COT = REPO_ROOT / "prompts/verilog_repair_v2_cot.yaml"
DEFAULT_DATASET_DIR = REPO_ROOT / "data/cleaned/v2_clean_v1"

# 严禁出现在思考正文中的“偷看答案”元叙述短语
META_LEAK_PATTERNS = (
    "参考补丁",
    "标准答案",
    "给定补丁",
    "原补丁",
    "真值补丁",
    "目标补丁",
    "修改后的代码显示",
    "根据补丁",
    "补丁中",
    "gold patch",
    "reference patch",
)

DISTILL_SYSTEM = """你是北航计算机组成原理 Verilog 助教与硬件调试专家。
我会提供一道 Verilog 题目描述、评测反馈、学生错误代码，以及对应的正确最小修改补丁（仅用于帮助你准确判断根因）。

你的唯一任务：写一段 **2 到 4 行** 的极简正向排查思考（中文，总字数 50～320 字），用来教小模型“如何从题面、报错和错误代码一步定位到该最小修改”。

严格规则：
1. **必须纯正向推理口吻**：假装你没有看过任何参考补丁，严禁出现“参考补丁/标准答案/给定补丁/根据补丁/修改后代码显示”等出戏词汇；
2. **精准且极简**：直接点名出错的信号名、状态/分支或语法点，说明为什么导致当前报错/逻辑错，并一句话点明最小修改动作；
3. **只输出纯文本思考内容**：不要包含 `<think>` 标签、不要包含 `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE`、不要包含 Markdown 代码围栏 ```；
4. 禁止空泛套话，禁止重写整段代码。"""


def validate_short_cot(thought: str) -> list[str]:
    """对蒸馏生成的短根因分析执行自动质量检查，返回问题列表（空列表表示通过）。"""
    issues: list[str] = []
    text = (thought or "").strip()
    if not text:
        return ["输出为空"]
    if len(text) < 25:
        issues.append(f"过短（仅 {len(text)} 字符）")
    if len(text) > 500:
        issues.append(f"过长（{len(text)} 字符 > 500）")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 6:
        issues.append(f"行数过多（{len(lines)} 行 > 6）")
    low = text.lower()
    for pat in META_LEAK_PATTERNS:
        if pat.lower() in low:
            issues.append(f"含元叙述词汇 '{pat}'")
    for bad in ("<<<<<<<", ">>>>>>>", "=======", "```", "<think>", "</think>"):
        if bad in text:
            issues.append(f"含禁用标记 '{bad}'")
    return issues


def _call_codex_text(
    prompt: str,
    *,
    model: str,
    effort: str,
    service_tier: str,
    timeout_sec: int,
    max_retries: int,
    trace_run: LLMTraceRun,
    job_id: str,
) -> str:
    empty_dir = REPO_ROOT / "data/synthetic/.empty_workdir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    call_params = {
        "effort": effort,
        "service_tier": service_tier,
        "timeout_sec": timeout_sec,
        "sandbox": "read-only",
        "ephemeral": True,
    }
    last_err = ""
    for attempt in range(1, max_retries + 1):
        with tempfile.TemporaryDirectory(prefix="codex_cot_") as td:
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
                    input=prompt,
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
                        tag=f"short_cot:{job_id}",
                        model=model,
                        params=call_params,
                        prompt=prompt,
                        raw_response={"events": events, "stderr": proc.stderr or ""},
                        parsed_output={"thought": content},
                        usage=usage,
                        elapsed_sec=elapsed,
                        attempt=attempt,
                        status="ok",
                    )
                    return content
                last_err = f"rc={proc.returncode}, len={len(content)}, stderr={(proc.stderr or '')[:240]}"
                trace_run.log_call(
                    job_id=job_id,
                    tag=f"short_cot:{job_id}",
                    model=model,
                    params=call_params,
                    prompt=prompt,
                    raw_response={"events": events, "stderr": proc.stderr or ""},
                    parsed_output=None,
                    usage=usage,
                    elapsed_sec=elapsed,
                    attempt=attempt,
                    status="error",
                    error=last_err,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.time() - t0
                last_err = f"timeout after {timeout_sec}s"
                out_p = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                events, usage = parse_codex_jsonl_events(out_p)
                trace_run.log_call(
                    job_id=job_id,
                    tag=f"short_cot:{job_id}",
                    model=model,
                    params=call_params,
                    prompt=prompt,
                    raw_response={"events": events, "timeout": True},
                    parsed_output=None,
                    usage=usage,
                    elapsed_sec=elapsed,
                    attempt=attempt,
                    status="timeout",
                    error=last_err,
                )
        if attempt < max_retries:
            time.sleep(min(30.0, (2.0**attempt) * 2.0 + random.uniform(0.3, 1.5)))
    raise RuntimeError(f"Codex 蒸馏失败 ({job_id}): {last_err}")


def _clean_thought(raw: str) -> str:
    """轻度清洗首尾多余标签，再交由自动规则严格校验。"""
    s = raw.strip()
    s = re.sub(r"^<think>\s*", "", s)
    s = re.sub(r"\s*</think>$", "", s)
    return s.strip()


def _pack_cot_dataset(
    train_rows: list[dict[str, Any]],
    cot_map: dict[str, dict[str, Any]],
    *,
    prompt_cot_file: Path,
    out_jsonl: Path,
    dataset_key: str,
    dataset_dir: Path,
    max_tokens: int = 4096,
    model_name: str = "Qwen/Qwen3-4B",
) -> dict[str, Any]:
    """将已验证通过的短根因分析打包为 LLaMA-Factory 训练集并注册到 dataset_info.json。"""
    prompt_tpl = load_prompt_template(prompt_cot_file)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)

    packed: list[dict[str, Any]] = []
    dropped_over_len = 0
    dropped_gate = 0
    thought_lens: list[int] = []

    for row in train_rows:
        pid = row["pair_id"]
        c = cot_map.get(pid)
        if not c:
            continue
        if not c.get("gate_ok"):
            dropped_gate += 1
            continue
        thought = str(c["thought"]).strip()
        user_content = row["messages"][1]["content"]
        gold_patch = row["messages"][2]["content"]
        assistant_content = f"<think>\n{thought}\n</think>\n{gold_patch}"
        messages = [
            {"role": "system", "content": prompt_tpl.system_template},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
        enc = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )
        tok_len = len(enc["input_ids"]) if (isinstance(enc, dict) or hasattr(enc, "input_ids")) else len(enc)
        if tok_len > max_tokens:
            dropped_over_len += 1
            continue
        thought_lens.append(len(thought))
        packed.append(
            {
                "pair_id": pid,
                "problem_id": row["problem_id"],
                "split": "train",
                "eval_subset": "train_s4_cot",
                "error_type": row["error_type"],
                "token_count": tok_len,
                "num_patch_blocks": row.get("num_patch_blocks", 1),
                "messages": messages,
            }
        )

    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as wf:
        for r in packed:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    ds_info_path = dataset_dir / "dataset_info.json"
    ds_info = json.loads(ds_info_path.read_text(encoding="utf-8"))
    ds_info[dataset_key] = {
        "file_name": out_jsonl.name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
            "system_tag": "system",
        },
    }
    ds_info_path.write_text(json.dumps(ds_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dataset_key": dataset_key,
        "output_file": str(out_jsonl),
        "packed_count": len(packed),
        "dropped_gate": dropped_gate,
        "dropped_over_len": dropped_over_len,
        "median_thought_chars": sorted(thought_lens)[len(thought_lens) // 2] if thought_lens else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Codex 短根因分析（Short CoT）并发蒸馏与打包")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--prompt-cot", type=Path, default=DEFAULT_PROMPT_COT)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--effort", type=str, default="low")
    parser.add_argument("--service-tier", type=str, default="priority")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=None, help="先蒸馏分层抽样前 N 条（支持后续扩量续跑）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", type=str, default=None, help="导出的训练集文件名（默认自动命名）")
    parser.add_argument("--dataset-key", type=str, default=None, help="注册到 dataset_info.json 的键名")
    args = parser.parse_args()

    train_rows = [
        json.loads(line)
        for line in args.train_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 固定随机打乱顺序，使 --limit 500 天然覆盖各题目与 WA/CE/TLE 错误类型，且后续全量可直接复用
    indexed = list(train_rows)
    rng = random.Random(args.seed)
    rng.shuffle(indexed)
    target_rows = indexed[: args.limit] if args.limit is not None else indexed

    args.cache_file.parent.mkdir(parents=True, exist_ok=True)
    cot_map: dict[str, dict[str, Any]] = {}
    if args.cache_file.exists():
        for line in args.cache_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cot_map[r["pair_id"]] = r
        print(f"[short-cot] 已加载缓存 {len(cot_map)} 条。")

    pending = [r for r in target_rows if r["pair_id"] not in cot_map]
    print(
        f"[short-cot] 目标={len(target_rows)} 条 | 已缓存命中={len(target_rows) - len(pending)} | "
        f"待蒸馏={len(pending)} | workers={args.workers} | model={args.model} ({args.effort})"
    )

    t0 = time.time()
    write_lock = threading.Lock()
    failed = 0

    if pending:
        trace_run = LLMTraceRun(
            stage="distill_short_cot_v1",
            provider="codex",
            model=args.model,
            purpose=f"为 Clean V1 训练集蒸馏 2-4 行极简硬件根因诊断（本次 {len(pending)} 条）",
            params={"effort": args.effort, "workers": args.workers, "limit": args.limit},
        )
        try:
            def _worker(row: dict[str, Any]) -> dict[str, Any]:
                pid = row["pair_id"]
                user_msg = row["messages"][1]["content"]
                gold_patch = row["messages"][2]["content"]
                base_prompt = (
                    f"{DISTILL_SYSTEM}\n\n"
                    "注意：不要运行任何工具或读取文件，直接输出 2-4 行中文纯文本根因排查思考。\n\n"
                    f"【学生提交与题面信息】\n{user_msg}\n\n"
                    f"【已验证的最小修复补丁（仅供你内部核对根因，严禁在思考中提及它）】\n{gold_patch}"
                )
                thought = _clean_thought(
                    _call_codex_text(
                        base_prompt,
                        model=args.model,
                        effort=args.effort,
                        service_tier=args.service_tier,
                        timeout_sec=args.timeout,
                        max_retries=4,
                        trace_run=trace_run,
                        job_id=pid,
                    )
                )
                issues = validate_short_cot(thought)
                repaired_once = False
                if issues:
                    repaired_once = True
                    fix_prompt = (
                        f"{base_prompt}\n\n"
                        f"【上一版草稿未通过检查】\n{thought}\n"
                        f"【需修正的问题】：{'; '.join(issues)}\n"
                        "请严格修正上述问题，直接输出干净的 2-4 行纯文本根因分析："
                    )
                    thought = _clean_thought(
                        _call_codex_text(
                            fix_prompt,
                            model=args.model,
                            effort=args.effort,
                            service_tier=args.service_tier,
                            timeout_sec=args.timeout,
                            max_retries=3,
                            trace_run=trace_run,
                            job_id=f"{pid}#fix",
                        )
                    )
                    issues = validate_short_cot(thought)
                return {
                    "pair_id": pid,
                    "problem_id": row["problem_id"],
                    "error_type": row["error_type"],
                    "thought": thought,
                    "gate_ok": len(issues) == 0,
                    "gate_issues": issues,
                    "repaired_once": repaired_once,
                }

            done_cnt = 0
            ok_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(_worker, r): r["pair_id"] for r in pending}
                for fut in concurrent.futures.as_completed(fut_map):
                    pid = fut_map[fut]
                    try:
                        rec = fut.result()
                        with write_lock:
                            cot_map[pid] = rec
                            with open(args.cache_file, "a", encoding="utf-8") as wf:
                                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                wf.flush()
                            done_cnt += 1
                            if rec["gate_ok"]:
                                ok_cnt += 1
                            if done_cnt % 50 == 0 or done_cnt == len(pending):
                                print(
                                    f"[short-cot] 进度 {done_cnt}/{len(pending)} "
                                    f"(通过检查={ok_cnt}/{done_cnt}, 耗时 {time.time() - t0:.1f}s)"
                                )
                    except Exception as exc:
                        with write_lock:
                            failed += 1
                            print(f"[short-cot][ERROR] {pid}: {exc}", file=sys.stderr)
        finally:
            trace_run.finalize(status="completed" if failed == 0 else "partial_failed")

    out_name = args.out_name or (f"train_s4_cot{args.limit}.jsonl" if args.limit else "train_s4_cot.jsonl")
    ds_key = args.dataset_key or (f"verilog_s4_cot{args.limit}_train" if args.limit else "verilog_s4_cot_train")
    pack_summary = _pack_cot_dataset(
        target_rows,
        cot_map,
        prompt_cot_file=args.prompt_cot,
        out_jsonl=args.dataset_dir / out_name,
        dataset_key=ds_key,
        dataset_dir=args.dataset_dir,
    )
    print("[short-cot] 打包完成:")
    print(json.dumps(pack_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
