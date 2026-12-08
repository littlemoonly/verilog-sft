#!/usr/bin/env python3
"""打包 S0 未清洗对照组训练集（3,870 条，与 Clean V1 降采样训练集等规模）。

设计原则（保证面试消融严谨、公平、零泄漏）：
  1. 数据源直接取自 Stage 2 回放池 s2_exec_verified.jsonl（domain == "verilog"），
     完全跳过 V2 的全部质量清洗：不做 E01–E13 规则过滤、不做 LOHO 最小化裁剪、
     不做纯注释/死代码清理、不做训练集内去重、不做 OJ Hint 剥离、不做 Verilator/Yosys
     静态检查、不做热门题均衡降采样；
  2. 为防止测试集泄漏污染对比，仅保留与 Clean V1 相同的“防泄漏硬边界”：
     仅取 <=2024 学年、剔除与 dev/test 重合的学生账号、剔除与 dev/test 跨集 5-gram
     Jaccard >= 0.80 的样本，并保留可生成有效 Search/Replace 补丁且 <=4096 Token 的样本；
  3. 固定种子随机抽样至与 Clean V1 train.jsonl 完全一致的 3,870 条，写入
     data/cleaned/v2_clean_v1/train_s0_raw.jsonl 并注册到 dataset_info.json，
     同时输出对比审计 JSON（data/cleaned/audit/v2/s0_raw_baseline.json）。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v2_step3_dedup import build_token_shingles, tokenize_verilog  # noqa: E402
from verilog_sft.patch import (  # noqa: E402
    compute_edit_metrics,
    generate_search_replace_patch,
    normalize_verilog_whitespace,
)
from verilog_sft.prompt import (  # noqa: E402
    DEFAULT_PROMPT_FILE,
    load_prompt_template,
    render_prompt_messages,
)

DEFAULT_RAW_INPUT = REPO_ROOT / "data/cleaned/cache/s2_exec_verified.jsonl"
DEFAULT_SPLIT_REF = REPO_ROOT / "data/cleaned/cache/v2_s4_split.jsonl"
DEFAULT_PROBLEMS = REPO_ROOT / "data/synthetic/p0_canonical_problems.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "data/cleaned/v2_clean_v1"
DEFAULT_AUDIT = REPO_ROOT / "data/cleaned/audit/v2/s0_raw_baseline.json"


def _extract_year(rec: dict[str, Any]) -> int:
    for field in ("ac_submitted_at", "fail_submitted_at"):
        val = str(rec.get(field) or "").strip()
        if len(val) >= 4 and val[:4].isdigit():
            return int(val[:4])
    return 9999


def _load_canonical_descriptions(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("domain") == "verilog":
                out[int(r["problem_id"])] = str(r["canonical_description"])
    return out


def _build_eval_leakage_index(
    split_ref_path: Path,
    dataset_dir: Path,
) -> tuple[set[str], set[int], dict[int, list[set[int]]]]:
    """从 dev/test 中收集受保护学生集合、未见题集合及按题分桶的 5-gram 指纹集合。"""
    eval_users: set[str] = set()
    unseen_pids: set[int] = set()
    with open(split_ref_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") in ("dev", "test"):
                eval_users.add(str(r["user_hash"]))
                if r.get("eval_subset") == "unseen":
                    unseen_pids.add(int(r["problem_id"]))

    eval_shingles_by_pid: dict[int, list[set[int]]] = defaultdict(list)
    for fname in ("dev.jsonl", "test.jsonl"):
        p = dataset_dir / fname
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pid = int(r["problem_id"])
                toks = tokenize_verilog(r["fail_code"])
                sh = build_token_shingles(toks, k=5)
                if sh:
                    eval_shingles_by_pid[pid].append(sh)

    return eval_users, unseen_pids, eval_shingles_by_pid


def _has_cross_split_leak(
    shingle: set[int],
    eval_shingles: list[set[int]],
    threshold: float = 0.80,
) -> bool:
    """精确检查单个训练候选是否与同题 dev/test 样本存在 5-gram Jaccard >= threshold。"""
    if not shingle or not eval_shingles:
        return False
    na = len(shingle)
    for sb in eval_shingles:
        nb = len(sb)
        # 长度上界剪枝：min/max < threshold 时不可能达标
        if min(na, nb) / max(na, nb) < threshold:
            continue
        inter = len(shingle & sb)
        if inter / (na + nb - inter) >= threshold:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 S0 未清洗对照组训练集")
    parser.add_argument("--raw-input", type=Path, default=DEFAULT_RAW_INPUT)
    parser.add_argument("--split-ref", type=Path, default=DEFAULT_SPLIT_REF)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--target-size", type=int, default=3870)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    prompt_tpl = load_prompt_template(args.prompt_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    desc_map = _load_canonical_descriptions(args.problems)
    eval_users, unseen_pids, eval_shingles_by_pid = _build_eval_leakage_index(
        args.split_ref, args.out_dir
    )

    # 先按学年与防泄漏条件筛选全部 <=2024 原始候选，再打乱按需打包至 target_size
    raw_pool: list[dict[str, Any]] = []
    skip_stats: Counter[str] = Counter()
    with open(args.raw_input, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("domain") != "verilog":
                continue
            year = _extract_year(rec)
            if year > 2024:
                skip_stats["year_gt_2024"] += 1
                continue
            pid = int(rec["problem_id"])
            if pid in unseen_pids:
                skip_stats["in_unseen_pids"] += 1
                continue
            if str(rec.get("user_hash", "")) in eval_users:
                skip_stats["overlap_eval_user"] += 1
                continue
            if pid not in desc_map:
                skip_stats["missing_desc"] += 1
                continue
            raw_pool.append(rec)

    rng = random.Random(args.seed)
    rng.shuffle(raw_pool)
    print(f"[s0-pack] <=2024 原始无跨年用户候选池: {len(raw_pool)} 条，目标抽取 {args.target_size} 条")

    selected_rows: list[dict[str, Any]] = []
    lines_changed_list: list[int] = []
    tok_edit_list: list[float] = []
    tok_lens: list[int] = []
    pid_counter: Counter[int] = Counter()
    err_counter: Counter[str] = Counter()
    over_edit_cnt = 0

    for rec in raw_pool:
        if len(selected_rows) >= args.target_size:
            break
        pid = int(rec["problem_id"])
        fail_code = normalize_verilog_whitespace(rec["fail_code"])
        ac_code = normalize_verilog_whitespace(rec["ac_code"])

        # 跨集防泄漏检查（仅拦截与 dev/test 高度雷同的源码，不做训练集内去重）
        if pid in eval_shingles_by_pid:
            sh = build_token_shingles(tokenize_verilog(fail_code), k=5)
            if _has_cross_split_leak(sh, eval_shingles_by_pid[pid], threshold=0.80):
                skip_stats["cross_split_code_leak"] += 1
                continue

        patch_text, p_meta = generate_search_replace_patch(fail_code, ac_code)
        if patch_text is None:
            skip_stats[f"patch_{p_meta['status']}"] += 1
            continue

        prompt_msgs = render_prompt_messages(
            prompt_tpl,
            canonical_desc=desc_map[pid],
            error_type=rec["error_type"],
            fail_comment=rec["fail_comment"],
            fail_code=fail_code,
        )
        messages = [*prompt_msgs, {"role": "assistant", "content": patch_text}]
        enc = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        tok_len = len(enc["input_ids"]) if (isinstance(enc, dict) or hasattr(enc, "input_ids")) else len(enc)
        if tok_len > args.max_tokens:
            skip_stats["over_max_tokens"] += 1
            continue

        edit_m = compute_edit_metrics(fail_code, ac_code)
        lc = int(edit_m["lines_changed"])
        tr = float(edit_m["tok_edit_ratio"])
        lines_changed_list.append(lc)
        tok_edit_list.append(tr)
        tok_lens.append(tok_len)
        pid_counter[pid] += 1
        err_counter[str(rec["error_type"])] += 1
        if lc > 15 or tr > 0.25:
            over_edit_cnt += 1

        selected_rows.append(
            {
                "pair_id": rec["pair_id"],
                "problem_id": pid,
                "split": "train",
                "eval_subset": "train_s0_raw",
                "error_type": rec["error_type"],
                "token_count": tok_len,
                "num_patch_blocks": p_meta["num_blocks"],
                "messages": messages,
            }
        )

    assert len(selected_rows) == args.target_size, (
        f"S0 样本数不足：仅收集到 {len(selected_rows)}/{args.target_size}"
    )

    out_jsonl = args.out_dir / "train_s0_raw.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as wf:
        for row in selected_rows:
            wf.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 同步注册到 dataset_info.json
    ds_info_path = args.out_dir / "dataset_info.json"
    ds_info = json.loads(ds_info_path.read_text(encoding="utf-8"))
    ds_info["verilog_s0_raw_train"] = {
        "file_name": "train_s0_raw.jsonl",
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

    top10_share = sum(c for _, c in pid_counter.most_common(10)) / len(selected_rows)
    audit = {
        "output_file": str(out_jsonl),
        "dataset_key": "verilog_s0_raw_train",
        "seed": args.seed,
        "count": len(selected_rows),
        "unique_problems": len(pid_counter),
        "top10_problem_share": round(top10_share, 4),
        "max_problem_count": pid_counter.most_common(1)[0][1],
        "error_type_counts": dict(err_counter),
        "edit_stats": {
            "median_lines_changed": round(statistics.median(lines_changed_list), 2),
            "mean_lines_changed": round(statistics.mean(lines_changed_list), 2),
            "p90_lines_changed": sorted(lines_changed_list)[int(0.9 * len(lines_changed_list))],
            "over_edit_rate": round(over_edit_cnt / len(selected_rows), 4),
            "mean_tok_edit_ratio": round(statistics.mean(tok_edit_list), 4),
        },
        "token_stats": {
            "p50": sorted(tok_lens)[len(tok_lens) // 2],
            "p90": sorted(tok_lens)[int(0.9 * len(tok_lens))],
            "max": max(tok_lens),
        },
        "skip_stats": dict(skip_stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
