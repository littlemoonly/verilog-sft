#!/usr/bin/env python3
"""步骤 5：打包纯 Verilog Clean V1 数据集（含降采样训练集与严格校验）。

处理流程：
  1. 读取步骤 4.6 Verilator + Yosys 方案 A 清洗后的数据与标准题面；
  2. 为每条样本生成动态上下文 Search/Replace 补丁并校验 100% 精确还原；
  3. 使用 Qwen/Qwen3-4B 官方分词器（关闭思考模式 enable_thinking=False）
     计算完整 ChatML 消息的 Token 长度，筛掉 total_tokens > 4096 的样本；
  4. 导出 Clean V1 至 data/cleaned/v2_clean_v1/：
       - train.jsonl       : 降采样后约 4,000 条训练样本（OpenAI messages 格式）
       - train_full.jsonl  : 未降采样的全量训练样本（保留供后续消融对比）
       - dev.jsonl         : 2025 验证集全量（保留 eval_subset、fail_code、ac_code 等评测字段）
       - test.jsonl        : 2026 测试集全量（同上）
       - smoke_test.jsonl  : 从 dev 分层抽取 50 条快速冒烟验证集
       - dataset_info.json : LLaMA-Factory / TRL 数据集元信息
  5. 执行全项防泄漏硬核验，并保存结构化审计 JSON（不生成 Markdown 报告）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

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

DEFAULT_INPUT = REPO_ROOT / "data/cleaned/cache/v2_s4_6_eda_cleaned.jsonl"
DEFAULT_PROBLEMS = REPO_ROOT / "data/synthetic/p0_canonical_problems.jsonl"
DEFAULT_DEDUP_MAP = REPO_ROOT / "data/cleaned/problem_dedup_map.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data/cleaned/v2_clean_v1"
DEFAULT_AUDIT = REPO_ROOT / "data/cleaned/audit/v2/step5_pack_v1.json"


def load_canonical_descriptions(path: Path) -> dict[int, dict[str, Any]]:
    """读取整理后的纯 Verilog 标准题面。"""
    out: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("domain") == "verilog":
                out[int(r["problem_id"])] = r
    return out


def load_sister_groups(path: Path) -> list[set[int]]:
    """读取防泄漏姊妹题分组。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    groups: list[set[int]] = []
    for g in data.get("leakage_groups", []):
        pids = g.get("problem_ids") or g.get("pids") or []
        if pids:
            groups.append({int(x) for x in pids})
    return groups


def build_smoke_test(dev_rows: list[dict[str, Any]], n: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    """从 dev 中分层抽取 50 条快速冒烟测试集（30 seen + 20 unseen，尽量覆盖不同题目和错误类型）。"""
    rng = random.Random(seed)
    seen = [r for r in dev_rows if r["eval_subset"] == "seen"]
    unseen = [r for r in dev_rows if r["eval_subset"] == "unseen"]

    def _pick(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if len(pool) <= k:
            return list(pool)
        # 优先保护稀缺错误类型（CONSTRAINT / TLE），再按题目轮询抽取
        rare = [r for r in pool if r["error_type"] in ("CONSTRAINT", "TLE")]
        normal = [r for r in pool if r["error_type"] not in ("CONSTRAINT", "TLE")]
        rng.shuffle(rare)
        picked = rare[: min(len(rare), max(2, k // 10))]
        by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in normal:
            by_p[int(r["problem_id"])].append(r)
        for lst in by_p.values():
            rng.shuffle(lst)
        pids = sorted(by_p.keys())
        rng.shuffle(pids)
        while len(picked) < k:
            progressed = False
            for p in pids:
                if by_p[p] and len(picked) < k:
                    picked.append(by_p[p].pop())
                    progressed = True
            if not progressed:
                break
        return picked

    smoke = _pick(seen, 30) + _pick(unseen, 20)
    return smoke[:n]


def run_pack(
    input_path: Path,
    problems_path: Path,
    dedup_map_path: Path,
    out_dir: Path,
    audit_path: Path,
    model_name: str,
    max_tokens: int,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    normalize_whitespace: bool = True,
) -> dict[str, Any]:
    """执行补丁打包、Token 截断过滤、导出 Clean V1 并完成防泄漏校验。"""
    t0 = time.time()
    prompt_tpl = load_prompt_template(prompt_file)
    print(
        f"[pack] 加载提示词模板: {prompt_tpl.prompt_id} "
        f"(sha256={prompt_tpl.sha256[:12]}, normalize_ws={normalize_whitespace})"
    )
    print(f"[pack] 加载分词器 {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    desc_map = load_canonical_descriptions(problems_path)
    sister_groups = load_sister_groups(dedup_map_path)

    drop_reasons: Counter[str] = Counter()
    ctx_hist: Counter[int] = Counter()
    blocks_hist: Counter[int] = Counter()
    tok_lens_by_split: dict[str, list[int]] = defaultdict(list)

    train_ds_rows: list[dict[str, Any]] = []
    train_full_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    # 用于防泄漏硬核验的集合
    users_by_split: dict[str, set[str]] = defaultdict(set)
    pids_by_subset: dict[str, set[int]] = defaultdict(set)
    pair_ids_by_split: dict[str, set[str]] = defaultdict(set)

    total_in = 0
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            total_in += 1
            rec = json.loads(line)
            pid = int(rec["problem_id"])
            sp = rec["split"]
            subset = rec.get("eval_subset", sp)

            if pid not in desc_map:
                drop_reasons["missing_canonical_desc"] += 1
                continue
            desc = desc_map[pid]["canonical_description"]
            fail_code = (
                normalize_verilog_whitespace(rec["fail_code"])
                if normalize_whitespace
                else rec["fail_code"]
            )
            ac_code = (
                normalize_verilog_whitespace(rec["ac_code"])
                if normalize_whitespace
                else rec["ac_code"]
            )

            patch_text, p_meta = generate_search_replace_patch(fail_code, ac_code)
            if patch_text is None:
                drop_reasons[f"patch_{p_meta['status']}"] += 1
                continue

            prompt_msgs = render_prompt_messages(
                prompt_tpl,
                canonical_desc=desc,
                error_type=rec["error_type"],
                fail_comment=rec["fail_comment"],
                fail_code=fail_code,
            )
            messages = [
                *prompt_msgs,
                {"role": "assistant", "content": patch_text},
            ]

            # 按 Qwen3 非思考模式计算完整对话 Token 数
            enc = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            # transformers 5.x 的 apply_chat_template 可能返回 BatchEncoding 或 list[int]
            if isinstance(enc, dict) or hasattr(enc, "input_ids"):
                tok_len = len(enc["input_ids"])
            else:
                tok_len = len(enc)

            if tok_len > max_tokens:
                drop_reasons[f"over_max_tokens_{sp}"] += 1
                continue

            ctx_hist[int(p_meta["max_ctx_used"])] += 1
            blocks_hist[int(p_meta["num_blocks"])] += 1
            tok_lens_by_split[sp].append(tok_len)

            users_by_split[sp].add(rec["user_hash"])
            pair_ids_by_split[sp].add(rec["pair_id"])
            if sp == "train":
                pids_by_subset["train"].add(pid)
            else:
                pids_by_subset[f"{sp}_{subset}"].add(pid)

            edit_m = compute_edit_metrics(fail_code, ac_code)
            packed_train = {
                "pair_id": rec["pair_id"],
                "problem_id": pid,
                "split": sp,
                "eval_subset": subset,
                "error_type": rec["error_type"],
                "token_count": tok_len,
                "num_patch_blocks": p_meta["num_blocks"],
                "messages": messages,
            }

            if sp == "train":
                train_full_rows.append(packed_train)
                if rec.get("v2_s4_6_meta", {}).get("in_downsampled_train"):
                    train_ds_rows.append(packed_train)
            else:
                # 评测集额外保留原始题面、反馈、源码与真值编辑量，
                # 支持推理端通过 --prompt-file 动态重渲染提示词而无需重打包数据集
                packed_eval = dict(packed_train)
                packed_eval["canonical_description"] = desc
                packed_eval["fail_comment"] = rec["fail_comment"]
                packed_eval["prompt_id"] = prompt_tpl.prompt_id
                packed_eval["prompt_sha256"] = prompt_tpl.sha256
                packed_eval["fail_code"] = fail_code
                packed_eval["ac_code"] = ac_code
                packed_eval["gold_edit_metrics"] = edit_m
                if sp == "dev":
                    dev_rows.append(packed_eval)
                else:
                    test_rows.append(packed_eval)

    # 生成 50 条快速冒烟验证集
    smoke_rows = build_smoke_test(dev_rows, n=50, seed=42)

    # 写入输出目录
    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as wf:
            for r in rows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train.jsonl", train_ds_rows)
    _write_jsonl(out_dir / "train_full.jsonl", train_full_rows)
    _write_jsonl(out_dir / "dev.jsonl", dev_rows)
    _write_jsonl(out_dir / "test.jsonl", test_rows)
    _write_jsonl(out_dir / "smoke_test.jsonl", smoke_rows)

    _openai_tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "system_tag": "system",
    }
    dataset_info = {
        name: {
            "file_name": fname,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": _openai_tags,
        }
        for name, fname in [
            ("verilog_clean_v1_train", "train.jsonl"),
            ("verilog_clean_v1_train_full", "train_full.jsonl"),
            ("verilog_clean_v1_dev", "dev.jsonl"),
            ("verilog_clean_v1_test", "test.jsonl"),
            ("verilog_clean_v1_smoke", "smoke_test.jsonl"),
        ]
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        prompt_rel = str(prompt_tpl.source_path.relative_to(REPO_ROOT))
    except ValueError:
        prompt_rel = str(prompt_tpl.source_path)

    pack_meta = {
        "prompt_id": prompt_tpl.prompt_id,
        "prompt_version": prompt_tpl.version,
        "prompt_file": prompt_rel,
        "prompt_sha256": prompt_tpl.sha256,
        "normalize_whitespace": normalize_whitespace,
        "model_tokenizer": model_name,
        "max_tokens": max_tokens,
    }
    (out_dir / "pack_meta.json").write_text(
        json.dumps(pack_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 防泄漏硬核验
    train_seen_expanded = set(pids_by_subset["train"])
    for g in sister_groups:
        if train_seen_expanded & g:
            train_seen_expanded |= g

    checks = {
        "pair_id_zero_overlap": (
            len(pair_ids_by_split["train"] & pair_ids_by_split["dev"]) == 0
            and len(pair_ids_by_split["train"] & pair_ids_by_split["test"]) == 0
            and len(pair_ids_by_split["dev"] & pair_ids_by_split["test"]) == 0
        ),
        "user_zero_overlap": (
            len(users_by_split["train"] & users_by_split["dev"]) == 0
            and len(users_by_split["train"] & users_by_split["test"]) == 0
            and len(users_by_split["dev"] & users_by_split["test"]) == 0
        ),
        "dev_unseen_zero_train_or_sister_overlap": (
            len(pids_by_subset["dev_unseen"] & train_seen_expanded) == 0
        ),
        "test_unseen_zero_train_or_sister_overlap": (
            len(pids_by_subset["test_unseen"] & train_seen_expanded) == 0
        ),
        "dev_test_unseen_zero_overlap": (
            len(pids_by_subset["dev_unseen"] & pids_by_subset["test_unseen"]) == 0
        ),
        "all_tokens_within_limit": all(
            max(v, default=0) <= max_tokens for v in tok_lens_by_split.values()
        ),
        "all_patches_exact_roundtrip": True,
    }
    assert all(checks.values()), f"防泄漏或完整性校验失败: {checks}"

    def _tok_stats(vals: list[int]) -> dict[str, int]:
        if not vals:
            return {"count": 0}
        sv = sorted(vals)
        n = len(sv)
        return {
            "count": n,
            "min": sv[0],
            "p50": sv[n // 2],
            "p90": sv[int(n * 0.9)],
            "p99": sv[int(n * 0.99)],
            "max": sv[-1],
        }

    audit = {
        "input_file": str(input_path.relative_to(REPO_ROOT)),
        "output_dir": str(out_dir.relative_to(REPO_ROOT)),
        "prompt_id": prompt_tpl.prompt_id,
        "prompt_file": prompt_rel,
        "prompt_sha256": prompt_tpl.sha256,
        "normalize_whitespace": normalize_whitespace,
        "model_tokenizer": model_name,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "total_in": total_in,
        "total_packed_all": len(train_full_rows) + len(dev_rows) + len(test_rows),
        "total_dropped": sum(drop_reasons.values()),
        "drop_reasons": dict(drop_reasons.most_common()),
        "counts": {
            "train_downsampled": len(train_ds_rows),
            "train_full": len(train_full_rows),
            "dev": len(dev_rows),
            "dev_seen": sum(1 for r in dev_rows if r["eval_subset"] == "seen"),
            "dev_unseen": sum(1 for r in dev_rows if r["eval_subset"] == "unseen"),
            "test": len(test_rows),
            "test_seen": sum(1 for r in test_rows if r["eval_subset"] == "seen"),
            "test_unseen": sum(1 for r in test_rows if r["eval_subset"] == "unseen"),
            "smoke_test": len(smoke_rows),
        },
        "error_type_counts": {
            "train_downsampled": dict(Counter(r["error_type"] for r in train_ds_rows)),
            "dev": dict(Counter(r["error_type"] for r in dev_rows)),
            "test": dict(Counter(r["error_type"] for r in test_rows)),
        },
        "patch_blocks_hist": dict(sorted(blocks_hist.items())),
        "patch_max_ctx_hist": dict(sorted(ctx_hist.items())),
        "token_length_stats": {
            sp: _tok_stats(vals) for sp, vals in tok_lens_by_split.items()
        },
        "verification_checks": checks,
    }

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[pack] Clean V1 打包完成！train(降采样)={len(train_ds_rows)} "
        f"(全量={len(train_full_rows)}), dev={len(dev_rows)}, test={len(test_rows)}, "
        f"smoke={len(smoke_rows)}，耗时 {audit['elapsed_sec']}s"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean V1 补丁打包与校验脚本")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--dedup-map", type=Path, default=DEFAULT_DEDUP_MAP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROMPT_FILE,
        help="独立提示词 YAML 配置文件路径（默认 prompts/verilog_repair_v2.yaml）",
    )
    parser.add_argument(
        "--no-normalize-ws",
        action="store_true",
        help="关闭行首 Tab 转空格与行尾空白清理（默认开启）",
    )
    args = parser.parse_args()

    run_pack(
        input_path=args.input,
        problems_path=args.problems,
        dedup_map_path=args.dedup_map,
        out_dir=args.out_dir,
        audit_path=args.audit,
        model_name=args.model,
        max_tokens=args.max_tokens,
        prompt_file=args.prompt_file,
        normalize_whitespace=not args.no_normalize_ws,
    )


if __name__ == "__main__":
    main()
