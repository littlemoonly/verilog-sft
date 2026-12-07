#!/usr/bin/env python3
"""使用 Codex CLI 并发审计 Stage 2 剩余未标注异常样本，并原子写回 annotations.json。

核心特点：
1. 自动对比 samples.json 与 annotations.json，跳过已标注记录（支持断点续传）；
2. Python 预统计 S1 各题样本量与测试点更新时间，减少 Codex 重复扫描开销；
3. Codex 运行在只读沙箱（-s read-only，工作目录为仓库根），可读取 testcases/*.zip
   并在临时目录执行 iverilog/vvp 实测对照实验，绝不直接修改仓库文件；
4. 使用 --ephemeral --json --output-schema，完整交互轨迹按 GEMINI.md 规范落盘至
   logs/llm_traces/，最终由主脚本原子追加写回 annotations.json。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

# 将仓库根目录加入模块搜索路径，复用公共轨迹记录器
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.llm_tracer import active_trace_run, parse_codex_jsonl_events

AUDIT_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_s2"
CORPUS_PATH = AUDIT_DIR / "corpus.json"
SAMPLES_PATH = AUDIT_DIR / "samples.json"
ANNOTATIONS_PATH = AUDIT_DIR / "annotations.json"
S1_PATH = REPO_ROOT / "data/cleaned/cache/s1_normalized.jsonl"
PROBLEMS_PATH = REPO_ROOT / "data/verilog/problems.json"

# 强制 Codex 输出严格 JSON：note 写回 annotations.json，evidence_summary 供终端复核
AUDIT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["note", "evidence_summary"],
    "properties": {
        "note": {
            "type": "string",
            "minLength": 40,
            "description": "可直接写入 Review 界面 annotations.json 的精炼中文标注块（紧凑、不超过 10 行）。",
        },
        "evidence_summary": {
            "type": "string",
            "minLength": 20,
            "description": "3-5 条简短实测证据（如具体拍数、对照命令结论、关键代码行号），供终端复核。",
        },
    },
}

# 并发写盘锁，保证多线程下原子更新 annotations.json 不互相覆盖
_WRITE_LOCK = threading.Lock()


def load_s1_counts() -> tuple[Counter[int], Counter[int]]:
    """一次性统计 s1_normalized.jsonl 中各 problem_id 与 raw_problem_id 的 Verilog 样本数。"""
    pid_cnt: Counter[int] = Counter()
    raw_cnt: Counter[int] = Counter()
    if not S1_PATH.exists():
        return pid_cnt, raw_cnt
    with open(S1_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("domain") != "verilog":
                continue
            if d.get("problem_id") is not None:
                pid_cnt[int(d["problem_id"])] += 1
            if d.get("raw_problem_id") is not None:
                raw_cnt[int(d["raw_problem_id"])] += 1
    return pid_cnt, raw_cnt


def load_problem_tcs_summary() -> dict[int, list[dict[str, Any]]]:
    """提取 problems.json 中各题测试点元信息及 OSS 上传时间，辅助判断历史测试点漂移。"""
    by_pid: dict[int, list[dict[str, Any]]] = {}
    if not PROBLEMS_PATH.exists():
        return by_pid
    problems = json.loads(PROBLEMS_PATH.read_text(encoding="utf-8"))
    for p in problems:
        pid = p.get("id")
        if pid is None:
            continue
        tcs_info: list[dict[str, Any]] = []
        for tc in p.get("testcases", []):
            tok = str(tc.get("admin_oss_token") or "")
            upload_time = ""
            parts = tok.split("/")
            if len(parts) >= 2 and parts[1].isdigit():
                try:
                    dt = datetime.datetime.fromtimestamp(int(parts[1]) / 1000)
                    upload_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                except Exception:
                    upload_time = ""
            tcs_info.append(
                {
                    "id": tc.get("id"),
                    "name": tc.get("name"),
                    "admin_filename": tc.get("admin_filename"),
                    "upload_time": upload_time,
                }
            )
        by_pid[int(pid)] = tcs_info
    return by_pid


def number_lines(code: str) -> str:
    """为代码添加行号，方便 Codex 精确定位并引用缺陷行号。"""
    return "\n".join(f"{idx:3d}: {ln}" for idx, ln in enumerate(code.splitlines(), 1))


def build_audit_prompt(
    rec: dict[str, Any],
    s1_pid_count: int,
    s1_raw_count: int,
    tcs_info: list[dict[str, Any]],
) -> str:
    """构造单条异常样本的 Codex 审计提示词（含预计算元数据与实测指令）。"""
    pid = rec["problem_id"]
    raw_pid = rec.get("raw_problem_id")
    is_long_tail = "是（<30 长尾题）" if s1_pid_count < 30 else "否（非长尾题）"
    meta_brief = {
        "pair_id": rec["id"],
        "problem_id": pid,
        "raw_problem_id": raw_pid,
        "problem_name": rec.get("problem_name"),
        "anomaly_type": rec.get("anomaly_type"),
        "error_sig": rec.get("error_sig"),
        "orig_error_type": rec.get("orig_error_type"),
        "orig_fail_tc_id": rec.get("orig_fail_tc_id"),
        "orig_tc_in_current": rec.get("orig_tc_in_current"),
        "failed_tc_id": rec.get("failed_tc_id"),
        "local_result": rec.get("local_result"),
        "local_detail": rec.get("local_detail"),
        "orig_fail_comment": rec.get("orig_fail_comment"),
        "ac_submitted_at": rec.get("ac_submitted_at"),
        "port_width_warn_fail": rec.get("port_width_warn_fail"),
        "port_width_warn_ac": rec.get("port_width_warn_ac"),
        "s1_problem_total": s1_pid_count,
        "s1_raw_problem_total": s1_raw_count,
        "is_long_tail_lt30": is_long_tail,
        "current_testcases": tcs_info,
    }

    prompt = f"""你是 verilog-sft 项目的 Stage 2 异常样本审计助手。请只读核查下面这条异常样本，不要修改任何仓库文件。

## 一、已预提取的样本信息
```json
{json.dumps(meta_brief, ensure_ascii=False, indent=2)}
```

### Unified Diff
```diff
{rec.get("unified_diff", "")}
```

### fail_code（带行号）
```verilog
{number_lines(rec.get("fail_code", ""))}
```

### ac_code（带行号）
```verilog
{number_lines(rec.get("ac_code", ""))}
```

### 规范题面（canonical_description）
{rec.get("canonical_description", "")}

## 二、必须完成的只读核查与实测步骤
1. **核查官方测试点与判题口径**：
   - 读取 `data/verilog/testcases/{pid}/` 下对应测试点 zip 里的完整 `tb.v` 与 `standard.txt`（对照 `scripts/exec/verilog_judge.py` 的 `iverilog -g2005 -Wall` + `_patch_tb_decl_order` + `vvp` 逻辑）。
   - 如涉及 `fail_passed` / `ac_failed` / `ce_mismatch`、历史漂移、方言差异或竞争冒险，**禁止纯猜**：必须在 `/tmp` 临时目录（如 Python `tempfile.TemporaryDirectory()`）运行最小 `iverilog`/`vvp` 对照实验（例如对比 `-g2005` vs `-g2012`、阻塞 `=` vs 非阻塞 `<=`、精确定位首次 mismatch 的输出序号/拍数与激励，或必要时核查 `data/verilog/files/` 原始文件或 `data/cleaned/cache/s1_normalized.jsonl` 时间线）。
   - 同时确认 `data/clean-data.md` 中关于 Stage 2 / Stage 2.5（仅限 Train、长尾阈值 <30、`is_synthetic: true`）/ Stage 3（最小编辑）/ Stage 4（Leave-One-Hunk-Out 必要性裁剪）的规则。
2. **双层诊断**：
   - **直接诱因（核心归因）**：明确归类属于以下哪类（可多因并存）：
     a) 仿真器/方言差异（Xilinx ISim vs iverilog -g2005，如 `for` 内声明、端口重声明、先用后声明、未定义溢出/位宽填充行为）；
     b) 学生代码真实缺陷（如时序块阻塞赋值 Active Region 竞争、未初始化 `x` 态、锁存器/逻辑错被旧测点或 ISim 掩盖）；
     c) 历史题面/测试点漂移（旧 `fail_testcase_id` 失联、测试点原地热更新加强、后台调测零改动等）；
     d) 本地判题脚本封装缺陷（需修 `scripts/exec/verilog_judge.py`）。
   - **顺带深挖隐含代码质量问题**（实事求是，有就写，没有不硬凑）：时序块阻塞赋值、状态机转移/吸收态隐患、寄存器位宽与常量不匹配、`case` 缺 `default`、端口/信号隐式声明、组合锁存等。
3. **结合流水线规范给出处理建议**：
   - 明确原 pair 应 **剔除 / 修判题器召回 / 保留**；
   - 结合本题 S1 样本量（`problem_id={pid}` 共 {s1_pid_count} 条，{is_long_tail}）评估是否值得进入 Stage 2.5（仅 Train、`is_synthetic: true`）做救活或转 WA 种子，并主动提醒是否与 Stage 3/4（如 LOHO 裁为空补丁）冲突。

## 三、输出格式要求（严格按 JSON Schema 返回）
- `note` 字段：中文、紧凑、信息密度高、**不超过 10 行**，严格遵循以下格式（直接贴进 Review 界面，不要包 markdown 代码块）：
  `<anomaly_type> (<error_sig>) — <一句话归因短标签>： <直接触发本地异常的根因，写清具体代码位置 + 实测证据（如第 X/Y 拍、具体报错或对照实验结论）>； <隐含代码逻辑/规范问题（若有则精炼列出；若无则省略）>； 后续评估方向：<原 pair 处置结论（剔除 / 修判题器召回 / 保留）+ 是否值得进 Stage 2.5（仅 Train）或需注意的 Stage 3/4 冲突 + 该题样本量参考>。`
- `evidence_summary` 字段：3–5 条简短要点，列出关键代码行号与实测命令结果，供人工快速抽检。
"""
    return prompt


def call_codex_audit(
    rec: dict[str, Any],
    prompt: str,
    *,
    model: str,
    effort: str,
    service_tier: str,
    timeout_sec: int,
    trace_run: Any,
) -> dict[str, Any]:
    """针对单条异常样本调用一次 `codex exec --json`，并记录完整轨迹。"""
    pair_id = rec["id"]
    call_params = {
        "effort": effort,
        "service_tier": service_tier,
        "timeout_sec": timeout_sec,
        "sandbox": "read-only",
        "ephemeral": True,
        "cwd": str(REPO_ROOT),
    }

    with tempfile.TemporaryDirectory(prefix="codex_s2_audit_") as td:
        schema_path = os.path.join(td, "schema.json")
        out_path = os.path.join(td, "out.json")
        with open(schema_path, "w", encoding="utf-8") as sf:
            json.dump(AUDIT_OUTPUT_SCHEMA, sf, ensure_ascii=False)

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
                str(REPO_ROOT),
                "--output-schema",
                schema_path,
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
        except subprocess.TimeoutExpired as exc:
            elapsed = time.time() - t0
            out_partial = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err_partial = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            events, usage = parse_codex_jsonl_events(out_partial)
            err_msg = f"timeout after {timeout_sec}s"
            trace_run.log_call(
                job_id=pair_id,
                tag=f"s2_audit:{pair_id}",
                model=model,
                params=call_params,
                prompt=prompt,
                raw_response={"events": events, "stderr": err_partial, "timeout": True},
                parsed_output=None,
                usage=usage,
                elapsed_sec=elapsed,
                attempt=1,
                status="error",
                error=err_msg,
            )
            raise RuntimeError(f"{pair_id}: {err_msg}") from exc

        elapsed = time.time() - t0
        events, usage = parse_codex_jsonl_events(proc.stdout or "")

        if proc.returncode != 0 or not os.path.exists(out_path):
            err_msg = (proc.stderr or "").strip()[-400:] or f"exit={proc.returncode}, missing out.json"
            trace_run.log_call(
                job_id=pair_id,
                tag=f"s2_audit:{pair_id}",
                model=model,
                params=call_params,
                prompt=prompt,
                raw_response={"events": events, "stderr": proc.stderr or "", "returncode": proc.returncode},
                parsed_output=None,
                usage=usage,
                elapsed_sec=elapsed,
                attempt=1,
                status="error",
                error=err_msg,
            )
            raise RuntimeError(f"{pair_id}: codex exec 失败 ({err_msg})")

        raw_out_text = Path(out_path).read_text(encoding="utf-8").strip()
        try:
            parsed = json.loads(raw_out_text)
        except json.JSONDecodeError as exc:
            err_msg = f"JSON 解析失败: {exc}"
            trace_run.log_call(
                job_id=pair_id,
                tag=f"s2_audit:{pair_id}",
                model=model,
                params=call_params,
                prompt=prompt,
                raw_response={"events": events, "stderr": proc.stderr or "", "raw_out": raw_out_text},
                parsed_output=None,
                usage=usage,
                elapsed_sec=elapsed,
                attempt=1,
                status="error",
                error=err_msg,
            )
            raise RuntimeError(f"{pair_id}: {err_msg}") from exc

        trace_run.log_call(
            job_id=pair_id,
            tag=f"s2_audit:{pair_id}",
            model=model,
            params=call_params,
            prompt=prompt,
            raw_response={"events": events, "stderr": proc.stderr or ""},
            parsed_output=parsed,
            usage=usage,
            elapsed_sec=elapsed,
            attempt=1,
            status="ok",
            error="",
        )
        return {
            "pair_id": pair_id,
            "note": str(parsed["note"]).strip(),
            "evidence_summary": str(parsed["evidence_summary"]).strip(),
            "elapsed_sec": round(elapsed, 2),
            "usage": usage,
        }


def append_annotation_atomic(record_id: str, note: str, *, force: bool = False) -> dict[str, Any]:
    """线程安全地向 annotations.json 原子追加单条标注（首次写入前自动备份）。"""
    with _WRITE_LOCK:
        if ANNOTATIONS_PATH.exists():
            backup_path = ANNOTATIONS_PATH.with_suffix(".json.bak")
            if not backup_path.exists():
                shutil.copy2(ANNOTATIONS_PATH, backup_path)
            annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
        else:
            annotations = []

        if not force and any(a.get("record_id") == record_id for a in annotations):
            return {}

        if force:
            annotations = [a for a in annotations if a.get("record_id") != record_id]

        now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        entry = {
            "id": f"ann_codex_{uuid.uuid4().hex[:8]}",
            "record_id": record_id,
            "section": "record_note",
            "text": "",
            "start": None,
            "end": None,
            "note": note,
            "created_at": now_iso,
        }
        annotations.append(entry)

        tmp_path = ANNOTATIONS_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, ANNOTATIONS_PATH)
        return entry


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="使用 Codex CLI 并发审计 Stage 2 剩余未标注异常样本")
    parser.add_argument("--model", default="gpt-6.1-sol", help="Codex 模型名（默认 gpt-6.1-sol）")
    parser.add_argument("--effort", default="medium", help="推理深度（默认 medium）")
    parser.add_argument("--service-tier", default="priority", help="服务档位（默认 priority，空串不传）")
    parser.add_argument("--workers", type=int, default=3, help="并发数（默认 3）")
    parser.add_argument("--limit", type=int, default=0, help="最多处理条数（0 表示全部未标注；试跑可设 1）")
    parser.add_argument("--pair-id", action="append", default=[], help="仅审计指定 pair_id（可重复传入）")
    parser.add_argument("--timeout", type=int, default=300, help="单条调用超时秒数（默认 300）")
    parser.add_argument("--dry-run", action="store_true", help="仅运行并打印结果，不写入 annotations.json")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有标注的 record_id")
    return parser.parse_args()


def main() -> int:
    """主入口：筛选待审计样本、并发执行 Codex 审计并原子落盘。"""
    args = parse_args()

    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    corpus_by_id = {r["id"]: r for r in corpus}
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    sample_ids = [s["id"] if isinstance(s, dict) else str(s) for s in samples]

    existing_anns = (
        json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
        if ANNOTATIONS_PATH.exists()
        else []
    )
    annotated_ids = {a.get("record_id") for a in existing_anns if isinstance(a, dict)}

    if args.pair_id:
        targets = [pid for pid in args.pair_id if pid in corpus_by_id]
    else:
        targets = [
            pid
            for pid in sample_ids
            if pid in corpus_by_id and (args.force or pid not in annotated_ids)
        ]

    if args.limit > 0:
        targets = targets[: args.limit]

    if not targets:
        print(f"没有待审计样本（samples={len(sample_ids)}, 已标注={len(annotated_ids)}）。")
        return 0

    print(
        f"[准备] 总抽样={len(sample_ids)}, 已标注={len(annotated_ids)}, "
        f"本次待审计={len(targets)}, 模型={args.model} ({args.effort}), 并发={args.workers}",
        flush=True,
    )

    s1_pid_cnt, s1_raw_cnt = load_s1_counts()
    tcs_by_pid = load_problem_tcs_summary()

    trace_params = {
        "model": args.model,
        "effort": args.effort,
        "service_tier": args.service_tier,
        "workers": args.workers,
        "limit": args.limit,
        "dry_run": args.dry_run,
        "targets": targets,
    }

    ok_cnt = 0
    err_cnt = 0

    with active_trace_run(
        stage="s2_anomaly_audit",
        provider="codex",
        model=args.model,
        purpose=f"Stage 2 异常样本自动审计（本次 {len(targets)} 条）",
        params=trace_params,
    ) as trace_run:
        def _worker(pair_id: str) -> dict[str, Any]:
            rec = corpus_by_id[pair_id]
            pid = int(rec["problem_id"])
            raw_pid = int(rec.get("raw_problem_id") or pid)
            prompt = build_audit_prompt(
                rec,
                s1_pid_count=s1_pid_cnt.get(pid, 0),
                s1_raw_count=s1_raw_cnt.get(raw_pid, 0),
                tcs_info=tcs_by_pid.get(pid, []),
            )
            return call_codex_audit(
                rec,
                prompt,
                model=args.model,
                effort=args.effort,
                service_tier=args.service_tier,
                timeout_sec=args.timeout,
                trace_run=trace_run,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            fut_map = {ex.submit(_worker, pid): pid for pid in targets}
            for fut in concurrent.futures.as_completed(fut_map):
                pair_id = fut_map[fut]
                try:
                    res = fut.result()
                    ok_cnt += 1
                    written_tag = "DRY-RUN"
                    if not args.dry_run:
                        entry = append_annotation_atomic(pair_id, res["note"], force=args.force)
                        written_tag = f"已写入 {entry.get('id', 'skip')}"
                    print(
                        f"\n[OK {ok_cnt}/{len(targets)}] {pair_id} ({res['elapsed_sec']}s, {written_tag})\n"
                        f"--- note ---\n{res['note']}\n"
                        f"--- evidence ---\n{res['evidence_summary']}\n",
                        flush=True,
                    )
                except Exception as exc:
                    err_cnt += 1
                    print(f"\n[FAIL] {pair_id}: {exc}\n", file=sys.stderr, flush=True)

        print(
            f"[完成] 成功={ok_cnt}, 失败={err_cnt}, 轨迹目录={trace_run.run_dir}",
            flush=True,
        )

    return 0 if err_cnt == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
