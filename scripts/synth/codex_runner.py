"""通用 Codex CLI 并发批跑引擎、断点续传落盘与公共数据加载工具。

核心设计：
1. 使用 `codex exec --ignore-user-config` + `respect_system_proxy=true` + `--ephemeral`
   + `-C <空目录>` + `--output-schema`，彻底跳过多余 MCP/插件与桌面通知，强制 JSON 结构化输出；
2. 支持多线程并发、限流自动指数退避重试、JSONL 逐批原子追加与断点续传；
3. 提供补丁应用校验、简单防泄题检测、测试点摘要提取与缺失题面合并加载。
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

# 项目根目录与常用路径常量
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.llm_tracer import (
    active_trace_run,
    get_or_create_trace_run,
    parse_codex_jsonl_events,
)

DATA_DIR = REPO_ROOT / "data"
S1_PATH = DATA_DIR / "cleaned" / "cache" / "s1_normalized.jsonl"
DEDUP_MAP_PATH = DATA_DIR / "cleaned" / "problem_dedup_map.json"
SYNTH_DIR = DATA_DIR / "synthetic"

# 限流/临时网络异常特征关键词，命中时执行更长指数退避
RETRYABLE_PATTERNS = (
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


@dataclass
class CodexConfig:
    """Codex CLI 调用参数配置。"""

    model: str = "gpt-6.2-sol"
    effort: str = "medium"
    service_tier: str = "priority"
    timeout_sec: int = 360
    max_retries: int = 4
    workers: int = 4


def _ensure_empty_workdir() -> Path:
    """创建并返回一个空工作目录，防止 Codex 扫描仓库上下文。"""
    empty_dir = SYNTH_DIR / ".empty_workdir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    return empty_dir


def call_codex_json(
    prompt: str,
    schema: dict[str, Any],
    cfg: CodexConfig,
    tag: str = "",
    job_id: str = "",
) -> dict[str, Any]:
    """调用一次 `codex exec --json` 并按严格 JSON Schema 返回解析后的字典。

    所有尝试（含成功、超时与异常重试）均按 `GEMINI.md` 规范完整落盘至 `logs/llm_traces/`；
    同时保持 `--ephemeral` 避免污染 `~/.codex/sessions/`。超过最大重试次数后抛出 RuntimeError。
    """
    empty_dir = _ensure_empty_workdir()
    last_err = ""
    call_params = {
        "effort": cfg.effort,
        "service_tier": cfg.service_tier,
        "timeout_sec": cfg.timeout_sec,
        "sandbox": "read-only",
        "ephemeral": True,
    }
    trace_run = get_or_create_trace_run(
        tag=tag or job_id or "codex_call",
        provider="codex",
        model=cfg.model,
        params=call_params,
    )
    eff_job_id = job_id or tag

    for attempt in range(1, cfg.max_retries + 1):
        with tempfile.TemporaryDirectory(prefix="codex_synth_") as td:
            schema_path = os.path.join(td, "schema.json")
            out_path = os.path.join(td, "out.json")
            with open(schema_path, "w", encoding="utf-8") as sf:
                json.dump(schema, sf, ensure_ascii=False)

            cmd = [
                "codex",
                "exec",
                "--ignore-user-config",
                "-c",
                "features.respect_system_proxy=true",
                "-c",
                "features.system_proxy_fallback=true",
                "-m",
                cfg.model,
                "-c",
                f'model_reasoning_effort="{cfg.effort}"',
            ]
            if cfg.service_tier:
                cmd.extend(["-c", f'service_tier="{cfg.service_tier}"'])
            cmd.extend(
                [
                    "--ephemeral",
                    "--json",
                    "-s",
                    "read-only",
                    "--skip-git-repo-check",
                    "-C",
                    str(empty_dir),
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
                    timeout=cfg.timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.time() - t0
                last_err = f"timeout after {cfg.timeout_sec}s"
                out_partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_partial = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                events, usage = parse_codex_jsonl_events(out_partial)
                trace_run.log_call(
                    job_id=eff_job_id,
                    tag=tag,
                    model=cfg.model,
                    params=call_params,
                    prompt=prompt,
                    raw_response={"events": events, "stderr": err_partial, "timeout": True},
                    parsed_output=None,
                    usage=usage,
                    elapsed_sec=elapsed,
                    attempt=attempt,
                    status="timeout",
                    error=last_err,
                )
                wait_s = min(60.0, (2.0**attempt) * 3.0 + random.uniform(0.5, 2.5))
                if attempt < cfg.max_retries:
                    time.sleep(wait_s)
                continue

            elapsed = time.time() - t0
            events, usage = parse_codex_jsonl_events(proc.stdout or "")
            raw_resp = {
                "returncode": proc.returncode,
                "events": events,
                "stderr": (proc.stderr or "").strip(),
            }

            if proc.returncode == 0 and os.path.exists(out_path):
                raw_text = Path(out_path).read_text(encoding="utf-8").strip()
                try:
                    data = json.loads(raw_text)
                    if isinstance(data, dict):
                        trace_id = trace_run.log_call(
                            job_id=eff_job_id,
                            tag=tag,
                            model=cfg.model,
                            params=call_params,
                            prompt=prompt,
                            raw_response=raw_resp,
                            parsed_output=data,
                            usage=usage,
                            elapsed_sec=elapsed,
                            attempt=attempt,
                            status="ok",
                            error="",
                        )
                        data.setdefault("_codex_meta", {})
                        data["_codex_meta"].update(
                            {
                                "model": cfg.model,
                                "effort": cfg.effort,
                                "elapsed_sec": round(elapsed, 2),
                                "attempt": attempt,
                                "tag": tag,
                                "trace_id": trace_id,
                                "usage": usage,
                            }
                        )
                        return data
                    last_err = f"JSON root is not dict: {type(data)}"
                except json.JSONDecodeError as exc:
                    last_err = f"JSON decode error: {exc}; preview={raw_text[:200]!r}"
                raw_resp["out_file_text"] = raw_text
            else:
                err_blob = (proc.stderr or "") + "\n" + (proc.stdout or "")
                last_err = f"rc={proc.returncode}, elapsed={elapsed:.1f}s, msg={err_blob[-500:].strip()}"

            trace_run.log_call(
                job_id=eff_job_id,
                tag=tag,
                model=cfg.model,
                params=call_params,
                prompt=prompt,
                raw_response=raw_resp,
                parsed_output=None,
                usage=usage,
                elapsed_sec=elapsed,
                attempt=attempt,
                status="error",
                error=last_err,
            )

            # 根据错误类型决定退避时长
            lower_err = last_err.lower()
            is_rate = any(pat in lower_err for pat in RETRYABLE_PATTERNS)
            if attempt < cfg.max_retries:
                base_wait = (2.5**attempt) * (6.0 if is_rate else 2.0)
                time.sleep(min(90.0, base_wait + random.uniform(0.5, 3.0)))

    raise RuntimeError(f"Codex call failed after {cfg.max_retries} attempts [{tag}]: {last_err}")


def load_done_keys(jsonl_path: Path, key_field: str = "job_id") -> set[str]:
    """扫描已落盘 JSONL，返回已完成任务键集合用于断点续传。"""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                k = obj.get(key_field)
                if k is not None:
                    done.add(str(k))
            except json.JSONDecodeError:
                continue
    return done


def run_parallel_jobs(
    stage_name: str,
    jobs: list[dict[str, Any]],
    worker_fn: Callable[[dict[str, Any]], list[dict[str, Any]]],
    output_jsonl: Path,
    key_field: str = "job_id",
    max_workers: int = 4,
) -> dict[str, int]:
    """多线程并发执行批任务，并实现原子 JSONL 落盘与断点续传。

    参数：
    - `jobs`: 待处理任务列表，每个任务必须包含 `job_id` 字段；
    - `worker_fn`: 接收单个任务 dict，返回需要写入 JSONL 的记录列表（每条建议自带 `job_id`）；
    - `output_jsonl`: 成功结果落盘路径（失败任务自动记入同目录 `*.errors.jsonl`）。
    """
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    error_jsonl = output_jsonl.with_suffix(".errors.jsonl")

    done_keys = load_done_keys(output_jsonl, key_field=key_field)
    pending = [j for j in jobs if str(j["job_id"]) not in done_keys]

    total = len(jobs)
    skipped = total - len(pending)
    print(
        f"[{stage_name}] 总任务={total}，已完成跳过={skipped}，本次待跑={len(pending)}，并发={max_workers}"
    )
    if not pending:
        return {"total": total, "skipped": skipped, "succeeded": 0, "failed": 0, "written_rows": 0}

    write_lock = threading.Lock()
    stats = {"total": total, "skipped": skipped, "succeeded": 0, "failed": 0, "written_rows": 0}
    t_start = time.time()

    def _run_one(job: dict[str, Any]) -> tuple[str, list[dict[str, Any]] | None, str | None]:
        jid = str(job["job_id"])
        try:
            rows = worker_fn(job)
            return jid, rows, None
        except Exception as exc:
            return jid, None, str(exc)

    # 开启本批次统一的轨迹记录目录，多线程 worker 共享同一目录落盘
    with active_trace_run(
        stage=stage_name,
        provider="codex",
        purpose=f"批跑阶段 {stage_name}（输出 {output_jsonl.name}）",
        params={
            "total_jobs": total,
            "skipped": skipped,
            "pending": len(pending),
            "max_workers": max_workers,
            "output_jsonl": output_jsonl.name,
        },
    ) as trace_run:
        print(f"[{stage_name}] 轨迹目录: {trace_run.run_dir}", flush=True)
        with open(output_jsonl, "a", encoding="utf-8") as fout, open(
            error_jsonl, "a", encoding="utf-8"
        ) as ferr:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_one, j) for j in pending]
                for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                    jid, rows, err = fut.result()
                    with write_lock:
                        if err is None and rows is not None:
                            for row in rows:
                                row.setdefault(key_field, jid)
                                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fout.flush()
                            stats["succeeded"] += 1
                            stats["written_rows"] += len(rows)
                        else:
                            ferr.write(
                                json.dumps(
                                    {
                                        "job_id": jid,
                                        "error": err or "unknown",
                                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            ferr.flush()
                            stats["failed"] += 1

                        # 定期输出进度与速率，方便监控长任务
                        if idx % max(1, min(5, len(pending))) == 0 or idx == len(pending):
                            dt = max(0.1, time.time() - t_start)
                            rate = idx / dt * 60.0
                            eta_min = (len(pending) - idx) / max(0.01, idx / dt) / 60.0
                            print(
                                f"[{stage_name}] 进度 {idx}/{len(pending)} "
                                f"(成功={stats['succeeded']}, 失败={stats['failed']}, "
                                f"产出={stats['written_rows']}条, 速率={rate:.1f}批/分, ETA≈{eta_min:.1f}分)",
                                flush=True,
                            )

    return stats


def load_problem_dedup_map() -> dict[str, Any]:
    """加载重复题物理归并映射表（若不存在则返回空结构）。"""
    if not DEDUP_MAP_PATH.exists():
        return {"alias_to_canonical": {"verilog": {}, "mars": {}}, "groups": [], "leakage_groups": []}
    return json.loads(DEDUP_MAP_PATH.read_text(encoding="utf-8"))


def load_problems(dedup: bool = True) -> dict[str, dict[str, dict[str, Any]]]:
    """加载 Verilog 与 MARS 官方 `problems.json`，按 `{domain: {str(pid): problem}}` 返回。

    默认启用 `dedup=True`，自动按 `data/cleaned/problem_dedup_map.json` 剔除已合并的旧 `pid`，
    并在对应主代表条目中附加 `merged_problem_ids`，保证全下游仅消费去重后的唯一题库。
    """
    dedup_data = load_problem_dedup_map() if dedup else {}
    alias_map = dedup_data.get("alias_to_canonical", {})
    merged_by_primary: dict[tuple[str, str], list[str]] = {
        (g["domain"], str(g["canonical_pid"])): [str(x) for x in g.get("merged_pids", [])]
        for g in dedup_data.get("groups", [])
    }

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for domain in ("verilog", "mars"):
        path = DATA_DIR / domain / "problems.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        dom_alias = alias_map.get(domain, {}) if dedup else {}
        items = [(str(p["id"]), p) for p in raw] if isinstance(raw, list) else [(str(k), v) for k, v in raw.items()]
        dom_map: dict[str, dict[str, Any]] = {}
        for pid, prob in items:
            if dedup and pid in dom_alias:
                continue
            entry = dict(prob)
            if (domain, pid) in merged_by_primary:
                entry["merged_problem_ids"] = merged_by_primary[(domain, pid)]
            dom_map[pid] = entry
        result[domain] = dom_map
    return result


def load_effective_descriptions(
    problems: dict[str, dict[str, dict[str, Any]]],
    reconstructed_path: Path | None = None,
) -> dict[tuple[str, str], str]:
    """加载每道题的有效题面文本，返回 `(domain, pid) -> 题面`。

    优先级：
    1. 新版全量 SFT 规范化题面 `p0_canonical_problems.jsonl`（原生与重建同分布，不再额外拼接后缀）；
    2. 兼容旧版缺题面重建 `p0_reconstructed_specs.jsonl`；
    3. 原始 `problems.json` 的 `description`。
    """
    canonical_map: dict[tuple[str, str], tuple[str, str]] = {}
    cpath = reconstructed_path or (SYNTH_DIR / "p0_canonical_problems.jsonl")
    if cpath.exists():
        with open(cpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    cdesc = (obj.get("canonical_description") or "").strip()
                    title = (obj.get("title_cn") or "").strip()
                    if cdesc:
                        canonical_map[(obj["domain"], str(obj["problem_id"]))] = (title, cdesc)
                except Exception:
                    continue

    # 兼容旧版缺题面缓存（当新版尚未生成时回退）
    legacy_map: dict[tuple[str, str], str] = {}
    legacy_path = SYNTH_DIR / "p0_reconstructed_specs.jsonl"
    if legacy_path.exists():
        with open(legacy_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    desc = (obj.get("reconstructed_description") or "").strip()
                    iface = (obj.get("interface_summary") or "").strip()
                    if desc:
                        full = f"{desc}\n\n接口/格式说明：\n{iface}" if iface else desc
                        legacy_map[(obj["domain"], str(obj["problem_id"]))] = full
                except Exception:
                    continue

    eff: dict[tuple[str, str], str] = {}
    for domain, pmap in problems.items():
        for pid, p in pmap.items():
            raw_desc = (p.get("description") or "").strip()
            name = (p.get("name") or "").strip()
            if (domain, pid) in canonical_map:
                title, cdesc = canonical_map[(domain, pid)]
                header = title or name
                eff[(domain, pid)] = f"# {header}\n\n{cdesc}"
            elif len(raw_desc) >= 60:
                eff[(domain, pid)] = f"题名：{name}\n{raw_desc}"
            elif (domain, pid) in legacy_map:
                eff[(domain, pid)] = f"题名：{name}\n{legacy_map[(domain, pid)]}"
            else:
                eff[(domain, pid)] = f"题名：{name}\n{raw_desc}"
    return eff


def _decode_bytes(raw: bytes) -> str:
    """按常见编码容错解码测试点文本。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_testcase_summary(
    domain: str,
    pid: str,
    max_zips: int = 2,
    max_chars: int = 1800,
) -> str:
    """从官方测试点 zip 中抽取紧凑规格摘要（供 P0.0 逆向还原题面或 P0.2 校对接口用）。"""
    tc_dir = DATA_DIR / domain / "testcases" / str(pid)
    if not tc_dir.exists():
        return "(无本地测试点文件)"
    zips = sorted(tc_dir.glob("*.zip"))[:max_zips]
    if not zips:
        return "(无测试点 zip)"

    chunks: list[str] = []
    for zp in zips:
        try:
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                parts = [f"--- 测试点 {zp.name} ---"]
                if domain == "verilog":
                    if "argv.txt" in names:
                        argv_txt = _decode_bytes(zf.read("argv.txt"))[:400].strip()
                        parts.append(f"[argv.txt]\n{argv_txt}")
                    if "tb.v" in names:
                        tb_txt = _decode_bytes(zf.read("tb.v")).replace("\r\n", "\n")
                        tb_lines = tb_txt.splitlines()[:70]
                        parts.append("[tb.v 片段]\n" + "\n".join(tb_lines))
                    if "standard.txt" in names:
                        std_txt = _decode_bytes(zf.read("standard.txt")).replace("\r\n", "\n")
                        std_lines = std_txt.splitlines()[:10]
                        parts.append("[standard.txt 前10行]\n" + "\n".join(std_lines))
                else:
                    if "input.txt" in names:
                        inp_txt = _decode_bytes(zf.read("input.txt")).replace("\r\n", "\n")[:350]
                        parts.append(f"[input.txt]\n{inp_txt.strip()}")
                    if "standard.txt" in names:
                        std_txt = _decode_bytes(zf.read("standard.txt")).replace("\r\n", "\n")[:350]
                        parts.append(f"[standard.txt]\n{std_txt.strip()}")
                chunks.append("\n".join(parts))
        except Exception as exc:
            chunks.append(f"(读取 {zp.name} 失败: {exc})")

    text = "\n\n".join(chunks)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (truncated)"
    return text


def apply_patch_blocks(
    source_code: str,
    blocks: list[dict[str, str]],
) -> tuple[bool, str, str]:
    """将 Search/Replace 块列表确定性应用到源码，返回 `(是否成功, 结果代码, 错误原因)`。

    规则：每块 `search` 必须在当前代码中**恰好出现 1 次**且与 `replace` 不同，防止歧义替换。
    """
    if not blocks:
        return False, source_code, "empty_blocks"

    cur = source_code.replace("\r\n", "\n").replace("\r", "\n")
    for idx, blk in enumerate(blocks):
        search = (blk.get("search") or "").replace("\r\n", "\n").replace("\r", "\n")
        replace = (blk.get("replace") or "").replace("\r\n", "\n").replace("\r", "\n")
        if not search:
            return False, source_code, f"block_{idx}_empty_search"
        if search == replace:
            return False, source_code, f"block_{idx}_noop"
        cnt = cur.count(search)
        if cnt == 0:
            return False, source_code, f"block_{idx}_not_found"
        if cnt > 1:
            return False, source_code, f"block_{idx}_ambiguous_count_{cnt}"
        cur = cur.replace(search, replace, 1)

    return True, cur, "ok"


def format_search_replace_blocks(blocks: list[dict[str, str]]) -> str:
    """将结构化补丁块渲染为 Stage 1 约定的标准 Search/Replace 文本格式。"""
    parts: list[str] = []
    for blk in blocks:
        s = (blk.get("search") or "").replace("\r\n", "\n").rstrip("\n")
        r = (blk.get("replace") or "").replace("\r\n", "\n").rstrip("\n")
        parts.append(f"<<<<<<< SEARCH\n{s}\n=======\n{r}\n>>>>>>> REPLACE")
    return "\n\n".join(parts)


def compute_line_diff_stats(code_a: str, code_b: str) -> dict[str, Any]:
    """计算两份代码的粗略行级改动统计与紧凑 unified diff。"""
    la = code_a.replace("\r\n", "\n").splitlines()
    lb = code_b.replace("\r\n", "\n").splitlines()
    sm = difflib.SequenceMatcher(None, la, lb)
    changed_lines = 0
    num_hunks = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed_lines += max(i2 - i1, j2 - j1)
            num_hunks += 1
    denom = max(1, max(len(la), len(lb)))
    udiff = "\n".join(
        difflib.unified_diff(la, lb, fromfile="fail", tofile="ac", lineterm="", n=2)
    )
    return {
        "changed_lines": changed_lines,
        "num_hunks": num_hunks,
        "line_edit_ratio": round(changed_lines / denom, 4),
        "unified_diff": udiff,
    }


def check_hint_leakage(hint_text: str) -> bool:
    """轻量防泄题启发式检查：返回 True 表示未发现明显代码围栏或直接赋值泄露。"""
    if not hint_text or len(hint_text.strip()) < 10:
        return False
    if "```" in hint_text:
        return False
    # 检测直接给出完整 Verilog/MARS 语句的高风险泄题模式
    leak_patterns = [
        r"\bmodule\s+\w+\s*\(",
        r"\balways\s*@\s*\([^)]+\)\s*begin",
        r"\b(addi|addiu|lw|sw|beq|bne|jal|jr)\s+\$\w+\s*,",
        r"<<<<<<<\s*SEARCH",
    ]
    for pat in leak_patterns:
        if re.search(pat, hint_text):
            return False
    return True


def iter_s1_records() -> Iterable[dict[str, Any]]:
    """流式读取 Stage 1 规范化缓存 `s1_normalized.jsonl`。"""
    with open(S1_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
