"""通用 LLM / Codex 调用轨迹记录模块。

严格遵循项目 `GEMINI.md` 中的《LLM / Codex 调用轨迹记录规范》，适用于
`codex exec` 以及后续任意外部模型 API（OpenAI / Gemini / Anthropic / 自建推理服务等）。

目录结构（统一收口于 `logs/llm_traces/`，已被 `.gitignore` 忽略）：
  logs/llm_traces/
  ├── index.jsonl                         # 全局运行索引（每次运行追加 1 行）
  └── <YYYYMMDD>/
      └── <HHMMSS>_<stage>_<provider>/    # 单次运行目录
          ├── summary.md                  # 人类可读运行摘要
          ├── traces.jsonl                # 完整交互轨迹（逐行原子追加）
          └── errors.jsonl                # 仅在出现失败/异常时创建并追加
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_ROOT = REPO_ROOT / "logs" / "llm_traces"
INDEX_JSONL = TRACES_ROOT / "index.jsonl"

# 已知合成阶段中文名到简洁英文目录名的映射，避免目录名过长或含特殊字符
STAGE_SLUG_ALIASES: dict[str, str] = {
    "P0.0-全量题面规范化": "p0_canonical",
    "P0.0-题面规范化": "p0_canonical",
    "P0.1-缺陷分类学": "p0_taxonomy",
    "P0.2-长尾多样化AC": "p0_tail_ac",
    "P0.3-长尾语义Bug注入": "p0_tail_bugs",
    "P1-大Diff最小修复救活": "p1_rescue_minimal",
    "P2-短CoT与防泄题提示联合蒸馏": "p2_distill_cot_hints",
    "p0_canon": "p0_canonical",
    "p0_tax": "p0_taxonomy",
    "p0_ac": "p0_tail_ac",
    "p0_bug": "p0_tail_bugs",
    "p1_rescue": "p1_rescue_minimal",
    "p2_distill": "p2_distill_cot_hints",
}

# 需要整值脱敏的敏感字段名关键字（不区分大小写）
SENSITIVE_KEY_WORDS = (
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "access_token",
    "refresh_token",
    "id_token",
    "client_secret",
    "private_key",
    "secret_key",
)

# 文本内嵌凭据脱敏正则（覆盖 Bearer Token、OpenAI/Anthropic/Google 常见 Key、Header 等）
SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{16,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:x-api-key|cookie|set-cookie)\s*:\s*)[^\r\n;\"']{6,}"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret)\s*[=:]\s*['\"]?)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED]"),
]

# 全局活动运行栈（支持多线程批跑共享同一运行目录，也支持独立单次调用自动归档）
_GLOBAL_LOCK = threading.Lock()
_ACTIVE_RUNS: list["LLMTraceRun"] = []
_AUTO_RUNS: dict[tuple[str, str], "LLMTraceRun"] = {}


def slugify_stage(stage: str) -> str:
    """将阶段名称规范化为简短安全的目录 slug。"""
    s = (stage or "misc").strip()
    if s in STAGE_SLUG_ALIASES:
        return STAGE_SLUG_ALIASES[s]
    # 若带冒号（如 tag="p0_tax:verilog"），优先取前缀查别名
    if ":" in s:
        prefix = s.split(":", 1)[0].strip()
        if prefix in STAGE_SLUG_ALIASES:
            return STAGE_SLUG_ALIASES[prefix]
        s = prefix
    slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_-").lower()
    return (slug[:40] or "misc")


def sanitize_secrets(obj: Any) -> Any:
    """递归脱敏任意对象中的 API Key、Authorization Header、Cookie 等敏感凭据。"""
    if isinstance(obj, str):
        text = obj
        for pat, repl in SECRET_PATTERNS:
            text = pat.sub(repl, text)
        return text
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            k_low = str(k).lower()
            if any(sw in k_low for sw in SENSITIVE_KEY_WORDS):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = sanitize_secrets(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_secrets(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_secrets(item) for item in obj]
    return obj


def parse_codex_jsonl_events(stdout_text: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """解析 `codex exec --json` 的 stdout 事件流，并聚合其中的 Token 用量。"""
    events: list[dict[str, Any]] = []
    usage_acc: dict[str, int] = {}
    if not stdout_text:
        return events, usage_acc

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
            if isinstance(ev, dict):
                events.append(ev)
                # 聚合 turn.completed 或其他带 usage 字段的事件
                ev_usage = ev.get("usage")
                if isinstance(ev_usage, dict):
                    for uk, uv in ev_usage.items():
                        if isinstance(uv, (int, float)):
                            usage_acc[uk] = usage_acc.get(uk, 0) + int(uv)
            else:
                events.append({"type": "raw_json", "value": ev})
        except json.JSONDecodeError:
            events.append({"type": "raw_line", "text": line})
    return events, usage_acc


class LLMTraceRun:
    """单次批跑或单阶段调用的轨迹记录器（线程安全）。"""

    def __init__(
        self,
        stage: str,
        provider: str = "codex",
        model: str = "",
        purpose: str = "",
        params: dict[str, Any] | None = None,
        traces_root: Path | None = None,
    ) -> None:
        self.stage_label = stage or "misc"
        self.stage_slug = slugify_stage(self.stage_label)
        self.provider = slugify_stage(provider or "unknown")
        self.model = model
        self.purpose = purpose or self.stage_label
        self.run_params = sanitize_secrets(params or {})
        self.traces_root = traces_root or TRACES_ROOT
        self.index_path = self.traces_root / "index.jsonl"

        self.started_at = time.time()
        self.started_ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_at))
        date_str = time.strftime("%Y%m%d", time.localtime(self.started_at))
        time_str = time.strftime("%H%M%S", time.localtime(self.started_at))

        # 构造防碰撞的运行目录：<YYYYMMDD>/<HHMMSS>_<stage>_<provider>/
        day_dir = self.traces_root / date_str
        day_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"{time_str}_{self.stage_slug}_{self.provider}"
        run_dir = day_dir / base_name
        if run_dir.exists():
            run_dir = day_dir / f"{base_name}_{uuid.uuid4().hex[:4]}"
        run_dir.mkdir(parents=True, exist_ok=True)

        self.run_dir = run_dir
        self.run_id = f"{date_str}_{run_dir.name}"
        self.traces_path = self.run_dir / "traces.jsonl"
        self.errors_path = self.run_dir / "errors.jsonl"
        self.summary_path = self.run_dir / "summary.md"

        # 命令行（做敏感信息脱敏，避免把命令行传入的 key 写入 summary.md）
        self.command = sanitize_secrets(" ".join(sys.argv))

        self._lock = threading.Lock()
        self._finalized = False
        self._stats = {
            "total_calls": 0,
            "ok_calls": 0,
            "error_calls": 0,
            "total_elapsed_sec": 0.0,
            "models": collections.Counter(),
            "usage": collections.Counter(),
            "error_samples": [],
        }

        # 创建初始 summary.md，便于运行过程中随时查看
        self._write_summary(status="running", extra_notes="运行中...")

    def _rel_dir_str(self) -> str:
        """返回相对仓库根目录的运行目录路径，便于写入索引和展示。"""
        try:
            return str(self.run_dir.relative_to(REPO_ROOT))
        except ValueError:
            return str(self.run_dir)

    def log_call(
        self,
        *,
        job_id: str,
        tag: str,
        model: str,
        params: dict[str, Any],
        prompt: str,
        raw_response: Any,
        parsed_output: Any = None,
        usage: dict[str, Any] | None = None,
        elapsed_sec: float = 0.0,
        attempt: int = 1,
        status: str = "ok",
        error: str = "",
        provider: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """原子追加一条完整调用轨迹，返回生成的 `trace_id`。"""
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        eff_provider = provider or self.provider
        eff_model = model or self.model
        clean_usage = sanitize_secrets(usage or {})

        record: dict[str, Any] = {
            "ts": ts,
            "trace_id": trace_id,
            "job_id": str(job_id or tag or ""),
            "tag": str(tag or job_id or ""),
            "provider": eff_provider,
            "model": eff_model,
            "params": sanitize_secrets(params or {}),
            "prompt": sanitize_secrets(prompt),
            "raw_response": sanitize_secrets(raw_response),
            "parsed_output": sanitize_secrets(parsed_output),
            "usage": clean_usage,
            "elapsed_sec": round(float(elapsed_sec), 3),
            "attempt": int(attempt),
            "status": status,
            "error": sanitize_secrets(error or ""),
        }
        if extra:
            record["extra"] = sanitize_secrets(extra)

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            if not self.model and eff_model:
                self.model = eff_model
            with open(self.traces_path, "a", encoding="utf-8") as ft:
                ft.write(line)
                ft.flush()

            self._stats["total_calls"] += 1
            self._stats["total_elapsed_sec"] += float(elapsed_sec)
            if eff_model:
                self._stats["models"][eff_model] += 1
            if isinstance(clean_usage, dict):
                for uk, uv in clean_usage.items():
                    if isinstance(uv, (int, float)):
                        self._stats["usage"][uk] += int(uv)

            if status == "ok":
                self._stats["ok_calls"] += 1
            else:
                self._stats["error_calls"] += 1
                with open(self.errors_path, "a", encoding="utf-8") as fe:
                    fe.write(line)
                    fe.flush()
                if len(self._stats["error_samples"]) < 8:
                    self._stats["error_samples"].append(
                        f"- `{record['tag']}` (attempt={attempt}): {record['error'][:200]}"
                    )

        return trace_id

    def _write_summary(self, status: str, extra_notes: str = "") -> None:
        """生成或刷新人类可读的 `summary.md`。"""
        now_ts = time.strftime("%Y-%m-%d %H:%M:%S")
        wall_sec = round(time.time() - self.started_at, 2)
        total = self._stats["total_calls"]
        ok = self._stats["ok_calls"]
        err = self._stats["error_calls"]
        avg_sec = round(self._stats["total_elapsed_sec"] / total, 2) if total > 0 else 0.0
        models_str = ", ".join(f"`{m}` ({c})" for m, c in self._stats["models"].most_common()) or f"`{self.model or '未知'}`"
        usage_dict = dict(self._stats["usage"])

        lines = [
            f"# LLM 调用轨迹摘要：{self.stage_label}",
            "",
            f"- **Run ID**：`{self.run_id}`",
            f"- **状态**：`{status}`",
            f"- **提供方**：`{self.provider}`",
            f"- **模型**：{models_str}",
            f"- **用途**：{self.purpose}",
            f"- **启动命令**：`{self.command}`",
            f"- **运行参数**：`{json.dumps(self.run_params, ensure_ascii=False)}`",
            f"- **起止时间**：`{self.started_ts}` → `{now_ts}`（墙钟耗时 `{wall_sec}s`）",
            "",
            "## 调用统计",
            "",
            "| 指标 | 数值 |",
            "| :--- | :---: |",
            f"| 总调用尝试数（含重试） | {total} |",
            f"| 成功数 | {ok} |",
            f"| 失败/异常数 | {err} |",
            f"| 单次调用平均耗时 | {avg_sec}s |",
            f"| 累计 Token 用量 | `{json.dumps(usage_dict, ensure_ascii=False)}` |",
            "",
            "## 轨迹文件",
            "",
            f"- 完整轨迹：`{self.traces_path.name}`（存在={self.traces_path.exists()}）",
            f"- 异常记录：`{self.errors_path.name}`（存在={self.errors_path.exists()}）",
        ]
        if extra_notes:
            lines.extend(["", "## 备注", "", extra_notes])
        if self._stats["error_samples"]:
            lines.extend(["", "## 失败样例（最多前 8 条）", "", *self._stats["error_samples"]])

        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def finalize(self, status: str = "completed", extra_notes: str = "") -> None:
        """结束本次轨迹记录：刷新 `summary.md` 并向全局 `index.jsonl` 追加 1 行索引。"""
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            self._write_summary(status=status, extra_notes=extra_notes)

            idx_row = {
                "run_id": self.run_id,
                "started_at": self.started_ts,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stage": self.stage_label,
                "stage_slug": self.stage_slug,
                "provider": self.provider,
                "model": self.model or (
                    self._stats["models"].most_common(1)[0][0] if self._stats["models"] else ""
                ),
                "status": status,
                "total_calls": self._stats["total_calls"],
                "ok_calls": self._stats["ok_calls"],
                "error_calls": self._stats["error_calls"],
                "wall_sec": round(time.time() - self.started_at, 2),
                "usage": dict(self._stats["usage"]),
                "path": self._rel_dir_str(),
            }
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.index_path, "a", encoding="utf-8") as fi:
                fi.write(json.dumps(idx_row, ensure_ascii=False) + "\n")
                fi.flush()

    def __enter__(self) -> "LLMTraceRun":
        with _GLOBAL_LOCK:
            _ACTIVE_RUNS.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        with _GLOBAL_LOCK:
            if self in _ACTIVE_RUNS:
                _ACTIVE_RUNS.remove(self)
        status = "failed" if exc_type is not None else "completed"
        note = f"退出异常：{exc_type.__name__}: {exc}" if exc_type is not None else ""
        self.finalize(status=status, extra_notes=note)


@contextlib.contextmanager
def active_trace_run(
    stage: str,
    provider: str = "codex",
    model: str = "",
    purpose: str = "",
    params: dict[str, Any] | None = None,
) -> Iterator[LLMTraceRun]:
    """上下文管理器：开启一个跨多线程共享的活动轨迹批次。"""
    run = LLMTraceRun(
        stage=stage,
        provider=provider,
        model=model,
        purpose=purpose,
        params=params,
    )
    with run:
        yield run


def get_or_create_trace_run(
    tag: str = "",
    provider: str = "codex",
    model: str = "",
    params: dict[str, Any] | None = None,
) -> LLMTraceRun:
    """获取当前活动轨迹批次；若无显式上下文，则按 `(stage_slug, provider)` 自动创建并在退出时收尾。"""
    with _GLOBAL_LOCK:
        if _ACTIVE_RUNS:
            return _ACTIVE_RUNS[-1]
        stage_slug = slugify_stage(tag or "standalone")
        key = (stage_slug, slugify_stage(provider))
        if key not in _AUTO_RUNS:
            _AUTO_RUNS[key] = LLMTraceRun(
                stage=stage_slug,
                provider=provider,
                model=model,
                purpose=f"自动归档的单次/独立调用（tag={tag or 'unknown'}）",
                params=params,
            )
        return _AUTO_RUNS[key]


def _finalize_auto_runs() -> None:
    """进程退出兜底钩子：收尾所有自动创建或尚未显式关闭的轨迹记录器。"""
    with _GLOBAL_LOCK:
        pending = list(_AUTO_RUNS.values()) + list(_ACTIVE_RUNS)
    for run in pending:
        if not run._finalized:
            run.finalize(status="completed")


atexit.register(_finalize_auto_runs)
