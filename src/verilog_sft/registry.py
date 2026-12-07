"""全局实验汇总总表（JSONL）读写与终端横向对比展示模块。

每条记录对应一次 `(exp_id, eval_tag, checkpoint, split)` 的评测结果，
支持同一实验下多套提示词或多组采样参数并存而不互相覆盖，并向后兼容旧版不含 `eval_tag` 的记录。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _row_dedup_key(item: dict[str, Any]) -> tuple[Any, ...]:
    """生成总表唯一去重键：(exp_id, eval_tag, checkpoint, split)。"""
    return (
        item.get("exp_id"),
        item.get("eval_tag") or "",
        item.get("checkpoint"),
        item.get("split"),
    )


def load_registry_rows(registry_path: Path) -> list[dict[str, Any]]:
    """读取全局实验总表中的所有记录。"""
    if not registry_path.exists():
        return []
    return [
        json.loads(line)
        for line in registry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_registry_row(registry_path: Path, row: dict[str, Any]) -> None:
    """向全局实验总表（JSONL）写入一条评测记录，按唯一键去重更新并原子落盘。"""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_registry_rows(registry_path)

    key = _row_dedup_key(row)
    replaced = False
    for i, item in enumerate(existing):
        if _row_dedup_key(item) == key:
            existing[i] = row
            replaced = True
            break
    if not replaced:
        existing.append(row)

    tmp_path = registry_path.with_suffix(registry_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as wf:
        for item in existing:
            wf.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp_path.replace(registry_path)


def format_registry_table(
    registry_path: Path,
    *,
    split_filter: str | None = None,
    exp_filter: str | None = None,
    sort_by: str | None = None,
) -> str:
    """读取全局实验总表，返回便于终端直接查看的对齐对比表格文本。"""
    if not registry_path.exists():
        return f"尚无实验总表记录: {registry_path}"

    rows = load_registry_rows(registry_path)
    if split_filter:
        rows = [r for r in rows if r.get("split") == split_filter]
    if exp_filter:
        rows = [r for r in rows if exp_filter in str(r.get("exp_id", ""))]
    if not rows:
        return "无符合条件的实验记录。"

    if sort_by:
        rows = sorted(
            rows,
            key=lambda r: float(r.get(sort_by)) if r.get(sort_by) is not None else -1.0,
            reverse=True,
        )

    headers = [
        "exp_id",
        "eval_tag",
        "checkpoint",
        "split",
        "Apply@1",
        "Exact@1",
        "Comp@1",
        "Pass@1",
        "Pass@5",
        "Macro@1",
        "Seen@1",
        "Unseen@1",
        "Trunc",
    ]
    table_rows: list[list[str]] = []
    for r in rows:
        def _pct(val: Any) -> str:
            if val is None:
                return "-"
            return f"{float(val) * 100:.2f}%"

        eval_tag_display = str(r.get("eval_tag") or r.get("prompt_id") or "-")
        table_rows.append(
            [
                str(r.get("exp_id", "")),
                eval_tag_display,
                str(r.get("checkpoint", "")),
                str(r.get("split", "")),
                _pct(r.get("apply_at_1")),
                _pct(r.get("exact_apply_at_1")),
                _pct(r.get("compile_at_1")),
                _pct(r.get("pass_at_1_micro")),
                _pct(r.get("pass_at_5_micro")),
                _pct(r.get("pass_at_1_macro")),
                _pct(r.get("seen_pass_at_1")),
                _pct(r.get("unseen_pass_at_1")),
                _pct(r.get("truncation_rate")),
            ]
        )

    widths = [
        max(len(headers[c]), max(len(tr[c]) for tr in table_rows))
        for c in range(len(headers))
    ]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for tr in table_rows:
        lines.append(fmt.format(*tr))
    return "\n".join(lines)
