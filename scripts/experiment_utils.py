#!/usr/bin/env python3
"""SFT 实验管理公共工具模块。

提供配置合并、测试集保护、数据集哈希、checkpoint 发现与元信息提取、
运行环境快照采集（不含任何敏感凭据）以及全局实验总表读写与终端展示能力。
本模块不导入 torch/vllm，便于在本地 Mac 或无 GPU 环境下直接跑自动化测试与汇总分析。
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# 支持的评测分片名称到数据文件名的映射
SPLIT_FILE_MAP: dict[str, str] = {
    "smoke": "smoke_test.jsonl",
    "dev": "dev.jsonl",
    "test": "test.jsonl",
}

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


@dataclass(frozen=True)
class CheckpointTarget:
    """单个待推理/评测的模型目标（零样本基座或具体某个 LoRA checkpoint）。"""

    tag: str
    adapter_path: Path | None
    step: int | None = None
    epoch: float | None = None


def utc_now_iso() -> str:
    """返回 ISO-8601 格式的当前 UTC 时间字符串。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个配置字典：字典按键覆盖合并，列表与标量直接由 override 替换。"""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_experiment_config(exp_yaml_path: Path) -> dict[str, Any]:
    """加载实验 YAML 并递归合并其 `base` 继承配置。"""
    exp_path = exp_yaml_path.resolve()
    raw = yaml.safe_load(exp_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件内容必须为映射字典: {exp_path}")

    base_ref = raw.pop("base", None)
    if base_ref:
        base_path = (exp_path.parent / str(base_ref)).resolve()
        if not base_path.exists():
            raise FileNotFoundError(f"未找到继承的基础配置文件: {base_path}")
        base_cfg = load_experiment_config(base_path)
        cfg = deep_merge(base_cfg, raw)
    else:
        cfg = raw

    cfg.setdefault("exp_id", exp_path.stem)
    cfg.setdefault("mode", "sft")
    cfg.setdefault("description", "")
    return cfg


def validate_eval_splits(
    eval_splits: list[str], allow_test_eval: bool = False
) -> list[str]:
    """校验待评测分片列表，并在未显式授权时拦截 `test` 集，防止超参调优阶段泄漏测试集。"""
    normalized: list[str] = []
    for sp in eval_splits:
        s = sp.strip().lower()
        if s not in SPLIT_FILE_MAP:
            raise ValueError(
                f"不支持的评测分片 '{sp}'，仅支持: {sorted(SPLIT_FILE_MAP.keys())}"
            )
        if s == "test" and not allow_test_eval:
            raise PermissionError(
                "已拦截对 test 集的评测：为防止测试集泄漏，所有消融与选模均应只在 dev 上完成；"
                "若确定要对最终定稿模型跑测试集，请显式传入 --allow-test-eval。"
            )
        if s not in normalized:
            normalized.append(s)
    return normalized


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """计算单个文件的 SHA-256 摘要，用于数据版本指纹存档。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def collect_dataset_hashes(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    """统计数据目录下主要数据文件的 SHA-256、字节大小与行数，写入实验清单。"""
    out: dict[str, dict[str, Any]] = {}
    candidates = [
        "dataset_info.json",
        "train.jsonl",
        "train_full.jsonl",
        "dev.jsonl",
        "test.jsonl",
        "smoke_test.jsonl",
    ]
    for fn in candidates:
        p = dataset_dir / fn
        if not p.exists():
            continue
        info: dict[str, Any] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        if fn.endswith(".jsonl"):
            with open(p, encoding="utf-8") as f:
                info["lines"] = sum(1 for line in f if line.strip())
        out[fn] = info
    return out


def _read_epoch_by_step(checkpoints_dir: Path) -> dict[int, float]:
    """从 trainer_state.json 中读取每个 step 对应的 epoch 编号。"""
    candidates = [checkpoints_dir / "trainer_state.json"]
    # 若根目录尚无 trainer_state.json，则从最新 checkpoint 目录读取
    ckpt_dirs = sorted(
        (
            (int(m.group(1)), p)
            for p in checkpoints_dir.iterdir()
            if p.is_dir() and (m := _CKPT_RE.match(p.name))
        ),
        key=lambda x: x[0],
        reverse=True,
    )
    for _, p in ckpt_dirs:
        candidates.append(p / "trainer_state.json")

    mapping: dict[int, float] = {}
    for state_path in candidates:
        if not state_path.exists():
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for entry in state.get("log_history", []):
            step = entry.get("step")
            epoch = entry.get("epoch")
            if isinstance(step, int) and isinstance(epoch, (int, float)):
                mapping[step] = round(float(epoch), 2)
        if isinstance(state.get("global_step"), int) and isinstance(
            state.get("epoch"), (int, float)
        ):
            mapping[int(state["global_step"])] = round(float(state["epoch"]), 2)
        if mapping:
            break
    return mapping


def discover_checkpoints(checkpoints_dir: Path) -> list[CheckpointTarget]:
    """扫描训练输出目录中的全部 LoRA checkpoint（按 step 升序返回）。

    若目录中存在多个 `checkpoint-<step>`（如每个 epoch 存一份），全部返回；
    若只有根目录保存了最终 `adapter_config.json`，则退回返回单个 `final` 目标。
    """
    if not checkpoints_dir.exists():
        return []

    epoch_by_step = _read_epoch_by_step(checkpoints_dir)
    found: list[tuple[int, Path]] = []
    for p in checkpoints_dir.iterdir():
        if not p.is_dir():
            continue
        m = _CKPT_RE.match(p.name)
        if m and (p / "adapter_config.json").exists():
            found.append((int(m.group(1)), p))

    found.sort(key=lambda x: x[0])
    targets: list[CheckpointTarget] = []
    for idx, (step, p) in enumerate(found, 1):
        ep = epoch_by_step.get(step)
        if ep is not None:
            ep_label = f"ep{ep:g}"
            tag = f"ckpt_{ep_label}_step{step}"
        else:
            tag = f"ckpt_{idx}_step{step}"
        targets.append(
            CheckpointTarget(tag=tag, adapter_path=p, step=step, epoch=ep)
        )

    if not targets and (checkpoints_dir / "adapter_config.json").exists():
        targets.append(
            CheckpointTarget(
                tag="ckpt_final", adapter_path=checkpoints_dir, step=None, epoch=None
            )
        )
    return targets


def find_latest_checkpoint(checkpoints_dir: Path) -> Path | None:
    """查找最近一次保存的 `checkpoint-<step>` 目录，供 `--resume` 断点续训使用。"""
    if not checkpoints_dir.exists():
        return None
    found: list[tuple[int, Path]] = []
    for p in checkpoints_dir.iterdir():
        if p.is_dir() and (m := _CKPT_RE.match(p.name)):
            found.append((int(m.group(1)), p))
    if not found:
        return None
    found.sort(key=lambda x: x[0])
    return found[-1][1]


def _run_git_cmd(repo_dir: Path | None, args: list[str]) -> str | None:
    """安全获取 git 元信息，非 git 目录或命令失败时返回 None。"""
    if repo_dir is None or not repo_dir.exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), *args],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or None
    except Exception:
        return None


def _get_pkg_version(name: str) -> str | None:
    """读取已安装 Python 包版本号，未安装时返回 None。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment_info(
    repo_root: Path, llamafactory_dir: Path | None = None
) -> dict[str, Any]:
    """采集当前运行环境快照（不含任何 API Key 或环境变量敏感凭据）。"""
    pkgs = [
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "vllm",
        "llamafactory",
        "wandb",
        "bitsandbytes",
    ]
    pkg_versions = {p: _get_pkg_version(p) for p in pkgs}

    iverilog_ver: str | None = None
    try:
        out = subprocess.check_output(
            ["iverilog", "-V"], stderr=subprocess.STDOUT, text=True, timeout=5
        )
        iverilog_ver = out.splitlines()[0].strip() if out else None
    except Exception:
        iverilog_ver = None

    git_dirty = _run_git_cmd(repo_root, ["status", "--porcelain"])
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repo_git_sha": _run_git_cmd(repo_root, ["rev-parse", "HEAD"]),
        "repo_git_dirty": bool(git_dirty) if git_dirty is not None else None,
        "llamafactory_git_sha": _run_git_cmd(llamafactory_dir, ["rev-parse", "HEAD"]),
        "iverilog_version": iverilog_ver,
        "packages": pkg_versions,
    }


def append_registry_row(registry_path: Path, row: dict[str, Any]) -> None:
    """向全局实验总表（JSONL）追加一条评测记录，并按 (exp_id, checkpoint, split) 去重更新。"""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if registry_path.exists():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))

    key = (row.get("exp_id"), row.get("checkpoint"), row.get("split"))
    replaced = False
    for i, item in enumerate(existing):
        if (item.get("exp_id"), item.get("checkpoint"), item.get("split")) == key:
            existing[i] = row
            replaced = True
            break
    if not replaced:
        existing.append(row)

    with open(registry_path, "w", encoding="utf-8") as wf:
        for item in existing:
            wf.write(json.dumps(item, ensure_ascii=False) + "\n")


def format_registry_table(registry_path: Path, split_filter: str | None = None) -> str:
    """读取全局实验总表，返回便于终端直接查看的对齐对比表格文本。"""
    if not registry_path.exists():
        return f"尚无实验总表记录: {registry_path}"

    rows = [
        json.loads(line)
        for line in registry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split_filter:
        rows = [r for r in rows if r.get("split") == split_filter]
    if not rows:
        return "无符合条件的实验记录。"

    headers = [
        "exp_id",
        "checkpoint",
        "split",
        "Apply@1",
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

        table_rows.append(
            [
                str(r.get("exp_id", "")),
                str(r.get("checkpoint", "")),
                str(r.get("split", "")),
                _pct(r.get("apply_at_1")),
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
