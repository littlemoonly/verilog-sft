"""实验运行环境守卫、数据集指纹、子进程流式调度与 Checkpoint 管理模块。

本模块在导入时不依赖 torch/vllm（GPU 校验内部延迟导入 torch），
便于在本地 Mac 或无 GPU 环境下执行自动化测试、干跑检查与汇总分析。
"""

from __future__ import annotations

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

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")

# 训练完成后可通过 --prune-optimizer 清理的大型优化器/调度器状态文件名模式
_OPTIMIZER_STATE_FILES: tuple[str, ...] = (
    "optimizer.pt",
    "optimizer.bin",
    "scheduler.pt",
    "rng_state.pth",
    "scaler.pt",
    "zero_to_fp32.py",
)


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


def write_json_atomic(path: Path, data: Any) -> None:
    """通过临时文件原子替换写入 JSON，避免中途断连导致清单文件截断损坏。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def check_gpu_hardware(hw_cfg: dict[str, Any]) -> dict[str, Any]:
    """核验当前 GPU 是否满足配置要求的精度与显存（默认严格要求 A100 40GB）。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 Colab 中切换至 A100 GPU 运行时。")

    props = torch.cuda.get_device_properties(0)
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(props.total_memory / 1e9, 2)
    gpu_info = {
        "name": props.name,
        "compute_capability": f"{cap_major}.{cap_minor}",
        "vram_gb": vram_gb,
        "device_count": torch.cuda.device_count(),
    }

    require_bf16 = bool(hw_cfg.get("require_bf16", True))
    min_vram_gb = float(hw_cfg.get("min_vram_gb", 35.0))

    if require_bf16 and cap_major < 8:
        raise RuntimeError(
            f"当前显卡 {props.name}（计算能力 {cap_major}.{cap_minor}）不支持原生 BF16，"
            "为确保消融实验口径严格一致，已中止运行。请更换为 A100 40GB。"
        )
    if vram_gb < min_vram_gb:
        raise RuntimeError(
            f"当前显卡 {props.name} 显存仅 {vram_gb} GB，低于本配置要求的 {min_vram_gb} GB（A100 40GB）。"
            "已中止运行，避免显存不足或降级配置污染对比实验。"
        )
    return gpu_info


def stream_command(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None = None,
) -> None:
    """执行子进程命令并将输出实时打印到终端，同时可选追加写入日志文件。"""
    print(f"[cmd] {' '.join(cmd)}")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "a", encoding="utf-8") if log_path is not None else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_f is not None:
                log_f.write(line)
                log_f.flush()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"命令执行失败（exit={ret}）: {' '.join(cmd)}")
    finally:
        if log_f is not None:
            log_f.close()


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
        "pack_meta.json",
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


def is_valid_checkpoint_dir(p: Path) -> bool:
    """判断目录是否为有效的 LoRA 适配器目录或全参微调模型目录。"""
    if not p.is_dir():
        return False
    if (p / "adapter_config.json").exists():
        return True
    if (p / "config.json").exists() and (
        (p / "model.safetensors").exists()
        or (p / "model.safetensors.index.json").exists()
        or (p / "pytorch_model.bin").exists()
    ):
        return True
    return False


def discover_checkpoints(checkpoints_dir: Path) -> list[CheckpointTarget]:
    """扫描训练输出目录中的全部 LoRA 或全参 checkpoint（按 step 升序返回）。

    若目录中存在多个 `checkpoint-<step>`（如每个 epoch 存一份），全部返回；
    若只有根目录保存了最终权重，则退回返回单个 `ckpt_final` 目标。
    """
    if not checkpoints_dir.exists():
        return []

    epoch_by_step = _read_epoch_by_step(checkpoints_dir)
    found: list[tuple[int, Path]] = []
    for p in checkpoints_dir.iterdir():
        if not p.is_dir():
            continue
        m = _CKPT_RE.match(p.name)
        if m and is_valid_checkpoint_dir(p):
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

    if not targets and is_valid_checkpoint_dir(checkpoints_dir):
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


def is_training_finished(checkpoints_dir: Path, target_epochs: float) -> bool:
    """判断上次训练是否已经完整跑完目标 epoch，供 --resume 直接跳过训练。"""
    state_path = checkpoints_dir / "trainer_state.json"
    if not state_path.exists():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        done_epoch = float(state.get("epoch", 0.0))
        return done_epoch >= (target_epochs - 1e-3)
    except Exception:
        return False


def read_trainer_summary(checkpoints_dir: Path) -> dict[str, Any]:
    """从 trainer_state.json 与 trainer_results 中提取训练汇总信息（用于写入清单与 W&B）。"""
    summary: dict[str, Any] = {}
    state_path = checkpoints_dir / "trainer_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            summary["global_step"] = state.get("global_step")
            summary["epoch"] = state.get("epoch")
            log_history = state.get("log_history", [])
            train_losses = [e["loss"] for e in log_history if "loss" in e]
            eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]
            if train_losses:
                summary["final_train_loss"] = round(float(train_losses[-1]), 4)
            if eval_losses:
                summary["final_eval_loss"] = round(float(eval_losses[-1]), 4)
                summary["min_eval_loss"] = round(float(min(eval_losses)), 4)
        except Exception:
            pass

    train_res_path = checkpoints_dir / "train_results.json"
    if train_res_path.exists():
        try:
            res = json.loads(train_res_path.read_text(encoding="utf-8"))
            for k in (
                "train_runtime",
                "train_samples_per_second",
                "train_steps_per_second",
                "train_loss",
            ):
                if k in res:
                    summary[k] = res[k]
        except Exception:
            pass
    return summary


def prune_optimizer_states(checkpoints_dir: Path) -> dict[str, Any]:
    """清理已完成训练目录内全部 checkpoint-* 中的大型优化器状态文件，仅保留 LoRA 权重与元信息。"""
    removed_files: list[str] = []
    freed_bytes = 0
    if not checkpoints_dir.exists():
        return {"removed_count": 0, "freed_mb": 0.0, "removed_files": []}

    for ckpt_dir in sorted(checkpoints_dir.iterdir()):
        if not ckpt_dir.is_dir() or not _CKPT_RE.match(ckpt_dir.name):
            continue
        for fname in _OPTIMIZER_STATE_FILES:
            fp = ckpt_dir / fname
            if fp.exists() and fp.is_file():
                size = fp.stat().st_size
                fp.unlink()
                freed_bytes += size
                removed_files.append(f"{ckpt_dir.name}/{fname}")

    return {
        "removed_count": len(removed_files),
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "removed_files": removed_files,
    }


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
