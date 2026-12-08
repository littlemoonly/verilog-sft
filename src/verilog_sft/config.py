"""实验配置加载、点号命令行覆盖、前置校验与评测标签生成模块。

支持：
  1. YAML 配置文件的 `base` 递归继承与深合并；
  2. 通过 `--set key.subkey=value` 直接覆盖任意嵌套参数，避免为微调超参复制大量 YAML；
  3. 训练 / 评测运行前的必填字段与合理性校验（尽早发现配置拼写或参数冲突）；
  4. 测试集防泄漏保护（默认禁止评测 `test` 分片，须显式传 `--allow-test-eval`）；
  5. 根据提示词 ID 与解码参数自动生成稳定的 `eval_tag`，隔离同一实验下的多次评测产物。
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

# 支持的评测分片名称到数据文件名的映射
SPLIT_FILE_MAP: dict[str, str] = {
    "smoke": "smoke_test.jsonl",
    "dev_fast": "dev_fast.jsonl",
    "dev": "dev.jsonl",
    "test": "test.jsonl",
}

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]+")
# 匹配不带小数点的科学计数法（YAML 1.1 中 PyYAML 会将 `5e-5` 误解析为字符串）
_SCI_FLOAT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")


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
    if not exp_path.exists():
        raise FileNotFoundError(f"未找到实验配置文件: {exp_path}")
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


def parse_override_value(raw_value: str) -> Any:
    """用 YAML 规则将命令行覆盖值解析为 int/float/bool/list/None/str（兼容 5e-5 科学计数法）。"""
    stripped = raw_value.strip()
    parsed = yaml.safe_load(stripped)
    if isinstance(parsed, str) and _SCI_FLOAT_RE.match(stripped):
        return float(stripped)
    return parsed


def apply_config_overrides(
    cfg: dict[str, Any], overrides: list[str] | None
) -> dict[str, Any]:
    """按点号路径将 `key.subkey=value` 列表应用到配置字典上（返回新字典，不改原对象）。

    示例：
      - `train.learning_rate=5e-5` -> `cfg["train"]["learning_rate"] = 5e-5`
      - `infer.eval_splits=[smoke,dev]` -> `cfg["infer"]["eval_splits"] = ["smoke", "dev"]`
      - `infer.temperature=0` -> `cfg["infer"]["temperature"] = 0`
    """
    updated = copy.deepcopy(cfg)
    if not overrides:
        return updated

    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"无效的 --set 参数 '{item}'，必须采用 key.subkey=value 格式。"
            )
        raw_key, raw_val = item.split("=", 1)
        key_parts = [p.strip() for p in raw_key.strip().split(".") if p.strip()]
        if not key_parts:
            raise ValueError(f"无效的 --set 键名: '{item}'")

        val = parse_override_value(raw_val.strip())
        cur: dict[str, Any] = updated
        for part in key_parts[:-1]:
            nxt = cur.get(part)
            if nxt is None:
                cur[part] = {}
                nxt = cur[part]
            if not isinstance(nxt, dict):
                raise ValueError(
                    f"--set 路径冲突：'{part}' 当前值为 {type(nxt).__name__}，无法继续向下赋值 ({item})"
                )
            cur = nxt
        cur[key_parts[-1]] = val
    return updated


def validate_eval_splits(
    eval_splits: list[str], allow_test_eval: bool = False
) -> list[str]:
    """校验待评测分片列表，并在未显式授权时拦截 `test` 集，防止超参调优阶段泄漏测试集。"""
    if not eval_splits:
        raise ValueError("待评测分片列表不能为空，请至少指定 smoke、dev 或 test 之一。")
    normalized: list[str] = []
    for sp in eval_splits:
        s = str(sp).strip().lower()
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


def validate_experiment_config(
    cfg: dict[str, Any],
    *,
    stage: str,
) -> None:
    """在启动耗时 GPU 任务之前校验必填字段与参数合法性。

    stage:
      - "train": 校验训练必需字段（model_name_or_path、dataset、num_train_epochs 等）；
      - "eval":  校验推理与评测必需字段（model_name_or_path、infer 超参、贪心与 n 冲突检查）。
    """
    if stage not in {"train", "eval"}:
        raise ValueError(f"不支持的校验阶段: {stage}")

    exp_id = cfg.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id.strip():
        raise ValueError("配置缺少有效的 exp_id。")

    mode = cfg.get("mode", "sft")
    if mode not in {"zeroshot", "sft"}:
        raise ValueError(f"不支持的 mode: '{mode}'，仅支持 'zeroshot' 或 'sft'。")

    train_cfg = cfg.get("train")
    if not isinstance(train_cfg, dict) or not train_cfg.get("model_name_or_path"):
        raise ValueError("配置缺少 train.model_name_or_path。")

    if stage == "train":
        if mode != "sft":
            raise ValueError(
                f"当前配置 mode='{mode}' 不是 sft，无法启动训练（零样本请直接运行 scripts/eval/run_eval.py）。"
            )
        required_train = (
            "dataset",
            "template",
            "finetuning_type",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "num_train_epochs",
        )
        missing = [k for k in required_train if train_cfg.get(k) is None]
        if missing:
            raise ValueError(f"训练配置 train 缺少必填字段: {missing}")
        if float(train_cfg["num_train_epochs"]) <= 0:
            raise ValueError("train.num_train_epochs 必须大于 0。")
        if int(train_cfg["per_device_train_batch_size"]) <= 0:
            raise ValueError("train.per_device_train_batch_size 必须为正整数。")
        if int(train_cfg["gradient_accumulation_steps"]) <= 0:
            raise ValueError("train.gradient_accumulation_steps 必须为正整数。")

    if stage == "eval":
        infer_cfg = cfg.get("infer")
        if not isinstance(infer_cfg, dict):
            raise ValueError("配置缺少 infer 字段块。")
        required_infer = (
            "max_model_len",
            "max_new_tokens",
            "max_lora_rank",
            "gpu_memory_utilization",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "n",
            "seed",
            "batch_size",
        )
        missing = [k for k in required_infer if infer_cfg.get(k) is None]
        if missing:
            raise ValueError(f"推理配置 infer 缺少必填字段: {missing}")
        temp = float(infer_cfg["temperature"])
        n = int(infer_cfg["n"])
        if n <= 0:
            raise ValueError("infer.n 必须为正整数。")
        if temp <= 0.0 and n > 1:
            raise ValueError(
                "infer.temperature=0（贪心解码）时 infer.n 必须为 1；"
                "如需多样本计算 Pass@k，请设置 temperature > 0。"
            )
        if int(infer_cfg["max_new_tokens"]) >= int(infer_cfg["max_model_len"]):
            raise ValueError("infer.max_new_tokens 必须小于 infer.max_model_len。")


def sanitize_tag(tag: str) -> str:
    """将用户自定义或自动生成的标签清洗为安全的文件系统目录名。"""
    cleaned = _SAFE_TAG_RE.sub("_", tag.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"无效的标签名（清洗后为空）: '{tag}'")
    return cleaned


def build_eval_tag(
    prompt_id: str,
    infer_cfg: dict[str, Any],
    *,
    explicit_tag: str | None = None,
) -> str:
    """生成稳定的评测标签，用于隔离同一实验下不同提示词或采样参数的评测产物。

    默认格式：`{prompt_id}_t{temp}_n{n}`（若 seed != 42 则附带 `_s{seed}`）。
    """
    if explicit_tag:
        return sanitize_tag(explicit_tag)

    temp = float(infer_cfg.get("temperature", 0.7))
    temp_str = f"{temp:g}"
    n = int(infer_cfg.get("n", 5))
    seed = int(infer_cfg.get("seed", 42))
    parts = [prompt_id or "default", f"t{temp_str}", f"n{n}"]
    if seed != 42:
        parts.append(f"s{seed}")
    return sanitize_tag("_".join(parts))
