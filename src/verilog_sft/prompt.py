"""提示词配置加载、安全渲染与版本指纹工具模块。

将系统提示词与用户输入模板从脚本中解耦至独立的 prompts/*.yaml 文件，
确保数据打包、零样本推理与 SFT 训练共享同一份模板并可按 SHA-256 精确追溯。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from verilog_sft import REPO_ROOT

DEFAULT_PROMPT_FILE = REPO_ROOT / "prompts/verilog_repair_v2.yaml"

_REQUIRED_FIELDS = ("prompt_id", "system_template", "user_template")


@dataclass(frozen=True)
class PromptTemplate:
    """不可变的提示词模板对象（含版本标识与文件 SHA-256 指纹）。"""

    prompt_id: str
    version: str
    description: str
    system_template: str
    user_template: str
    source_path: Path
    sha256: str


def resolve_prompt_path(
    prompt_ref: str | Path | None,
    *,
    base_dir: Path | None = None,
) -> Path:
    """解析提示词配置文件路径：支持绝对路径、相对调用目录路径或相对仓库根目录路径。"""
    if prompt_ref is None:
        return DEFAULT_PROMPT_FILE
    p = Path(prompt_ref)
    if p.is_absolute():
        return p
    if base_dir is not None:
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
    cand_repo = (REPO_ROOT / p).resolve()
    if cand_repo.exists():
        return cand_repo
    return p.resolve()


def load_prompt_template(prompt_ref: str | Path | None = None) -> PromptTemplate:
    """从 YAML 文件加载提示词模板并校验必填字段。"""
    path = resolve_prompt_path(prompt_ref)
    if not path.exists():
        raise FileNotFoundError(f"未找到提示词配置文件: {path}")

    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    data: Any = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"提示词配置文件内容必须为 YAML 字典: {path}")

    for field in _REQUIRED_FIELDS:
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"提示词配置文件缺少有效字段 '{field}': {path}")

    return PromptTemplate(
        prompt_id=data["prompt_id"].strip(),
        version=str(data.get("version", "")).strip(),
        description=str(data.get("description", "")).strip(),
        system_template=data["system_template"].strip(),
        user_template=data["user_template"].strip(),
        source_path=path,
        sha256=sha,
    )


def _format_canonical_desc(canonical_desc: str) -> str:
    """规范化题面文本，避免重复拼接 `## 题目描述` 标题。"""
    desc = canonical_desc.replace("\r\n", "\n").strip()
    if not desc.startswith("## 题目描述"):
        desc = f"## 题目描述\n{desc}"
    return desc


def render_user_prompt(
    template: PromptTemplate,
    *,
    canonical_desc: str,
    error_type: str,
    fail_comment: str,
    fail_code: str,
) -> str:
    """安全渲染用户输入文本（仅替换白名单占位符，避免代码内花括号引发格式化异常）。"""
    replacements = {
        "{canonical_desc}": _format_canonical_desc(canonical_desc),
        "{error_type}": (error_type or "").strip(),
        "{fail_comment}": (fail_comment or "").replace("\r\n", "\n").strip(),
        "{fail_code}": fail_code.replace("\r\n", "\n").rstrip("\n"),
    }
    text = template.user_template
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    return text


def render_prompt_messages(
    template: PromptTemplate,
    *,
    canonical_desc: str,
    error_type: str,
    fail_comment: str,
    fail_code: str,
) -> list[dict[str, str]]:
    """按指定提示词模板渲染完整的 [system, user] 对话消息列表。"""
    return [
        {"role": "system", "content": template.system_template},
        {
            "role": "user",
            "content": render_user_prompt(
                template,
                canonical_desc=canonical_desc,
                error_type=error_type,
                fail_comment=fail_comment,
                fail_code=fail_code,
            ),
        },
    ]
