"""Verilog 代码修复 SFT 实验核心包。

提供配置合并与命令行覆盖、提示词管理、Search/Replace 补丁还原、
iverilog 仿真判题、多样本 Pass@k 指标汇总、vLLM 批量推理、
运行环境守卫与 W&B 结构化日志上报等公共能力。
"""

from __future__ import annotations

from pathlib import Path

# 仓库根目录：src/verilog_sft/__init__.py -> 上溯三级
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

__all__ = ["REPO_ROOT"]
