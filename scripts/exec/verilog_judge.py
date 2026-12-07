#!/usr/bin/env python3
"""历史脚本兼容转发层：实际判题实现已迁入 src/verilog_sft/judge.py。

保留本文件是为了让历史数据清洗脚本（v2_step2_loho.py、stage2_verify.py、
mars_judge.py 等）继续通过 `from exec.verilog_judge import ...` 无缝运行。
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from verilog_sft.judge import *  # noqa: E402, F401, F403
