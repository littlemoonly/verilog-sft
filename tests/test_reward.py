"""Verilog 可验证奖励引擎（binary vs composite 防过度编辑惩罚）自动化测试。"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from verilog_sft.judge import JudgeResult  # noqa: E402
from verilog_sft.reward import (  # noqa: E402
    RewardConfig,
    compute_over_edit_penalty,
    score_single_completion,
)


def _pass_result() -> JudgeResult:
    return JudgeResult(passed=True, error_type="PASS", tc_result=0, tc_id=1)


def _wa_result() -> JudgeResult:
    return JudgeResult(passed=False, error_type="WA", tc_result=1, tc_id=1)


def _ce_result() -> JudgeResult:
    return JudgeResult(passed=False, error_type="CE", tc_result=6, tc_id=1)


def test_over_edit_penalty_separates_minimal_from_rewrite() -> None:
    """验证最小改动获得加分，而大面积重写会触发明显平滑扣分。"""
    cfg = RewardConfig(mode="composite")
    bonus, pen, is_over = compute_over_edit_penalty(
        {"lines_changed": 2, "tok_edit_ratio": 0.04}, cfg
    )
    assert bonus == pytest.approx(0.05) and pen == 0.0 and not is_over

    bonus2, pen2, is_over2 = compute_over_edit_penalty(
        {"lines_changed": 30, "tok_edit_ratio": 0.60}, cfg
    )
    assert bonus2 == 0.0 and pen2 == pytest.approx(0.40) and is_over2


def test_composite_vs_binary_reward_hierarchy() -> None:
    """验证复合奖励严格满足：极简通过 > 过度编辑通过 > 编译过但WA > 编译错 > 补丁失败 > 思考截断。"""
    base_lines = [f"  wire w{i} = a & b;" for i in range(20)]
    src = "module m(input a, input b, output y);\n" + "\n".join(base_lines) + "\n  assign y = a;\nendmodule\n"

    minimal_patch = "<<<<<<< SEARCH\n  assign y = a;\n=======\n  assign y = ~a;\n>>>>>>> REPLACE"
    rewrite_patch = (
        "<<<<<<< SEARCH\n"
        + "\n".join(base_lines)
        + "\n  assign y = a;\n=======\n"
        + "\n".join(f"  wire z{i} = b | a;" for i in range(20))
        + "\n  assign y = ~a;\n>>>>>>> REPLACE"
    )
    unclosed_think = "<think>\n思考一直没结束被截断了..."

    cfg_comp = RewardConfig(mode="composite", use_verilator=False)
    cfg_bin = RewardConfig(mode="binary", use_verilator=False)

    with patch("verilog_sft.reward.judge_all_tcs", return_value=_pass_result()):
        r_min = score_single_completion(src, minimal_patch, [], cfg_comp)
        r_rew = score_single_completion(src, rewrite_patch, [], cfg_comp)
        r_bin_min = score_single_completion(src, minimal_patch, [], cfg_bin)
        r_bin_rew = score_single_completion(src, rewrite_patch, [], cfg_bin)

    # 二值奖励无法区分极简修复和整文件重写；复合奖励能显著拉开差距
    assert r_bin_min["reward"] == pytest.approx(1.0)
    assert r_bin_rew["reward"] == pytest.approx(1.0)
    assert r_min["reward"] > r_rew["reward"] + 0.35
    assert r_rew["is_over_edit"] is True
    assert r_min["is_over_edit"] is False

    with patch("verilog_sft.reward.judge_all_tcs", return_value=_wa_result()):
        r_wa = score_single_completion(src, minimal_patch, [], cfg_comp)
    with patch("verilog_sft.reward.judge_all_tcs", return_value=_ce_result()):
        r_ce = score_single_completion(src, minimal_patch, [], cfg_comp)

    r_bad = score_single_completion(src, "not a patch", [], cfg_comp)
    r_trunc = score_single_completion(src, unclosed_think, [], cfg_comp)

    assert r_min["reward"] > r_rew["reward"] > r_wa["reward"] > r_ce["reward"] > r_bad["reward"] > r_trunc["reward"]
