#!/usr/bin/env python3
"""步骤 4.5 新增自动过滤规则（E10–E13）、LOHO 机械副作用回退及 Hint 清洗的自动化测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evals.verilog_code_evals import (  # noqa: E402
    ALL_RULES,
    ALL_RULES_V2,
    POST_AUDIT_RULES,
    check_e10_comb_initial,
    check_e11_sv_nonstandard_ops,
    check_e12_literal_overflow,
    check_e13_incomplete_comb_sens,
    evaluate_record_v2,
    strip_oj_hint,
)
from v2_step4_5_post_audit_refine import (  # noqa: E402
    detect_loho_mechanical_side_effect,
    refine_single_record,
)


def _make_rec(fail_code: str, ac_code: str, **extra) -> dict:
    """构造最小化测试样本字典。"""
    rec = {
        "pair_id": "test_pair",
        "problem_id": 1,
        "fail_comment": "Wrong answer:We got '0' when we expected '1'. Total valid output(s): 10.",
        "fail_code": fail_code,
        "ac_code": ac_code,
        "s2_meta": {"suspect_hardcode": False},
        "v2_s2_meta": {"loho_removed_hunks": 0, "orig_merged_hunks": 1},
    }
    rec.update(extra)
    return rec


def test_rule_registry_counts() -> None:
    """验证向后兼容的 E01–E09 数量不变，且新增 E10–E13 后共 13 条。"""
    assert len(ALL_RULES) == 9
    assert len(POST_AUDIT_RULES) == 4
    assert len(ALL_RULES_V2) == 13


def test_e10_comb_initial() -> None:
    """纯组合电路含 initial 应拦截；时序电路含 initial 应放行。"""
    comb_bad = _make_rec(
        "module m(input a, output reg y); always @(*) y = a; endmodule",
        "module m(input a, output reg y); initial y = 0; always @(*) y = a; endmodule",
    )
    ok, rid, _ = check_e10_comb_initial(comb_bad)
    assert not ok and rid == "E10_comb_initial"

    seq_ok = _make_rec(
        "module m(input clk, input a, output reg y); always @(posedge clk) y <= a; endmodule",
        "module m(input clk, input a, output reg y); initial y = 0; always @(posedge clk) y <= a; endmodule",
    )
    ok2, _, _ = check_e10_comb_initial(seq_ok)
    assert ok2


def test_e11_sv_nonstandard_ops() -> None:
    """代码中出现 ++/-- 应拦截；注释或字符串中的 ++ 应放行。"""
    bad = _make_rec(
        "module m(input [3:0] a, output reg [3:0] y); integer i; always @(*) begin y = 0; for (i=0;i<4;i=i+1) if (a[i:0]) y = y + 1; end endmodule",
        "module m(input [3:0] a, output reg [3:0] y); integer i; always @(*) begin y = 0; for (i=0;i<4;i=i+1) if (a[i]) y++; end endmodule",
    )
    ok, rid, _ = check_e11_sv_nonstandard_ops(bad)
    assert not ok and rid == "E11_sv_nonstandard_ops"

    good = _make_rec(
        "module m(input a, output y); assign y = ~a; endmodule",
        "module m(input a, output y); // a++ comment\nassign y = a; endmodule",
    )
    ok2, _, _ = check_e11_sv_nonstandard_ops(good)
    assert ok2


def test_e12_literal_overflow() -> None:
    """十进制字面量超过位宽上限（如 2'd10）应拦截；合法十进制与二进制应放行。"""
    bad = _make_rec(
        "module m(input [1:0] a, output y); assign y = (a == 2'd1); endmodule",
        "module m(input [1:0] a, output y); assign y = (a == 2'd10); endmodule",
    )
    ok, rid, _ = check_e12_literal_overflow(bad)
    assert not ok and rid == "E12_literal_overflow"

    good = _make_rec(
        "module m(input [1:0] a, output y); assign y = (a == 2'd1); endmodule",
        "module m(input [1:0] a, output y); assign y = (a == 2'd3) || (a == 2'b10); endmodule",
    )
    ok2, _, _ = check_e12_literal_overflow(good)
    assert ok2


def test_e13_incomplete_comb_sens() -> None:
    """显式组合敏感列表漏读信号应拦截；完整敏感列表、@(*)、带空格字面量与常量应放行。"""
    bad = _make_rec(
        "module m(input a, input b, input en, output reg y); always @(a) y = en ? b : a; endmodule",
        "module m(input a, input b, input en, output reg y); always @(a or b) y = en ? b : a; endmodule",
    )
    ok, rid, reason = check_e13_incomplete_comb_sens(bad)
    assert not ok and rid == "E13_incomplete_comb_sens" and "en" in reason

    good_complete = _make_rec(
        "module m(input [2:0] state, output reg out); localparam S6 = 3'd6; always @(state) if (state == S6) out = 1; endmodule",
        "module m(input [2:0] state, output reg out); localparam S6 = 3'd6; always @(state) if (state == S6) out = 1; else out = 0; endmodule",
    )
    assert check_e13_incomplete_comb_sens(good_complete)[0]

    good_spaced_lit = _make_rec(
        "module m(input [2:0] op, input a, output reg y); always @(op or a) case(op) 3'b 000: y = a; default: y = 0; endcase endmodule",
        "module m(input [2:0] op, input a, output reg y); always @(op or a) case(op) 3'b 001: y = a; default: y = 0; endcase endmodule",
    )
    assert check_e13_incomplete_comb_sens(good_spaced_lit)[0]


def test_strip_oj_hint() -> None:
    """剥离尾部 OJ Hint 评分提示并保留前部标准报错文本。"""
    raw = (
        "Wrong answer:We got 'avg:0' when we expected 'avg:21'. Total valid output(s): 100. \n"
        "Hint: avg信号依赖有问题,score:150\navg信号有误,score:50"
    )
    cleaned, changed = strip_oj_hint(raw)
    assert changed is True
    assert cleaned == "Wrong answer:We got 'avg:0' when we expected 'avg:21'. Total valid output(s): 100."

    plain = "Wrong answer:We got '0' when we expected '1'. Total valid output(s): 10."
    cleaned2, changed2 = strip_oj_hint(plain)
    assert changed2 is False and cleaned2 == plain


def test_loho_mechanical_side_effect_revert() -> None:
    """LOHO 误删 wire 声明或还原废弃 reg 声明时应触发回退；纯 timescale 变动不应触发。"""
    rec_wire = _make_rec(
        fail_code='module m(input [7:0] c, output y); wire ifd = (c == "8\'d0"); assign y = ifd; endmodule',
        ac_code='module m(input [7:0] c, output y); assign ifd = (c == "0"); assign y = ifd; endmodule',
        ac_code_orig='module m(input [7:0] c, output y); wire ifd; assign ifd = (c == "0"); assign y = ifd; endmodule',
        v2_s2_meta={"loho_removed_hunks": 1, "orig_merged_hunks": 1, "orig_raw_hunks": 2},
    )
    assert detect_loho_mechanical_side_effect(rec_wire) == "loho_deleted_wire_decl"
    kept, refined, trace = refine_single_record(rec_wire)
    assert kept and refined is not None and trace["loho_reverted"] is True
    assert "wire ifd;" in refined["ac_code"]

    rec_dead = _make_rec(
        fail_code="module m(input clk, input a, output y);\nreg d;\nalways @(posedge clk) d <= a;\nassign y = d;\nendmodule",
        ac_code="module m(input clk, input a, output y);\nreg d;\nalways @(posedge clk) d <= a;\nassign y = a;\nendmodule",
        ac_code_orig="module m(input clk, input a, output y);\nassign y = a;\nendmodule",
        v2_s2_meta={"loho_removed_hunks": 2, "orig_merged_hunks": 2, "orig_raw_hunks": 2},
    )
    assert detect_loho_mechanical_side_effect(rec_dead) == "loho_restored_dead_decl"
    kept2, refined2, trace2 = refine_single_record(rec_dead)
    assert kept2 and refined2 is not None and trace2["loho_reverted"] is True
    assert "reg d;" not in refined2["ac_code"]

    rec_timescale = _make_rec(
        fail_code="`timescale 1ns/1ps\nmodule m(input a, output y); assign y = ~a; endmodule",
        ac_code="`timescale 1ns/1ps\nmodule m(input a, output y); assign y = a; endmodule",
        ac_code_orig="module m(input a, output y); assign y = a; endmodule",
        v2_s2_meta={"loho_removed_hunks": 1, "orig_merged_hunks": 2, "orig_raw_hunks": 2},
    )
    assert detect_loho_mechanical_side_effect(rec_timescale) is None


def test_alignment_with_40_human_judgments() -> None:
    """若本地存在 40 条人工审查数据，验证 30 条 Pass 零误杀，且 M1–M3 及 LOHO 机械副作用均被准确处理。"""
    jud_path = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4/judgments.json"
    corpus_path = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4/corpus.json"
    if not jud_path.exists() or not corpus_path.exists():
        pytest.skip("本地审查数据不存在，跳过对齐核验")

    juds = json.loads(jud_path.read_text(encoding="utf-8"))
    corpus = {r["id"]: r for r in json.loads(corpus_path.read_text(encoding="utf-8"))}

    for rid, info in juds.items():
        rec = corpus[rid]
        kept, _, trace = refine_single_record(rec)
        if info["label"] == "pass":
            assert kept, f"人工 PASS 样本被误删：{rid} -> {trace}"

    # 确认 5 条规则可拦 fail 均被筛除
    for rid in [
        "verilog_32_26339_26396",
        "verilog_326_188782_189064",
        "verilog_1144_726386_726488",
        "verilog_401_515667_515689",
        "verilog_1173_889020_889081",
    ]:
        kept, _, _ = refine_single_record(corpus[rid])
        assert not kept, f"规则应筛除的 FAIL 样本漏过：{rid}"

    # 确认 2 条 LOHO 机械副作用 fail 均被无损回退修复
    for rid in ["verilog_1469_999973_999982", "verilog_396_357600_357638"]:
        kept, refined, trace = refine_single_record(corpus[rid])
        assert kept and trace["loho_reverted"] and refined is not None
        assert evaluate_record_v2(refined)["passed"]
