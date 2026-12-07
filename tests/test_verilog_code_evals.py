#!/usr/bin/env python3
"""第一轮自动过滤规则（E01–E09）自动化测试套件。

包含两部分：
  1. 38 条前期人工确认参考样本（来自 annotations.json）的逐条预期验收测试；
  2. 覆盖 E01–E09 正负例与关键 Verilog 边界惯用法的单元测试（避免误删合法写法）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evals.verilog_code_evals import (  # noqa: E402
    ALL_RULES,
    check_e01_empty_feedback,
    check_e02_zero_sem_diff,
    check_e03_edit_budget,
    check_e04_nonsynth_ops,
    check_e05_seq_blocking,
    check_e06_comb_nonblocking,
    check_e07_multi_driver,
    check_e08_assign_self_loop,
    check_e09_ac_debug_or_hardcode,
    evaluate_record,
)

ANNOTATIONS_PATH = (
    REPO_ROOT / "data/cleaned/audit/error_discovery_s2_kept/annotations.json"
)
S2_DATA_PATH = REPO_ROOT / "data/cleaned/cache/s2_exec_verified.jsonl"


# ---------------------------------------------------------------------------
# 38 条人工参考样本的预期结果表
# 格式：pair_id -> (expected_passed, expected_failed_rules_subset)
# 说明：
#   - expected_passed=True  时，要求全部 9 条规则均通过（failed_rules == []）；
#   - expected_passed=False 时，要求至少命中预期核心规则（允许同时命中多条并存问题）。
# ---------------------------------------------------------------------------
EXPECTED_38_SAMPLES: dict[str, tuple[bool, set[str]]] = {
    # --- 应通过第一轮硬过滤的 11 条样本 ---
    # 6 条人工确认高质量保留（CLEAN_KEEP / 防误删红线）
    "verilog_423_582453_582492": (True, set()),     # 含正常 reset 的 initial 块
    "verilog_277_101902_102236": (True, set()),     # 341 行优质长代码
    "verilog_405_712200_712205": (True, set()),     # 截断但仍含有效信息的 CE 报错
    "verilog_1133_670606_670607": (True, set()),    # 标杆 1 行修复
    "verilog_326_188229_188421": (True, set()),     # 27 行短文件改 6 行（豁免 25% 占比）
    "verilog_397_855760_855761": (True, set()),     # 353 行优质长代码
    # 2 条仅涉及“注释代替删除”（已移至第二步静态清理处理，第一步放行）
    "verilog_510_582306_582436": (True, set()),     # 且含时序块无 default 的 case
    "verilog_425_287187_287325": (True, set()),
    # 2 条小改型同错多目标冲突（留待第三步去重消歧，第一步放行）
    "verilog_27_884500_884502": (True, set()),
    "verilog_1606_1189077_1189366": (True, set()),
    # 1 条隐蔽带病通过（删 else 靠溢出，留待第六步大模型审查，第一步代码规则不拦截）
    "verilog_270_198637_198678": (True, set()),
    # --- 应被第一轮 E01–E09 拦截的 27 条样本 ---
    "verilog_403_286868_286938": (False, {"E04_nonsynth_ops"}),
    "verilog_323_175553_175696": (False, {"E05_seq_blocking"}),
    "verilog_401_376965_377026": (False, {"E03_edit_budget"}),
    "verilog_32_200056_217044": (False, {"E01_empty_feedback", "E03_edit_budget"}),
    "verilog_335_193615_193767": (False, {"E06_comb_nonblocking", "E07_multi_driver"}),
    "verilog_1345_843977_844558": (False, {"E03_edit_budget"}),
    "verilog_1502_1038558_1038689": (False, {"E01_empty_feedback", "E03_edit_budget"}),
    "verilog_202_113223_113267": (False, {"E02_zero_sem_diff"}),
    "verilog_1508_1040001_1040060": (False, {"E08_assign_self_loop"}),
    "verilog_425_287516_287883": (False, {"E05_seq_blocking"}),
    "verilog_1508_1043854_1046221": (False, {"E03_edit_budget"}),
    "verilog_26_30366_30594": (False, {"E07_multi_driver"}),
    "verilog_334_195079_195133": (False, {"E07_multi_driver"}),
    "verilog_24_277129_277131": (False, {"E07_multi_driver"}),
    "verilog_508_416368_416731": (False, {"E07_multi_driver"}),
    "verilog_335_193494_193742": (False, {"E06_comb_nonblocking"}),
    "verilog_834_503450_503451": (False, {"E06_comb_nonblocking"}),
    "verilog_28_98637_98641": (False, {"E06_comb_nonblocking"}),
    "verilog_270_231725_231789": (False, {"E05_seq_blocking"}),
    "verilog_834_571325_571381": (False, {"E05_seq_blocking"}),
    "verilog_6_168261_168270": (False, {"E04_nonsynth_ops"}),
    "verilog_399_812900_812904": (False, {"E04_nonsynth_ops"}),
    "verilog_336_721806_721807": (False, {"E04_nonsynth_ops"}),
    "verilog_398_669831_669855": (False, {"E01_empty_feedback"}),
    "verilog_271_275223_275224": (False, {"E01_empty_feedback"}),
    "verilog_397_522015_522016": (False, {"E02_zero_sem_diff"}),
    "verilog_839_570643_570765": (False, {"E05_seq_blocking"}),
}


@pytest.fixture(scope="module")
def annotated_records() -> dict[str, dict[str, Any]]:
    """一次性加载 annotations.json 对应的 38 条原始 Verilog 记录。"""
    if not ANNOTATIONS_PATH.exists() or not S2_DATA_PATH.exists():
        pytest.skip("本地数据集或标注文件不存在，跳过真实样本验收测试")

    anns = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    unique_ids = set(a["record_id"] for a in anns)
    assert unique_ids == set(EXPECTED_38_SAMPLES.keys()), (
        f"测试预期清单与 annotations.json 不一致："
        f"缺少={unique_ids - set(EXPECTED_38_SAMPLES.keys())}, "
        f"多余={set(EXPECTED_38_SAMPLES.keys()) - unique_ids}"
    )

    records: dict[str, dict[str, Any]] = {}
    with S2_DATA_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            pid = rec.get("pair_id")
            if pid in unique_ids:
                records[pid] = rec
    assert len(records) == 38
    return records


@pytest.mark.parametrize("pair_id", sorted(EXPECTED_38_SAMPLES.keys()))
def test_38_reference_samples(
    pair_id: str, annotated_records: dict[str, dict[str, Any]]
) -> None:
    """逐条验证 38 条人工参考样本的通过/拦截结果与命中规则。"""
    rec = annotated_records[pair_id]
    expected_passed, expected_rules = EXPECTED_38_SAMPLES[pair_id]

    result = evaluate_record(rec)
    assert len(result["results"]) == len(ALL_RULES) == 9

    if expected_passed:
        assert result["passed"] is True, (
            f"{pair_id} 应通过第一轮过滤，但被误拦：{result['reasons']}"
        )
        assert result["failed_rules"] == []
    else:
        assert result["passed"] is False, f"{pair_id} 应被拦截，但却通过了过滤"
        actual_set = set(result["failed_rules"])
        assert expected_rules.issubset(actual_set), (
            f"{pair_id} 预期命中 {sorted(expected_rules)}，实际命中 {sorted(actual_set)}；"
            f"详情：{result['reasons']}"
        )


# ---------------------------------------------------------------------------
# 合成边界用例测试：验证每条规则的正负例与防误删边界
# ---------------------------------------------------------------------------


def _make_record(
    fail_code: str,
    ac_code: str,
    fail_comment: str = "Wrong answer: expected 1 got 0",
    suspect_hardcode: bool = False,
) -> dict[str, Any]:
    """构造最小化测试样本字典。"""
    return {
        "pair_id": "synthetic_test",
        "domain": "verilog",
        "fail_comment": fail_comment,
        "fail_code": fail_code,
        "ac_code": ac_code,
        "s2_meta": {"suspect_hardcode": suspect_hardcode},
    }


def test_e01_empty_feedback_boundaries() -> None:
    """E01：空洞黑名单拦截，但保留有效报错、无有效输出与 TLE。"""
    for bad in [
        "",
        "   \n\t ",
        "I give up.",
        "  i give up. ",
        "Could not parse your submission.",
        'Could not parse your submission.Possible reason: your are not using the "+" operator.',
    ]:
        passed, rid, _ = check_e01_empty_feedback(_make_record("a", "b", fail_comment=bad))
        assert not passed and rid == "E01_empty_feedback", f"应拦截：{bad!r}"

    for good in [
        "solution.v:2: syntax error\nI give up.",
        "We got no valid output.",
        "Time limit exceeded.",
        "Wrong answer:We got '0' when we expected '1'.",
    ]:
        passed, _, _ = check_e01_empty_feedback(_make_record("a", "b", fail_comment=good))
        assert passed, f"不应误拦：{good!r}"


def test_e02_zero_sem_diff_boundaries() -> None:
    """E02：仅改注释/空白判不通过，实质改 1 行代码判通过。"""
    fc = "module m(input a, output b);\n  // old comment\n  assign b = a;\nendmodule\n"
    ac_same = "module m(input a, output b);\n  /* new */\n  assign   b = a;\nendmodule\n"
    ac_diff = "module m(input a, output b);\n  assign b = ~a;\nendmodule\n"
    assert not check_e02_zero_sem_diff(_make_record(fc, ac_same))[0]
    assert check_e02_zero_sem_diff(_make_record(fc, ac_diff))[0]


def test_e03_edit_budget_boundaries() -> None:
    """E03：短文件 <=6 行豁免 25% 占比；>6 行且 >25% 拦截；>15 行无论占比均拦截。"""
    # 20 行文件改 6 行（占比 30%），因 <=6 行应豁免通过
    base20 = [f"wire w{i} = a;" for i in range(20)]
    mod6 = list(base20)
    for i in range(6):
        mod6[i] = f"wire w{i} = ~a;"
    assert check_e03_edit_budget(_make_record("\n".join(base20), "\n".join(mod6)))[0]

    # 20 行文件改 7 行（占比 35%），>6 行且 >25% 应拦截
    mod7 = list(mod6)
    mod7[6] = "wire w6 = ~a;"
    assert not check_e03_edit_budget(_make_record("\n".join(base20), "\n".join(mod7)))[0]

    # 100 行文件改 15 行（占比 15%）通过，改 16 行（占比 16%）拦截
    base100 = [f"wire w{i} = a;" for i in range(100)]
    mod15 = list(base100)
    for i in range(15):
        mod15[i] = f"wire w{i} = ~a;"
    assert check_e03_edit_budget(_make_record("\n".join(base100), "\n".join(mod15)))[0]

    mod16 = list(mod15)
    mod16[15] = "wire w15 = ~a;"
    assert not check_e03_edit_budget(_make_record("\n".join(base100), "\n".join(mod16)))[0]


def test_e04_nonsynth_ops_boundaries() -> None:
    """E04：拦截 ===、!==、#10、forever #(P/2)，但放行 `timescale、参数 #(...) 与注释内符号。"""
    bad_codes = [
        "module m(input a, output b); assign b = (a === 1'b1); endmodule",
        "module m(input a, output b); assign b = (a !== 1'b0); endmodule",
        "module m(input a, output reg b); always @(*) #1 b = a; endmodule",
        "module m; reg clk; initial forever #(PERIOD/2) clk = ~clk; endmodule",
    ]
    for code in bad_codes:
        assert not check_e04_nonsynth_ops(_make_record("x", code))[0], f"应拦截：{code}"

    good_codes = [
        "`timescale 1ns / 1ps\nmodule m #(parameter W = 8)(input [W-1:0] a, output [W-1:0] b);\n"
        "  // comment === #10\n  sub #(.MAX(3)) u0(.a(a), .b(b));\nendmodule",
        'module m(input [7:0] a, output b); assign b = (a == "===#10"); endmodule',
    ]
    for code in good_codes:
        assert check_e04_nonsynth_ops(_make_record("x", code))[0], f"不应误拦：{code}"


def test_e05_seq_blocking_boundaries() -> None:
    """E05：时序块阻塞赋值拦截（含无 begin/end 的 else 分支及拼接），豁免 for 循环变量与比较符。"""
    bad_codes = [
        "module m(input clk, d, output reg q); always @(posedge clk) q = d; endmodule",
        "module m(input clk, rst, d, output reg q); always @(posedge clk) if (rst) q <= 0; else q = d; endmodule",
        "module m(input clk, a, b, output reg x, y); always @(negedge clk) begin {x, y} = {a, b}; end endmodule",
    ]
    for code in bad_codes:
        assert not check_e05_seq_blocking(_make_record("x", code))[0], f"应拦截：{code}"

    good_codes = [
        """module m(input clk, rst, output reg [7:0] mem [0:3]);
           integer i;
           always @(posedge clk) begin
               if (rst) begin
                   for (i = 0; i < 4; i = i + 1) begin
                       mem[i] <= 8'b0;
                   end
               end
           end
        endmodule""",
        "module m(input clk, [3:0] a, b, output reg q); always @(posedge clk) if (a <= b && a == 4'd1) q <= 1; endmodule",
    ]
    for code in good_codes:
        assert check_e05_seq_blocking(_make_record("x", code))[0], f"不应误拦：{code}"


def test_e06_comb_nonblocking_boundaries() -> None:
    """E06：拦截 @(*)、@* 与显式敏感列表中的 <= 赋值，但不误判比较运算 a <= b。"""
    bad_codes = [
        "module m(input a, output reg y); always @(*) y <= a; endmodule",
        "module m(input a, output reg y); always @* begin y <= a; end endmodule",
        "module m(input a, b, output reg y); always @(a or b) y <= a & b; endmodule",
    ]
    for code in bad_codes:
        ok, _, reason = check_e06_comb_nonblocking(_make_record("x", code))
        assert not ok, f"应拦截：{code}"
        assert "@begin" not in reason, f"敏感列表解析异常：{reason}"

    good_codes = [
        "module m(input [3:0] a, b, output reg y); always @(*) if (a <= b) y = 1; else y = 0; endmodule",
        "module m(input [3:0] a, b, output reg y); always @* y = (a <= b) ? 1'b1 : 1'b0; endmodule",
        "module m(input clk, d, output reg q); always @(posedge clk) q <= d; endmodule",
    ]
    for code in good_codes:
        assert check_e06_comb_nonblocking(_make_record("x", code))[0], f"不应误拦：{code}"


def test_e07_multi_driver_boundaries() -> None:
    """E07：拦截单模块多 always 驱动及无索引 genvar always；放行 initial+always、跨模块同名、互斥常量位选与合规 generate。"""
    bad_codes = [
        """module m(input clk, rst, d, output reg q);
           always @(posedge rst) q <= 0;
           always @(posedge clk) q <= d;
        endmodule""",
        """module m(input clk, rst, [1:0] addr, [3:0] wd, output reg [3:0] mem [0:3]);
           integer i;
           always @(posedge rst) for (i = 0; i < 4; i = i + 1) mem[i] <= 0;
           always @(posedge clk) mem[addr] <= wd;
        endmodule""",
        """module m(input a, output reg y);
           genvar i;
           for (i = 0; i < 4; i = i + 1) begin
               always @(*) y = a;
           end
        endmodule""",
    ]
    for code in bad_codes:
        assert not check_e07_multi_driver(_make_record("x", code))[0], f"应拦截：{code}"

    good_codes = [
        # 合法 initial + always
        """module m(input clk, rst, d, output reg q);
           initial q = 0;
           always @(posedge clk) if (rst) q <= 0; else q <= d;
        endmodule""",
        # 跨模块同名信号 q
        """module m1(input clk, d, output reg q); always @(posedge clk) q <= d; endmodule
           module m2(input clk, d, output reg q); always @(posedge clk) q <= ~d; endmodule""",
        # 互不重叠的常量位选
        """module m(input a, b, output reg [1:0] out);
           always @(*) out[0] = a;
           always @(*) out[1] = b;
        endmodule""",
        # 合规按 genvar 索引拆分的 generate-for always
        """module roll(input [31:0] a, output reg [31:0] out);
           genvar i;
           generate
               for (i = 0; i < 8; i = i + 1) begin : g
                   always @(*) out[4*i+3 : 4*i] = a[4*i+3 : 4*i];
               end
           endgenerate
        endmodule""",
    ]
    for code in good_codes:
        assert check_e07_multi_driver(_make_record("x", code))[0], f"不应误拦：{code}"


def test_e08_assign_self_loop_boundaries() -> None:
    """E08：拦截组合自环，但放行行波进位 `assign c[1] = ... c[0]` 与串联多赋值的无环写法。"""
    bad_codes = [
        "module m(input a, output x); assign x = x + a; endmodule",
        "module m(input sel, a, output c); assign c = sel ? a : c; endmodule",
        "module m(input a, output x, y); assign x = a, y = y & x; endmodule",
        "module m(input [3:0] a, output [3:0] c); assign c[2:1] = c[1:0] & a[2:1]; endmodule",
    ]
    for code in bad_codes:
        assert not check_e08_assign_self_loop(_make_record("x", code))[0], f"应拦截：{code}"

    good_codes = [
        "module m(input [3:0] a, b, output [3:0] c); assign c[0] = 0; assign c[1] = (a[1]&b[1])|(a[1]&c[0]); endmodule",
        "module m(input [3:0] a, output [3:0] c); assign c[3:2] = c[1:0] ^ a[3:2]; endmodule",
        "module m(input a, output x, y); assign x = a, y = ~x; endmodule",
        # 抽查发现的真实边界：进制字面量 1'b0、宏 `walk_left 与递推链 sum[i]/sum[i-1] 均不应误判为自环
        "module m(input [7:0] b, output [8:0] b0); assign b0 = {1'b0, b[7:0]}; endmodule",
        "`define walk_left 2'd1\nmodule m(input [1:0] state, output walk_left); assign walk_left = (state == `walk_left); endmodule",
        "module m(input [3:0] arr [0:3], output [3:0] sum [0:3]); genvar i; generate for (i=1;i<4;i=i+1) begin : g assign sum[i] = sum[i - 1] + arr[i]; end endgenerate endmodule",
        "module m(output [7:0] reachable [0:3]); genvar stage; generate for (stage=0;stage<3;stage=stage+1) begin : g assign reachable[stage + 1] = reachable[stage] | 8'b1; end endgenerate endmodule",
    ]
    for code in good_codes:
        assert check_e08_assign_self_loop(_make_record("x", code))[0], f"不应误拦：{code}"


def test_e09_ac_debug_or_hardcode_boundaries() -> None:
    """E09：拦截疑似硬编码和 ac_code 中的调试/终止系统任务，但忽略注释与字符串中的文本。"""
    assert not check_e09_ac_debug_or_hardcode(
        _make_record("a", "b", suspect_hardcode=True)
    )[0]
    for task in ["$display", "$write", "$monitor", "$finish", "$strobe", "$stop"]:
        code = f'module m; initial {task}("ok"); endmodule'
        assert not check_e09_ac_debug_or_hardcode(_make_record("x", code))[0], task

    safe_code = 'module m(output reg [7:0] c); // $display("dbg");\n initial c = "$finish"; endmodule'
    assert check_e09_ac_debug_or_hardcode(_make_record("x", safe_code))[0]


def test_non_short_circuit_multi_failure() -> None:
    """验证 evaluate_record 全量运行不短路，同时报告所有命中的规则。"""
    rec = _make_record(
        fail_code="module m(input a, output reg b); always @(*) b = a; endmodule",
        ac_code='module m(input a, output reg b); always @(*) b <= (a === 1\'b1); initial $display("x"); endmodule',
        fail_comment="I give up.",
    )
    res = evaluate_record(rec)
    assert res["passed"] is False
    assert set(res["failed_rules"]) == {
        "E01_empty_feedback",
        "E04_nonsynth_ops",
        "E06_comb_nonblocking",
        "E09_ac_debug_or_hardcode",
    }
