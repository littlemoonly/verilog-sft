#!/usr/bin/env python3
"""V2 第二步（两层补丁清理与 LOHO 逐块试删）的自动化单元测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from exec.verilog_judge import JudgeResult  # noqa: E402
from v2_step2_loho import (  # noqa: E402
    build_static_clean_candidates,
    extract_raw_hunks,
    has_unbalanced_block_comment,
    merge_hunks,
    process_one_record_core,
    run_loho_prune,
    run_static_clean,
    run_step2_loho,
)


def _pass_res() -> JudgeResult:
    """构造一个通过的模拟判题结果。"""
    return JudgeResult(passed=True, error_type="PASS", tc_result=0, tc_id=1, verified_tcs=1)


def _fail_res(error_type: str = "WA") -> JudgeResult:
    """构造一个失败的模拟判题结果。"""
    return JudgeResult(passed=False, error_type=error_type, tc_result=1, tc_id=1, verified_tcs=1)


def _make_record(
    fail_code: str,
    ac_code: str,
    *,
    pair_id: str = "verilog_test_1",
    problem_id: int = 1,
    error_type: str = "WA",
) -> dict[str, Any]:
    """构造最小测试样本记录。"""
    return {
        "pair_id": pair_id,
        "domain": "verilog",
        "problem_id": problem_id,
        "user_hash": "u_test",
        "error_type": error_type,
        "fail_testcase_id": 1,
        "fail_comment": "Wrong answer.",
        "fail_code": fail_code,
        "ac_code": ac_code,
        "s2_meta": {"suspect_hardcode": False},
    }


# ---------------------------------------------------------------------------
# 1. Layer 1 静态清理：纯注释/空行/缩进还原 + // 注释化删除行 + 跨块保护
# ---------------------------------------------------------------------------


def test_static_clean_reverts_pure_noise_and_strips_commented_out_lines() -> None:
    """验证整块纯注释/空行/缩进会被还原，块内 // 注释化旧代码行会被干净删除。"""
    fail_code = (
        "module top(input a, input b, output reg y);\n"
        "    // old comment\n"
        "    always @(*) begin\n"
        "        y = a & b;\n"
        "        y = a ^ b;\n"
        "    end\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input a, input b, output reg y);\n"
        "    // modified pure comment\n"
        "\n"
        "    always @(*) begin\n"
        "        y = a | b;\n"
        "        //y=a^b;\n"
        "    end\n"
        "endmodule\n"
    )
    cand = build_static_clean_candidates(fail_code, ac_code)
    assert cand["pure_noise_hunks"] == 1
    assert cand["commented_out_lines"] == 1
    assert cand["skipped_block_comment_hunks"] == 0
    # 纯注释与空行改动已还原为 fail_code 的原文
    assert "// old comment" in cand["full_clean_code"]
    assert "// modified pure comment" not in cand["full_clean_code"]
    # //y=a^b;（带空格微调）已被识别为注释化删除行并彻底删掉
    assert "//y=a^b;" not in cand["full_clean_code"]
    assert "y = a | b;" in cand["full_clean_code"]
    # 原本的换行结尾保持不变
    assert cand["full_clean_code"].endswith("\n")


def test_static_clean_preserves_existing_comment_line() -> None:
    """验证原本在 fail_code 中就是注释的行不会被误删。"""
    fail_code = (
        "module top(input a, output reg y);\n"
        "    always @(*) begin\n"
        "        // y = 0;\n"
        "        y = 0;\n"
        "    end\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input a, output reg y);\n"
        "    always @(*) begin\n"
        "        // y = 0;\n"
        "        y = a;\n"
        "    end\n"
        "endmodule\n"
    )
    cand = build_static_clean_candidates(fail_code, ac_code)
    assert cand["commented_out_lines"] == 0
    assert cand["full_clean_code"] == ac_code


def test_static_clean_skips_unbalanced_cross_hunk_block_comments() -> None:
    """验证跨 hunk 未闭合的 /* 或 */ 会被安全跳过，不会破坏外部块注释语法。"""
    assert has_unbalanced_block_comment(["/* open comment"]) is True
    assert has_unbalanced_block_comment(["close comment */"]) is True
    assert has_unbalanced_block_comment(['$display("/* not comment");']) is False
    assert has_unbalanced_block_comment(["/* balanced */"]) is False

    fail_code = (
        "module top(input a, output y);\n"
        "    assign y = a;\n"
        "    wire t = 1'b0;\n"
        "    wire u = 1'b1;\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input a, output y);\n"
        "    assign y = ~a;\n"
        "    /* wire t = 1'b0;\n"
        "    wire u = 1'b1; */\n"
        "endmodule\n"
    )
    # 构造两个分开的未闭合块注释 hunk
    fail_split = (
        "module top(input a, output y);\n"
        "    assign y = a;\n"
        "    wire k = 1'b0;\n"
        "    wire m = 1'b1;\n"
        "    wire n = 1'b0;\n"
        "endmodule\n"
    )
    ac_split = (
        "module top(input a, output y);\n"
        "    assign y = ~a;\n"
        "    /* wire k = 1'b0;\n"
        "    wire m = 1'b1;\n"
        "    wire n = 1'b0; */\n"
        "endmodule\n"
    )
    cand = build_static_clean_candidates(fail_split, ac_split)
    assert cand["skipped_block_comment_hunks"] == 2
    assert cand["full_clean_code"] == ac_split


def test_static_clean_fallback_stages_when_sim_fails() -> None:
    """验证静态清理后仿真失败时的两级回退：先回退注释化删除行，仍失败则全部回退。"""
    fail_code = (
        "module top(input a, output reg y);\n"
        "    // c1\n"
        "    always @(*) begin\n"
        "        y = 1'b0;\n"
        "        y = 1'b1;\n"
        "    end\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input a, output reg y);\n"
        "    // c2\n"
        "    always @(*) begin\n"
        "        y = a;\n"
        "        // y = 1'b1;\n"
        "    end\n"
        "endmodule\n"
    )
    rec = _make_record(fail_code, ac_code)

    # 场景 A：删掉注释化删除行后仿真失败，但仅做纯注释还原时仿真通过 -> fallback_drop_comment_out
    def judge_only_pure_pass(code: str) -> JudgeResult:
        if "// y = 1'b1;" in code:
            return _pass_res()
        return _fail_res("WA")

    res_a = run_static_clean(fail_code, ac_code, rec, judge_only_pure_pass)
    assert res_a["status"] == "fallback_drop_comment_out"
    assert res_a["pure_noise_hunks_reverted"] == 1
    assert res_a["commented_out_lines_removed"] == 0
    assert res_a["sim_runs"] == 2
    assert "// c1" in res_a["ac_clean"]
    assert "// y = 1'b1;" in res_a["ac_clean"]

    # 场景 B：两级候选均不通过 -> reverted_all，恢复原 ac_code
    res_b = run_static_clean(fail_code, ac_code, rec, lambda _: _fail_res("WA"))
    assert res_b["status"] == "reverted_all"
    assert res_b["ac_clean"] == ac_code
    assert res_b["sim_runs"] == 2


# ---------------------------------------------------------------------------
# 2. Layer 2 LOHO 逐块试删：多轮联动收敛 + E04–E09 防还原护栏
# ---------------------------------------------------------------------------


def test_loho_multi_round_convergence() -> None:
    """验证 LOHO 多轮不动点收敛：第 1 轮撤掉多余赋值，第 2 轮联动撤掉已无用的辅助变量声明。"""
    fail_code = (
        "module top(input a, output reg y);\n"
        "    reg unused_orig;\n"
        "    wire w1 = 1'b0;\n"
        "    wire w2 = 1'b0;\n"
        "    wire w3 = 1'b0;\n"
        "    always @(*) begin\n"
        "        y = ~a;\n"
        "    end\n"
        "    wire w4 = 1'b0;\n"
        "    wire w5 = 1'b0;\n"
        "    wire w6 = 1'b0;\n"
        "    wire extra_end = 1'b0;\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input a, output reg y);\n"
        "    reg helper;\n"
        "    wire w1 = 1'b0;\n"
        "    wire w2 = 1'b0;\n"
        "    wire w3 = 1'b0;\n"
        "    always @(*) begin\n"
        "        y = a;\n"
        "    end\n"
        "    wire w4 = 1'b0;\n"
        "    wire w5 = 1'b0;\n"
        "    wire w6 = 1'b0;\n"
        "    wire extra_end = helper;\n"
        "endmodule\n"
    )
    rec = _make_record(fail_code, ac_code)

    # 模拟依赖关系：
    # 1) 必须保留 "y = a;" 才能 PASS；
    # 2) 只要还有 "extra_end = helper;"，就必须保留 "reg helper;" 否则 CE；
    # 3) 撤掉 "extra_end = helper;" 之后，"reg helper;" 也不再被引用，第二轮可一并撤掉！
    def judge_dep(code: str) -> JudgeResult:
        if "extra_end = helper;" in code and "reg helper;" not in code:
            return _fail_res("CE")
        if "y = a;" in code:
            return _pass_res()
        return _fail_res("WA")

    l_res = run_loho_prune(fail_code, ac_code, rec, judge_dep)
    assert l_res["status"] == "ok"
    assert l_res["loho_removed_hunks"] == 2
    assert l_res["loho_rounds"] >= 2
    assert "reg unused_orig;" in l_res["ac_pruned"]
    assert "wire extra_end = 1'b0;" in l_res["ac_pruned"]
    assert "y = a;" in l_res["ac_pruned"]


def test_loho_guard_blocks_restoring_debug_or_blocking_assignment() -> None:
    """验证 E04–E09 护栏会拦截 LOHO 把 fail_code 中的 $display 或时序阻塞赋值还原回 ac。"""
    fail_code = (
        "module top(input clk, input d, output reg q);\n"
        "    always @(posedge clk) begin\n"
        "        $display(\"debug=%b\", d);\n"
        "        q <= ~d;\n"
        "    end\n"
        "endmodule\n"
    )
    # 留出 3 行间隔使其成为两个独立 hunk：hunk 1 删 $display，hunk 2 修 q <= d
    fail_code = (
        "module top(input clk, input d, output reg q);\n"
        "    reg p;\n"
        "    always @(posedge clk) begin\n"
        "        $display(\"debug=%b\", d);\n"
        "        p <= d;\n"
        "        p <= p;\n"
        "        p <= d;\n"
        "        q <= ~d;\n"
        "    end\n"
        "endmodule\n"
    )
    ac_code = (
        "module top(input clk, input d, output reg q);\n"
        "    reg p;\n"
        "    always @(posedge clk) begin\n"
        "        p <= d;\n"
        "        p <= p;\n"
        "        p <= d;\n"
        "        q <= d;\n"
        "    end\n"
        "endmodule\n"
    )
    rec = _make_record(fail_code, ac_code)

    sim_called_with_display = False

    def judge_allow_display(code: str) -> JudgeResult:
        nonlocal sim_called_with_display
        if "$display" in code:
            sim_called_with_display = True
        return _pass_res() if "q <= d;" in code else _fail_res("WA")

    l_res = run_loho_prune(fail_code, ac_code, rec, judge_allow_display)
    assert l_res["status"] == "ok"
    assert l_res["loho_guard_blocked"] >= 1
    assert "E09_ac_debug_or_hardcode" in l_res["loho_guard_rules"]
    assert "$display" not in l_res["ac_pruned"]
    # 被护栏直接拦截，甚至不会浪费仿真时间去跑带 $display 的候选代码
    assert sim_called_with_display is False


# ---------------------------------------------------------------------------
# 3. Hunk 合并、上限丢弃与最终核对（含 --verify-all）
# ---------------------------------------------------------------------------


def test_merge_hunks_gap2_and_final_checks() -> None:
    """验证相邻 <=2 行合并口径：隔 2 行的两处小改合并为 1 个逻辑块；>6 块直接丢弃；>3 块丢弃。"""
    fail_lines = [f"wire w{i} = 1'b0;" for i in range(20)]
    ac_lines = list(fail_lines)
    # 改第 2 行与第 5 行（中间隔 3, 4 共 2 行）-> 合并后应为 1 个 hunk
    ac_lines[2] = "wire w2 = 1'b1;"
    ac_lines[5] = "wire w5 = 1'b1;"
    raw = extract_raw_hunks(fail_lines, ac_lines)
    merged = merge_hunks(raw, max_gap=2)
    assert len(raw) == 2
    assert len(merged) == 1

    # 超过 6 个独立逻辑块 -> 直接丢弃（0 次仿真）
    fail_gt6 = ["module top(output y);"] + [f"wire s{i} = 1'b0;" for i in range(40)] + ["assign y = s0;", "endmodule"]
    ac_gt6 = list(fail_gt6)
    for idx in (1, 6, 11, 16, 21, 26, 31):
        ac_gt6[idx] = f"wire s{idx - 1} = 1'b1;"
    rec_gt6 = _make_record("\n".join(fail_gt6) + "\n", "\n".join(ac_gt6) + "\n")
    sim_count = 0

    def counting_judge(_: str) -> JudgeResult:
        nonlocal sim_count
        sim_count += 1
        return _pass_res()

    res_gt6 = process_one_record_core(rec_gt6, judge_all_fn=counting_judge)
    assert res_gt6["status"] == "drop"
    assert res_gt6["drop_reason"] == "too_many_hunks_gt6"
    assert sim_count == 0

    # 4 个全部必要的独立逻辑块 -> LOHO 无法删掉任意一块 -> 最终核对 final_hunks_gt3 丢弃
    ac_4 = list(fail_gt6)
    for idx in (1, 6, 11, 16):
        ac_4[idx] = f"wire s{idx - 1} = 1'b1;"
    rec_4 = _make_record("\n".join(fail_gt6) + "\n", "\n".join(ac_4) + "\n")
    res_4 = process_one_record_core(rec_4, judge_all_fn=lambda _: _fail_res("WA"))
    assert res_4["status"] == "drop"
    assert res_4["drop_reason"] == "final_hunks_gt3"
    assert res_4["meta"]["loho_attempted"] is True
    assert res_4["meta"]["final_hunks"] == 4


def test_single_hunk_unmodified_skip_and_verify_all_mode() -> None:
    """验证 1-hunk 未改动样本默认不触发仿真，开启 verify_all 后执行双端复核。"""
    fail_code = "module top(input a, output y);\n    assign y = ~a;\nendmodule\n"
    ac_code = "module top(input a, output y);\n    assign y = a;\nendmodule\n"
    rec = _make_record(fail_code, ac_code, error_type="WA")

    # 默认模式：0 次仿真，不写 ac_code_orig
    calls_all = 0
    calls_fail = 0

    def j_all(_: str) -> JudgeResult:
        nonlocal calls_all
        calls_all += 1
        return _pass_res()

    def j_fail(_: str) -> JudgeResult:
        nonlocal calls_fail
        calls_fail += 1
        return _fail_res("WA")

    res_default = process_one_record_core(
        rec, judge_all_fn=j_all, judge_fail_tc_fn=j_fail, verify_all=False
    )
    assert res_default["status"] == "keep"
    assert calls_all == 0 and calls_fail == 0
    assert "ac_code_orig" not in res_default["rec"]
    assert res_default["meta"]["ac_modified"] is False

    # --verify-all 模式：ac_pruned 与 fail_code 各跑 1 次
    res_verify = process_one_record_core(
        rec, judge_all_fn=j_all, judge_fail_tc_fn=j_fail, verify_all=True
    )
    assert res_verify["status"] == "keep"
    assert calls_all == 1 and calls_fail == 1

    # --verify-all 下 fail_code 错误类型不匹配 -> fail_repro_mismatch 丢弃
    res_mismatch = process_one_record_core(
        rec,
        judge_all_fn=lambda _: _pass_res(),
        judge_fail_tc_fn=lambda _: _fail_res("CE"),
        verify_all=True,
    )
    assert res_mismatch["status"] == "drop"
    assert res_mismatch["drop_reason"] == "fail_repro_mismatch"


# ---------------------------------------------------------------------------
# 4. 真实 iverilog + 断点续跑端到端测试（依赖本地数据与 iverilog）
# ---------------------------------------------------------------------------


def test_end_to_end_real_samples_and_resume(tmp_path: Path) -> None:
    """使用真实官方测试点与 iverilog 端到端验证清理、JSON 统计输出与断点续跑一致性。"""
    src_jsonl = REPO_ROOT / "data/cleaned/cache/v2_s1_code_eval.jsonl"
    if not src_jsonl.exists():
        pytest.skip("缺少本地 v2_s1_code_eval.jsonl，跳过端到端测试")

    # 取前 6 条真实样本写入临时输入
    mini_in = tmp_path / "mini_in.jsonl"
    lines: list[str] = []
    with src_jsonl.open("r", encoding="utf-8") as f:
        for _ in range(6):
            ln = f.readline()
            if ln:
                lines.append(ln)
    mini_in.write_text("".join(lines), encoding="utf-8")

    out_jsonl = tmp_path / "out.jsonl"
    audit_json = tmp_path / "step2.json"
    ckpt_jsonl = tmp_path / "ckpt.jsonl"

    # 第一次运行：写入断点与正式输出（不生成 .md）
    summary1 = run_step2_loho(
        input_path=mini_in,
        output_path=out_jsonl,
        audit_json_path=audit_json,
        ckpt_path=ckpt_jsonl,
        workers=2,
        verify_all=True,
        resume=False,
    )
    assert summary1["entered"] == 6
    assert summary1["kept"] + summary1["dropped"] == 6
    assert audit_json.exists()
    assert not (tmp_path / "step2.md").exists()
    assert ckpt_jsonl.exists()

    # 第二次运行开启 --resume：应 100% 命中缓存（0 新增仿真）且输出完全一致
    out_jsonl2 = tmp_path / "out2.jsonl"
    audit_json2 = tmp_path / "step2_resume.json"
    summary2 = run_step2_loho(
        input_path=mini_in,
        output_path=out_jsonl2,
        audit_json_path=audit_json2,
        ckpt_path=ckpt_jsonl,
        workers=2,
        verify_all=True,
        resume=True,
    )
    assert summary2["kept"] == summary1["kept"]
    assert summary2["dropped"] == summary1["dropped"]
    assert out_jsonl.read_text(encoding="utf-8") == out_jsonl2.read_text(encoding="utf-8")

    # 校验 JSON 统计结构完整
    report = json.loads(audit_json.read_text(encoding="utf-8"))
    assert report["step"] == "v2_step2_loho"
    assert "static_clean_stats" in report
    assert "loho_stats" in report
    assert "final_hunk_dist" in report
