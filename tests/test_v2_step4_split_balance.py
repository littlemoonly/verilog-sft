"""V2 流水线第四步（按学年防泄漏切分，无降采样）的自动化测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from v2_step4_split_balance import (  # noqa: E402
    expand_seen_pids_with_leakage_groups,
    remove_cross_split_similar_train,
    remove_cross_year_overlapping_users,
    run_step4_pipeline,
    split_by_academic_year,
)


def _make_rec(
    pair_id: str,
    *,
    problem_id: int = 100,
    user_hash: str = "u1",
    error_type: str = "WA",
    year: int = 2023,
    fail_code: str = "module m(input a, output b); assign b = a; endmodule\n",
    ac_code: str = "module m(input a, output b); assign b = ~a; endmodule\n",
) -> dict[str, Any]:
    """构造最小化第四步测试样本。"""
    ts = f"{year}-10-01T12:00:00+08:00"
    return {
        "pair_id": pair_id,
        "problem_id": problem_id,
        "user_hash": user_hash,
        "error_type": error_type,
        "fail_submitted_at": ts,
        "ac_submitted_at": ts,
        "fail_code": fail_code,
        "ac_code": ac_code,
    }


def test_academic_year_split_and_user_earlier_year_first() -> None:
    """验证按学年切分与跨年重合学生的早年优先剔除（三集学生严格零交集）。"""
    records = [
        _make_rec("tr_1", user_hash="u_tr_only", year=2022),
        _make_rec("tr_2", user_hash="u_both_tr_dev", year=2024),
        _make_rec("tr_3", user_hash="u_all_three", year=2023),
        _make_rec("dv_1", user_hash="u_dev_only", year=2025),
        _make_rec("dv_2", user_hash="u_both_tr_dev", year=2025),
        _make_rec("dv_3", user_hash="u_both_dev_te", year=2025),
        _make_rec("dv_4", user_hash="u_all_three", year=2025),
        _make_rec("te_1", user_hash="u_te_only", year=2026),
        _make_rec("te_2", user_hash="u_both_dev_te", year=2026),
        _make_rec("te_3", user_hash="u_all_three", year=2026),
    ]
    tr_raw, dv_raw, te_raw, meta = split_by_academic_year(records)
    assert meta["raw_counts"] == {"train": 3, "dev": 4, "test": 3}

    tr_out, dv_out, te_out, dropped, stats = remove_cross_year_overlapping_users(
        tr_raw, dv_raw, te_raw
    )
    assert [r["pair_id"] for r in tr_out] == ["tr_1", "tr_2", "tr_3"]
    assert [r["pair_id"] for r in dv_out] == ["dv_1", "dv_3"]
    assert [r["pair_id"] for r in te_out] == ["te_1"]
    assert stats["total_dropped_rows"] == 4

    dropped_map = {d["pair_id"]: d["drop_reason"] for d in dropped}
    assert dropped_map["dv_2"] == "cross_year_user_overlap_train"
    assert dropped_map["dv_4"] == "cross_year_user_overlap_train"
    assert dropped_map["te_2"] == "cross_year_user_overlap_dev"
    assert dropped_map["te_3"] == "cross_year_user_overlap_train"

    tr_u = {r["user_hash"] for r in tr_out}
    dv_u = {r["user_hash"] for r in dv_out}
    te_u = {r["user_hash"] for r in te_out}
    assert not (tr_u & dv_u) and not (tr_u & te_u) and not (dv_u & te_u)


def test_sister_group_expansion_marks_sister_problem_as_seen() -> None:
    """验证若姊妹题组任一成员在 train 出现，同组另一题在评测集会被标为 seen 而非 unseen。"""
    groups = [
        {"leakage_group_id": "L01", "domain": "verilog", "canonical_pids": [27, 102], "reason": "ALU"},
        {"leakage_group_id": "L02", "domain": "verilog", "canonical_pids": [145, 277], "reason": "FSM"},
    ]
    expanded, triggered = expand_seen_pids_with_leakage_groups({27, 500}, groups)
    assert 102 in expanded
    assert 145 not in expanded and 277 not in expanded
    assert len(triggered) == 1
    assert triggered[0]["added_as_seen"] == [102]


def test_cross_split_similarity_drops_only_train_keeps_dev_test() -> None:
    """验证跨集 5-gram Jaccard >= 0.80 仅删除 train 侧样本，dev 与 test 互不删除但计入审计。"""
    shared_code = (
        "module alu(input [3:0] a, input [3:0] b, input [1:0] op, output reg [3:0] y);\n"
        "  always @(*) begin\n"
        "    case(op)\n"
        "      2'b00: y = a + b;\n"
        "      2'b01: y = a - b;\n"
        "      2'b10: y = a & b;\n"
        "      default: y = a | b;\n"
        "    endcase\n"
        "  end\n"
        "endmodule\n"
    )
    distinct_code = (
        "module fsm(input clk, input rst, input in, output reg out);\n"
        "  reg [1:0] state;\n"
        "  always @(posedge clk) begin\n"
        "    if (rst) state <= 2'b00;\n"
        "    else state <= {state[0], in};\n"
        "  end\n"
        "  always @(*) out = (state == 2'b11);\n"
        "endmodule\n"
    )
    tr_pool = [
        _make_rec("tr_dup", problem_id=27, user_hash="u1", year=2023, fail_code=shared_code),
        _make_rec("tr_ok", problem_id=99, user_hash="u2", year=2023, fail_code=distinct_code),
    ]
    dv_clean = [
        _make_rec("dv_1", problem_id=27, user_hash="u3", year=2025, fail_code=shared_code),
    ]
    te_clean = [
        _make_rec("te_1", problem_id=27, user_hash="u4", year=2026, fail_code=shared_code),
    ]

    tr_clean, dropped, stats = remove_cross_split_similar_train(
        tr_pool, dv_clean, te_clean, sim_threshold=0.80
    )
    assert [r["pair_id"] for r in tr_clean] == ["tr_ok"]
    assert [d["pair_id"] for d in dropped] == ["tr_dup"]
    assert stats["train_dropped_rows"] == 1
    assert stats["dev_test_high_sim_pairs_audit_only"] == 1


def test_end_to_end_pipeline_no_downsampling_and_zero_leakage(tmp_path: Path) -> None:
    """端到端验证第四步流水线（无降采样）输出文件、标签归属与零泄漏断言。"""
    def _code(tag: str) -> str:
        return (
            f"module mod_{tag}(input clk, input [7:0] d_{tag}, output reg [7:0] q_{tag});\n"
            f"  always @(posedge clk) q_{tag} <= d_{tag} + 8'd1;\n"
            f"endmodule\n"
        )

    rows = [
        _make_rec("p_tr1", problem_id=10, user_hash="u1", year=2022, fail_code=_code("a1"), ac_code=_code("a1x")),
        _make_rec("p_tr2", problem_id=27, user_hash="u2", year=2024, fail_code=_code("a2"), ac_code=_code("a2x")),
        _make_rec("p_tr3", problem_id=10, user_hash="u8", year=2023, fail_code=_code("a3"), ac_code=_code("a3x")),
        _make_rec("p_dv_seen", problem_id=10, user_hash="u3", year=2025, fail_code=_code("b1"), ac_code=_code("b1x")),
        # pid=102 是 pid=27 的姊妹题，即便 102 未在 train 出现，也应被标为 seen
        _make_rec("p_dv_sister", problem_id=102, user_hash="u4", year=2025, fail_code=_code("b2"), ac_code=_code("b2x")),
        _make_rec("p_dv_unseen", problem_id=1500, user_hash="u5", year=2025, fail_code=_code("b3"), ac_code=_code("b3x")),
        # 重合学生应被剔除
        _make_rec("p_dv_overlap", problem_id=10, user_hash="u1", year=2025, fail_code=_code("b4"), ac_code=_code("b4x")),
        _make_rec("p_te_seen", problem_id=10, user_hash="u6", year=2026, fail_code=_code("c1"), ac_code=_code("c1x")),
        _make_rec("p_te_unseen", problem_id=1600, user_hash="u7", year=2026, fail_code=_code("c2"), ac_code=_code("c2x")),
    ]

    in_file = tmp_path / "s3.jsonl"
    in_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    dedup_map = tmp_path / "dedup_map.json"
    dedup_map.write_text(
        json.dumps(
            {"leakage_groups": [{"leakage_group_id": "L01", "domain": "verilog", "canonical_pids": ["27", "102"]}]}
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "s4.jsonl"
    manifest_file = tmp_path / "manifest.json"
    audit_file = tmp_path / "audit.json"

    audit = run_step4_pipeline(
        input_path=in_file,
        output_path=out_file,
        manifest_path=manifest_file,
        audit_path=audit_file,
        dedup_map_path=dedup_map,
        problems_path=tmp_path / "missing_problems.json",
    )

    assert audit["verification"]["all_checks_passed"] is True
    assert audit["verification"]["train_downsampling_enabled"] is False
    assert audit["funnel"]["final_kept"] == {
        "total": 8,
        "train": 3,
        "dev": 3,
        "dev_seen": 2,
        "dev_unseen": 1,
        "test": 2,
        "test_seen": 1,
        "test_unseen": 1,
    }

    out_rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r["pair_id"]: r for r in out_rows}
    assert by_id["p_dv_sister"]["eval_subset"] == "seen"
    assert by_id["p_dv_unseen"]["eval_subset"] == "unseen"
    assert by_id["p_te_unseen"]["eval_subset"] == "unseen"
    assert "p_dv_overlap" not in by_id

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["counts"]["dropped_total"] == 1
    assert len(manifest["records"]) == len(rows)
