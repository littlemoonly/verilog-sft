"""V2 流水线第三步（冲突处理与多层次去重）的自动化测试。"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from v2_step3_dedup import (  # noqa: E402
    build_patch_2gram_shingles,
    build_token_shingles,
    dedup_layer1_exact_conflicts,
    dedup_layer2_user_problem,
    dedup_layer3_intra_problem_near_dup,
    exact_jaccard_pairs,
    hash_token_sequence,
    jaccard_similarity,
    run_step3_pipeline,
    tokenize_verilog,
)


def _make_record(
    pair_id: str,
    *,
    problem_id: int = 100,
    user_hash: str = "u1",
    error_type: str = "WA",
    fail_code: str = "module m(input a, output b); assign b = a; endmodule\n",
    ac_code: str = "module m(input a, output b); assign b = ~a; endmodule\n",
    final_hunks: int = 1,
    final_sem_changed: int = 1,
    has_comment_diff: bool = False,
    ac_submitted_at: str = "2023-10-01T10:00:00+08:00",
) -> dict[str, Any]:
    """构造最小化可测试样本记录。"""
    return {
        "pair_id": pair_id,
        "problem_id": problem_id,
        "user_hash": user_hash,
        "error_type": error_type,
        "fail_code": fail_code,
        "ac_code": ac_code,
        "ac_submitted_at": ac_submitted_at,
        "v2_s2_meta": {
            "final_hunks": final_hunks,
            "final_sem_changed": final_sem_changed,
            "has_comment_diff": has_comment_diff,
        },
    }


def test_tokenize_ignores_comments_and_whitespace_but_keeps_strings() -> None:
    """验证词法归一化忽略注释与运算符空格，但保留字符串字面量与有符号字面量。"""
    code_a = """
    // 行注释
    module alu(input [3:0] a, output reg [3:0] y);
        /* 块注释 */
        assign y=a+4'sb0001;
        localparam MSG = "// not a comment";
    endmodule
    """
    code_b = """
    module alu ( input [3:0] a , output reg [3:0] y ) ;
        assign y = a + 4'sb0001 ;
        localparam MSG = "// not a comment" ;
    endmodule
    """
    toks_a = tokenize_verilog(code_a)
    toks_b = tokenize_verilog(code_b)
    assert toks_a == toks_b
    assert "4'sb0001" in toks_a
    assert '"// not a comment"' in toks_a
    # 块注释紧贴两侧标识符时不能粘连成同一个标识符
    assert tokenize_verilog("wire a/*mid*/b;") == ["wire", "a", "b", ";"]


def test_exact_jaccard_pairs_matches_bruteforce() -> None:
    """验证前缀过滤精确算法与暴力全对计算在随机集及浮点边界上 100% 一致。"""
    rng = random.Random(42)
    vocab = [(f"t{i}",) for i in range(30)]
    sets: list[set[tuple[str, ...]]] = []

    # 构造精确踩在 17/20 = 0.85 边界的集合对
    base = set(vocab[:20])
    sets.append(base)
    sets.append(set(vocab[:17]) | {("extra1",), ("extra2",), ("extra3",)})  # inter=17, union=23 -> 0.739
    sets.append(set(vocab[:17]))  # inter=17, union=20 -> 0.85 精确边界

    # 追加随机小簇与噪声集合
    for _ in range(45):
        center = set(rng.sample(vocab, rng.randint(8, 22)))
        sets.append(center)
        # 微调几个元素制造高相似邻居
        tweaked = set(center)
        if tweaked:
            tweaked.remove(next(iter(tweaked)))
        tweaked.add(rng.choice(vocab))
        sets.append(tweaked)

    for threshold in (0.75, 0.80, 0.85, 0.90):
        got = exact_jaccard_pairs(sets, threshold)
        expected = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                sim = jaccard_similarity(sets[i], sets[j])
                if sim + 1e-12 >= threshold:
                    expected.append((i, j, sim))
        assert [(a, b) for a, b, _ in got] == [(a, b) for a, b, _ in expected]
        for (_, _, s1), (_, _, s2) in zip(got, expected):
            assert abs(s1 - s2) < 1e-12


def test_layer1_conflict_priority_and_majority_vote() -> None:
    """验证第一层：纯空格差异合并 + 块数/行数/无注释/多数改法/时间最新优先级。"""
    fail_1 = "module m(input a,output b);assign b=a;endmodule\n"
    fail_2 = "module m ( input a , output b ) ; assign b = a ; endmodule\n"
    ac_maj = "module m(input a,output b);assign b=~a;endmodule\n"
    ac_min = "module m(input a,output b);assign b=a^1'b1;endmodule\n"

    # 3 条同改动规模（1 块 1 行无注释）：2 人采用 ac_maj（时间较早），1 人采用 ac_min（时间最新）
    # 另有 1 条改动更大（2 块）与 1 条带注释改动
    records = [
        _make_record("p_big", user_hash="u1", fail_code=fail_1, ac_code=ac_maj, final_hunks=2, final_sem_changed=1),
        _make_record("p_cmt", user_hash="u2", fail_code=fail_1, ac_code=ac_maj, has_comment_diff=True),
        _make_record(
            "p_maj_old",
            user_hash="u3",
            fail_code=fail_1,
            ac_code=ac_maj,
            ac_submitted_at="2023-09-01T10:00:00+08:00",
        ),
        _make_record(
            "p_maj_new",
            user_hash="u4",
            fail_code=fail_2,
            ac_code=ac_maj,
            ac_submitted_at="2023-10-01T10:00:00+08:00",
        ),
        _make_record(
            "p_min_latest",
            user_hash="u5",
            fail_code=fail_2,
            ac_code=ac_min,
            ac_submitted_at="2024-11-01T10:00:00+08:00",
        ),
    ]
    fhash = {r["pair_id"]: hash_token_sequence(tokenize_verilog(r["fail_code"])) for r in records}
    ahash = {r["pair_id"]: hash_token_sequence(tokenize_verilog(r["ac_code"])) for r in records}

    kept, meta, stats = dedup_layer1_exact_conflicts(records, fhash, ahash)
    assert len(kept) == 1
    # 多数改法 ac_maj 胜出，并在同为 ac_maj 且无注释改动的 2 条中选较新的 p_maj_new
    assert kept[0]["pair_id"] == "p_maj_new"
    assert meta["p_maj_new"]["l1_group_size"] == 5
    assert meta["p_maj_new"]["l1_is_conflict"] is True
    assert stats["true_conflict_groups"] == 1
    assert stats["majority_override_latest_groups"] == 1


def test_layer2_rare_error_type_protection() -> None:
    """验证第二层同学生同题保留 1 条时，CONSTRAINT > TLE > WA/CE 优先于改动行数。"""
    records = [
        # 学生 u1 同时有改动极小的 WA 与改动略大的 TLE -> 应保留 TLE
        _make_record("u1_wa", problem_id=10, user_hash="u1", error_type="WA", final_hunks=1, final_sem_changed=1),
        _make_record("u1_tle", problem_id=10, user_hash="u1", error_type="TLE", final_hunks=2, final_sem_changed=5),
        # 学生 u2 同时有 TLE 与 CONSTRAINT -> 应保留 CONSTRAINT
        _make_record("u2_tle", problem_id=10, user_hash="u2", error_type="TLE", final_hunks=1, final_sem_changed=1),
        _make_record("u2_con", problem_id=10, user_hash="u2", error_type="CONSTRAINT", final_hunks=2, final_sem_changed=4),
        # 学生 u3 有两条 WA -> 按改动最小保留
        _make_record("u3_wa_big", problem_id=10, user_hash="u3", error_type="WA", final_hunks=2, final_sem_changed=3),
        _make_record("u3_wa_small", problem_id=10, user_hash="u3", error_type="WA", final_hunks=1, final_sem_changed=1),
    ]
    kept, meta, stats = dedup_layer2_user_problem(records)
    kept_ids = [r["pair_id"] for r in kept]
    assert kept_ids == ["u1_tle", "u2_con", "u3_wa_small"]
    assert meta["u1_tle"]["l2_group_size"] == 2
    assert stats["rare_error_type_saved"] == {"TLE": 1, "CONSTRAINT": 1}


def test_layer3_greedy_prevents_snowball_chaining() -> None:
    """验证第三层贪心中心聚类：A~B 且 B~C 但 A 与 C 不相似时，不会滚雪球合并成 1 条。"""
    # 构造 3 个 5-gram 集合：
    # A = {0..19} (20), B = {2..21} (20, 与 A 交 18 并 22 -> Jac=0.818? 调大集合使 Jac=18/21=0.857)
    # 设 A={0..20}(21), B={1..21}(21) -> inter=20, union=22 -> 0.909
    # 设 C={3..23}(21) -> B 与 C inter=19, union=23 -> 0.826; 改为每步移动 2 个元素、长度 30：
    # A={0..29}(30), B={2..31}(30) -> inter=28, union=32 -> 0.875 >= 0.85
    # C={4..33}(30) -> B 与 C: 28/32=0.875 >= 0.85; A 与 C: inter=26, union=34 -> 0.765 < 0.85!
    sh_a = {(f"k{i}",) for i in range(0, 30)}
    sh_b = {(f"k{i}",) for i in range(2, 32)}
    sh_c = {(f"k{i}",) for i in range(4, 34)}
    same_patch = {("F", "a", "b"), ("A", "a", "c")}

    # 质量排序：A 最优（1 块 1 行），B 次之（1 块 2 行），C 第三（1 块 3 行）
    records = [
        _make_record("A", user_hash="u1", final_sem_changed=1),
        _make_record("B", user_hash="u2", final_sem_changed=2),
        _make_record("C", user_hash="u3", final_sem_changed=3),
    ]
    sh_map = {"A": sh_a, "B": sh_b, "C": sh_c}
    psh_map = {"A": same_patch, "B": same_patch, "C": same_patch}

    kept, meta, stats = dedup_layer3_intra_problem_near_dup(
        records, sh_map, psh_map, fail_sim_threshold=0.85, patch_sim_threshold=0.40
    )
    # A 吸收 B，但 C 与 A 相似度仅 0.765，因此 C 独立保留，不发生滚雪球
    assert [r["pair_id"] for r in kept] == ["A", "C"]
    assert meta["A"]["l3_cluster_size"] == 2
    assert meta["C"]["l3_cluster_size"] == 1
    assert stats["max_cluster_size"] == 2


def test_layer3_patch_protection_and_hard_override() -> None:
    """验证第三层双条件：同模板不同 Bug 保留、同 Bug 合并、>=0.95 兜底合并、跨错误类型不合并。"""
    template = """module demo(
    input clk,
    input rst,
    input [7:0] a,
    input [7:0] b,
    input [1:0] sel,
    output reg [7:0] out_x,
    output reg [7:0] out_y
);
    always @(posedge clk) begin
        if (rst) begin
            out_x <= 8'd0;
            out_y <= 8'd0;
        end else begin
            case (sel)
                2'b00: out_x <= {LINE_X};
                2'b01: begin
                    out_x <= a - b;
                    out_y <= b - a;
                end
                2'b10: out_y <= {LINE_Y};
                default: begin
                    out_x <= a ^ b;
                    out_y <= ~(a ^ b);
                end
            endcase
        end
    end
endmodule
"""
    # 样本 1 与样本 2：错代码高度相似（~0.88），但修的是两个完全不同的分支 Bug
    f1 = template.format(LINE_X="a | b", LINE_Y="a & b")
    a1 = template.format(LINE_X="a + b", LINE_Y="a & b")
    f2 = template.format(LINE_X="a + b", LINE_Y="a | b")
    a2 = template.format(LINE_X="a + b", LINE_Y="a & b")

    # 样本 3：与样本 1 同 Bug（仅把 2'b00 分支错写成 a ^ b 再改回 a + b，且错代码略微改一个空白外常量）
    f3 = template.format(LINE_X="a | b", LINE_Y="a & b").replace("8'd0;", "8'h00;", 1)
    a3 = template.format(LINE_X="a + b", LINE_Y="a & b").replace("8'd0;", "8'h00;", 1)

    # 样本 4：与样本 1 几乎完全相同（fail_sim >= 0.95），且错误类型为 CE（跨错误类型不应被 WA 吸收）
    f4 = f1.replace("default: out_y <= a ^ b;", "default: out_y <= a ^ b; // tail")

    r1 = _make_record("r1_bugX", user_hash="u1", error_type="WA", fail_code=f1, ac_code=a1, final_sem_changed=1)
    r2 = _make_record("r2_bugY", user_hash="u2", error_type="WA", fail_code=f2, ac_code=a2, final_sem_changed=2)
    r3 = _make_record("r3_sameBugX", user_hash="u3", error_type="WA", fail_code=f3, ac_code=a3, final_sem_changed=2)
    r4 = _make_record("r4_ce", user_hash="u4", error_type="CE", fail_code=f4, ac_code=a1, final_sem_changed=2)

    records = [r1, r2, r3, r4]
    sh_map = {r["pair_id"]: build_token_shingles(tokenize_verilog(r["fail_code"]), k=5) for r in records}
    psh_map = {r["pair_id"]: build_patch_2gram_shingles(r["fail_code"], r["ac_code"]) for r in records}

    # 先确认前置条件符合预期
    sim_12 = jaccard_similarity(sh_map["r1_bugX"], sh_map["r2_bugY"])
    sim_13 = jaccard_similarity(sh_map["r1_bugX"], sh_map["r3_sameBugX"])
    assert 0.85 <= sim_12 < 0.95
    assert sim_13 >= 0.85

    kept, _meta, stats = dedup_layer3_intra_problem_near_dup(
        records, sh_map, psh_map, fail_sim_threshold=0.85, patch_sim_threshold=0.40, hard_fail_sim_threshold=0.95
    )
    kept_ids = {r["pair_id"] for r in kept}
    # r3 与 r1 修同一个 Bug 被合并；r2 修不同 Bug 保留；r4 为 CE 跨错误类型保留
    assert kept_ids == {"r1_bugX", "r2_bugY", "r4_ce"}
    assert stats["filtered_diff_error_type_edges"] >= 1
    assert stats["filtered_diff_patch_edges"] >= 1

    # 额外验证 >= 0.95 兜底合并（同一错误类型下，哪怕补丁完全不同，fail_sim >= 0.95 也强制合并）
    sh_same = {(f"x{i}",) for i in range(40)}
    sh_almost = {(f"x{i}",) for i in range(39)} | {("x_new",)}  # 39/41 = 0.9512 >= 0.95
    h1 = _make_record("h1", user_hash="u1", error_type="WA", final_sem_changed=1)
    h2 = _make_record("h2", user_hash="u2", error_type="WA", final_sem_changed=2)
    kept_hard, _, stats_hard = dedup_layer3_intra_problem_near_dup(
        [h1, h2],
        {"h1": sh_same, "h2": sh_almost},
        {"h1": {("F", "a", "b")}, "h2": {("F", "c", "d")}},
        fail_sim_threshold=0.85,
        patch_sim_threshold=0.40,
        hard_fail_sim_threshold=0.95,
    )
    assert [r["pair_id"] for r in kept_hard] == ["h1"]
    assert stats_hard["accepted_hard_override_edges"] == 1


def test_end_to_end_pipeline_determinism_and_cross_problem_audit(tmp_path: Path) -> None:
    """验证完整流水线的顺序无关确定性、v2_s3_meta 完整性及跨题相似核验。"""
    dedup_map_path = tmp_path / "dedup_map.json"
    dedup_map_path.write_text(
        json.dumps(
            {
                "leakage_groups": [
                    {"leakage_group_id": "L01", "domain": "verilog", "canonical_pids": ["10", "20"]}
                ]
            }
        ),
        encoding="utf-8",
    )
    code_shared = (
        "module top(input [3:0] a, input [3:0] b, output [3:0] y); "
        "wire [3:0] t1 = a + b; wire [3:0] t2 = t1 ^ a; assign y = t2; endmodule\n"
    )
    ac_shared = code_shared.replace("t1 ^ a", "t1 & a")

    records = [
        _make_record("p1", problem_id=10, user_hash="u1", fail_code=code_shared, ac_code=ac_shared),
        _make_record("p2", problem_id=20, user_hash="u2", fail_code=code_shared, ac_code=ac_shared),
        _make_record("p3", problem_id=30, user_hash="u3", fail_code=code_shared, ac_code=ac_shared),
    ]

    kept_1, audit_1 = run_step3_pipeline(records, dedup_map_path=dedup_map_path, problems_path=tmp_path / "missing.json")
    kept_2, _ = run_step3_pipeline(
        list(reversed(records)), dedup_map_path=dedup_map_path, problems_path=tmp_path / "missing.json"
    )

    assert {r["pair_id"] for r in kept_1} == {r["pair_id"] for r in kept_2} == {"p1", "p2", "p3"}
    for rec in kept_1:
        assert "v2_s3_meta" in rec
        assert rec["v2_s3_meta"]["l1_group_size"] == 1
        assert rec["v2_s3_meta"]["l2_group_size"] == 1
        assert rec["v2_s3_meta"]["l3_cluster_size"] == 1

    # (10, 20) 已覆盖，(10, 30) 与 (20, 30) 未覆盖
    cross = audit_1["cross_problem_similarity_audit"]
    assert cross["cross_problem_pair_groups"] == 3
    assert cross["uncovered_problem_pair_groups"] == 2
