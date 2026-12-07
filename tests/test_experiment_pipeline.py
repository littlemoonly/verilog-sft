"""SFT 实验管理、多样本 Pass@k 评测与配置体系自动化测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_verilog_patch as evp  # noqa: E402
import experiment_utils as eu  # noqa: E402
import infer_vllm  # noqa: E402


def test_estimate_pass_at_k_exact_values() -> None:
    """验证无偏 pass@k 估计器在边界与典型多样本场景下的数学精度。"""
    assert evp.estimate_pass_at_k(5, 0, 1) == 0.0
    assert evp.estimate_pass_at_k(5, 0, 5) == 0.0
    assert evp.estimate_pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert evp.estimate_pass_at_k(5, 1, 5) == pytest.approx(1.0)
    assert evp.estimate_pass_at_k(5, 2, 1) == pytest.approx(0.4)
    # 1 - C(3, 2) / C(5, 2) = 1 - 3/10 = 0.7
    assert evp.estimate_pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert evp.estimate_pass_at_k(1, 1, 1) == pytest.approx(1.0)
    assert evp.estimate_pass_at_k(1, 1, 5) == pytest.approx(1.0)


def test_aggregate_group_multisample_and_truncation() -> None:
    """验证多样本汇总同时正确计算 Pass@1、Pass@5、按题 Macro 与截断率。"""
    rows = [
        {
            "pair_id": "p1_a",
            "problem_id": 100,
            "eval_subset": "seen",
            "error_type": "WA",
            "n_samples": 5,
            "n_applied": 5,
            "n_compiled": 4,
            "n_passed": 2,
            "n_truncated": 1,
            "gold_lines_changed": 2,
            "candidates": [
                {"applied": True, "compiled": True, "passed": True, "judge_result": "PASS", "edit_metrics": {"lines_changed": 2, "tok_edit_ratio": 0.05}, "finish_reason": "stop"},
                {"applied": True, "compiled": True, "passed": True, "judge_result": "PASS", "edit_metrics": {"lines_changed": 4, "tok_edit_ratio": 0.08}, "finish_reason": "stop"},
                {"applied": True, "compiled": True, "passed": False, "judge_result": "WA", "edit_metrics": {"lines_changed": 2, "tok_edit_ratio": 0.05}, "finish_reason": "stop"},
                {"applied": True, "compiled": True, "passed": False, "judge_result": "WA", "edit_metrics": {"lines_changed": 2, "tok_edit_ratio": 0.05}, "finish_reason": "stop"},
                {"applied": True, "compiled": False, "passed": False, "judge_result": "CE", "edit_metrics": {"lines_changed": 20, "tok_edit_ratio": 0.40}, "finish_reason": "length"},
            ],
        },
        {
            "pair_id": "p2_a",
            "problem_id": 200,
            "eval_subset": "unseen",
            "error_type": "CE",
            "n_samples": 5,
            "n_applied": 0,
            "n_compiled": 0,
            "n_passed": 0,
            "n_truncated": 0,
            "gold_lines_changed": 1,
            "candidates": [
                {"applied": False, "compiled": False, "passed": False, "judge_result": "APPLY_FAIL", "edit_metrics": None, "finish_reason": "stop"}
                for _ in range(5)
            ],
        },
    ]

    agg = evp._aggregate_group(rows, [1, 5])
    assert agg["samples_per_item"] == 5
    assert agg["total_generations"] == 10
    # Pass@1 = (0.4 + 0.0) / 2 = 0.2; Pass@5 = (1.0 + 0.0) / 2 = 0.5
    assert agg["pass_at_k_micro"]["@1"] == pytest.approx(0.2)
    assert agg["pass_at_k_micro"]["@5"] == pytest.approx(0.5)
    assert agg["pass_at_k_macro"]["@1"] == pytest.approx(0.2)
    assert agg["pass_at_k_macro"]["@5"] == pytest.approx(0.5)
    assert agg["apply_at_k"]["@1"] == pytest.approx(0.5)
    assert agg["compile_at_k"]["@1"] == pytest.approx(0.4)
    assert agg["truncation_rate"] == pytest.approx(0.1)


def test_load_preset_experiment_configs() -> None:
    """验证 e00 与 e01 预置配置正确继承基线参数且符合 A100 40GB 与 Qwen3-2507 规范。"""
    e00 = eu.load_experiment_config(REPO_ROOT / "configs/exp/e00_zeroshot.yaml")
    assert e00["mode"] == "zeroshot"
    assert e00["train"]["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert e00["train"]["template"] == "qwen3_nothink"
    assert e00["infer"]["eval_splits"] == ["smoke", "dev"]
    assert e00["infer"]["n"] == 5
    assert e00["infer"]["temperature"] == pytest.approx(0.7)
    assert e00["infer"]["top_p"] == pytest.approx(0.8)
    assert e00["infer"]["top_k"] == 20
    assert e00["tracking"]["wandb_project"] == "verilog-sft"

    e01 = eu.load_experiment_config(REPO_ROOT / "configs/exp/e01_clean_v1_bs16.yaml")
    assert e01["mode"] == "sft"
    assert e01["hardware"]["require_bf16"] is True
    assert e01["hardware"]["min_vram_gb"] == pytest.approx(35.0)
    assert e01["train"]["per_device_train_batch_size"] == 4
    assert e01["train"]["gradient_accumulation_steps"] == 4
    assert e01["train"]["save_total_limit"] == 5
    assert e01["train"]["load_best_model_at_end"] is False
    assert e01["train"]["report_to"] == "wandb"
    assert e01["infer"]["max_lora_rank"] == 64


def test_eval_split_test_guard() -> None:
    """验证未授权时拦截 test 集评测，显式授权后放行。"""
    assert eu.validate_eval_splits(["smoke", "dev"]) == ["smoke", "dev"]
    with pytest.raises(PermissionError):
        eu.validate_eval_splits(["dev", "test"], allow_test_eval=False)
    assert eu.validate_eval_splits(["dev", "test"], allow_test_eval=True) == [
        "dev",
        "test",
    ]


def test_discover_checkpoints_and_registry(tmp_path: Path) -> None:
    """验证多 checkpoint 数值排序、epoch 标签提取以及总表去重更新与格式化展示。"""
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    for step in (729, 243, 486):
        d = ckpts / f"checkpoint-{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")

    (ckpts / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 729,
                "epoch": 3.0,
                "log_history": [
                    {"step": 243, "epoch": 1.0},
                    {"step": 486, "epoch": 2.0},
                    {"step": 729, "epoch": 3.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    targets = eu.discover_checkpoints(ckpts)
    assert [t.tag for t in targets] == [
        "ckpt_ep1_step243",
        "ckpt_ep2_step486",
        "ckpt_ep3_step729",
    ]
    assert eu.find_latest_checkpoint(ckpts) == ckpts / "checkpoint-729"

    reg = tmp_path / "experiments.jsonl"
    row1 = {
        "exp_id": "e01",
        "checkpoint": "ckpt_ep1_step243",
        "split": "dev",
        "apply_at_1": 0.90,
        "compile_at_1": 0.85,
        "pass_at_1_micro": 0.50,
        "pass_at_5_micro": 0.72,
        "pass_at_1_macro": 0.48,
        "seen_pass_at_1": 0.55,
        "unseen_pass_at_1": 0.40,
        "truncation_rate": 0.01,
    }
    eu.append_registry_row(reg, row1)
    # 同键再次写入应覆盖而非重复追加
    row1_updated = dict(row1, pass_at_1_micro=0.52)
    eu.append_registry_row(reg, row1_updated)
    lines = [l for l in reg.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["pass_at_1_micro"] == pytest.approx(0.52)

    table = eu.format_registry_table(reg, split_filter="dev")
    assert "52.00%" in table
    assert "72.00%" in table


def test_infer_vllm_helpers_and_notebook_json(tmp_path: Path) -> None:
    """验证推理目标解析、断点完成度检查以及 Colab Notebook JSON 合法性。"""
    assert infer_vllm.parse_target_spec("zeroshot") == ("zeroshot", None)
    fake_ckpt = tmp_path / "ckpt1"
    fake_ckpt.mkdir()
    assert infer_vllm.parse_target_spec(f"ep1={fake_ckpt}") == ("ep1", fake_ckpt)

    out_file = tmp_path / "pred.jsonl"
    out_file.write_text(
        json.dumps({"pair_id": "a", "predictions": ["p"] * 5}) + "\n",
        encoding="utf-8",
    )
    assert infer_vllm._is_output_complete(out_file, expected_rows=1, expected_n=5)
    assert not infer_vllm._is_output_complete(out_file, expected_rows=2, expected_n=5)
    assert not infer_vllm._is_output_complete(out_file, expected_rows=1, expected_n=1)

    nb_path = REPO_ROOT / "colab/verilog_clean_v1_baseline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5
