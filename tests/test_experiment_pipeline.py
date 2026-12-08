"""Verilog SFT 核心包、分阶段入口脚本、配置覆写与 W&B 上报自动化测试。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from verilog_sft import (  # noqa: E402
    config as cfg_mod,
    infer as infer_mod,
    metrics as metrics_mod,
    patch as patch_mod,
    prompt as prompt_mod,
    registry as reg_mod,
    runtime as rt_mod,
    wandb_logger as wb_mod,
)


def _load_script_module(rel_path: str, module_name: str):
    """按路径加载脚本模块，便于在测试中直接校验入口脚本逻辑。"""
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_estimate_pass_at_k_exact_values() -> None:
    """验证无偏 pass@k 估计器在边界与典型多样本场景下的数学精度。"""
    assert metrics_mod.estimate_pass_at_k(5, 0, 1) == 0.0
    assert metrics_mod.estimate_pass_at_k(5, 0, 5) == 0.0
    assert metrics_mod.estimate_pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert metrics_mod.estimate_pass_at_k(5, 1, 5) == pytest.approx(1.0)
    assert metrics_mod.estimate_pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert metrics_mod.estimate_pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert metrics_mod.estimate_pass_at_k(1, 1, 1) == pytest.approx(1.0)
    assert metrics_mod.estimate_pass_at_k(1, 1, 5) == pytest.approx(1.0)


def test_aggregate_group_multisample_and_truncation() -> None:
    """验证多样本汇总同时正确计算 Pass@1、Pass@5、按题 Macro、截断率与失败分布。"""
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
                {"applied": False, "apply_err": "no_valid_block", "compiled": False, "passed": False, "judge_result": "APPLY_FAIL", "edit_metrics": None, "finish_reason": "stop"}
                for _ in range(5)
            ],
        },
    ]

    agg = metrics_mod.aggregate_group(rows, [1, 5])
    assert agg["samples_per_item"] == 5
    assert agg["total_generations"] == 10
    assert agg["pass_at_k_micro"]["@1"] == pytest.approx(0.2)
    assert agg["pass_at_k_micro"]["@5"] == pytest.approx(0.5)
    assert agg["pass_at_k_macro"]["@1"] == pytest.approx(0.2)
    assert agg["pass_at_k_macro"]["@5"] == pytest.approx(0.5)
    assert agg["apply_at_k"]["@1"] == pytest.approx(0.5)
    assert agg["compile_at_k"]["@1"] == pytest.approx(0.4)
    assert agg["truncation_rate"] == pytest.approx(0.1)
    assert agg["apply_err_breakdown"]["no_valid_block"] == 5


def test_load_preset_experiment_configs_and_overrides() -> None:
    """验证预置 YAML 继承、--set 点号覆盖、合法性校验以及 eval_tag 生成。"""
    e00 = cfg_mod.load_experiment_config(REPO_ROOT / "configs/exp/e00_zeroshot.yaml")
    assert e00["mode"] == "zeroshot"
    assert e00["train"]["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert e00["infer"]["eval_splits"] == ["smoke", "dev"]
    assert e00["eval"]["wandb_sample_cases"] == 30
    cfg_mod.validate_experiment_config(e00, stage="eval")

    with pytest.raises(ValueError, match="mode='zeroshot'"):
        cfg_mod.validate_experiment_config(e00, stage="train")

    e01 = cfg_mod.load_experiment_config(REPO_ROOT / "configs/exp/e01_clean_v1_bs16.yaml")
    cfg_mod.validate_experiment_config(e01, stage="train")
    cfg_mod.validate_experiment_config(e01, stage="eval")

    # 点号覆盖标量、科学计数法、布尔与列表
    e01_ov = cfg_mod.apply_config_overrides(
        e01,
        [
            "train.learning_rate=5e-5",
            "train.lora_rank=32",
            "infer.temperature=0",
            "infer.n=1",
            "infer.eval_splits=[smoke]",
        ],
    )
    assert e01_ov["train"]["learning_rate"] == pytest.approx(5e-5)
    assert e01_ov["train"]["lora_rank"] == 32
    assert e01_ov["infer"]["temperature"] == 0
    assert e01_ov["infer"]["n"] == 1
    assert e01_ov["infer"]["eval_splits"] == ["smoke"]
    # 不污染原字典
    assert e01["train"]["lora_rank"] == 16
    cfg_mod.validate_experiment_config(e01_ov, stage="eval")

    # 贪心温度为 0 但 n > 1 应直接拦截
    bad_greedy = cfg_mod.apply_config_overrides(e01, ["infer.temperature=0", "infer.n=5"])
    with pytest.raises(ValueError, match="贪心解码"):
        cfg_mod.validate_experiment_config(bad_greedy, stage="eval")

    with pytest.raises(ValueError, match="无效的 --set 参数"):
        cfg_mod.apply_config_overrides(e01, ["train.learning_rate"])

    # 自动生成与自定义 eval_tag
    assert (
        cfg_mod.build_eval_tag("verilog_repair_v2", {"temperature": 0.7, "n": 5, "seed": 42})
        == "verilog_repair_v2_t0.7_n5"
    )
    assert (
        cfg_mod.build_eval_tag("verilog_repair_v2", {"temperature": 0.0, "n": 1, "seed": 123})
        == "verilog_repair_v2_t0_n1_s123"
    )
    assert (
        cfg_mod.build_eval_tag("v2", {"temperature": 0.7, "n": 5}, explicit_tag="greedy / dev!")
        == "greedy_dev"
    )


def test_eval_split_test_guard() -> None:
    """验证未授权时拦截 test 集评测，显式授权后放行。"""
    assert cfg_mod.validate_eval_splits(["smoke", "dev"]) == ["smoke", "dev"]
    with pytest.raises(PermissionError):
        cfg_mod.validate_eval_splits(["dev", "test"], allow_test_eval=False)
    assert cfg_mod.validate_eval_splits(["dev", "test"], allow_test_eval=True) == [
        "dev",
        "test",
    ]


def test_discover_checkpoints_prune_optimizer_and_registry(tmp_path: Path) -> None:
    """验证 checkpoint 发现、优化器清理保留 LoRA 权重以及总表按 eval_tag 隔离去重。"""
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    for step in (729, 243, 486):
        d = ckpts / f"checkpoint-{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(b"weights")
        (d / "optimizer.pt").write_bytes(b"0" * 1024)
        (d / "scheduler.pt").write_bytes(b"1" * 256)

    (ckpts / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 729,
                "epoch": 3.0,
                "log_history": [
                    {"step": 243, "epoch": 1.0, "loss": 0.9},
                    {"step": 486, "epoch": 2.0, "loss": 0.6},
                    {"step": 729, "epoch": 3.0, "loss": 0.4, "eval_loss": 0.55},
                ],
            }
        ),
        encoding="utf-8",
    )

    targets = rt_mod.discover_checkpoints(ckpts)
    assert [t.tag for t in targets] == [
        "ckpt_ep1_step243",
        "ckpt_ep2_step486",
        "ckpt_ep3_step729",
    ]
    assert rt_mod.find_latest_checkpoint(ckpts) == ckpts / "checkpoint-729"
    assert rt_mod.is_training_finished(ckpts, 3.0)
    tsum = rt_mod.read_trainer_summary(ckpts)
    assert tsum["final_train_loss"] == pytest.approx(0.4)
    assert tsum["min_eval_loss"] == pytest.approx(0.55)

    # 清理优化器状态：只删 optimizer/scheduler，不删 LoRA 权重与 trainer_state.json
    pruned = rt_mod.prune_optimizer_states(ckpts)
    assert pruned["removed_count"] == 6
    assert (ckpts / "checkpoint-729/adapter_model.safetensors").exists()
    assert not (ckpts / "checkpoint-729/optimizer.pt").exists()
    assert (ckpts / "trainer_state.json").exists()

    # 总表按 (exp_id, eval_tag, checkpoint, split) 去重，不同 eval_tag 并存
    reg = tmp_path / "experiments.jsonl"
    row_a = {
        "exp_id": "e01",
        "eval_tag": "v2_t0.7_n5",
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
    row_b = dict(row_a, eval_tag="v2_t0_n1", pass_at_1_micro=0.58)
    reg_mod.append_registry_row(reg, row_a)
    reg_mod.append_registry_row(reg, dict(row_a, pass_at_1_micro=0.52))
    reg_mod.append_registry_row(reg, row_b)

    rows = reg_mod.load_registry_rows(reg)
    assert len(rows) == 2
    by_tag = {r["eval_tag"]: r for r in rows}
    assert by_tag["v2_t0.7_n5"]["pass_at_1_micro"] == pytest.approx(0.52)
    assert by_tag["v2_t0_n1"]["pass_at_1_micro"] == pytest.approx(0.58)

    table = reg_mod.format_registry_table(reg, split_filter="dev", sort_by="pass_at_1_micro")
    assert "v2_t0_n1" in table
    assert "58.00%" in table
    assert table.index("58.00%") < table.index("52.00%")


def test_wandb_env_payload_and_stratified_case_sampling(tmp_path: Path) -> None:
    """验证 W&B 训练分组环境变量、评测完整标量构造与分层抽样案例逻辑。"""
    cfg = cfg_mod.load_experiment_config(REPO_ROOT / "configs/exp/e01_clean_v1_bs16.yaml")
    env = wb_mod.build_train_wandb_env({}, cfg, "abcd1234", disabled=False)
    assert env["WANDB_PROJECT"] == "verilog-sft"
    assert env["WANDB_RUN_GROUP"] == cfg["exp_id"]
    assert env["WANDB_JOB_TYPE"] == "train"
    assert env["WANDB_NAME"] == f"{cfg['exp_id']}/train"
    assert env["WANDB_RUN_ID"] == "abcd1234"

    env_off = wb_mod.build_train_wandb_env({}, cfg, "abcd1234", disabled=True)
    assert env_off["WANDB_DISABLED"] == "true"

    # 构造覆盖多类别的明细和预测，检验分层抽样是否覆盖全部结果桶
    details_path = tmp_path / "details.jsonl"
    preds_path = tmp_path / "preds.jsonl"
    detail_rows = []
    pred_rows = []
    cats = ["APPLY_FAIL", "APPLY_FAIL", "CE", "WA", "TLE", "PASS"]
    for i, cat in enumerate(cats):
        pid = f"pair_{i}"
        detail_rows.append(
            {
                "pair_id": pid,
                "problem_id": 100 + i,
                "eval_subset": "dev",
                "error_type": "WA",
                "n_samples": 5,
                "n_passed": 5 if cat == "PASS" else 0,
                "judge_result": cat,
                "apply_err": "no_valid_block" if cat == "APPLY_FAIL" else "ok",
                "match_level": None if cat == "APPLY_FAIL" else "exact",
                "candidates": [
                    {
                        "finish_reason": "stop",
                        "edit_metrics": {"lines_changed": 2} if cat != "APPLY_FAIL" else None,
                    }
                ],
            }
        )
        pred_rows.append({"pair_id": pid, "predictions": [f"PRED_{cat}_" + "x" * 100]})

    details_path.write_text(
        "\n".join(json.dumps(r) for r in detail_rows) + "\n", encoding="utf-8"
    )
    preds_path.write_text(
        "\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8"
    )

    sampled = wb_mod.sample_eval_cases(
        details_path, preds_path, limit=5, max_preview_chars=30
    )
    assert len(sampled) == 5
    # 5 个不同桶各应被抽到 1 条
    assert {s["judge_result"] for s in sampled} == {"APPLY_FAIL", "CE", "WA", "TLE", "PASS"}
    assert all(s["prediction_preview"].endswith("...[已截断]") for s in sampled)

    # 检验 W&B 标量 payload 含失败分布、错因拆解与推理吞吐
    bundle = wb_mod.EvalArtifactBundle(
        row={
            "split": "dev",
            "epoch": 2.0,
            "step": 486,
            "apply_at_1": 0.9,
            "exact_apply_at_1": 0.85,
            "compile_at_1": 0.7,
            "pass_at_1_micro": 0.4,
            "pass_at_5_micro": 0.65,
            "pass_at_1_macro": 0.38,
            "seen_pass_at_1": 0.45,
            "unseen_pass_at_1": 0.32,
            "truncation_rate": 0.02,
        },
        summary={
            "elapsed_sec": 12.5,
            "dedup_sim_saved": 40,
            "overall": {
                "total_generations": 100,
                "result_breakdown": {"PASS": 40, "WA": 30, "CE": 20, "APPLY_FAIL": 10},
            },
            "by_error_type": {
                "WA": {"count": 10, "pass_at_k_micro": {"@1": 0.42}},
                "CE": {"count": 5, "pass_at_k_micro": {"@1": 0.60}},
            },
        },
        infer_meta={
            "tokens_per_sec": 850.5,
            "elapsed_sec": 35.2,
            "avg_output_tokens": 180.4,
            "truncation_count": 2,
        },
    )
    payload = wb_mod.build_eval_step_payload(bundle, ckpt_idx=2)
    assert payload["eval_dev/epoch"] == pytest.approx(2.0)
    assert payload["eval_dev/breakdown/APPLY_FAIL_rate"] == pytest.approx(0.1)
    assert payload["eval_dev/breakdown/PASS_rate"] == pytest.approx(0.4)
    assert payload["eval_dev/breakdown/TLE_rate"] == pytest.approx(0.0)
    assert payload["eval_dev/by_error_type/WA_pass_at_1"] == pytest.approx(0.42)
    assert payload["eval_dev/by_error_type/CE_pass_at_1"] == pytest.approx(0.60)
    assert payload["eval_dev/infer_tokens_per_sec"] == pytest.approx(850.5)
    assert payload["eval_dev/dedup_sim_saved"] == 40


def test_staged_entry_scripts_dry_run_and_failure_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证训练与评测薄入口的 --dry-run、--config 解析及失败状态写入 manifest。"""
    train_mod = _load_script_module("scripts/train/sft_train.py", "sft_train_mod")
    eval_mod = _load_script_module("scripts/eval/run_eval.py", "run_eval_mod")
    infer_cli = _load_script_module("scripts/eval/infer_vllm.py", "infer_vllm_cli")

    fake_ds = tmp_path / "ds"
    fake_ds.mkdir()
    runs_root = tmp_path / "runs"

    # 1. sft_train.py --dry-run + --set 覆写
    t_args = train_mod.build_parser().parse_args(
        [
            "--config",
            str(REPO_ROOT / "configs/exp/e01_clean_v1_bs16.yaml"),
            "--dataset-dir",
            str(fake_ds),
            "--runs-root",
            str(runs_root),
            "--set",
            "train.learning_rate=5e-5",
            "--dry-run",
        ]
    )
    t_res = train_mod.run_train(t_args)
    assert t_res["status"] == "dry_run"
    assert t_res["llamafactory_yaml"]["learning_rate"] == pytest.approx(5e-5)

    # 2. sft_train.py 模拟训练失败时必须把 train_manifest.json 标记为 failed
    def _boom(*_a, **_kw):
        raise RuntimeError("模拟训练子进程崩溃")

    monkeypatch.setattr(train_mod, "stream_command", _boom)
    t_fail_args = train_mod.build_parser().parse_args(
        [
            "--config",
            str(REPO_ROOT / "configs/exp/e01_clean_v1_bs16.yaml"),
            "--exp-id",
            "e_fail_case",
            "--dataset-dir",
            str(fake_ds),
            "--runs-root",
            str(runs_root),
            "--skip-gpu-check",
            "--no-wandb",
        ]
    )
    with pytest.raises(RuntimeError, match="模拟训练子进程崩溃"):
        train_mod.run_train(t_fail_args)
    fail_manifest = json.loads(
        (runs_root / "e_fail_case/train_manifest.json").read_text(encoding="utf-8")
    )
    assert fail_manifest["status"] == "failed"
    assert fail_manifest["failed_stage"] == "train"
    assert "模拟训练子进程崩溃" in fail_manifest["error"]

    # 3. run_eval.py --dry-run + eval_tag 隔离路径校验
    e_args = eval_mod.build_parser().parse_args(
        [
            "--config",
            str(REPO_ROOT / "configs/exp/e00_zeroshot.yaml"),
            "--dataset-dir",
            str(fake_ds),
            "--runs-root",
            str(runs_root),
            "--set",
            "infer.temperature=0",
            "--set",
            "infer.n=1",
            "--dry-run",
        ]
    )
    e_res = eval_mod.run_evaluation(e_args)
    assert e_res["status"] == "dry_run"
    assert e_res["eval_tag"] == "verilog_repair_v2_t0_n1"
    assert e_res["eval_root"].endswith("e00_qwen3_4b_2507_zeroshot/evals/verilog_repair_v2_t0_n1")

    # 4. infer_vllm.py --config 加载配置并允许 CLI 单项覆盖
    cfg_file = tmp_path / "resolved.yaml"
    cfg_file.write_text(yaml.safe_dump(e_res["config"]), encoding="utf-8")
    i_args = infer_cli.build_parser().parse_args(
        [
            "--config",
            str(cfg_file),
            "--dataset-dir",
            str(fake_ds),
            "--output-dir",
            str(tmp_path / "out"),
            "--target",
            "zeroshot",
            "--batch-size",
            "64",
        ]
    )
    resolved_kw = infer_cli.resolve_infer_kwargs(i_args)
    assert resolved_kw["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert resolved_kw["temperature"] == 0.0
    assert resolved_kw["n"] == 1
    assert resolved_kw["batch_size"] == 64


def test_infer_helpers_and_notebook_json(tmp_path: Path) -> None:
    """验证推理目标解析、断点完成度检查以及 Colab Notebook JSON 合法性与新入口引用。"""
    assert infer_mod.parse_target_spec("zeroshot") == ("zeroshot", None)
    fake_ckpt = tmp_path / "ckpt1"
    fake_ckpt.mkdir()
    assert infer_mod.parse_target_spec(f"ep1={fake_ckpt}") == ("ep1", fake_ckpt)

    out_file = tmp_path / "pred.jsonl"
    out_file.write_text(
        json.dumps({"pair_id": "a", "predictions": ["p"] * 5}) + "\n",
        encoding="utf-8",
    )
    assert infer_mod.is_output_complete(out_file, expected_rows=1, expected_n=5)
    assert not infer_mod.is_output_complete(out_file, expected_rows=2, expected_n=5)
    assert not infer_mod.is_output_complete(out_file, expected_rows=1, expected_n=1)

    nb_path = REPO_ROOT / "colab/verilog_clean_v1_baseline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    nb_text = nb_path.read_text(encoding="utf-8")
    assert "scripts/train/sft_train.py" in nb_text
    assert "scripts/eval/run_eval.py" in nb_text
    assert "scripts/analysis/show_registry.py" in nb_text
    assert "run_sft_experiment.py" not in nb_text


def test_prompt_template_loading_and_safe_rendering() -> None:
    """验证独立提示词 YAML 加载、题面标题去重与 Verilog 花括号安全渲染。"""
    tpl = prompt_mod.load_prompt_template(prompt_mod.DEFAULT_PROMPT_FILE)
    assert tpl.prompt_id == "verilog_repair_v2"
    assert len(tpl.sha256) == 64
    assert "<<<<<<< SEARCH" in tpl.system_template
    assert ">>>>>>> REPLACE" in tpl.system_template

    msgs_with_hdr = prompt_mod.render_prompt_messages(
        tpl,
        canonical_desc="## 题目描述\n\n设计 ALU 模块。",
        error_type="WA",
        fail_comment="Wrong answer",
        fail_code="assign C = {32{A[31]}};\n",
    )
    assert msgs_with_hdr[0]["role"] == "system"
    assert msgs_with_hdr[1]["content"].count("## 题目描述") == 1
    assert "{32{A[31]}}" in msgs_with_hdr[1]["content"]

    msgs_no_hdr = prompt_mod.render_prompt_messages(
        tpl,
        canonical_desc="设计 ALU 模块。",
        error_type="CE",
        fail_comment="syntax error",
        fail_code="module m; endmodule",
    )
    assert msgs_no_hdr[1]["content"].startswith("## 题目描述\n设计 ALU 模块。")


def test_normalize_whitespace_and_tiered_patch_matching() -> None:
    """验证行首空白规范化保护字符串字面量，以及补丁应用的三级容错匹配与缩进还原。"""
    raw = "module m;\r\n\t\tif (ch == \"\\t\")   \r\n\t\t\ta <= 1;\t \r\nendmodule\r\n"
    norm = patch_mod.normalize_verilog_whitespace(raw)
    assert "\r" not in norm
    assert norm == 'module m;\n        if (ch == "\\t")\n            a <= 1;\nendmodule\n'

    fail_code = (
        "module top(input clk, output reg q);\n"
        "    always @(posedge clk) begin\n"
        "        if (q)\n"
        "            q <= 1'b0;\n"
        "    end\n"
        "endmodule\n"
    )

    exact_patch = (
        "<<<<<<< SEARCH\n"
        "        if (q)\n"
        "            q <= 1'b0;\n"
        "=======\n"
        "        if (q)\n"
        "            q <= 1'b1;\n"
        ">>>>>>> REPLACE"
    )
    rep1, err1, lvl1 = patch_mod.apply_search_replace_patch_detailed(
        fail_code, exact_patch, strict=False
    )
    assert err1 == "ok" and lvl1 == "exact" and rep1 is not None
    assert "            q <= 1'b1;" in rep1

    rstrip_patch = (
        "<<<<<<< SEARCH  \n"
        "        if (q)   \n"
        "            q <= 1'b0;\n"
        "=======  \n"
        "        if (q)\n"
        "            q <= 1'b1;\n"
        ">>>>>>> REPLACE  "
    )
    rep2, err2, lvl2 = patch_mod.apply_search_replace_patch_detailed(
        fail_code, rstrip_patch, strict=False
    )
    assert err2 == "ok" and lvl2 == "rstrip" and rep2 is not None
    assert (
        patch_mod.apply_search_replace_patch_detailed(
            fail_code, rstrip_patch, strict=True
        )[0]
        is None
    )

    indent_patch = (
        "```verilog\n"
        "<<<<<<< SEARCH\n"
        "    if (q)\n"
        "        q <= 1'b0;\n"
        "=======\n"
        "    if (q)\n"
        "        q <= 1'b1;\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    rep3, err3, lvl3 = patch_mod.apply_search_replace_patch_detailed(
        fail_code, indent_patch, strict=False
    )
    assert err3 == "ok" and lvl3 == "indent_insensitive" and rep3 is not None
    assert "        if (q)\n            q <= 1'b1;\n" in rep3
    assert patch_mod.compute_edit_metrics(fail_code, rep3)["lines_changed"] == 2
    assert (
        patch_mod.apply_search_replace_patch_detailed(
            fail_code, indent_patch, strict=True
        )[0]
        is None
    )

    dup_code = "    a <= 1;\n        a <= 1;\n"
    dup_patch = "<<<<<<< SEARCH\na <= 1;\n=======\na <= 0;\n>>>>>>> REPLACE"
    rep_dup, err_dup, lvl_dup = patch_mod.apply_search_replace_patch_detailed(
        dup_code, dup_patch, strict=False
    )
    assert rep_dup is None and err_dup == "block_0_ambiguous" and lvl_dup is None


def test_infer_dynamic_prompt_render_and_cache_invalidation(tmp_path: Path) -> None:
    """验证推理模块支持外部提示词动态重渲染，并在提示词指纹变更时触发重跑。"""
    custom_prompt = tmp_path / "custom.yaml"
    custom_prompt.write_text(
        "prompt_id: custom_test\n"
        "version: '1.0'\n"
        "system_template: CUSTOM_SYS\n"
        "user_template: 'DESC={canonical_desc}|ERR={error_type}|FB={fail_comment}|CODE={fail_code}'\n",
        encoding="utf-8",
    )
    tpl = prompt_mod.load_prompt_template(custom_prompt)

    row_new = {
        "pair_id": "p1",
        "error_type": "WA",
        "canonical_description": "## 题目描述\n测试题",
        "fail_comment": "Wrong answer",
        "fail_code": "module a; endmodule\n",
        "messages": [
            {"role": "system", "content": "OLD_SYS"},
            {"role": "user", "content": "OLD_USER"},
            {"role": "assistant", "content": "GOLD"},
        ],
    }
    msgs = infer_mod.build_prompt_messages_for_row(row_new, 0, prompt_template=tpl)
    assert msgs[0]["content"] == "CUSTOM_SYS"
    assert (
        msgs[1]["content"]
        == "DESC=## 题目描述\n测试题|ERR=WA|FB=Wrong answer|CODE=module a; endmodule"
    )

    row_old = {
        "pair_id": "p2",
        "messages": [
            {"role": "system", "content": "OLD_SYS"},
            {"role": "user", "content": "OLD_USER"},
            {"role": "assistant", "content": "GOLD"},
        ],
    }
    msgs_old = infer_mod.build_prompt_messages_for_row(row_old, 0, prompt_template=tpl)
    assert msgs_old[0]["content"] == "CUSTOM_SYS"
    assert msgs_old[1]["content"] == "OLD_USER"

    pred_file = tmp_path / "zeroshot_smoke.jsonl"
    pred_file.write_text(
        json.dumps({"pair_id": "p1", "predictions": ["x"] * 5}) + "\n",
        encoding="utf-8",
    )
    meta_file = tmp_path / "zeroshot_smoke.meta.json"
    meta_file.write_text(json.dumps({"prompt_sha256": tpl.sha256}), encoding="utf-8")
    assert infer_mod.is_output_complete(
        pred_file, expected_rows=1, expected_n=5, expected_prompt_sha=tpl.sha256
    )
    assert not infer_mod.is_output_complete(
        pred_file, expected_rows=1, expected_n=5, expected_prompt_sha="different_sha"
    )


def test_patch_apply_strips_thinking_blocks() -> None:
    """验证非严格模式下能正确剥离思考模型的 <think>...</think> 块，并拒判未闭合思考截断。"""
    src = "module m(input a, output b);\n  assign b = a;\nendmodule\n"
    # 1. 标准 <think>...</think> 后跟补丁（且思考内故意含误导性标记）
    pred_full = (
        "<think>\n我先检查一下：<<<<<<< SEARCH\n假例子\n=======\n假替换\n>>>>>>> REPLACE\n"
        "真正应该改成 ~a。\n</think>\n"
        "<<<<<<< SEARCH\n  assign b = a;\n=======\n  assign b = ~a;\n>>>>>>> REPLACE"
    )
    rep, err, lvl = patch_mod.apply_search_replace_patch_detailed(src, pred_full, strict=False)
    assert err == "ok" and lvl == "exact" and rep == "module m(input a, output b);\n  assign b = ~a;\nendmodule\n"

    # 2. Qwen3-Thinking 模板风格：生成内容直接从思考正文开始，仅有闭合 </think>
    pred_no_open = (
        "分析完成，修改 assign 语句。\n</think>\n\n"
        "<<<<<<< SEARCH\n  assign b = a;\n=======\n  assign b = ~a;\n>>>>>>> REPLACE"
    )
    rep2, err2, lvl2 = patch_mod.apply_search_replace_patch_detailed(src, pred_no_open, strict=False)
    assert err2 == "ok" and lvl2 == "exact" and rep2 == rep

    # 3. 未闭合的 <think>（思考阶段被 max_tokens 截断）应直接判为 thinking_unclosed
    pred_unclosed = "<think>\n思考未完成被截断\n<<<<<<< SEARCH\n  assign b = a;\n=======\n  assign b = ~a;\n>>>>>>> REPLACE"
    rep3, err3, _ = patch_mod.apply_search_replace_patch_detailed(src, pred_unclosed, strict=False)
    assert rep3 is None and err3 == "thinking_unclosed"

