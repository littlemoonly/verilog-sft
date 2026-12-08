"""Verilog 最小补丁修复的可验证奖励引擎（供 GRPO / RFT 强化学习与防作弊消融复用）。

支持两种核心奖励模式：
  1. `binary`（纯二值奖励，用于 R2 对照消融）：
     补丁成功应用且通过全部官方 iverilog 测试点得 1.0，否则得 0.0；
  2. `composite`（复合硬件真值奖励，用于 R3 核心方法）：
     - 精确应用补丁（+0.10，容错匹配 +0.05；未闭合思考截断 -0.10）；
     - iverilog 编译通过（+0.15）；
     - 全部官方测试点通过（+1.00）；
     - 通过后可选 Verilator 可综合静态检查无严重告警（+0.10）；
     - 最小编辑约束：改动简洁（<=6 行且词法改动 <=12%）额外 +0.05；
       过度编辑（>15 行或词法改动 >25%）按超额比例平滑扣分（最高 -0.40），
       从根源抑制模型通过“整文件重写”刷高 Pass@1 的奖励作弊行为。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verilog_sft.judge import (
    TestcaseSpec,
    VerilogTestcaseStore,
    judge_all_tcs,
)
from verilog_sft.patch import (
    apply_search_replace_patch_detailed,
    compute_edit_metrics,
)

# Verilator 严重硬件缺陷告警白名单（命中则不给可综合清洁加分）
SEVERE_VERILATOR_TAGS: frozenset[str] = frozenset(
    {
        "LATCH",
        "BLKSEQ",
        "COMBDLY",
        "MULTIDRIVEN",
        "UNOPTFLAT",
        "PROCASSINIT",
        "IMPLICIT",
    }
)
_RE_VERILATOR_WARN = re.compile(r"%Warning-([A-Z0-9_]+):")
_RE_VERILATOR_ERR = re.compile(r"^%Error", re.MULTILINE)


@dataclass(frozen=True)
class RewardConfig:
    """可验证奖励权重与防过度编辑超参配置。"""

    mode: str = "composite"  # "binary" | "composite"
    use_verilator: bool = False
    max_lines_free: int = 15
    max_tok_ratio_free: float = 0.25
    compact_lines_bonus_thresh: int = 6
    compact_tok_ratio_bonus_thresh: float = 0.12
    over_edit_max_penalty: float = 0.40
    compile_timeout: float = 10.0
    sim_timeout: float = 5.0


def check_verilator_clean(code: str, timeout: float = 5.0) -> tuple[bool, list[str]]:
    """使用 Verilator 静态检查代码是否无报错与严重可综合告警。"""
    if shutil.which("verilator") is None:
        return True, []
    with tempfile.TemporaryDirectory(prefix="vlint_rw_") as td:
        sol = os.path.join(td, "solution.v")
        with open(sol, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                ["verilator", "--lint-only", "-Wall", "--no-timing", sol],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, ["VERILATOR_TIMEOUT"]
        out = (proc.stderr or "") + "\n" + (proc.stdout or "")
        issues: list[str] = []
        if _RE_VERILATOR_ERR.search(out):
            issues.append("VERILATOR_ERROR")
        for tag in sorted(set(_RE_VERILATOR_WARN.findall(out))):
            if tag in SEVERE_VERILATOR_TAGS:
                issues.append(f"V_WARN_{tag}")
        return len(issues) == 0, issues


def compute_over_edit_penalty(
    edit_metrics: dict[str, Any],
    cfg: RewardConfig,
) -> tuple[float, float, bool]:
    """根据改动行数与词法改动比例，返回 (compact_bonus, penalty, is_over_edit)。"""
    lc = int(edit_metrics.get("lines_changed", 0))
    tr = float(edit_metrics.get("tok_edit_ratio", 0.0))

    over_lines = max(0.0, (lc - cfg.max_lines_free) / max(1.0, float(cfg.max_lines_free)))
    over_tok = max(0.0, (tr - cfg.max_tok_ratio_free) / max(0.05, cfg.max_tok_ratio_free))
    severity = max(over_lines, over_tok)
    is_over = (lc > cfg.max_lines_free) or (tr > cfg.max_tok_ratio_free)

    if is_over:
        penalty = min(cfg.over_edit_max_penalty, round(cfg.over_edit_max_penalty * min(1.0, severity), 4))
        return 0.0, penalty, True

    compact_bonus = (
        0.05
        if (lc <= cfg.compact_lines_bonus_thresh and tr <= cfg.compact_tok_ratio_bonus_thresh)
        else 0.0
    )
    return compact_bonus, 0.0, False


def score_single_completion(
    fail_code: str,
    completion: str,
    tcs: list[TestcaseSpec],
    cfg: RewardConfig | None = None,
) -> dict[str, Any]:
    """对单条模型补丁生成打分，返回标量 reward 与细粒度诊断字段。"""
    rcfg = cfg or RewardConfig()
    repaired, apply_err, match_level = apply_search_replace_patch_detailed(
        fail_code, completion, strict=False
    )

    if repaired is None:
        rw = -0.10 if (rcfg.mode == "composite" and apply_err == "thinking_unclosed") else 0.0
        return {
            "reward": rw,
            "applied": False,
            "apply_err": apply_err,
            "match_level": None,
            "compiled": False,
            "passed": False,
            "judge_result": "APPLY_FAIL",
            "is_over_edit": False,
            "verilator_clean": None,
            "edit_metrics": None,
        }

    edit_m = compute_edit_metrics(fail_code, repaired)
    jres = judge_all_tcs(
        repaired,
        tcs,
        compile_timeout=rcfg.compile_timeout,
        sim_timeout=rcfg.sim_timeout,
    )
    compiled = jres.error_type != "CE"
    passed = bool(jres.passed)

    if rcfg.mode == "binary":
        _, _, is_over = compute_over_edit_penalty(edit_m, rcfg)
        return {
            "reward": 1.0 if passed else 0.0,
            "applied": True,
            "apply_err": "ok",
            "match_level": match_level,
            "compiled": compiled,
            "passed": passed,
            "judge_result": jres.error_type,
            "is_over_edit": is_over,
            "verilator_clean": None,
            "edit_metrics": edit_m,
        }

    # 复合奖励分项累加
    reward = 0.10 if match_level == "exact" else 0.05
    if compiled:
        reward += 0.15
    compact_bonus, over_penalty, is_over = compute_over_edit_penalty(edit_m, rcfg)
    verilator_clean: bool | None = None
    verilator_issues: list[str] = []

    if passed:
        reward += 1.00 + compact_bonus - over_penalty
        if rcfg.use_verilator:
            verilator_clean, verilator_issues = check_verilator_clean(repaired)
            if verilator_clean:
                reward += 0.10
    else:
        # 未通过但严重过度编辑也轻度扣分，避免探索期往整文件重写漂移
        reward -= round(over_penalty * 0.25, 4)

    return {
        "reward": round(reward, 4),
        "applied": True,
        "apply_err": "ok",
        "match_level": match_level,
        "compiled": compiled,
        "passed": passed,
        "judge_result": jres.error_type,
        "is_over_edit": is_over,
        "over_edit_penalty": over_penalty,
        "verilator_clean": verilator_clean,
        "verilator_issues": verilator_issues,
        "edit_metrics": edit_m,
    }


_RW_SPECS: dict[int, list[TestcaseSpec]] = {}
_RW_CFG: RewardConfig = RewardConfig()


def _init_rw_worker(specs: dict[int, list[TestcaseSpec]], cfg: RewardConfig) -> None:
    global _RW_SPECS, _RW_CFG
    _RW_SPECS = specs
    _RW_CFG = cfg


def _eval_rw_item(item: tuple[int, str, str]) -> dict[str, Any]:
    pid, fail_code, completion = item
    return score_single_completion(fail_code, completion, _RW_SPECS.get(pid, []), _RW_CFG)


class VerilogBatchRewardEngine:
    """持久化多进程 Verilog 奖励打分器，供 GRPO 训练循环每步毫秒级批量调用。"""

    def __init__(
        self,
        problems_json: Path,
        testcases_dir: Path,
        *,
        cfg: RewardConfig | None = None,
        workers: int = 8,
        problem_ids: set[int] | None = None,
    ) -> None:
        self.cfg = cfg or RewardConfig()
        self.workers = max(1, workers)
        self._store = VerilogTestcaseStore(
            problems_json, testcases_dir, problem_ids=problem_ids
        )
        self._specs = self._store.build()
        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_init_rw_worker,
            initargs=(self._specs, self.cfg),
        )

    def score_batch(
        self,
        problem_ids: list[int],
        fail_codes: list[str],
        completions: list[str],
    ) -> list[dict[str, Any]]:
        """并发对一批 (problem_id, fail_code, completion) 执行真值打分。"""
        items = list(zip(problem_ids, fail_codes, completions))
        if not items:
            return []
        chunk = max(1, len(items) // (self.workers * 4))
        return list(self._pool.map(_eval_rw_item, items, chunksize=chunk))

    def close(self) -> None:
        """关闭进程池并清理临时解压测试点目录。"""
        self._pool.shutdown(wait=True)
        self._store.cleanup()

    def __enter__(self) -> "VerilogBatchRewardEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
