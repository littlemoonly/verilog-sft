"""一键编排并运行 P0.0 -> P0.1 -> P0.2 -> P0.3 -> P1 -> P2 全套 Codex CLI 合成流水线。

用法示例：
  # 1) 全阶段冒烟测试（每阶段仅跑 1-2 批，检查格式与样例质量）
  python3 scripts/synth/run_all.py --smoke --workers 4

  # 2) 全速正式批跑（按 P0 -> P1 -> P2 顺序，支持随时中断与断点续传）
  python3 scripts/synth/run_all.py --workers 6 --effort medium

  # 3) 仅重跑或单独运行某几个阶段
  python3 scripts/synth/run_all.py --stages p1,p2 --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.synth.codex_runner import SYNTH_DIR, CodexConfig
from scripts.synth.p0_specs_and_taxonomy import (
    SPEC_OUT,
    TAXONOMY_OUT,
    run_p0_extract_taxonomy,
    run_p0_reconstruct_specs,
)
from scripts.synth.p0_tail_augment import (
    TAIL_AC_OUT,
    TAIL_BUGS_OUT,
    run_p0_tail_ac,
    run_p0_tail_bugs,
)
from scripts.synth.p1_rescue_big_diff import P1_OUT, run_p1_rescue
from scripts.synth.p2_distill_cot_hints import P2_OUT, run_p2_distill

ALL_STAGES = ("p0_spec", "p0_tax", "p0_ac", "p0_bug", "p1", "p2")


def print_summary() -> None:
    """扫描 `data/synthetic/` 并打印各阶段当前累计落盘条数与核心质量指标。"""
    print("\n================ 合成产物汇总看板 ================")
    for label, path in (
        ("P0.0 全量规范题面", SPEC_OUT),
        ("P0.2 长尾多样AC", TAIL_AC_OUT),
        ("P0.3 长尾Bug注入", TAIL_BUGS_OUT),
        ("P1 大Diff最小修复", P1_OUT),
        ("P2 CoT+提示蒸馏", P2_OUT),
    ):
        if not path.exists():
            print(f"- {label:16s}: 尚未生成")
            continue
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        extra = ""
        if path == SPEC_OUT and rows:
            gate_ok = sum(1 for r in rows if r.get("gate_ok"))
            wave_ok = sum(1 for r in rows if r.get("has_waveform_table"))
            extra = (
                f" | 门控通过={gate_ok}/{len(rows)} ({gate_ok/len(rows)*100:.1f}%) "
                f"| 含时序/样例表={wave_ok}/{len(rows)}"
            )
        elif path == TAIL_BUGS_OUT and rows:
            rt = sum(1 for r in rows if r.get("roundtrip_exact"))
            c1 = sum(1 for r in rows if r.get("hint_l1_clean") and r.get("hint_l2_clean"))
            extra = f" | 往返精确还原={rt}/{len(rows)} ({rt/len(rows)*100:.1f}%) | 提示无泄题={c1}/{len(rows)}"
        elif path == P1_OUT and rows:
            fixable = [r for r in rows if r.get("can_minimal_fix")]
            applied = sum(1 for r in fixable if r.get("patch_apply_ok"))
            c1 = sum(1 for r in rows if r.get("hint_l1_clean") and r.get("hint_l2_clean"))
            extra = (
                f" | 可最小修复={len(fixable)}/{len(rows)} | "
                f"Patch精确Apply={applied}/{max(1, len(fixable))} | 提示无泄题={c1}/{len(rows)}"
            )
        elif path == P2_OUT and rows:
            valid = sum(1 for r in rows if r.get("is_valid_minimal_pair"))
            c1 = sum(1 for r in rows if r.get("hint_l1_clean") and r.get("hint_l2_clean"))
            extra = f" | 有效最小对={valid}/{len(rows)} | 提示无泄题={c1}/{len(rows)}"
        print(f"- {label:16s}: {len(rows):5d} 条 ({path.name}){extra}")

    if TAXONOMY_OUT.exists():
        tax = json.loads(TAXONOMY_OUT.read_text(encoding="utf-8"))
        vc = len(tax.get("verilog", {}).get("categories", []))
        mc = len(tax.get("mars", {}).get("categories", []))
        print(f"- {'P0.1 真实错因表':16s}: Verilog={vc}类, MARS={mc}类 ({TAXONOMY_OUT.name})")
    print("==================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Codex CLI 合成数据总控流水线")
    parser.add_argument(
        "--stages",
        default=",".join(ALL_STAGES),
        help=f"逗号分隔要执行的阶段，可选：{','.join(ALL_STAGES)}",
    )
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--service-tier", default="priority")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--tail-threshold", type=int, default=30)
    parser.add_argument("--p1-verilog", type=int, default=2400)
    parser.add_argument("--p1-mars", type=int, default=1600)
    parser.add_argument("--p2-verilog", type=int, default=3000)
    parser.add_argument("--p2-mars", type=int, default=2000)
    parser.add_argument("--smoke", action="store_true", help="全阶段极小冒烟测试")
    args = parser.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"未知阶段: {unknown}，支持: {ALL_STAGES}")

    cfg = CodexConfig(
        model=args.model,
        effort=args.effort,
        service_tier=args.service_tier,
        timeout_sec=args.timeout,
        workers=args.workers,
    )
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(
        f"启动合成流水线 | stages={stages} | model={cfg.model} | effort={cfg.effort} | "
        f"workers={cfg.workers} | smoke={args.smoke}"
    )

    if "p0_spec" in stages:
        run_p0_reconstruct_specs(cfg, smoke=args.smoke)
    if "p0_tax" in stages:
        run_p0_extract_taxonomy(cfg, smoke=args.smoke)
    if "p0_ac" in stages:
        run_p0_tail_ac(cfg, tail_threshold=args.tail_threshold, smoke=args.smoke)
    if "p0_bug" in stages:
        run_p0_tail_bugs(cfg, tail_threshold=args.tail_threshold, smoke=args.smoke)
    if "p1" in stages:
        run_p1_rescue(
            cfg,
            target_verilog=args.p1_verilog,
            target_mars=args.p1_mars,
            smoke=args.smoke,
        )
    if "p2" in stages:
        run_p2_distill(
            cfg,
            target_verilog=args.p2_verilog,
            target_mars=args.p2_mars,
            smoke=args.smoke,
        )

    print(f"全部选定阶段执行完成，总耗时 {(time.time() - t0) / 60.0:.2f} 分钟。")
    print_summary()


if __name__ == "__main__":
    main()
