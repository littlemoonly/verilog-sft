#!/usr/bin/env python3
"""[已停用 / Legacy V1] 旧版 clean-data.md（Stage 1–8）清洗流水线审计工具。

注意：
  - 本模块对应旧版方案（data/clean-data.md），已随流水线切换至 V2 方案
    （data/verilog-sft-pipeline-v2.md）正式停用；
  - 仅保留供历史脚本 stage1_clean.py 与 stage2_verify.py 兼容参考，
    V2 及后续所有新脚本严禁再引入本模块，历史产物已归档至 data/cleaned/audit/legacy_v1/。
"""

from __future__ import annotations

import json
import random
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

warnings.warn(
    "scripts/audit_utils.py 属于旧版 clean-data.md 流水线，已停用；"
    "V2 新脚本请将报告直接写入 data/cleaned/audit/v2/，勿再引用本模块。",
    DeprecationWarning,
    stacklevel=2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DIR = REPO_ROOT / "data" / "cleaned"
AUDIT_DIR = CLEANED_DIR / "audit"


def _clip(text: str, max_chars: int = 240) -> str:
    """截断过长预览片段，避免审计日志被单条超长代码撑爆。"""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ... (truncated)"


def _md_code_fence(text: str, lang: str = "") -> str:
    """安全包裹代码块，若文本内含反引号则自动升级围栏长度。"""
    fence = "````" if "```" in text else "```"
    return f"{fence}{lang}\n{text}\n{fence}"


class _Reservoir:
    """固定容量蓄水池抽样器：流式扫描全量数据时保证每条样本等概率入选。"""

    def __init__(self, k: int, rng: random.Random) -> None:
        self.k = k
        self.rng = rng
        self.seen = 0
        self.items: list[dict[str, Any]] = []

    def add(self, item: dict[str, Any]) -> None:
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = item


class StageAudit:
    """单阶段清洗审计记录器，按领域（verilog / mars）独立统计并抽样。"""

    def __init__(
        self,
        stage_id: str,
        title: str,
        sample_size: int = 5,
        seed: int = 42,
        audit_dir: Path = AUDIT_DIR,
    ) -> None:
        self.stage_id = stage_id
        self.title = title
        self.sample_size = sample_size
        self.audit_dir = audit_dir
        self._rng = random.Random(seed)

        self._domains: list[str] = []
        self._entered: Counter[str] = Counter()
        self._kept: Counter[str] = Counter()
        self._drop_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._drop_samples: dict[str, dict[str, _Reservoir]] = defaultdict(dict)
        self._mod_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._mod_samples: dict[str, dict[str, _Reservoir]] = defaultdict(dict)
        self._extras: dict[str, dict[str, Any]] = defaultdict(dict)
        self._assertions: list[dict[str, Any]] = []

    def _ensure_domain(self, domain: str) -> None:
        if domain not in self._domains:
            self._domains.append(domain)

    def enter(self, domain: str) -> None:
        """记录进入当前阶段的样本数。"""
        self._ensure_domain(domain)
        self._entered[domain] += 1

    def keep(self, domain: str) -> None:
        """记录通过当前阶段并保留下来的样本数。"""
        self._ensure_domain(domain)
        self._kept[domain] += 1

    def drop(
        self,
        domain: str,
        reason: str,
        rec: dict[str, Any],
        detail: str = "",
        snippet: str = "",
    ) -> None:
        """记录被剔除样本及其原因，并通过蓄水池均匀抽样。"""
        self._ensure_domain(domain)
        self._drop_counts[domain][reason] += 1
        res = self._drop_samples[domain].get(reason)
        if res is None:
            res = _Reservoir(self.sample_size, self._rng)
            self._drop_samples[domain][reason] = res
        res.add(
            {
                "pair_id": rec.get("pair_id", ""),
                "problem_id": rec.get("problem_id"),
                "detail": _clip(detail, 240),
                "snippet": _clip(snippet, 300),
            }
        )

    def modify(
        self,
        domain: str,
        tag: str,
        rec: dict[str, Any],
        before: str = "",
        after: str = "",
        detail: str = "",
    ) -> None:
        """记录原地修改类规则（如脱敏、去模板、裁剪 hunk）的命中次数与前后对比抽样。"""
        self._ensure_domain(domain)
        self._mod_counts[domain][tag] += 1
        res = self._mod_samples[domain].get(tag)
        if res is None:
            res = _Reservoir(self.sample_size, self._rng)
            self._mod_samples[domain][tag] = res
        res.add(
            {
                "pair_id": rec.get("pair_id", ""),
                "problem_id": rec.get("problem_id"),
                "detail": _clip(detail, 200),
                "before": _clip(before, 260),
                "after": _clip(after, 260),
            }
        )

    def set_extra(self, domain: str, key: str, value: Any) -> None:
        """附加领域级补充指标（如编码分布、错误类型分布、直方图等）。"""
        self._ensure_domain(domain)
        self._extras[domain][key] = value

    def record_assertion(self, name: str, passed: bool, detail: str = "") -> None:
        """记录阶段验收断言结果。"""
        self._assertions.append({"name": name, "passed": bool(passed), "detail": detail})

    def build_payload(self, warn_drop_ratio: float = 0.4) -> dict[str, Any]:
        """校验计数守恒并构造结构化审计结果。"""
        domains_out: dict[str, Any] = {}
        warnings: list[str] = []

        for dom in self._domains:
            entered = self._entered[dom]
            kept = self._kept[dom]
            dropped = sum(self._drop_counts[dom].values())
            # 硬守恒校验：防止遗漏分支或重复计数
            if entered != kept + dropped:
                raise AssertionError(
                    f"[{self.stage_id}/{dom}] 漏斗计数不守恒: "
                    f"entered={entered} != kept({kept}) + dropped({dropped})"
                )

            keep_rate = round(kept / entered, 4) if entered else 0.0
            drop_rate = round(dropped / entered, 4) if entered else 0.0

            if entered > 0 and keep_rate < 0.1:
                warnings.append(f"[{dom}] 留存率过低 ({keep_rate:.1%})，请检查过滤规则是否误杀")
            for reason, cnt in self._drop_counts[dom].items():
                if entered > 0 and (cnt / entered) > warn_drop_ratio:
                    warnings.append(
                        f"[{dom}] 单一规则 '{reason}' 剔除占比过高 ({cnt}/{entered} = {cnt/entered:.1%})"
                    )

            domains_out[dom] = {
                "entered": entered,
                "kept": kept,
                "dropped": dropped,
                "keep_rate": keep_rate,
                "drop_rate": drop_rate,
                "drop_reasons": dict(self._drop_counts[dom].most_common()),
                "drop_samples": {
                    reason: self._drop_samples[dom][reason].items
                    for reason, _ in self._drop_counts[dom].most_common()
                },
                "modifications": dict(self._mod_counts[dom].most_common()),
                "modification_samples": {
                    tag: self._mod_samples[dom][tag].items
                    for tag, _ in self._mod_counts[dom].most_common()
                },
                "extras": self._extras[dom],
            }

        for a in self._assertions:
            if not a["passed"]:
                warnings.append(f"[验收断言失败] {a['name']}: {a['detail']}")

        return {
            "stage_id": self.stage_id,
            "title": self.title,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "warnings": warnings,
            "assertions": self._assertions,
            "domains": domains_out,
        }

    def save(self, warn_drop_ratio: float = 0.4, rebuild_funnel: bool = True) -> tuple[Path, Path]:
        """保存单阶段 JSON + Markdown 审计日志，并按需刷新全局漏斗报告。"""
        payload = self.build_payload(warn_drop_ratio=warn_drop_ratio)
        self.audit_dir.mkdir(parents=True, exist_ok=True)

        json_path = self.audit_dir / f"{self.stage_id}_audit.json"
        md_path = self.audit_dir / f"{self.stage_id}_audit.md"

        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(render_stage_markdown(payload), encoding="utf-8")

        if rebuild_funnel:
            build_funnel_report(self.audit_dir, self.audit_dir.parent)

        # 终端打印醒目告警（若有）
        for w in payload["warnings"]:
            print(f"  [AUDIT WARNING] {w}", flush=True)

        return json_path, md_path


def render_stage_markdown(payload: dict[str, Any]) -> str:
    """将单阶段审计 JSON 渲染为便于人工快速核查的 Markdown 报告。"""
    lines: list[str] = [
        f"# {payload['title']}（`{payload['stage_id']}` 审计日志）",
        "",
        f"> 生成时间：`{payload['generated_at']}`",
        "",
    ]

    if payload["warnings"]:
        lines.append("## 告警")
        lines.append("")
        for w in payload["warnings"]:
            lines.append(f"- **WARNING**：{w}")
        lines.append("")

    # 1. 漏斗总表
    lines.extend(
        [
            "## 1. 漏斗统计",
            "",
            "| 领域 | 进入条数 | 保留条数 | 剔除条数 | 留存率 |",
            "| :--- | --: | --: | --: | --: |",
        ]
    )
    for dom, info in payload["domains"].items():
        lines.append(
            f"| `{dom}` | {info['entered']:,} | {info['kept']:,} | "
            f"{info['dropped']:,} | {info['keep_rate']:.2%} |"
        )
    lines.append("")

    # 2. 验收断言
    if payload["assertions"]:
        lines.extend(["## 2. 验收断言", ""])
        for a in payload["assertions"]:
            mark = "PASS" if a["passed"] else "FAIL"
            detail = f"（{a['detail']}）" if a["detail"] else ""
            lines.append(f"- `[{mark}]` {a['name']}{detail}")
        lines.append("")

    # 3. 分领域详细分布与抽样
    for dom, info in payload["domains"].items():
        lines.append(f"## 领域详情：`{dom}`")
        lines.append("")

        if info["extras"]:
            lines.append("### 补充分布")
            lines.append("")
            for k, v in info["extras"].items():
                lines.append(f"- **`{k}`**：`{json.dumps(v, ensure_ascii=False)}`")
            lines.append("")

        # 剔除原因分布 + 抽样
        lines.append("### 剔除原因分布与抽样（每类最多 5 条均匀抽样）")
        lines.append("")
        if not info["drop_reasons"]:
            lines.append("- 本阶段无剔除记录。")
            lines.append("")
        else:
            lines.extend(["| 剔除原因 | 剔除条数 | 占进入比例 |", "| :--- | --: | --: |"])
            entered = info["entered"] or 1
            for reason, cnt in info["drop_reasons"].items():
                lines.append(f"| `{reason}` | {cnt:,} | {cnt / entered:.2%} |")
            lines.append("")

            for reason, samples in info["drop_samples"].items():
                lines.append(f"#### 剔除抽样：`{reason}`（共 {info['drop_reasons'][reason]:,} 条）")
                lines.append("")
                for idx, s in enumerate(samples, 1):
                    detail = f" | {s['detail']}" if s.get("detail") else ""
                    lines.append(
                        f"{idx}. `{s['pair_id']}` (problem `{s['problem_id']}`){detail}"
                    )
                    if s.get("snippet"):
                        lines.append("")
                        lines.append(_md_code_fence(s["snippet"], "text"))
                lines.append("")

        # 修改类规则分布 + 前后对比抽样
        if info["modifications"]:
            lines.append("### 修改类规则命中与前后对比抽样（每类最多 5 条）")
            lines.append("")
            lines.extend(["| 修改规则 | 命中条数 | 占保留比例 |", "| :--- | --: | --: |"])
            kept = info["kept"] or 1
            for tag, cnt in info["modifications"].items():
                lines.append(f"| `{tag}` | {cnt:,} | {cnt / kept:.2%} |")
            lines.append("")

            for tag, samples in info["modification_samples"].items():
                lines.append(f"#### 修改抽样：`{tag}`（共 {info['modifications'][tag]:,} 条）")
                lines.append("")
                for idx, s in enumerate(samples, 1):
                    detail = f" | {s['detail']}" if s.get("detail") else ""
                    lines.append(
                        f"{idx}. `{s['pair_id']}` (problem `{s['problem_id']}`){detail}"
                    )
                    if s.get("before") or s.get("after"):
                        lines.append("")
                        lines.append(_md_code_fence(f"[BEFORE]\n{s.get('before', '')}\n\n[AFTER]\n{s.get('after', '')}", "text"))
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _stage_sort_key(path: Path) -> tuple[int, str]:
    """按 s1, s2, ..., s8 自然顺序排列单阶段审计文件。"""
    m = re.match(r"s(\d+)_audit\.json$", path.name)
    return (int(m.group(1)) if m else 999, path.name)


def build_funnel_report(
    audit_dir: Path = AUDIT_DIR,
    out_dir: Path = CLEANED_DIR,
) -> tuple[Path, Path]:
    """聚合所有已完成阶段的 s*_audit.json，输出全局 cleaning_report.{json,md}。"""
    stage_files = sorted(audit_dir.glob("s*_audit.json"), key=_stage_sort_key)
    stages = [json.loads(p.read_text(encoding="utf-8")) for p in stage_files]

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stages_completed": [s["stage_id"] for s in stages],
        "stages": [
            {
                "stage_id": s["stage_id"],
                "title": s["title"],
                "warnings": s.get("warnings", []),
                "assertions": s.get("assertions", []),
                "domains": {
                    dom: {
                        "entered": info["entered"],
                        "kept": info["kept"],
                        "dropped": info["dropped"],
                        "keep_rate": info["keep_rate"],
                        "top_drop_reasons": dict(list(info["drop_reasons"].items())[:3]),
                    }
                    for dom, info in s["domains"].items()
                },
            }
            for s in stages
        ],
    }

    md_lines = [
        "# 数据清洗全流程审计总览（Cleaning Funnel Report）",
        "",
        f"> 更新时间：`{summary['generated_at']}` | 已完成阶段：{', '.join(f'`{x}`' for x in summary['stages_completed'])}",
        "",
    ]

    all_domains: list[str] = []
    for s in summary["stages"]:
        for dom in s["domains"]:
            if dom not in all_domains:
                all_domains.append(dom)

    for dom in all_domains:
        md_lines.extend(
            [
                f"## `{dom}` 清洗漏斗",
                "",
                "| 阶段 | 进入条数 | 保留条数 | 剔除条数 | 阶段留存率 | Top 剔除原因 | 详细日志 |",
                "| :--- | --: | --: | --: | --: | :--- | :--- |",
            ]
        )
        for s in summary["stages"]:
            info = s["domains"].get(dom)
            if not info:
                continue
            top_str = ", ".join(f"`{k}`:{v:,}" for k, v in info["top_drop_reasons"].items()) or "—"
            sid = s["stage_id"]
            md_lines.append(
                f"| `{sid}` {s['title']} | {info['entered']:,} | {info['kept']:,} | "
                f"{info['dropped']:,} | {info['keep_rate']:.2%} | {top_str} | "
                f"[{sid}_audit.md](./audit/{sid}_audit.md) |"
            )
        md_lines.append("")

    # 汇总全部阶段告警
    all_warnings = [
        f"- `{s['stage_id']}`：{w}" for s in summary["stages"] for w in s["warnings"]
    ]
    if all_warnings:
        md_lines.extend(["## 跨阶段告警汇总", "", *all_warnings, ""])

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cleaning_report.json"
    md_path = out_dir / "cleaning_report.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    return json_path, md_path


def write_blind_review_md(
    records: list[dict[str, Any]],
    out_path: Path = AUDIT_DIR / "blind_review_40.md",
    total_samples: int = 40,
    seed: int = 42,
) -> Path:
    """按 (domain, error_type) 分层抽样生成人工盲审 Markdown 清单（供 Stage 8 调用）。"""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[(rec.get("domain", "unknown"), rec.get("error_type", "UNKNOWN"))].append(rec)

    selected: list[dict[str, Any]] = []
    n_total = len(records) or 1
    # 按各桶占比分配配额，每桶至少抽 1 条（若样本非空）
    for key, items in sorted(buckets.items()):
        quota = max(1, round(total_samples * len(items) / n_total))
        chosen = rng.sample(items, min(quota, len(items)))
        selected.extend(chosen)

    if len(selected) > total_samples:
        selected = rng.sample(selected, total_samples)
    rng.shuffle(selected)

    lines = [
        f"# 最终数据集人工盲审单（共 {len(selected)} 条）",
        "",
        f"> 生成时间：`{datetime.now().isoformat(timespec='seconds')}` | 抽样种子：`{seed}`",
        "> 盲审目标：核查通过率 `>= 95%`；若发现系统性瑕疵，请回溯对应 Stage 规则重跑。",
        "",
    ]

    for idx, rec in enumerate(selected, 1):
        dom = rec.get("domain", "")
        lang = "verilog" if dom == "verilog" else "mips"
        lines.extend(
            [
                f"## 样本 #{idx:02d}：`{rec.get('pair_id', '')}`",
                f"- **领域**：`{dom}` | **题号**：`{rec.get('problem_id')}` | **错误类型**：`{rec.get('error_type', '')}` | **切分**：`{rec.get('split', '-')}`",
                "",
                "**盲审核查项**：",
                "- [ ] 无乱码 / 无 PII / 无模板残留",
                "- [ ] `fail_comment` 与错误代码一致且清晰",
                "- [ ] 无过度编辑 / 无冗余 hunk",
                "- [ ] `SEARCH/REPLACE` 上下文自然且无歧义",
                "",
                "**清洗后 `fail_comment`**：",
                _md_code_fence(rec.get("fail_comment", ""), "text"),
                "",
                "**错误代码 `fail_code`**：",
                _md_code_fence(rec.get("fail_code", ""), lang),
                "",
            ]
        )
        if rec.get("target_patch"):
            lines.extend(["**目标 `SEARCH/REPLACE` 补丁**：", _md_code_fence(rec["target_patch"], "diff"), ""])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path
