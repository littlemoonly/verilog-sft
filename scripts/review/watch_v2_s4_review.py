#!/usr/bin/env python3
"""轻量轮询脚本：每 2 秒检查 judgments.json 与 annotations.json 变更并写入监控日志。

使用跨平台的读取比对循环，避免依赖特定操作系统的文件事件接口。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_v2_s4"


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="轮询监控第四步审查判定与批注文件变更")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    ann_path = args.data_dir / "annotations.json"
    jud_path = args.data_dir / "judgments.json"
    log_path = args.data_dir / "review_watch.log"

    last_ann = _read_text(ann_path)
    last_jud = _read_text(jud_path)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"[{datetime.now().strftime('%H:%M:%S')}] 开始轮询监控 {args.data_dir}\n")
        lf.flush()

    while True:
        time.sleep(args.interval)
        cur_ann = _read_text(ann_path)
        cur_jud = _read_text(jud_path)
        if cur_ann == last_ann and cur_jud == last_jud:
            continue

        ts = datetime.now().strftime("%H:%M:%S")
        parts: list[str] = []

        if cur_jud != last_jud:
            last_jud = cur_jud
            try:
                jdata = json.loads(cur_jud) if cur_jud else {}
                cnt = Counter(v.get("label") for v in jdata.values() if isinstance(v, dict) and v.get("label"))
                latest_id = ""
                latest_ts = ""
                latest_note = ""
                for rid, v in jdata.items():
                    if isinstance(v, dict) and str(v.get("updated_at") or "") >= latest_ts:
                        latest_ts = str(v.get("updated_at") or "")
                        latest_id = rid
                        latest_note = str(v.get("note") or "")[:60]
                parts.append(
                    f"三态判定更新: 共 {len(jdata)} 条 "
                    f"(Pass={cnt.get('pass', 0)}, Fail={cnt.get('fail', 0)}, Defer={cnt.get('defer', 0)})"
                    f" | 最新={latest_id}({jdata.get(latest_id, {}).get('label', '-')}) {latest_note}"
                )
            except Exception as exc:
                parts.append(f"judgments.json 解析失败: {exc}")

        if cur_ann != last_ann:
            last_ann = cur_ann
            try:
                adata = json.loads(cur_ann) if cur_ann else []
                n_ann = len(adata) if isinstance(adata, list) else 0
                n_rec = len({a.get("record_id") for a in adata if isinstance(a, dict)}) if isinstance(adata, list) else 0
                latest = adata[-1] if (isinstance(adata, list) and adata) else {}
                parts.append(
                    f"行内批注更新: 共 {n_ann} 条（覆盖 {n_rec} 条样本）| 最新={latest.get('record_id', '-')}: "
                    f"{str(latest.get('note', ''))[:60]}"
                )
            except Exception as exc:
                parts.append(f"annotations.json 解析失败: {exc}")

        msg = f"[{ts}] " + " ; ".join(parts) + "\n"
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(msg)
            lf.flush()
        print(msg, end="", flush=True)


if __name__ == "__main__":
    main()
