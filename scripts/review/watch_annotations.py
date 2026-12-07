#!/usr/bin/env python3
"""轻量轮询脚本：每 2 秒检查 annotations.json 变更并追加记录至日志文件。

遵循跨平台可靠性原则，不使用 inotifywait/fsevents，而是按内容哈希比对检测新增或删除标注。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANN_PATH = REPO_ROOT / "data/cleaned/audit/error_discovery_s2/annotations.json"
DEFAULT_LOG_PATH = REPO_ROOT / "data/cleaned/audit/error_discovery_s2/annotations_watch.log"


def main() -> None:
    parser = argparse.ArgumentParser(description="轮询监控 annotations.json 标注变更")
    parser.add_argument("--ann-path", type=Path, default=DEFAULT_ANN_PATH)
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    last_raw = args.ann_path.read_text(encoding="utf-8") if args.ann_path.exists() else ""
    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    with args.log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"[{datetime.now().strftime('%H:%M:%S')}] 开始轮询监控 {args.ann_path}\n")
        lf.flush()

    while True:
        time.sleep(args.interval)
        if not args.ann_path.exists():
            continue
        try:
            cur_raw = args.ann_path.read_text(encoding="utf-8")
        except Exception:
            continue
        if cur_raw != last_raw:
            last_raw = cur_raw
            try:
                data = json.loads(cur_raw)
                n_ann = len(data) if isinstance(data, list) else 0
                n_rec = len({a.get("record_id") for a in data if isinstance(a, dict)}) if isinstance(data, list) else 0
                latest = data[-1] if (isinstance(data, list) and data) else {}
                msg = (
                    f"[{datetime.now().strftime('%H:%M:%S')}] 标注已更新: "
                    f"共 {n_ann} 条标注（覆盖 {n_rec} 条样本）| 最新={latest.get('record_id', '-')}: {str(latest.get('note', ''))[:80]}\n"
                )
            except Exception as exc:
                msg = f"[{datetime.now().strftime('%H:%M:%S')}] 标注文件变化但解析失败: {exc}\n"
            with args.log_path.open("a", encoding="utf-8") as lf:
                lf.write(msg)
                lf.flush()
            print(msg, end="", flush=True)


if __name__ == "__main__":
    main()
