#!/usr/bin/env python3
"""Error Discovery 轻量本地 HTTP 服务（纯 Python 标准库，无第三方依赖）。

提供接口：
  GET  /                    -> 交互式 Diff 复核 HTML 应用
  GET  /api/samples         -> 当前抽样列表（附完整代码、Diff、题面与测试台）
  POST /api/samples         -> 追加新抽样记录（由 Agent 广度/深度探索动态推送）
  GET  /api/record/<id>     -> 读取全量语料中任意单条富上下文记录
  GET  /api/annotations     -> 读取当前人工标注
  POST /api/annotations     -> 原子落盘人工标注
  GET  /api/graph           -> 2D 聚类散点与凸包数据（实时叠加抽样与标注状态）
  GET  /api/patterns        -> 读取 Agent 整理的失败模式分类表
  POST /api/patterns        -> 推送更新后的失败模式分类表
  GET  /api/suggestions     -> 读取 Agent 扫描产生的候选标注建议
  POST /api/suggestions     -> 推送候选标注建议
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data/cleaned/audit/error_discovery_s2"
HTML_PATH = Path(__file__).resolve().parent / "index.html"


class DataStore:
    """线程安全的本地 JSON 文件存储封装，负责原子读写与全量语料索引。"""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self.corpus_list: list[dict[str, Any]] = []
        self.corpus_by_id: dict[str, dict[str, Any]] = {}
        self.reload_corpus()

    def reload_corpus(self) -> None:
        """从 corpus.json 加载全部 249 条富上下文异常记录。"""
        corpus_path = self.data_dir / "corpus.json"
        if corpus_path.exists():
            self.corpus_list = json.loads(corpus_path.read_text(encoding="utf-8"))
            self.corpus_by_id = {r["id"]: r for r in self.corpus_list}

    def _read_json(self, name: str, default: Any) -> Any:
        p = self.data_dir / name
        if not p.exists():
            return default
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json_atomic(self, name: str, obj: Any) -> None:
        """先写临时文件再 os.replace，避免前端高频自动保存时读到半截 JSON。"""
        p = self.data_dir / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def get_samples(self) -> list[dict[str, Any]]:
        with self._lock:
            entries = self._read_json("samples.json", [])
        out: list[dict[str, Any]] = []
        for e in entries:
            rec_id = e["id"] if isinstance(e, dict) else str(e)
            rec = self.corpus_by_id.get(rec_id)
            if not rec:
                continue
            enriched = dict(rec)
            if isinstance(e, dict):
                enriched["selection_reason"] = e.get("selection_reason", "sample")
            else:
                enriched["selection_reason"] = "sample"
            out.append(enriched)
        return out

    def add_samples(self, payload: Any) -> list[dict[str, Any]]:
        """支持传入完整列表或增量列表，自动按 id 去重追加。"""
        items = payload.get("samples", payload) if isinstance(payload, dict) else payload
        replace = bool(payload.get("replace", False)) if isinstance(payload, dict) else False
        if not isinstance(items, list):
            raise ValueError("samples payload must be a list or {samples: [...]}")

        with self._lock:
            existing = [] if replace else self._read_json("samples.json", [])
            seen = {e["id"] if isinstance(e, dict) else str(e) for e in existing}
            for it in items:
                rec_id = it["id"] if isinstance(it, dict) else str(it)
                if rec_id in seen or rec_id not in self.corpus_by_id:
                    continue
                reason = it.get("selection_reason", "agent_added") if isinstance(it, dict) else "agent_added"
                existing.append(
                    {
                        "id": rec_id,
                        "selection_reason": reason,
                        "cluster": self.corpus_by_id[rec_id].get("cluster", 0),
                    }
                )
                seen.add(rec_id)
            self._write_json_atomic("samples.json", existing)
        return self.get_samples()

    def get_record(self, rec_id: str) -> dict[str, Any] | None:
        rec = self.corpus_by_id.get(rec_id)
        return dict(rec) if rec else None

    def get_annotations(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_json("annotations.json", [])

    def save_annotations(self, annotations: Any) -> list[dict[str, Any]]:
        if not isinstance(annotations, list):
            raise ValueError("annotations must be a list")
        with self._lock:
            self._write_json_atomic("annotations.json", annotations)
        return annotations

    def get_judgments(self) -> dict[str, Any]:
        """读取整条样本的三态审核结论（pass / fail / defer 与整条备注）。"""
        with self._lock:
            data = self._read_json("judgments.json", {})
            return data if isinstance(data, dict) else {}

    def save_judgments(self, judgments: Any) -> dict[str, Any]:
        """原子保存整条样本的三态审核结论字典（以 record_id 为键）。"""
        if not isinstance(judgments, dict):
            raise ValueError("judgments must be an object")
        with self._lock:
            self._write_json_atomic("judgments.json", judgments)
        return judgments

    def get_patterns(self) -> dict[str, Any]:
        with self._lock:
            return self._read_json("patterns.json", {})

    def save_patterns(self, patterns: Any) -> dict[str, Any]:
        if not isinstance(patterns, dict):
            raise ValueError("patterns must be an object")
        with self._lock:
            self._write_json_atomic("patterns.json", patterns)
        return patterns

    def get_suggestions(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_json("suggestions.json", [])

    def save_suggestions(self, suggestions: Any) -> list[dict[str, Any]]:
        if not isinstance(suggestions, list):
            raise ValueError("suggestions must be a list")
        with self._lock:
            self._write_json_atomic("suggestions.json", suggestions)
        return suggestions

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            return self._read_json("pool_summary.json", {})

    def get_graph(self) -> dict[str, Any]:
        with self._lock:
            graph = self._read_json("graph.json", {"nodes": [], "clusters": []})
            samples = self._read_json("samples.json", [])
            annotations = self._read_json("annotations.json", [])
            judgments = self._read_json("judgments.json", {})
        sample_ids = {e["id"] if isinstance(e, dict) else str(e) for e in samples}
        ann_cnt = Counter(a.get("record_id") for a in annotations if isinstance(a, dict))
        jud_map = judgments if isinstance(judgments, dict) else {}
        for node in graph.get("nodes", []):
            nid = node["id"]
            node["in_sample"] = nid in sample_ids
            node["annotation_count"] = ann_cnt.get(nid, 0)
            j = jud_map.get(nid)
            node["judgment"] = j.get("label") if isinstance(j, dict) else None
        return graph


def make_handler(store: DataStore, html_path: Path) -> type[BaseHTTPRequestHandler]:
    """构造绑定指定 DataStore 的 HTTP 请求处理器类。"""

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # 静默常规轮询访问日志，保持后台输出整洁
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_body_json(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                if not html_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                    return
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/samples":
                self._send_json(store.get_samples())
                return
            if path == "/api/annotations":
                self._send_json(store.get_annotations())
                return
            if path == "/api/judgments":
                self._send_json(store.get_judgments())
                return
            if path == "/api/graph":
                self._send_json(store.get_graph())
                return
            if path == "/api/patterns":
                self._send_json(store.get_patterns())
                return
            if path == "/api/suggestions":
                self._send_json(store.get_suggestions())
                return
            if path == "/api/summary":
                self._send_json(store.get_summary())
                return
            if path.startswith("/api/record/"):
                rec_id = unquote(path[len("/api/record/") :])
                rec = store.get_record(rec_id)
                if rec is None:
                    self._send_json({"error": "record not found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(rec)
                return

            self._send_json({"error": f"unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_body_json()
                if path == "/api/samples":
                    self._send_json(store.add_samples(payload))
                    return
                if path == "/api/annotations":
                    self._send_json(store.save_annotations(payload))
                    return
                if path == "/api/judgments":
                    self._send_json(store.save_judgments(payload))
                    return
                if path == "/api/patterns":
                    self._send_json(store.save_patterns(payload))
                    return
                if path == "/api/suggestions":
                    self._send_json(store.save_suggestions(payload))
                    return
                self._send_json({"error": f"unknown route: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ReviewHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Error Discovery 本地复核服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="数据目录路径")
    parser.add_argument("--html", type=Path, default=HTML_PATH, help="前端 HTML 页面路径")
    args = parser.parse_args()

    store = DataStore(args.data_dir)
    handler = make_handler(store, args.html)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[ErrorDiscovery] 服务已启动: http://{args.host}:{args.port} "
        f"(语料={len(store.corpus_list)} 条, 目录={args.data_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
