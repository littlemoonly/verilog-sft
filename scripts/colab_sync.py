#!/usr/bin/env python3
"""通过 Google Colab 运行时代理 HTTP 接口快速上传/下载文件（自动分块，兼容大文件）。"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.error
import urllib.request
from pathlib import Path


def _ensure_remote_dirs(base_url: str, token: str, remote_path: str) -> None:
    """逐级确保远端父目录存在（Colab Jupyter Contents API 要求逐级创建）。"""
    parts = [p for p in remote_path.strip("/").split("/")[:-1] if p]
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}" if cur else p
        url = f"{base_url.rstrip('/')}/api/contents/{cur}"
        body = json.dumps({"type": "directory"}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-Colab-Runtime-Proxy-Token": token,
            },
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=30):
                pass
        except urllib.error.HTTPError as exc:
            # 409/400 表示目录已存在，直接忽略
            if exc.code not in (400, 409):
                raise


def upload_file(
    base_url: str,
    token: str,
    local_path: Path,
    remote_path: str,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> None:
    """将本地文件通过 base64 分块 PUT 上传至 Colab 运行时。"""
    remote_clean = remote_path.lstrip("/")
    _ensure_remote_dirs(base_url, token, remote_clean)
    data = local_path.read_bytes()
    url = f"{base_url.rstrip('/')}/api/contents/{remote_clean}"

    if len(data) <= chunk_bytes:
        payload = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode("ascii"),
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Colab-Runtime-Proxy-Token": token,
            },
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=120):
            pass
        print(f"[upload] 完成: {local_path.name} ({len(data)/1e6:.2f} MB) -> /{remote_clean}")
        return

    chunks = [data[i : i + chunk_bytes] for i in range(0, len(data), chunk_bytes)]
    for idx, ch in enumerate(chunks, 1):
        chunk_id = -1 if idx == len(chunks) else idx
        payload = {
            "type": "file",
            "format": "base64",
            "chunk": chunk_id,
            "content": base64.b64encode(ch).decode("ascii"),
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Colab-Runtime-Proxy-Token": token,
            },
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=120):
            pass
    print(
        f"[upload] 分块完成 ({len(chunks)} 块): {local_path.name} "
        f"({len(data)/1e6:.2f} MB) -> /{remote_clean}"
    )


def download_file(base_url: str, token: str, remote_path: str, local_path: Path) -> None:
    """从 Colab 运行时代理下载原始二进制文件。"""
    remote_clean = remote_path.lstrip("/")
    url = f"{base_url.rstrip('/')}/files/{remote_clean}"
    req = urllib.request.Request(
        url,
        headers={"X-Colab-Runtime-Proxy-Token": token},
        method="GET",
    )
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = resp.read()
    local_path.write_bytes(raw)
    print(f"[download] 完成: /{remote_clean} ({len(raw)/1e6:.2f} MB) -> {local_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab 运行时文件高速上传/下载工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload")
    p_up.add_argument("--url", required=True)
    p_up.add_argument("--token", required=True)
    p_up.add_argument("--local", type=Path, required=True)
    p_up.add_argument("--remote", required=True)

    p_dn = sub.add_parser("download")
    p_dn.add_argument("--url", required=True)
    p_dn.add_argument("--token", required=True)
    p_dn.add_argument("--remote", required=True)
    p_dn.add_argument("--local", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "upload":
        upload_file(args.url, args.token, args.local, args.remote)
    else:
        download_file(args.url, args.token, args.remote, args.local)


if __name__ == "__main__":
    main()
