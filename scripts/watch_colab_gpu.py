#!/Users/xinyue/miniconda3/bin/python3
"""Poll Google Colab for available GPU runtimes (e.g. A100 / T4) and notify on macOS.

Because ListRuntimeSpecs only reflects account eligibility (not live capacity),
this script probes live availability via CreateRuntime + LRO polling using the
dynamic OAuth headers from ~/.config/colab-cli/colab_token.py.

By default, once a GPU is allocated it is KEPT alive so you do not lose the slot,
and the script exits after notifying you. Pass --release for probe-only mode.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

COLAB_CLI_DIR = Path("~/.config/colab-cli").expanduser()
if str(COLAB_CLI_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_CLI_DIR))

import colab_token  # noqa: E402

API_BASE = "https://colaboratory.googleapis.com"
DEFAULT_SOUND = "/System/Library/Sounds/Glass.aiff"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def notify_macos(title: str, message: str, *, play_sound: bool = True) -> None:
    """Send a macOS Notification Center alert and optional chime."""
    # Terminal bell
    print("\a", end="", flush=True)

    # Escape quotes/backslashes for AppleScript string literals
    esc_title = title.replace("\\", "\\\\").replace('"', '\\"')
    esc_msg = message.replace("\\", "\\\\").replace('"', '\\"')
    script = f'display notification "{esc_msg}" with title "{esc_title}" sound name "Glass"'
    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception as exc:
        log(f"Warning: osascript notification failed: {exc}")

    if play_sound and os.path.exists(DEFAULT_SOUND):
        try:
            subprocess.Popen(
                ["afplay", DEFAULT_SOUND],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def notify_webhook(url: str, payload: dict[str, Any]) -> None:
    try:
        r = httpx.post(url, json=payload, timeout=15.0)
        log(f"Webhook POST -> HTTP {r.status_code}")
    except Exception as exc:
        log(f"Warning: webhook notification failed: {exc}")


def request_with_auth(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    headers = colab_token.get_headers()
    if json_body is not None:
        headers["Content-Type"] = "application/json"
    resp = client.request(method, url, headers=headers, json=json_body)
    if resp.status_code == 401:
        headers = colab_token.get_headers(force_refresh=True)
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        resp = client.request(method, url, headers=headers, json=json_body)
    return resp


def list_runtimes(client: httpx.Client) -> list[dict[str, Any]]:
    resp = request_with_auth(client, "GET", f"{API_BASE}/v1beta/runtimes")
    resp.raise_for_status()
    return resp.json().get("runtimes", [])


def delete_runtime(client: httpx.Client, runtime_name: str) -> bool:
    resp = request_with_auth(
        client, "DELETE", f"{API_BASE}/v1beta/{runtime_name}?allowMissing=true"
    )
    if resp.is_success:
        log(f"Released runtime: {runtime_name}")
        return True
    log(f"Failed to release {runtime_name}: HTTP {resp.status_code} {resp.text[:300]}")
    return False


def try_allocate_gpu(
    client: httpx.Client,
    accelerator: str,
    shape: str,
    poll_timeout: int = 90,
) -> tuple[bool, dict[str, Any] | str]:
    """Attempt to create a GPU runtime and poll the LRO until completion."""
    body = {
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": accelerator,
            "shape": shape,
        }
    }
    resp = request_with_auth(
        client, "POST", f"{API_BASE}/v1beta/runtimes", json_body=body
    )
    if not resp.is_success:
        return False, f"HTTP {resp.status_code}: {resp.text[:300]}"

    op = resp.json()
    op_name = op.get("name")
    if not op_name:
        return False, f"Unexpected CreateRuntime response: {op}"

    deadline = time.monotonic() + poll_timeout
    while not op.get("done"):
        if time.monotonic() >= deadline:
            return False, f"LRO polling timed out after {poll_timeout}s ({op_name})"
        time.sleep(3)
        poll_resp = request_with_auth(client, "GET", f"{API_BASE}/v1/{op_name}")
        if not poll_resp.is_success:
            return False, f"LRO poll HTTP {poll_resp.status_code}: {poll_resp.text[:300]}"
        op = poll_resp.json()

    if "error" in op:
        err = op["error"]
        reasons = [
            d.get("reason")
            for d in err.get("details", [])
            if isinstance(d, dict) and d.get("reason")
        ]
        reason_str = ",".join(reasons) if reasons else f"code={err.get('code')}"
        return False, f"{reason_str}: {err.get('message', '')}"

    runtime = op.get("response", {})
    # Never leak proxy token into logs
    if isinstance(runtime.get("connectionInfo"), dict):
        runtime["connectionInfo"].pop("token", None)
    return True, runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch Google Colab for available T4/A100 GPU runtimes and notify on macOS."
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        default=["A100:SHAPE_HIGHMEM", "A100:SHAPE_STANDARD", "L4:SHAPE_STANDARD"],
        help="GPU targets in priority order, formatted as ACCEL or ACCEL:SHAPE (default: A100:SHAPE_HIGHMEM A100:SHAPE_STANDARD L4:SHAPE_STANDARD).",
    )
    parser.add_argument(
        "--shape",
        default="SHAPE_STANDARD",
        choices=["SHAPE_STANDARD", "SHAPE_HIGHMEM"],
        help="Runtime memory shape (default: SHAPE_STANDARD).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=180,
        help="Seconds to wait between polling rounds (default: 180).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check round and exit (exit 0 if available, 1 otherwise).",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Probe-only mode: immediately delete the allocated runtime after notifying.",
    )
    parser.add_argument(
        "--webhook",
        default=os.environ.get("COLAB_WATCH_WEBHOOK", ""),
        help="Optional webhook URL to POST a JSON notification when a GPU is available.",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable macOS alert sound.",
    )
    parser.add_argument(
        "--test-notify",
        action="store_true",
        help="Send a test macOS notification and exit without calling Colab API.",
    )
    return parser.parse_args()


def parse_gpu_targets(raw_gpus: list[str], default_shape: str) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    for item in raw_gpus:
        if ":" in item:
            acc, shape = item.split(":", 1)
            targets.append((acc.strip().upper(), shape.strip().upper()))
        else:
            targets.append((item.strip().upper(), default_shape))
    return targets


def main() -> int:
    args = parse_args()
    targets = parse_gpu_targets(args.gpus, args.shape)
    target_accelerators = {acc for acc, _ in targets}

    if args.test_notify:
        notify_macos(
            "Colab GPU Monitor (Test)",
            "Notification test succeeded!",
            play_sound=not args.no_sound,
        )
        log("Sent test notification.")
        return 0

    mode_desc = "probe-only (--release)" if args.release else "acquire-and-keep"
    targets_desc = [f"{acc}({shape})" for acc, shape in targets]
    log(
        f"Starting Colab GPU watcher | priority={targets_desc} "
        f"| interval={args.interval}s | mode={mode_desc}"
    )

    round_num = 0
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=20.0)) as client:
        while True:
            round_num += 1
            log(f"--- Round #{round_num} ---")

            try:
                existing = list_runtimes(client)
            except Exception as exc:
                log(f"Warning: list_runtimes failed: {exc}")
                existing = []

            for rt in existing:
                spec = rt.get("runtimeSpec", {})
                acc = spec.get("accelerator", "")
                if acc in target_accelerators:
                    rt_name = rt.get("name", "<unknown>")
                    msg = f"Existing {acc} runtime already active: {rt_name}"
                    log(msg)
                    notify_macos(
                        f"Colab {acc} Ready",
                        msg,
                        play_sound=not args.no_sound,
                    )
                    if args.webhook:
                        notify_webhook(
                            args.webhook,
                            {"title": f"Colab {acc} Ready", "message": msg, "gpu": acc, "runtime": rt_name},
                        )
                    return 0

            for gpu, shape in targets:
                log(f"Checking {gpu} ({shape})...")
                try:
                    ok, result = try_allocate_gpu(client, gpu, shape)
                except Exception as exc:
                    log(f"  {gpu} ({shape}) request error: {exc}")
                    continue

                if ok and isinstance(result, dict):
                    rt_name = result.get("name", "<unknown>")
                    rt_url = result.get("connectionInfo", {}).get("url", "")
                    if args.release:
                        delete_runtime(client, rt_name)
                        msg = f"{gpu} ({shape}) is AVAILABLE now! (probe runtime released)"
                    else:
                        msg = f"{gpu} ({shape}) acquired and kept alive: {rt_name}"

                    log(f"SUCCESS: {msg}")
                    if rt_url and not args.release:
                        log(f"Runtime URL: {rt_url}")
                        log(
                            "To release manually later, run:\n"
                            f"  /Users/xinyue/miniconda3/bin/python3 -c \""
                            f"import sys,httpx; sys.path.insert(0,'{COLAB_CLI_DIR}'); "
                            f"import colab_token; "
                            f"print(httpx.delete('{API_BASE}/v1beta/{rt_name}', headers=colab_token.get_headers()))\""
                        )

                    notify_macos(
                        f"Colab {gpu} Available!",
                        msg,
                        play_sound=not args.no_sound,
                    )
                    if args.webhook:
                        notify_webhook(
                            args.webhook,
                            {
                                "title": f"Colab {gpu} Available!",
                                "message": msg,
                                "gpu": gpu,
                                "shape": shape,
                                "runtime": rt_name,
                                "released": args.release,
                            },
                        )
                    return 0

                log(f"  {gpu} ({shape}) unavailable -> {result}")

            if args.once:
                log("Single-run mode (--once) finished with no GPU acquired.")
                return 1

            log(f"No target GPU available yet. Sleeping {args.interval}s... (Ctrl+C to stop)")
            time.sleep(args.interval)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Stopped by user.")
        raise SystemExit(130)
