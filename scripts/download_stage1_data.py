#!/usr/bin/env python3
"""从 PostgreSQL 和 MinIO 下载阶段 1A 的 Verilog (.v) 与 MARS (.asm/.s) Fail->AC 代码对。

输出目录结构：
  data/verilog/{problems.json, pairs.jsonl, download_summary.json, files/<problem_id>/<att_id>.v}
  data/mars/{problems.json, pairs.jsonl, download_summary.json, files/<problem_id>/<att_id>.asm}

说明：
  - 严格排除 judge_testcasejudgerecord.raw_output 字段（约 66GB TOAST 大字段）。
  - 将 edx_username 哈希为 user_hash，在不保留原始个人敏感信息（PII）的前提下支持按学生维度隔离划分数据集。
  - 具备幂等性与断点续传能力：磁盘上已存在的非空文件会自动跳过。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import psycopg2
import urllib3
import yaml
from minio import Minio

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML = REPO_ROOT / "data" / "download" / "config.yaml"

SQL_PROBLEMS = """
WITH prob_pt AS (
    SELECT ptc.problem_id,
           min((tc.judge_parameter::json->>'problem_type')) AS ptype,
           bool_or(coalesce((tc.judge_parameter::json->'universal'->>'is_cpu')::boolean, false)) AS is_cpu
    FROM judge_problem_test_cases ptc
    JOIN judge_testcase tc ON tc.id = ptc.testcase_id
    WHERE tc.judge_parameter LIKE '{%'
    GROUP BY ptc.problem_id
)
SELECT p.id, p.name, p.description, p.created_at, pp.ptype, pp.is_cpu
FROM judge_problem p
JOIN prob_pt pp ON pp.problem_id = p.id
WHERE p.type = 0
  AND ((pp.ptype = 'ise' AND pp.is_cpu = false) OR pp.ptype = 'mars')
ORDER BY pp.ptype, p.id;
"""

SQL_TESTCASES = """
SELECT ptc.problem_id, tc.id, tc.name, tc.description, tc.judge_parameter,
       af.id AS admin_file_id, af.filename AS admin_filename, af.oss_token AS admin_oss_token
FROM judge_problem_test_cases ptc
JOIN judge_testcase tc ON tc.id = ptc.testcase_id
LEFT JOIN judge_adminuploadedfile af ON af.id = tc.judge_data_id
WHERE ptc.problem_id = ANY(%s)
ORDER BY ptc.problem_id, tc.id;
"""

SQL_PAIRS = r"""
WITH prob_pt AS (
    SELECT ptc.problem_id,
           min((tc.judge_parameter::json->>'problem_type')) AS ptype,
           bool_or(coalesce((tc.judge_parameter::json->'universal'->>'is_cpu')::boolean, false)) AS is_cpu
    FROM judge_problem_test_cases ptc
    JOIN judge_testcase tc ON tc.id = ptc.testcase_id
    WHERE tc.judge_parameter LIKE '{%'
    GROUP BY ptc.problem_id
),
seq AS (
    SELECT r.id AS fail_record_id,
           r.edx_username,
           r.problem_id,
           r.judge_result,
           r.submitted_at AS fail_submitted_at,
           r.attachment_id AS fail_attachment_id,
           pp.ptype,
           lead(r.id) OVER (PARTITION BY r.edx_username, r.problem_id ORDER BY r.submitted_at, r.id) AS ac_record_id,
           lead(r.judge_result) OVER (PARTITION BY r.edx_username, r.problem_id ORDER BY r.submitted_at, r.id) AS next_res,
           lead(r.attachment_id) OVER (PARTITION BY r.edx_username, r.problem_id ORDER BY r.submitted_at, r.id) AS ac_attachment_id,
           lead(r.submitted_at) OVER (PARTITION BY r.edx_username, r.problem_id ORDER BY r.submitted_at, r.id) AS ac_submitted_at
    FROM judge_problemjudgerecord r
    JOIN prob_pt pp ON pp.problem_id = r.problem_id
    WHERE ((pp.ptype = 'ise' AND pp.is_cpu = false) OR pp.ptype = 'mars')
      AND r.attachment_id IS NOT NULL
      AND r.edx_username IS NOT NULL
)
SELECT s.ptype,
       s.problem_id,
       s.edx_username,
       s.fail_record_id,
       s.fail_attachment_id,
       f1.filename AS fail_filename,
       f1.oss_token AS fail_oss_token,
       s.fail_submitted_at,
       s.ac_record_id,
       s.ac_attachment_id,
       f2.filename AS ac_filename,
       f2.oss_token AS ac_oss_token,
       s.ac_submitted_at
FROM seq s
JOIN judge_usersubmittedfile f1 ON f1.id = s.fail_attachment_id
JOIN judge_usersubmittedfile f2 ON f2.id = s.ac_attachment_id
WHERE s.judge_result = 1
  AND s.next_res = 0
  AND (
      (s.ptype = 'ise'  AND lower(f1.filename) ~ '\.v$'      AND lower(f2.filename) ~ '\.v$')
      OR
      (s.ptype = 'mars' AND lower(f1.filename) ~ '\.(asm|s)$' AND lower(f2.filename) ~ '\.(asm|s)$')
  )
ORDER BY s.ptype, s.problem_id, s.fail_record_id;
"""

SQL_FIRST_FAIL_COMMENTS = """
SELECT DISTINCT ON (tjr.problem_judge_record_id)
       tjr.problem_judge_record_id,
       tjr.judge_result,
       tjr.comment,
       tjr.test_case_id,
       tc.name
FROM judge_testcasejudgerecord tjr
LEFT JOIN judge_testcase tc ON tc.id = tjr.test_case_id
WHERE tjr.problem_judge_record_id = ANY(%s)
  AND tjr.judge_result <> 0
ORDER BY tjr.problem_judge_record_id, tjr.id ASC;
"""


def hash_user(username: str) -> str:
    return hashlib.sha256(username.encode("utf-8")).hexdigest()[:16]


def clean_ext(filename: str, fallback: str) -> str:
    ext = Path(filename).suffix.lower()
    return ext if ext in {".v", ".asm", ".s"} else fallback


def fetch_fail_comments(cur, fail_record_ids: list[int], batch_size: int = 1000) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    total = len(fail_record_ids)
    for i in range(0, total, batch_size):
        batch = fail_record_ids[i : i + batch_size]
        cur.execute(SQL_FIRST_FAIL_COMMENTS, (batch,))
        for rec_id, tc_res, comment, tc_id, tc_name in cur.fetchall():
            result[rec_id] = {
                "fail_tc_result": tc_res,
                "fail_comment": comment or "",
                "fail_testcase_id": tc_id,
                "fail_testcase_name": tc_name or "",
            }
        if (i + batch_size) % 10000 == 0 or i + batch_size >= total:
            print(f"  [comments] fetched {min(i + batch_size, total)}/{total} fail records ({len(result)} matched)", flush=True)
    return result


def download_one(client: Minio, bucket: str, oss_token: str, dst: Path) -> tuple[str, str]:
    if dst.exists() and dst.stat().st_size > 0:
        return "skipped", ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    resp = None
    try:
        resp = client.get_object(bucket, oss_token)
        with open(tmp, "wb") as f:
            for chunk in resp.stream(64 * 1024):
                f.write(chunk)
        os.replace(tmp, dst)
        return "downloaded", ""
    except Exception as exc:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return "failed", f"{oss_token}: {exc}"
    finally:
        if resp is not None:
            resp.close()
            resp.release_conn()


def run_downloads(
    client: Minio,
    bucket: str,
    jobs: list[tuple[str, Path]],
    workers: int,
    label: str,
) -> dict[str, Any]:
    t0 = time.time()
    counts = {"total": len(jobs), "downloaded": 0, "skipped": 0, "failed": 0}
    sample_errors: list[str] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(download_one, client, bucket, token, dst) for token, dst in jobs]
        done = 0
        for fut in as_completed(futures):
            status, err = fut.result()
            counts[status] += 1
            if err and len(sample_errors) < 20:
                sample_errors.append(err)
            done += 1
            if done % 2000 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                print(
                    f"  [{label}] {done}/{len(jobs)} "
                    f"(dl={counts['downloaded']} skip={counts['skipped']} fail={counts['failed']}) "
                    f"{rate:.0f} files/s",
                    flush=True,
                )

    counts["elapsed_sec"] = round(time.time() - t0, 2)
    counts["sample_errors"] = sample_errors
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Verilog & MARS Stage 1 data from PG + MinIO")
    parser.add_argument("--workers", type=int, default=24, help="Concurrent MinIO download workers")
    parser.add_argument("--skip-testcases", action="store_true", help="Skip best-effort admin testcase download")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    print(f"[1/5] Connecting PostgreSQL {cfg['host']}:{cfg['port']}/{cfg['db_name']} (readonly)...", flush=True)
    conn = psycopg2.connect(
        dbname=cfg["db_name"],
        user=cfg["db_user"],
        password=cfg["password"],
        host=cfg["host"],
        port=cfg["port"],
        connect_timeout=15,
    )
    conn.set_session(readonly=True)
    cur = conn.cursor()

    print("[2/5] Querying Verilog (is_cpu=false) & MARS problems and testcases...", flush=True)
    cur.execute(SQL_PROBLEMS)
    problems_by_domain: dict[str, dict[int, dict[str, Any]]] = {"verilog": {}, "mars": {}}
    all_prob_ids: list[int] = []
    for pid, name, desc, created_at, ptype, is_cpu in cur.fetchall():
        domain = "verilog" if ptype == "ise" else "mars"
        problems_by_domain[domain][pid] = {
            "id": pid,
            "name": name,
            "problem_type": ptype,
            "is_cpu": is_cpu,
            "description": desc or "",
            "created_at": created_at.isoformat() if created_at else None,
            "testcases": [],
        }
        all_prob_ids.append(pid)

    cur.execute(SQL_TESTCASES, (all_prob_ids,))
    for pid, tc_id, tc_name, tc_desc, tc_param, af_id, af_name, af_token in cur.fetchall():
        domain = "verilog" if pid in problems_by_domain["verilog"] else "mars"
        problems_by_domain[domain][pid]["testcases"].append(
            {
                "id": tc_id,
                "name": tc_name,
                "description": tc_desc or "",
                "judge_parameter": tc_param or "",
                "admin_file_id": af_id,
                "admin_filename": af_name,
                "admin_oss_token": af_token,
            }
        )
    print(
        f"  problems: verilog={len(problems_by_domain['verilog'])}, mars={len(problems_by_domain['mars'])}",
        flush=True,
    )

    print("[3/5] Querying adjacent Fail->AC pairs...", flush=True)
    cur.execute(SQL_PAIRS)
    raw_pairs = cur.fetchall()
    print(f"  total raw pairs: {len(raw_pairs)}", flush=True)

    fail_record_ids = sorted({row[3] for row in raw_pairs})
    print(f"[4/5] Fetching first failure testcase comments for {len(fail_record_ids)} fail records...", flush=True)
    fail_comments = fetch_fail_comments(cur, fail_record_ids)
    conn.close()

    # 按领域整理元数据并构造去重后的文件下载任务
    pairs_by_domain: dict[str, list[dict[str, Any]]] = {"verilog": [], "mars": []}
    file_jobs_by_domain: dict[str, dict[int, tuple[str, Path]]] = {"verilog": {}, "mars": {}}

    for row in raw_pairs:
        (
            ptype,
            problem_id,
            edx_username,
            fail_record_id,
            fail_att_id,
            fail_filename,
            fail_oss_token,
            fail_submitted_at,
            ac_record_id,
            ac_att_id,
            ac_filename,
            ac_oss_token,
            ac_submitted_at,
        ) = row
        domain = "verilog" if ptype == "ise" else "mars"
        default_ext = ".v" if domain == "verilog" else ".asm"
        fail_ext = clean_ext(fail_filename or "", default_ext)
        ac_ext = clean_ext(ac_filename or "", default_ext)

        domain_dir = REPO_ROOT / "data" / domain
        fail_rel = Path("files") / str(problem_id) / f"{fail_att_id}{fail_ext}"
        ac_rel = Path("files") / str(problem_id) / f"{ac_att_id}{ac_ext}"

        file_jobs_by_domain[domain][fail_att_id] = (fail_oss_token, domain_dir / fail_rel)
        file_jobs_by_domain[domain][ac_att_id] = (ac_oss_token, domain_dir / ac_rel)

        fc = fail_comments.get(fail_record_id, {})
        pairs_by_domain[domain].append(
            {
                "pair_id": f"{domain}_{problem_id}_{fail_record_id}_{ac_record_id}",
                "domain": domain,
                "problem_id": problem_id,
                "user_hash": hash_user(edx_username),
                "fail_record_id": fail_record_id,
                "fail_attachment_id": fail_att_id,
                "fail_filename": fail_filename,
                "fail_oss_token": fail_oss_token,
                "fail_submitted_at": fail_submitted_at.isoformat() if fail_submitted_at else None,
                "fail_file": str(fail_rel),
                "ac_record_id": ac_record_id,
                "ac_attachment_id": ac_att_id,
                "ac_filename": ac_filename,
                "ac_oss_token": ac_oss_token,
                "ac_submitted_at": ac_submitted_at.isoformat() if ac_submitted_at else None,
                "ac_file": str(ac_rel),
                "fail_tc_result": fc.get("fail_tc_result"),
                "fail_comment": fc.get("fail_comment", ""),
                "fail_testcase_id": fc.get("fail_testcase_id"),
                "fail_testcase_name": fc.get("fail_testcase_name", ""),
            }
        )

    # 先将 problems.json 和 pairs.jsonl 写入磁盘
    for domain in ("verilog", "mars"):
        out_dir = REPO_ROOT / "data" / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "problems.json").write_text(
            json.dumps(list(problems_by_domain[domain].values()), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as f:
            for item in pairs_by_domain[domain]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(
            f"  wrote data/{domain}/problems.json ({len(problems_by_domain[domain])}) & "
            f"pairs.jsonl ({len(pairs_by_domain[domain])}, unique_files={len(file_jobs_by_domain[domain])})",
            flush=True,
        )

    # 连接 MinIO，并扩大连接池容量以支持高并发下载
    print(f"[5/5] Connecting MinIO {cfg['remote']} (bucket={cfg['bucket_name']}, workers={args.workers})...", flush=True)
    http_client = urllib3.PoolManager(
        maxsize=max(32, args.workers + 8),
        timeout=urllib3.Timeout(connect=10.0, read=30.0),
        retries=urllib3.Retry(total=3, backoff_factor=0.3),
    )
    client = Minio(
        cfg["remote"],
        access_key=cfg["access_key"],
        secret_key=cfg["secret_key"],
        secure=False,
        http_client=http_client,
    )

    # 探测当前账号可见的 bucket（用于尽可能下载管理员上传的测试用例）
    visible_buckets: list[str] = []
    try:
        visible_buckets = [b.name for b in client.list_buckets()]
        print(f"  visible MinIO buckets: {visible_buckets}", flush=True)
    except Exception as exc:
        print(f"  list_buckets unavailable ({exc}); using configured bucket {cfg['bucket_name']}", flush=True)

    # 下载学生提交的代码文件
    overall_summary: dict[str, Any] = {"visible_buckets": visible_buckets}
    for domain in ("verilog", "mars"):
        out_dir = REPO_ROOT / "data" / domain
        jobs = list(file_jobs_by_domain[domain].values())
        stats = run_downloads(client, cfg["bucket_name"], jobs, args.workers, f"{domain}-files")

        # 统计磁盘上 fail 与 ac 两个文件均存在且非空的完整代码对数量
        complete_pairs = sum(
            1
            for p in pairs_by_domain[domain]
            if (out_dir / p["fail_file"]).exists()
            and (out_dir / p["fail_file"]).stat().st_size > 0
            and (out_dir / p["ac_file"]).exists()
            and (out_dir / p["ac_file"]).stat().st_size > 0
        )

        # 若可见管理员/测试用例相关的 bucket，则尽力尝试下载测试用例文件
        tc_stats: dict[str, Any] | None = None
        if not args.skip_testcases:
            tc_bucket = next(
                (b for b in visible_buckets if b != cfg["bucket_name"] and any(k in b.lower() for k in ("test", "admin", "judge", "data", "case"))),
                None,
            )
            if tc_bucket:
                tc_jobs: list[tuple[str, Path]] = []
                for prob in problems_by_domain[domain].values():
                    for tc in prob["testcases"]:
                        tok = tc.get("admin_oss_token")
                        fname = tc.get("admin_filename") or f"{tc['id']}.zip"
                        if tok:
                            safe_name = Path(fname).name
                            tc_jobs.append((tok, out_dir / "testcases" / str(prob["id"]) / f"{tc['id']}_{safe_name}"))
                if tc_jobs:
                    print(f"  attempting testcase download from bucket '{tc_bucket}' ({len(tc_jobs)} files)...", flush=True)
                    tc_stats = run_downloads(client, tc_bucket, tc_jobs, min(12, args.workers), f"{domain}-testcases")
            else:
                tc_stats = {"status": "skipped_no_testcase_bucket_visible", "visible_buckets": visible_buckets}

        summary = {
            "domain": domain,
            "problems_count": len(problems_by_domain[domain]),
            "pairs_count": len(pairs_by_domain[domain]),
            "complete_pairs_on_disk": complete_pairs,
            "files_download": stats,
            "testcases_download": tc_stats,
        }
        (out_dir / "download_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        overall_summary[domain] = summary

    print("\n=== DOWNLOAD COMPLETE ===", flush=True)
    for domain in ("verilog", "mars"):
        s = overall_summary[domain]
        fs = s["files_download"]
        print(
            f"  data/{domain}: problems={s['problems_count']}, "
            f"complete_pairs={s['complete_pairs_on_disk']}/{s['pairs_count']}, "
            f"files(dl={fs['downloaded']}, skip={fs['skipped']}, fail={fs['failed']}), "
            f"time={fs['elapsed_sec']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
