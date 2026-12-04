"""Retry the archived A/B/C Office Trials that failed strict-memory validation."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.run_credentials import trial_environment
from mem_demo.benchmarks.workbuddy_office.source_snapshot import freeze_source, verify_source

REPO = Path(__file__).resolve().parents[2]
TASKS = (("A", "crypto-backtest-chain-L4-002"),
         ("A", "execution-closeout-reconcile-L4-003-successor"),
         ("A", "invoice-email-archive-manifest"),
         ("A", "rank-ic-topn-L4-001"),
         ("A", "rule-based-stock-exclusion-L4-011"),
         ("A", "xmind-screenshot-template-ppt"),
         ("B", "contract-extract-L3-014"),
         ("B", "html-report-quadrant-ppt"),
         ("B", "xmind-screenshot-template-ppt"))

def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def run_one(item, root, frozen, env, python):
    index, condition, task_id = item
    name = f"{index:04d}-{condition}-office-{task_id}"
    output = root / "trials" / name
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    log = root / "trial-logs" / f"{name}.log"
    log.parent.mkdir(mode=0o700, exist_ok=True)
    command = [str(python), "-u", "-m", "scripts.workbuddy_office.run_single_strict",
               "--task-id", task_id, "--condition", condition, "--output", str(output)]
    with log.open("x") as stream:
        proc = subprocess.run(command, cwd=frozen, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, check=False)
    report = output / "report.json"
    payload = json.loads(report.read_text()) if report.is_file() else {}
    return {"index": index, "condition": condition, "suite": "office", "task_id": task_id,
            "attempt_id": "retry", "exit_code": proc.returncode,
            "report": str(report) if report.is_file() else None, "output": str(output),
            "log": str(log), "scored": payload.get("scored"),
            "cleanup_passed": (payload.get("docker") or {}).get("cleanup_passed"),
            "memory_metrics": payload.get("memory_metrics"),
            "strict_audit": payload.get("strict_audit"),
            "error": payload.get("error") or payload.get("memory_close_error")}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config_path = REPO / "configs/experiments/archive/abc/workbuddy-office-ablation.v1.json"
    config = json.loads(config_path.read_text())
    if config.get("max_concurrent_trials") != 4:
        raise SystemExit("formal retry concurrency must be exactly four")
    python = REPO / ".venv-office/bin/python"
    if not python.is_file():
        raise SystemExit(f"missing project-local Office Python: {python}")
    root = (args.output or REPO / "runs" /
            f"workbuddy-office-ablation-targeted-retry-{now()}-{secrets.token_hex(4)}").resolve()
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    selection = {"schema_version": 1, "run_id": root.name, "subset": "office",
                 "task_count": len(TASKS), "concurrency": 4,
                 "tasks": [{"index": i, "condition": c, "suite": "office", "task_id": t}
                           for i, (c, t) in enumerate(TASKS)]}
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    frozen = freeze_source(REPO, root)
    verify_source(root)
    env = trial_environment(REPO, dict(os.environ), config["providers"])
    env.update({"WB_OFFICE_PYTHON": str(python), "WB_OFFICE_WORKSPACE_ROOT": str(REPO),
                "WB_OFFICE_FROZEN_SOURCE": str(frozen),
                "WB_OFFICE_JEV_MAX_ATTEMPTS": str(config["jev_retry"]["max_attempts"]),
                "WB_OFFICE_JEV_RETRY_BACKOFF_SECONDS": str(config["jev_retry"]["initial_backoff_seconds"]),
                "PYTHONPATH": f"{frozen / 'src'}:{frozen / 'upstream/workbuddy-bench/src'}"})
    results = []
    items = [(i, c, t) for i, (c, t) in enumerate(TASKS)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_one, item, root, frozen, env, python) for item in items]
        for future in as_completed(futures):
            row = future.result(); results.append(row)
            with (root / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    results.sort(key=lambda row: row["index"])
    (root / "retry-results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"root": str(root), "count": len(results), "concurrency": 4}))

if __name__ == "__main__":
    raise SystemExit(main())
