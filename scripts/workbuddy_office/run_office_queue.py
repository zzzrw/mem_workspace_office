"""Run the canonical Office task set sequentially with a resource watchdog.

Every task is delegated to the already-smoke-tested strict Harbor controller,
which owns one task's bridge and Docker lifecycle. This queue never invokes
Docker cleanup itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mem_demo.benchmarks.workbuddy_office.manifest import load_office_dataset


REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "upstream/workbuddy-bench/datasets/wb-bench-office-v1.0"
SINGLE_MODULE = "scripts.workbuddy_office.run_single_strict"
GIB = 1024**3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def office_selection(dataset_path: Path = DATASET) -> list[dict[str, str]]:
    dataset = load_office_dataset(dataset_path, expected_count=50)
    tasks = [{"task_id": task.task_id,
              "category": task.task_config["metadata"]["category"]}
             for task in dataset.tasks]
    if len({item["task_id"] for item in tasks}) != 50:
        raise ValueError("Office selection is not exactly 50 unique tasks")
    return tasks


class OfficeQueueWatchdog:
    """Independent 60-second resource/task-time monitor for one queue PID."""

    def __init__(self, root: Path, *, task_timeout: int = 1200,
                 interval: int = 60, min_disk_gib: int = 200,
                 min_mem_gib: int = 64) -> None:
        self.root = root
        self.task_timeout = task_timeout
        self.interval = interval
        self.min_disk = min_disk_gib * GIB
        self.min_mem = min_mem_gib * GIB
        self.stop = threading.Event()
        self.reason: str | None = None
        self.current_child: subprocess.Popen | None = None
        self.child_started: float | None = None
        self._lock = threading.Lock()
        self._previous_swap: dict[str, int] | None = None
        self._thread = threading.Thread(target=self._run, name="office-watchdog", daemon=True)

    @staticmethod
    def _swap() -> dict[str, int]:
        rows = Path("/proc/vmstat").read_text().splitlines()
        return {line.split()[0]: int(line.split()[1]) for line in rows
                if line.startswith(("pswpin ", "pswpout "))}

    def _sample(self) -> dict[str, Any]:
        disk = shutil.disk_usage(self.root).free
        mem = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
        swap = self._swap()
        docker = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                check=False, capture_output=True, text=True, timeout=10)
        return {"disk_free_bytes": disk, "mem_available_bytes": mem, "swap": swap,
                "docker_ok": docker.returncode == 0,
                "docker_server_version": docker.stdout.strip() if docker.returncode == 0 else None}

    def _check(self, sample: dict[str, Any]) -> str | None:
        if sample["disk_free_bytes"] < self.min_disk:
            return "disk_below_threshold"
        if sample["mem_available_bytes"] < self.min_mem:
            return "memory_below_threshold"
        if not sample["docker_ok"]:
            return "docker_daemon_unhealthy"
        prior = self._previous_swap
        self._previous_swap = sample["swap"]
        if prior and sum(max(0, sample["swap"].get(key, 0) - prior.get(key, 0))
                         for key in ("pswpin", "pswpout")) > 65536:
            return "sustained_swap_io"
        with self._lock:
            if (self.child_started is not None and
                    time.monotonic() - self.child_started > self.task_timeout):
                return "task_timeout"
        return None

    def _run(self) -> None:
        path = self.root / "watchdog.json"
        while not self.stop.is_set():
            try:
                sample = self._sample()
                reason = self._check(sample)
            except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
                sample, reason = {"sample_error": type(exc).__name__}, "resource_sample_failed"
            if reason:
                with self._lock:
                    self.reason = reason
                    child = self.current_child
                if child and child.poll() is None:
                    child.terminate()  # Exact task controller Popen owned by this queue.
            record = {"at": _now(), "queue_pid": os.getpid(), "resource": sample,
                      "stop_reason": self.reason}
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(record, indent=2) + "\n")
            temp.replace(path)
            if reason:
                return
            self.stop.wait(self.interval)

    def start(self) -> None:
        sample = self._sample()
        reason = self._check(sample)
        initial = {"at": _now(), "queue_pid": os.getpid(), "resource": sample,
                   "stop_reason": reason}
        (self.root / "watchdog.json").write_text(json.dumps(initial, indent=2) + "\n")
        if reason:
            self.reason = reason
            raise RuntimeError(f"Office watchdog preflight failed: {reason}")
        self._thread.start()

    def attach(self, child: subprocess.Popen | None) -> None:
        with self._lock:
            self.current_child = child
            self.child_started = time.monotonic() if child else None

    def close(self) -> None:
        self.stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self.interval + 2)


def _save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def run_queue(output: Path, *, task_timeout: int = 1200,
              max_consecutive_failures: int = 3, dry_run: bool = False) -> int:
    tasks = office_selection()
    dataset = load_office_dataset(DATASET, expected_count=50)
    output = output.resolve()
    if not output.name.startswith("workbuddy-office-queue-"):
        raise ValueError("queue output must be named workbuddy-office-queue-<id>")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, mode=0o700)
    manifest = {"schema_version": 1, "run_id": output.name,
                "subset": "office", "task_count": len(tasks),
                "dataset_root": str(DATASET.resolve()),
                "dataset_config_sha256": dataset.dataset_config_sha256,
                "selection_sha256": _digest(tasks), "concurrency": 1,
                "task_timeout_seconds": task_timeout, "tasks": tasks}
    _save_new(output / "selection.json", manifest)
    identity = {"run_id": output.name, "pid": os.getpid(),
                "started_at": _now(), "selection_sha256": manifest["selection_sha256"],
                "output": str(output), "stop_command": f"kill -TERM {os.getpid()}",
                "task_concurrency": 1}
    _save_new(output / "queue-identity.json", identity)
    if dry_run:
        print(json.dumps({"dry_run": True, "output": str(output),
                          "task_count": len(tasks),
                          "selection_sha256": manifest["selection_sha256"],
                          "categories": dict(Counter(item["category"] for item in tasks))}))
        return 0

    watchdog = OfficeQueueWatchdog(output, task_timeout=task_timeout)
    active: dict[str, Any] = {"child": None, "started": None}

    def terminate(_signum, _frame):
        child = active.get("child")
        if child is not None and child.poll() is None:
            child.terminate()
        raise KeyboardInterrupt("Office queue stop requested")

    def wait_for_owned_child() -> None:
        child = active.get("child")
        if child is None or child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(timeout=70)
        except subprocess.TimeoutExpired:
            # Keep waiting instead of killing Harbor/CBC descendants without a
            # verified Docker cleanup record. The queue will not claim idle.
            child.wait()
        active.update(child=None, started=None)
        watchdog.attach(None)

    signal.signal(signal.SIGTERM, terminate)
    watchdog.start()
    _save_new(output / "queue-started.json", {"at": _now(), "pid": os.getpid(),
               "watchdog_interval_seconds": watchdog.interval,
               "docker_daemon_restarted": False})
    settled: list[dict[str, Any]] = []
    streak = 0
    exit_reason = None
    try:
        for index, item in enumerate(tasks, 1):
            if watchdog.reason:
                exit_reason = watchdog.reason
                break
            task_id = item["task_id"]
            if not task_id or "/" in task_id or "\\" in task_id or task_id in {".", ".."}:
                raise ValueError("unsafe Office task ID")
            log = output / "tasks" / f"{task_id}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u", "-m", SINGLE_MODULE, "--task-id", task_id]
            started = _now()
            active_path = output / "active-task.json"
            active_path.write_text(json.dumps({"task_id": task_id, "category": item["category"],
                                               "started_at": started}) + "\n")
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(command, cwd=REPO, stdout=stream,
                                         stderr=subprocess.STDOUT,
                                         env={**os.environ, "PYTHONPATH": f"{REPO / 'src'}:{REPO / 'upstream/workbuddy-bench/src'}"})
                active.update(child=child, started=time.monotonic())
                watchdog.attach(child)
                code = child.wait()
            active.update(child=None, started=None)
            watchdog.attach(None)
            active_path.unlink(missing_ok=True)
            report = {}
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                report_name = record.get("report") if isinstance(record, dict) else None
                if isinstance(report_name, str):
                    candidate = Path(report_name)
                    if candidate.is_file() and candidate.resolve().is_relative_to(REPO / "runs"):
                        report = json.loads(candidate.read_text())
            valid = (code == 0 and report.get("passed") is True and
                     report.get("task_id") == task_id and
                     report.get("category") == item["category"] and
                     report.get("strict_audit", {}).get("all_strict") is True and
                     report.get("docker", {}).get("cleanup_passed") is True)
            row = {"index": index, "task_id": task_id, "category": item["category"],
                   "started_at": started, "finished_at": _now(), "exit_code": code,
                   "report": report.get("run_root"), "passed": valid}
            settled.append(row)
            with (output / "progress.jsonl").open("a", encoding="utf-8") as progress:
                progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint = {"at": _now(), "selection_sha256": manifest["selection_sha256"],
                           "selected": len(tasks), "settled": len(settled),
                           "passed": sum(x["passed"] for x in settled),
                           "failed": sum(not x["passed"] for x in settled),
                           "active_task": None, "watchdog_stop_reason": watchdog.reason}
            temp = output / "checkpoint.json.tmp"
            temp.write_text(json.dumps(checkpoint, indent=2) + "\n")
            temp.replace(output / "checkpoint.json")
            streak = 0 if valid else streak + 1
            if report and report.get("docker", {}).get("cleanup_passed") is not True:
                exit_reason = "docker_cleanup_unverified"
            audit_path = Path(report.get("run_root", "")) / "strict-audit.jsonl" if report.get("run_root") else None
            if audit_path and audit_path.exists():
                audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
                if any(row.get("status") == "upstream_rejected" and
                       row.get("http_status") in {401, 402, 403, 429}
                       for row in audit):
                    exit_reason = "provider_auth_balance_or_throttle"
            if watchdog.reason:
                exit_reason = watchdog.reason
            if exit_reason or streak >= max_consecutive_failures:
                exit_reason = exit_reason or "consecutive_task_failures"
                break
    except KeyboardInterrupt:
        exit_reason = "operator_stop"
    finally:
        wait_for_owned_child()
        watchdog.close()
        if watchdog.reason and not exit_reason:
            exit_reason = watchdog.reason
        final = {"finished_at": _now(), "selected": len(tasks),
                 "settled": len(settled), "passed": sum(x["passed"] for x in settled),
                 "failed": sum(not x["passed"] for x in settled),
                 "remaining": len(tasks) - len(settled),
                 "stop_reason": exit_reason, "selection_sha256": manifest["selection_sha256"],
                 "queue_pid": os.getpid()}
        (output / "summary.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps({"queue": str(output), **final}, ensure_ascii=False), flush=True)
    return 0 if exit_reason is None and len(settled) == len(tasks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--task-timeout", type=int, default=1200)
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 60 <= args.task_timeout <= 3600:
        parser.error("--task-timeout must be 60..3600 seconds")
    output = args.output or REPO / "runs" / f"workbuddy-office-queue-{uuid.uuid4().hex[:16]}"
    return run_queue(output, task_timeout=args.task_timeout,
                     max_consecutive_failures=args.max_consecutive_failures,
                     dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
