from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "office_queue", ROOT / "scripts/workbuddy_office/run_office_queue.py"
)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_selection_is_exactly_canonical_office():
    tasks = queue.office_selection()
    assert len(tasks) == len({task["task_id"] for task in tasks}) == 50
    assert {task["category"] for task in tasks} == {
        "doc-ops", "data-file-ops", "automation-workdir"
    }
    assert "analyst-forecast-extract-L3-018" in {task["task_id"] for task in tasks}


def test_dry_run_isolated_manifest_and_never_starts_child(tmp_path, monkeypatch):
    monkeypatch.setattr(queue.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("no tasks in dry-run"))
    root = tmp_path / "workbuddy-office-queue-test"
    assert queue.run_queue(root, dry_run=True) == 0
    manifest = json.loads((root / "selection.json").read_text())
    assert manifest["task_count"] == 50
    assert manifest["concurrency"] == 1
    assert manifest["selection_sha256"] == queue._digest(manifest["tasks"])
    assert not (root / "queue-started.json").exists()
    with pytest.raises(FileExistsError):
        queue.run_queue(root, dry_run=True)


def test_watchdog_stops_on_resources_and_sustained_swap(tmp_path):
    watchdog = queue.OfficeQueueWatchdog(tmp_path)
    good = {"disk_free_bytes": 300 * queue.GIB,
            "mem_available_bytes": 100 * queue.GIB,
            "docker_ok": True, "swap": {"pswpin": 0, "pswpout": 0}}
    assert watchdog._check(good) is None
    assert watchdog._check({**good, "disk_free_bytes": 199 * queue.GIB}) == "disk_below_threshold"
    assert watchdog._check({**good, "mem_available_bytes": 63 * queue.GIB}) == "memory_below_threshold"
    assert watchdog._check({**good, "docker_ok": False}) == "docker_daemon_unhealthy"
    assert watchdog._check({**good, "swap": {"pswpin": 65537, "pswpout": 0}}) == "sustained_swap_io"
