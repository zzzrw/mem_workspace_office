from __future__ import annotations

import threading
import time
import json
from types import SimpleNamespace

import pytest

from mem_demo.benchmarks.workbuddy_office.ablation_queue import run_trials
from mem_demo.benchmarks.workbuddy_office.source_snapshot import SourceIntegrityError


def test_global_four_trial_limit_and_failure_isolation(tmp_path):
    lock = threading.Lock()
    active = peak = 0

    def launch(command, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(.02)
        with lock:
            active -= 1
        return SimpleNamespace(returncode=1 if command[-1] == "task-2" else 0)

    trials = [{"condition": "ABC"[i % 3], "suite": "office",
               "task_id": f"task-{i}", "attempt_id": "1"} for i in range(9)]
    result = run_trials(trials, tmp_path, lambda item: ["trial", item["task_id"]],
                        launch=launch)
    assert peak == 4 and active == 0
    assert len(result) == 9
    assert [item["exit_code"] for item in result].count(1) == 1
    assert all(item["validated"] is False for item in result)
    assert len((tmp_path / "progress.jsonl").read_text().splitlines()) == 9
    assert len(list((tmp_path / "trial-logs").iterdir())) == 9
    with pytest.raises(ValueError, match="duplicate"):
        run_trials([trials[0], trials[0]], tmp_path, lambda _: ["trial"])


def test_same_task_across_conditions_has_independent_trial_paths(tmp_path):
    barrier = threading.Barrier(4)

    def launch(command, **kwargs):
        barrier.wait(timeout=3)
        return SimpleNamespace(returncode=0)

    trials = [{"condition": condition, "suite": suite, "task_id": "shared-task",
               "attempt_id": "1"} for condition, suite in
              (("A", "office"), ("B", "office"), ("C", "office"), ("A", "web"))]
    rows = run_trials(trials, tmp_path, lambda item: ["trial", item["output"]],
                      launch=launch)
    assert len({row["output"] for row in rows}) == 4
    assert len({row["log"] for row in rows}) == 4
    assert all((tmp_path / "trials" / f"{i:04d}-{trial['condition']}-{trial['suite']}-shared-task").is_dir()
               for i, trial in enumerate(trials))
    progress = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert {(row["index"], row["condition"], row["suite"]) for row in progress} == {
        (i, trial["condition"], trial["suite"]) for i, trial in enumerate(trials)}


def test_systemic_failure_stops_new_dispatch_but_drains_running(tmp_path):
    barrier = threading.Barrier(4)
    launched = []
    lock = threading.Lock()

    def launch(command, **kwargs):
        with lock:
            launched.append(command[-1])
        barrier.wait(timeout=2)
        return SimpleNamespace(returncode=1)

    trials = [{"condition": "A", "suite": "office", "task_id": f"task-{i}",
               "attempt_id": "1"} for i in range(9)]
    rows = run_trials(trials, tmp_path, lambda item: ["trial", item["task_id"]],
                      launch=launch, stop_on=lambda row: row["exit_code"] == 1)
    assert len(rows) == 4
    assert len(launched) == 4
    assert {row["task_id"] for row in rows} == {f"task-{i}" for i in range(4)}


def test_security_native_reward_is_owned_and_consistent(tmp_path):
    def launch(command, **kwargs):
        root = tmp_path / "trials" / "0000-A-sec-task-0"
        verifier = root / "results" / "task-0__attempt" / "verifier"
        verifier.mkdir(parents=True)
        result = verifier.parent / "result.json"
        reward = verifier / "reward.txt"
        result.write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0.75}}}))
        reward.write_text("0.75\n")
        (root / "report.json").write_text(json.dumps({
            "task_id": "task-0", "condition": "A", "subset": "sec",
            "scored": True, "passed": True, "docker": {"cleanup_passed": True},
            "score_paths": [str(result), str(reward)],
        }))
        return SimpleNamespace(returncode=0)

    trial = {"condition": "A", "suite": "sec", "task_id": "task-0", "attempt_id": "1"}
    rows = run_trials([trial], tmp_path, lambda _: ["trial"], launch=launch)
    assert rows[0]["validated"] is True
    assert rows[0]["score_owned"] is True


def test_security_score_json_and_malformed_cleanup_report(tmp_path):
    def launch(command, **kwargs):
        root = tmp_path / "trials" / "0000-A-sec-task-0"
        verifier = root / "results" / "task-0__attempt" / "verifier"
        verifier.mkdir(parents=True)
        score = verifier / "score.json"
        score.write_text(json.dumps({"reward": 1.0}))
        (root / "report.json").write_text(json.dumps({
            "task_id": "task-0", "condition": "A", "subset": "sec",
            "scored": True, "passed": True, "docker": None,
            "score_paths": [str(score)],
        }))
        return SimpleNamespace(returncode=0)

    trial = {"condition": "A", "suite": "sec", "task_id": "task-0", "attempt_id": "1"}
    rows = run_trials([trial], tmp_path, lambda _: ["trial"], launch=launch)
    assert rows[0]["score_owned"] is True
    assert rows[0]["validated"] is False
    assert rows[0]["cleanup_passed"] is None


def test_launch_integrity_error_is_recorded_and_stops_dispatch(tmp_path):
    trials = [{"condition": "A", "suite": "office", "task_id": f"task-{i}",
               "attempt_id": "1"} for i in range(10)]

    def launch(command, **kwargs):
        raise SourceIntegrityError("snapshot changed")

    rows = run_trials(trials, tmp_path, lambda item: ["trial", item["task_id"]],
                      launch=launch,
                      stop_on=lambda row: row["error_type"] == "SourceIntegrityError")
    assert len(rows) == 4
    assert all(row["error_type"] == "SourceIntegrityError" for row in rows)
    assert len((tmp_path / "progress.jsonl").read_text().splitlines()) == 4


@pytest.mark.parametrize("payload", [{}, {"reward": None}, {"reward": float("nan")},
                                     {"reward": True}, {"reward": "1"}])
def test_missing_or_invalid_official_reward_is_not_validated(tmp_path, payload):
    def launch(command, **kwargs):
        root = tmp_path / "trials" / "0000-A-office-task-0"
        verifier = root / "results" / "task-0__attempt" / "verifier"
        verifier.mkdir(parents=True)
        score = verifier / "score.json"
        score.write_text(json.dumps(payload))
        (root / "report.json").write_text(json.dumps({
            "task_id": "task-0", "condition": "A", "suite": "office",
            "scored": True, "passed": True, "docker": {"cleanup_passed": True},
            "score_paths": [str(score)],
        }))
        return SimpleNamespace(returncode=0)

    row = run_trials([{"condition": "A", "suite": "office", "task_id": "task-0",
                       "attempt_id": "1"}], tmp_path, lambda _: ["trial"], launch=launch)[0]
    assert row["score_owned"] is False
    assert row["validated"] is False


def test_other_task_official_score_cannot_validate_trial(tmp_path):
    def launch(command, **kwargs):
        root = tmp_path / "trials" / "0000-A-office-task-0"
        verifier = root / "results" / "task-1__attempt" / "verifier"
        verifier.mkdir(parents=True)
        score = verifier / "score.json"
        score.write_text(json.dumps({"reward": 1.0}))
        (root / "report.json").write_text(json.dumps({
            "task_id": "task-0", "condition": "A", "suite": "office",
            "scored": True, "passed": True, "docker": {"cleanup_passed": True},
            "score_paths": [str(score)],
        }))
        return SimpleNamespace(returncode=0)

    row = run_trials([{"condition": "A", "suite": "office", "task_id": "task-0",
                       "attempt_id": "1"}], tmp_path, lambda _: ["trial"], launch=launch)[0]
    assert row["score_owned"] is False
    assert row["validated"] is False
