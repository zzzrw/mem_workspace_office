import json

import pytest

from mem_demo.benchmarks.workbuddy_office.ablation_resume import pending_trials


def test_resume_only_unstarted_trials(tmp_path):
    trials = [{"index": i, "condition": "A", "suite": "office",
               "task_id": f"task-{i}", "attempt_id": "1"} for i in range(3)]
    row = {**trials[0], "validated": False}
    (tmp_path / "progress.jsonl").write_text(json.dumps(row) + "\n")
    pending, rows = pending_trials(tmp_path, trials)
    assert [item["index"] for item in pending] == [1, 2]
    assert rows == [row]


def test_resume_rejects_unsettled_artifacts(tmp_path):
    trial = {"index": 0, "condition": "A", "suite": "office",
             "task_id": "task-0", "attempt_id": "1"}
    (tmp_path / "trials" / "0000-A-office-task-0").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="artifacts without"):
        pending_trials(tmp_path, [trial])


def test_resume_keeps_scored_but_unverified_trial_settled(tmp_path):
    trial = {"index": 0, "condition": "A", "suite": "office",
             "task_id": "task-0", "attempt_id": "1"}
    row = {**trial, "validated": False, "scored": True, "score_owned": True,
           "report_error": "strict audit failed"}
    trial_root = tmp_path / "trials" / "0000-A-office-task-0"
    score = trial_root / "results" / "task-0__attempt" / "verifier" / "score.json"
    score.parent.mkdir(parents=True)
    score.write_text('{"reward": 0.5}')
    (trial_root / "report.json").write_text(json.dumps({"score_paths": [str(score)]}))
    row["report"] = str(trial_root / "report.json")
    (tmp_path / "progress.jsonl").write_text(json.dumps(row) + "\n")
    pending, recorded = pending_trials(tmp_path, [trial])
    assert pending == []
    assert recorded == [row]


def test_resume_rejects_missing_scored_artifact(tmp_path):
    trial = {"index": 0, "condition": "A", "suite": "office",
             "task_id": "task-0", "attempt_id": "1"}
    trial_root = tmp_path / "trials" / "0000-A-office-task-0"
    trial_root.mkdir(parents=True)
    score = trial_root / "results" / "task-0__attempt" / "verifier" / "score.json"
    (trial_root / "report.json").write_text(json.dumps({"score_paths": [str(score)]}))
    (tmp_path / "progress.jsonl").write_text(json.dumps({**trial, "scored": True,
        "report": str(trial_root / "report.json")}) + "\n")
    with pytest.raises(RuntimeError, match="artifacts changed"):
        pending_trials(tmp_path, [trial])


def test_resume_never_relaunches_scored_trial_without_progress(tmp_path):
    trial = {"index": 0, "condition": "B", "suite": "web",
             "task_id": "task-0", "attempt_id": "1"}
    score = (tmp_path / "trials" / "0000-B-web-task-0" / "results" /
             "task-0__attempt" / "verifier" / "score.json")
    score.parent.mkdir(parents=True)
    score.write_text('{"reward": 1}')
    with pytest.raises(RuntimeError, match="artifacts without"):
        pending_trials(tmp_path, [trial])
    assert score.is_file()
