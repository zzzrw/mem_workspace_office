import json

from mem_demo.benchmarks.workbuddy_office.ablation_report import build_report


def test_missing_trials_are_not_claimed_as_complete():
    selection = {"conditions": ["A", "B", "C"], "suite_counts": {"office": 1},
                 "inventory": {"office": {"task_ids": ["task-1"]}},
                 "trials": [{"condition": c, "suite": "office", "task_id": "task-1"}
                            for c in "ABC"]}
    report = build_report(selection, [])
    assert len(report["trials"]) == 3
    assert len(report["pairs"]) == 2
    assert all(pair["reward_difference"] is None for pair in report["pairs"])
    assert report["summary"]["office"]["A"]["missing_task_ids"] == ["task-1"]
    assert report["summary"]["office"]["A"]["failure_types"] == {"missing": 1}
    assert report["summary"]["office"]["A"]["compression_count_reported"] == 0


def test_official_reward_pairs_keep_condition_identity(tmp_path):
    selection = {"conditions": ["A", "B", "C"], "suite_counts": {"office": 1},
                 "inventory": {"office": {"task_ids": ["task-1"]}},
                 "trials": [{"condition": c, "suite": "office", "task_id": "task-1"}
                            for c in "ABC"]}
    rows = []
    for condition, reward in (("A", 1), ("B", 0), ("C", 0.25)):
        score = tmp_path / condition / "verifier" / "score.json"
        score.parent.mkdir(parents=True)
        score.write_text(json.dumps({"reward": reward}))
        path = score.parent.parent / "report.json"
        path.write_text(json.dumps({"score_paths": [str(score)], "memory_metrics": {
            "compression_count": 2, "completed_steps": 7, "jev_retry_count": 1,
            "jev_failure_count": 0, "jev_failure_types": []}}))
        rows.append({"condition": condition, "suite": "office", "task_id": "task-1",
                     "score_owned": True, "report": str(path), "validated": True,
                     "cleanup_passed": True, "report_error": None, "error_type": None})
    report = build_report(selection, rows)
    assert [(p["comparison"], p["reward_difference"]) for p in report["pairs"]] == [
        ("A-B", 1.0), ("A-C", 0.75)]
    assert report["summary"]["office"]["B"]["reward_mean"] == 0.0
    assert report["summary"]["office"]["C"]["validated"] == 1
    assert report["summary"]["office"]["A"]["official_binary_pass"] == 1
    assert report["summary"]["office"]["C"]["official_binary_pass"] is None
    assert report["summary"]["office"]["A"]["compression_count_sum"] == 2
    assert report["summary"]["office"]["A"]["completed_steps_sum"] == 7
    assert report["summary"]["office"]["A"]["jev_retry_count_sum"] == 1


def test_scored_but_unverified_trial_retains_reward_and_failure_type(tmp_path):
    selection = {"conditions": ["A", "B", "C"], "suite_counts": {"office": 1},
                 "inventory": {"office": {"task_ids": ["task-1"]}},
                 "trials": [{"condition": c, "suite": "office", "task_id": "task-1"}
                            for c in "ABC"]}
    score = tmp_path / "verifier" / "score.json"
    score.parent.mkdir()
    score.write_text('{"reward": 0.5}')
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"score_paths": [str(score)]}))
    row = {"condition": "A", "suite": "office", "task_id": "task-1",
           "score_owned": True, "report": str(path), "validated": False,
           "cleanup_passed": True, "report_error": None, "error_type": None}
    report = build_report(selection, [row])
    assert report["trials"][0]["reward"] == 0.5
    assert report["trials"][0]["error"] == "unverified_trial"
    assert report["summary"]["office"]["A"]["failure_types"] == {"unverified_trial": 1}


def test_report_preserves_gate_failure_categories(tmp_path):
    selection = {"conditions": ["A"], "suite_counts": {"office": 1},
                 "inventory": {"office": {"task_ids": ["task-1"]}},
                 "trials": [{"condition": "A", "suite": "office", "task_id": "task-1"}]}
    score = tmp_path / "verifier" / "score.json"
    score.parent.mkdir()
    score.write_text('{"reward": 0.25}')
    path = tmp_path / "report.json"
    failures = [{"reason": "gate_fallback_forced", "body_chars_after": 123456}]
    path.write_text(json.dumps({"score_paths": [str(score)], "memory_metrics": {
        "gate_failure_count": 1, "gate_failures": failures,
        "gate_projection_omitted_fields": 9,
        "gate_projection_truncated_values": 3,
        "gate_projection_truncated_chars": 7000}}))
    rows = [{"condition": "A", "suite": "office", "task_id": "task-1",
             "score_owned": True, "report": str(path), "validated": False,
             "cleanup_passed": True, "report_error": None, "error_type": None}]

    report = build_report(selection, rows)

    assert report["trials"][0]["gate_failures"] == failures
    assert report["trials"][0]["gate_projection_omitted_fields"] == 9
    assert report["trials"][0]["gate_projection_truncated_values"] == 3
    assert report["trials"][0]["gate_projection_truncated_chars"] == 7000
    assert report["summary"]["office"]["A"]["gate_failure_count_sum"] == 1
    assert report["summary"]["office"]["A"]["gate_projection_truncated_values_sum"] == 3
    assert report["summary"]["office"]["A"]["gate_failure_reasons"] == {
        "gate_fallback_forced": 1}
