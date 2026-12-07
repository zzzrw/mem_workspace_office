import json

from scripts.workbuddy_office.subset_report import collect_subset_report


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def setup_trial(root, task, reward=0.0):
    trial = root / "results" / "job" / "truncated-trial-name__abc"
    write_json(trial / "result.json", {
        "task_id": {"path": f"/staged/tasks/{task}"},
        "task_name": f"workbuddy/{task}", "trial_name": "truncated-trial-name__abc",
        "verifier_result": {"rewards": {"reward": reward}}, "exception_info": None,
    })
    write_lines(root / "strict-audit.jsonl", [{
        "status": "ok", "attempt": 1, "audit_request_id": "r1",
        "all_tools_strict": True, "thinking": "enabled", "finish_reason": "stop",
        "returned_tool_names": [], "prompt_tokens": 100, "completion_tokens": 3,
        "memory": {"memory": {"injected": True}},
    }])
    write_lines(root / "trial-trajectory.jsonl", [{
        "event": "actor_step", "audit_request_id": "r1", "finish_reason": "stop",
        "assistant_message": {"tool_calls": []},
    }])
    return trial


def test_exact_task_identity_scoring_and_compression_are_independent(tmp_path):
    task = "a-long-task-name-which-harbor-truncates"
    trial = setup_trial(tmp_path, task)
    write_json(trial / "verifier/score.json", {"reward": 0.0, "judges": []})
    report = collect_subset_report(tmp_path, "code", task, max_turns=60,
                                   memory_metrics={"compression_count": 1},
                                   cleanup={"cleanup_passed": True})
    assert report["actor"]["normal_termination"] is True
    assert report["verifier"]["status"] == "scored"
    assert report["verifier"]["reward"] == 0.0
    assert report["memory"]["accepted_summary_updates"] == 1
    assert report["memory"]["injected_actor_calls"] == 1


def test_script_verifier_did_not_run_does_not_become_zero(tmp_path):
    trial = setup_trial(tmp_path, "some-task")
    write_json(trial / "verifier/score.json", {"test_status": "no_pass", "judges": [{
        "status": "fail", "ok": True, "metadata": {"raw": {"error": "verifier did not write reward.json"}}
    }]})
    report = collect_subset_report(tmp_path, "code", "some-task", max_turns=60)
    assert report["actor"]["normal_termination"] is True
    assert report["verifier"]["raw_reward"] == 0
    assert report["verifier"]["reward"] is None
    assert report["verifier"]["status"] == "verifier_error"


def test_zero_without_an_actor_request_is_invalid(tmp_path):
    trial = setup_trial(tmp_path, "some-task")
    write_json(trial / "verifier/score.json", {"reward": 0.0})
    (tmp_path / "strict-audit.jsonl").unlink()
    (tmp_path / "trial-trajectory.jsonl").unlink()
    report = collect_subset_report(tmp_path, "code", "some-task", max_turns=60)
    assert report["verifier"]["status"] == "actor_infrastructure_error"
    assert report["verifier"]["reward"] is None


def test_missing_or_multiple_trial_results_are_reported(tmp_path):
    assert collect_subset_report(tmp_path, "sec", "missing", max_turns=60)["verifier"]["status"] == "trial_result_missing"
    trial = setup_trial(tmp_path, "some-task")
    write_json(tmp_path / "results/second/run/result.json", json.loads((trial / "result.json").read_text()))
    assert collect_subset_report(tmp_path, "sec", "some-task", max_turns=60)["verifier"]["status"] == "multiple_trial_results"


def test_real_zero_is_retained_for_native_security_verifier(tmp_path):
    setup_trial(tmp_path, "some-task")
    report = collect_subset_report(tmp_path, "sec", "some-task", max_turns=60)
    assert report["verifier"]["status"] == "scored"
    assert report["verifier"]["reward"] == 0.0


def test_cbc_provider_failure_can_have_strict_calls_and_a_raw_zero(tmp_path):
    trial = setup_trial(tmp_path, "some-task")
    stream = trial / "agent/cbc-output.txt"
    stream.parent.mkdir()
    write_lines(stream, [{"type": "result", "subtype": "error_during_execution", "is_error": True}])
    report = collect_subset_report(tmp_path, "sec", "some-task", max_turns=60)
    assert report["actor"]["strict_audit_passed"] is True
    assert report["actor"]["normal_termination"] is False
    assert report["verifier"]["status"] == "actor_infrastructure_error"
    assert report["verifier"]["raw_reward"] == 0
    assert report["verifier"]["reward"] is None
