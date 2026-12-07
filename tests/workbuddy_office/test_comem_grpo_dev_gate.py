import json

import pytest

from scripts.workbuddy_office.check_comem_grpo_dev_gate import (
    ACTOR_FIELDS,
    DEFAULT_TASKS,
    FROZEN_ACTOR,
    GRPO_CONFIG,
    evaluate,
    main,
)


def _summary(candidate=False):
    config = GRPO_CONFIG if candidate else {"baseline": "full"}
    return {
        "status": "completed",
        "finished_at": "2026-12-06T10:15:31.222645+00:00",
        "all_tasks_ok": True,
        "config": {**dict(zip(ACTOR_FIELDS, FROZEN_ACTOR, strict=True)), **config, "tasks": list(DEFAULT_TASKS)},
        "tasks": {
            task_id: {
                "task_id": task_id,
                "status": "ok",
                "normal_termination": True,
                "reward": 0.85 if candidate else 0.90,
                "rejection_counts": {"length": 0} if candidate else None,
                "memory_failure_count": 0 if candidate else None,
            }
            for task_id in DEFAULT_TASKS
        },
    }


def test_cli_inclusive_reward_threshold_and_invalid_summary(tmp_path):
    g0, grpo, output = (tmp_path / f"{name}.json" for name in ("g0", "grpo", "gate"))
    g0.write_text(json.dumps(_summary()), encoding="utf-8")
    grpo.write_text(json.dumps(_summary(candidate=True)), encoding="utf-8")
    argv = [str(g0), str(grpo), str(output)]

    assert main(argv) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["decision"] == "PASS"
    assert result["mean_reward_drop"] == 0.05
    assert set(result["tasks"]) == set(DEFAULT_TASKS)

    grpo.write_text("{", encoding="utf-8")
    assert main(argv) != 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["decision"] == "FAIL"
    assert result["input_errors"]["grpo"]


@pytest.mark.parametrize(
    ("field", "value", "failed_check"),
    [
        ("status", "timed_out", "grpo_completed"),
        ("normal_termination", False, "grpo_normal_termination"),
        ("rejection_counts", {"length": 1}, "grpo_zero_length_rejections"),
        ("rejection_counts", {}, "grpo_zero_length_rejections"),
        ("memory_failure_count", 1, "grpo_zero_memory_failures"),
        ("memory_failure_count", False, "grpo_zero_memory_failures"),
        ("reward", float("nan"), "finite_rewards"),
        ("reward", True, "finite_rewards"),
        ("reward", 0.84, "mean_reward_drop_at_most_0_05"),
    ],
)
def test_gate_rejects_failed_trial_checks(field, value, failed_check):
    grpo = _summary(candidate=True)
    grpo["tasks"][DEFAULT_TASKS[0]][field] = value

    result = evaluate(_summary(), grpo)

    assert result["decision"] == "FAIL"
    assert result["checks"][failed_check] is False


def test_gate_validates_run_metadata_and_rejects_wrong_task_set():
    g0, grpo = _summary(), _summary(candidate=True)
    g0["finished_at"] = None
    grpo["config"].update(upstream_url="https://wrong.invalid", prompt_version="office-task-state")
    grpo["tasks"].pop(DEFAULT_TASKS[0])
    result = evaluate(g0, grpo)

    assert result["decision"] == "FAIL"
    assert all(not result["checks"][key] for key in ("g0_completed", "frozen_actor", "baseline_configs", "exact_dev_tasks"))
