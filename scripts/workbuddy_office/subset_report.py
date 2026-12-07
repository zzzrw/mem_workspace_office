"""Summarize a single WorkBuddy trial without treating infrastructure failures as scores."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from mem_demo.benchmarks.workbuddy_office.strict_audit import completed_calls
from scripts.workbuddy_office.run_single_strict import _compute_normal_termination, _read_jsonl_dicts


def _trial_identity(data: dict[str, Any]) -> tuple[str | None, str | None]:
    task_id = data.get("task_id")
    if isinstance(task_id, dict):
        task_id = task_id.get("path")
    path_name = Path(task_id).name if isinstance(task_id, str) and task_id else None
    task_name = data.get("task_name")
    name = str(task_name).rsplit("/", 1)[-1] if task_name else None
    return path_name, name


def _find_trial(results: Path, task_id: str) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    matches = []
    for path in sorted(results.rglob("result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("trial_name"):
            continue
        path_name, task_name = _trial_identity(data)
        identities = [value for value in (path_name, task_name) if value is not None]
        if identities and all(value == task_id for value in identities):
            matches.append((path, data))
    if not matches:
        return None, None, "trial_result_missing"
    if len(matches) != 1:
        return None, None, "multiple_trial_results"
    path, data = matches[0]
    return path, data, None


def _verifier_errors(score: Any) -> list[str]:
    if not isinstance(score, dict):
        return []
    errors: list[str] = []
    if score.get("test_status") in {"build_error", "judge_error"}:
        errors.append(f"test_status:{score['test_status']}")
    for judge in score.get("judges") or []:
        if not isinstance(judge, dict):
            continue
        if judge.get("status") in {"build_error", "judge_error"} or judge.get("ok") is False:
            errors.append(f"judge:{judge.get('judge_name', 'unknown')}:{judge.get('status', 'error')}")
        for error in judge.get("errors") or []:
            if error:
                errors.append(str(error))
        metadata = judge.get("metadata") or {}
        raw = metadata.get("raw") if isinstance(metadata, dict) else None
        if isinstance(raw, dict):
            if raw.get("error"):
                errors.append(str(raw["error"]))
            if raw.get("test_status") in {"build_error", "judge_error"}:
                errors.append(f"raw_test_status:{raw['test_status']}")
    return list(dict.fromkeys(errors))


def _cbc_execution_error(trial_result: Path | None) -> str | None:
    if trial_result is None:
        return None
    output = trial_result.parent / "agent/cbc-output.txt"
    if not output.is_file():
        return None
    last_result = None
    with output.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.lstrip().startswith("{"):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("type") == "result":
                last_result = row
    if not last_result or last_result.get("is_error") is not True:
        return None
    subtype = last_result.get("subtype")
    # Hitting the configured turn cap is observed policy behavior. CBC can
    # report execution/provider errors in its event stream with exit code zero.
    if subtype == "error_max_turns":
        return None
    return "error_during_execution" if subtype == "error_during_execution" else "cbc_result_error"


def collect_subset_report(
    run_root: Path,
    subset: str,
    task_id: str,
    *,
    max_turns: int,
    controller_error: str | None = None,
    memory_metrics: dict[str, Any] | None = None,
    cleanup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return independent Actor, verifier, memory and owned-cleanup status.

    A Harbor trial result uses an absolute task_id.path and may truncate its
    trial_name, so match the complete task identity rather than its directory.
    Reward is usable only after at least one strict Actor request and a working
    verifier. Preserve Harbor's raw score separately for error diagnosis.
    """
    if subset not in {"code", "web", "sec"}:
        raise ValueError("unsupported WorkBuddy subset")
    if not task_id or type(max_turns) is not int or max_turns < 1:
        raise ValueError("task_id and positive max_turns are required")
    root = Path(run_root).resolve(strict=True)
    result_path, trial, result_error = _find_trial(root / "results", task_id)
    exception = (trial or {}).get("exception_info") or {}
    exception_type = exception.get("exception_type") if isinstance(exception, dict) else str(exception)
    exception_message = exception.get("exception_message") if isinstance(exception, dict) else None
    cbc_error = _cbc_execution_error(result_path)

    audit, parse_errors = _read_jsonl_dicts(root / "strict-audit.jsonl")
    audit_error = None
    try:
        calls, retries = completed_calls(audit)
    except ValueError as exc:
        calls, retries, audit_error = [], 0, str(exc)
    strict = bool(calls) and not parse_errors and all(
        row.get("all_tools_strict") is True and row.get("thinking") == "enabled" for row in calls
    )
    actor_normal, termination = _compute_normal_termination(
        trajectory_path=root / "trial-trajectory.jsonl", audit_path=root / "strict-audit.jsonl",
        has_error=cbc_error is not None, max_turns=max_turns,
    )
    injected = 0
    for row in calls:
        memory_audit = row.get("memory")
        if not isinstance(memory_audit, dict):
            continue
        projection = memory_audit.get("memory")
        if isinstance(projection, dict) and projection.get("injected") is True:
            injected += 1
    memory_failures = [row.get("error_type", "unknown") for row in audit if row.get("status") == "memory_error"]

    verifier = (trial or {}).get("verifier_result") or {}
    rewards = (verifier.get("rewards") or {}) if isinstance(verifier, dict) else {}
    raw_reward = rewards.get("reward") if isinstance(rewards, dict) else None
    if isinstance(raw_reward, bool) or not isinstance(raw_reward, (int, float)) or not math.isfinite(raw_reward):
        raw_reward = None
    verifier_errors = []
    score_path = result_path.parent / "verifier/score.json" if result_path else None
    if score_path is not None and score_path.is_file():
        try:
            verifier_errors = _verifier_errors(json.loads(score_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            verifier_errors = ["invalid_verifier_score_json"]
    if result_error:
        verifier_status = result_error
    elif exception_type:
        verifier_status = "trial_exception"
    elif controller_error:
        verifier_status = "controller_error"
    elif raw_reward is None:
        verifier_status = "reward_missing"
    elif subset in {"code", "web"} and (score_path is None or not score_path.is_file()):
        verifier_status = "verifier_score_missing"
    elif verifier_errors:
        verifier_status = "verifier_error"
    elif cbc_error or not calls or not strict:
        verifier_status = "actor_infrastructure_error"
    else:
        verifier_status = "scored"
    reward = float(raw_reward) if verifier_status == "scored" else None

    return {
        "subset": subset, "task_id": task_id, "run_root": str(root),
        "actor": {
            "normal_termination": actor_normal, "termination_details": termination,
            "strict_audit_passed": strict, "audit_error": audit_error, "cbc_error": cbc_error,
            "audit_parse_errors": parse_errors, "retries": retries,
            "audit_status": dict(Counter(row.get("status") for row in audit)),
            "prompt_tokens": sum(value for row in calls if isinstance(value := row.get("prompt_tokens"), int) and not isinstance(value, bool)),
            "completion_tokens": sum(value for row in calls if isinstance(value := row.get("completion_tokens"), int) and not isinstance(value, bool)),
        },
        "memory": {"metrics": memory_metrics,
                   "accepted_summary_updates": memory_metrics.get("compression_count") if isinstance(memory_metrics, dict) else None,
                   "injected_actor_calls": injected,
                   "actually_injected": injected > 0, "errors": memory_failures},
        "verifier": {"status": verifier_status, "reward": reward, "raw_reward": raw_reward,
                     "errors": verifier_errors, "result_path": str(result_path) if result_path else None,
                     "score_path": str(score_path) if score_path and score_path.is_file() else None},
        "infrastructure": {"controller_error": controller_error, "trial_exception": exception_type,
                           "trial_exception_message": exception_message,
                           "cleanup_passed": (cleanup or {}).get("cleanup_passed")},
    }
