"""Summarize official WorkBuddy scores without altering Trial artifacts."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path


def _reward(row: dict) -> float | None:
    if not row.get("score_owned") or not row.get("report"):
        return None
    try:
        report = json.loads(Path(row["report"]).read_text(encoding="utf-8"))
        paths = report["score_paths"]
        score = json.loads(Path(paths[0]).read_text(encoding="utf-8"))
        if row["suite"] == "sec" and len(paths) == 2:
            value = score["verifier_result"]["rewards"]["reward"]
        else:
            value = score.get("reward")
            if value is None:
                value = (score.get("rewards") or {}).get("reward")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def build_report(selection: dict, rows: list[dict]) -> dict:
    expected = {(t["condition"], t["suite"], t["task_id"])
                for t in selection["trials"]}
    by_key = {}
    for row in rows:
        key = row["condition"], row["suite"], row["task_id"]
        if key not in expected or key in by_key:
            raise ValueError(f"unexpected or duplicate Trial: {key}")
        by_key[key] = row
    detail = []
    for condition, suite, task_id in sorted(expected):
        row = by_key.get((condition, suite, task_id))
        reward = _reward(row) if row is not None else None
        trial = None
        if row and row.get("report"):
            try:
                trial = json.loads(Path(row["report"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        metrics = trial.get("memory_metrics", {}) if isinstance(trial, dict) else {}
        if not isinstance(metrics, dict):
            metrics = {}
        jev_failure_types = metrics.get("jev_failure_types", [])
        if not isinstance(jev_failure_types, list):
            jev_failure_types = []
        detail.append({"condition": condition, "suite": suite, "task_id": task_id,
                       "reward": reward, "validated": bool(row and row["validated"]),
                       "task_passed": bool(row and row.get("task_passed", reward == 1.0)),
                       "error": (row.get("report_error") or row.get("error_type") or
                                 ("invalid_score" if row.get("score_owned") and reward is None
                                  else "unverified_trial" if not row.get("validated") else None))
                       if row else "missing",
                       "attempted": row is not None,
                       "compression_count": metrics.get("compression_count"),
                       "completed_steps": metrics.get("completed_steps"),
                       "jev_retry_count": metrics.get("jev_retry_count"),
                       "jev_failure_count": metrics.get("jev_failure_count"),
                       "jev_failure_types": sorted({value for value in jev_failure_types
                                                     if isinstance(value, str)}),
                       "gate_failure_count": metrics.get("gate_failure_count"),
                       "gate_failures": metrics.get("gate_failures", [])
                       if isinstance(metrics.get("gate_failures", []), list) else [],
                       "gate_projection_omitted_fields": metrics.get("gate_projection_omitted_fields"),
                       "gate_projection_truncated_values": metrics.get("gate_projection_truncated_values"),
                       "gate_projection_truncated_chars": metrics.get("gate_projection_truncated_chars"),
                       "cleanup_passed": row.get("cleanup_passed") if row else None,
                       "report": row.get("report") if row else None})
    lookup = {(r["condition"], r["suite"], r["task_id"]): r for r in detail}
    summary = {}
    pairs = []
    for suite, count in selection["suite_counts"].items():
        summary[suite] = {}
        for condition in selection["conditions"]:
            subset = [r for r in detail if r["suite"] == suite and r["condition"] == condition]
            rewards = [r["reward"] for r in subset if r["reward"] is not None]
            compression = [r["compression_count"] for r in subset
                           if type(r["compression_count"]) is int and r["compression_count"] >= 0]
            steps = [r["completed_steps"] for r in subset
                     if type(r["completed_steps"]) is int and r["completed_steps"] >= 0]
            jev_retries = [r["jev_retry_count"] for r in subset
                           if type(r["jev_retry_count"]) is int and r["jev_retry_count"] >= 0]
            jev_failures = [r["jev_failure_count"] for r in subset
                            if type(r["jev_failure_count"]) is int and r["jev_failure_count"] >= 0]
            gate_failure_count = sum(
                r["gate_failure_count"] for r in subset
                if type(r["gate_failure_count"]) is int and r["gate_failure_count"] >= 0
            )
            gate_failure_reasons = Counter(
                failure.get("reason") for row in subset for failure in row["gate_failures"]
                if isinstance(failure, dict) and isinstance(failure.get("reason"), str)
            )
            gate_projection_truncated_values = [
                r["gate_projection_truncated_values"] for r in subset
                if type(r["gate_projection_truncated_values"]) is int
                and r["gate_projection_truncated_values"] >= 0
            ]
            binary = all(value in (0.0, 1.0) for value in rewards)
            summary[suite][condition] = {
                "expected": count, "attempted": sum(r["attempted"] for r in subset),
                "validated": sum(r["validated"] for r in subset),
                "task_passed": sum(r.get("task_passed", False) for r in subset),
                "scored": len(rewards), "reward_mean": sum(rewards) / len(rewards) if rewards else None,
                "reward_sum": sum(rewards),
                "official_binary_pass": sum(value == 1.0 for value in rewards) if binary else None,
                "official_binary_pass_denominator": len(rewards) if binary else None,
                "missing_task_ids": [r["task_id"] for r in subset if r["error"] == "missing"],
                "cleanup_failed": sum(r["cleanup_passed"] is False for r in subset),
                "compression_count_sum": sum(compression),
                "compression_count_reported": len(compression),
                "completed_steps_sum": sum(steps),
                "completed_steps_reported": len(steps),
                "jev_retry_count_sum": sum(jev_retries),
                "jev_retry_count_reported": len(jev_retries),
                "jev_failure_count_sum": sum(jev_failures),
                "jev_failure_count_reported": len(jev_failures),
                "gate_failure_count_sum": gate_failure_count,
                "gate_failure_reasons": dict(sorted(gate_failure_reasons.items())),
                "gate_projection_truncated_values_sum": sum(gate_projection_truncated_values),
                "gate_projection_truncated_values_reported": len(gate_projection_truncated_values),
                "failure_types": dict(sorted(Counter(r["error"] for r in subset
                                                     if r["error"] is not None).items())),
            }
        for task_id in selection["inventory"][suite]["task_ids"]:
            if "A" not in selection["conditions"]:
                continue
            control = lookup.get(("A", suite, task_id))
            for condition in ("B", "C"):
                if condition not in selection["conditions"]:
                    continue
                treatment = lookup.get((condition, suite, task_id))
                a = control["reward"] if control is not None else None
                b = treatment["reward"] if treatment is not None else None
                pairs.append({"suite": suite, "task_id": task_id, "comparison": f"A-{condition}",
                              "control_reward": a, "other_reward": b,
                              "reward_difference": a - b if a is not None and b is not None else None})
    return {"schema_version": 1, "summary": summary, "trials": detail, "pairs": pairs}
