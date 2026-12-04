"""Deterministic full-scope WorkBuddy ablation selection."""

from __future__ import annotations

from pathlib import Path

from .suite_inventory import SUITE_COUNTS, official_inventory


CONDITIONS = ("A", "B", "C")


def split_smoke(trials: list[dict]) -> tuple[list[dict], list[dict]]:
    """Select one canonical first task for every suite and condition."""
    seen: set[tuple[str, str]] = set()
    smoke, remaining = [], []
    for item in trials:
        key = (item["condition"], item["suite"])
        if key not in seen:
            smoke.append(item)
            seen.add(key)
        else:
            remaining.append(item)
    expected = {(condition, suite) for condition in CONDITIONS for suite in SUITE_COUNTS}
    if seen != expected or len(smoke) != len(expected):
        raise ValueError("smoke selection does not cover every condition and suite")
    return smoke, remaining


def full_ablation_selection(dataset_root: Path) -> dict:
    inventory = official_inventory(dataset_root)
    if set(inventory) != set(SUITE_COUNTS):
        raise ValueError("official suite set is incomplete")
    tasks = [
        {"condition": condition, "suite": suite, "task_id": task_id,
         "attempt_id": "1", "seed": 0}
        for condition in CONDITIONS
        for suite in SUITE_COUNTS
        for task_id in inventory[suite]["task_ids"]
    ]
    keys = [(task["condition"], task["suite"], task["task_id"])
            for task in tasks]
    if len(tasks) != 3 * sum(SUITE_COUNTS.values()) or len(keys) != len(set(keys)):
        raise ValueError("ablation selection has missing or repeated tasks")
    return {"schema_version": 1, "conditions": list(CONDITIONS),
            "suite_counts": SUITE_COUNTS.copy(), "inventory": inventory,
            "trial_count": len(tasks), "trials": tasks}
