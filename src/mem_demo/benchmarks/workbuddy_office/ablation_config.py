"""Independent frozen WorkBuddy experiment contract."""

from __future__ import annotations

import json
from pathlib import Path

from .suite_inventory import SUITE_COUNTS


def load_workbuddy_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if (set(config) != {"schema_version", "experiment_id", "status", "suite_counts",
                        "conditions", "fixed_step", "seed", "max_concurrent_trials",
                        "task_selection", "strict_memory", "native_cbc_compaction", "providers",
                        "jev_retry"} or
            config.get("experiment_id") not in {
                "workbuddy-memory-ablation-v1", "workbuddy-office-ablation-v1"
            } or
            config.get("native_cbc_compaction") != "disabled_in_run_private_config" or
            config.get("schema_version") != 1 or
            config.get("status") not in {"preflight_only", "ready"} or
            config.get("suite_counts") != (
                {"office": 50}
                if config.get("experiment_id") == "workbuddy-office-ablation-v1"
                else SUITE_COUNTS
            ) or
            config.get("max_concurrent_trials") != 4 or
            config.get("seed") != 0 or
            config.get("task_selection") != (
                "all pinned official Office v1.0 task IDs, no sampling"
                if config.get("experiment_id") == "workbuddy-office-ablation-v1"
                else "all pinned official v1.0 task IDs, no sampling"
            ) or
            config.get("strict_memory") != "provider_enforced_json_schema_no_fallback"):
        raise ValueError("WorkBuddy experiment contract differs from pinned scope")
    conditions = config.get("conditions")
    if conditions != {
        "A": {"h": True, "g": True, "trigger": "jev_dynamic"},
        "B": {"h": True, "g": False, "trigger": "jev_dynamic"},
        "C": {"h": True, "g": True, "trigger": "fixed_step"},
    }:
        raise ValueError("WorkBuddy conditions differ from pinned contract")
    fixed = config.get("fixed_step", {})
    if (set(fixed) != {"k", "unit", "boundary", "source"} or
            fixed.get("k") != 5 or fixed.get("unit") != "completed_tool_call_result_turns" or
            not fixed.get("boundary") or not fixed.get("source")):
        raise ValueError("WorkBuddy fixed-step boundary differs")
    retry = config.get("jev_retry")
    if (not isinstance(retry, dict) or set(retry) != {"max_attempts", "initial_backoff_seconds"}
            or retry.get("max_attempts") != 3
            or retry.get("initial_backoff_seconds") != 0.25):
        raise ValueError("WorkBuddy JEV retry policy differs from the frozen contract")
    providers = config.get("providers")
    if providers != {
        "memory_base_url": "https://api.deepseek.com",
        "memory_model": "deepseek-chat",
        "jev_base_url": "https://api.site",
        "jev_model": "jev-1.14.0",
        "jev_api_format": "typesafe",
        "jev_path": "v1/systemone",
    }:
        raise ValueError("WorkBuddy provider routes differ from the frozen contract")
    return config
