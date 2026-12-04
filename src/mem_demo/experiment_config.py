"""Versioned experiment contract and deterministic offline task selection."""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any


EXPERIMENT_CONFIG = Path("configs/experiments/workbench-office-memory-ablation.v1.json")
_TOP_KEYS = {
    "schema_version", "experiment_id", "status", "random_seed",
    "max_concurrent_trials", "benchmarks", "conditions", "sampling",
    "model_calls", "memory_limits", "workbuddy_office", "session_routing",
    "limits", "outputs", "overrides", "known_blockers",
}


class ExperimentConfigError(ValueError):
    """The versioned experiment contract is incomplete or unsafe to use."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def load_experiment_config(path: str | Path = EXPERIMENT_CONFIG) -> dict[str, Any]:
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ExperimentConfigError(f"duplicate config key: {key}")
            value[key] = item
        return value

    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique,
                            parse_constant=lambda _: (_ for _ in ()).throw(
                                ExperimentConfigError("non-finite JSON value")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExperimentConfigError("cannot read experiment configuration") from exc
    validate_experiment_config(config)
    return config


def validate_experiment_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict) or set(config) != _TOP_KEYS:
        raise ExperimentConfigError("experiment config has missing or unknown top-level fields")
    if config["schema_version"] != 1 or type(config["schema_version"]) is not int:
        raise ExperimentConfigError("unsupported experiment config schema_version")
    if config["status"] != "preflight_only":
        raise ExperimentConfigError("this config is preflight-only; execution requires a reviewed version")
    if type(config["random_seed"]) is not int or config["random_seed"] != 0:
        raise ExperimentConfigError("random seed is fixed by this config version")
    if config["max_concurrent_trials"] != 1:
        raise ExperimentConfigError("concurrency may not be overridden")
    _validate_exact_conditions(config["conditions"])
    _require_exact(config["sampling"], {
        "seed": 0,
        "workbench_strata": ["source_domain", "instruction_length_tertile"],
        "workbench_sample_size": 50,
        "workbuddy_office_distribution_fields": ["metadata.category", "metadata.difficulty"],
        "workbuddy_office_select_all": True,
        "task_order": "canonical_task_id",
    }, "sampling")
    if config["workbuddy_office"].get("native_auto_compaction") is not False:
        raise ExperimentConfigError("Office native CBC auto-compaction must be false")
    if config["workbuddy_office"].get("context_window_tokens") is not None or config["workbuddy_office"].get("context_compact_pct") is not None:
        raise ExperimentConfigError("CBC context-window trigger settings must be unset")
    if config["limits"].get("max_concurrent_trials") != 1:
        raise ExperimentConfigError("max_concurrent_trials must remain one")
    if config["overrides"].get("runtime_overrides_allowed") is not False:
        raise ExperimentConfigError("runtime parameter overrides are forbidden")
    expected_benchmarks = {"workbench", "workbuddy_office"}
    if not isinstance(config["benchmarks"], dict) or set(config["benchmarks"]) != expected_benchmarks:
        raise ExperimentConfigError("only WorkBench and WorkBuddy Office are in scope")
    _require_keys(config["benchmarks"]["workbench"], {
        "enabled", "dataset_id", "dataset_root", "task_source", "expected_task_count", "sample_size",
        "selection", "scorer",
    }, "benchmarks.workbench")
    _require_keys(config["benchmarks"]["workbuddy_office"], {
        "enabled", "dataset_id", "dataset_root", "expected_task_count", "selection", "scorer",
    }, "benchmarks.workbuddy_office")
    if config["benchmarks"]["workbench"]["expected_task_count"] != 690:
        raise ExperimentConfigError("WorkBench dataset count differs from the pinned contract")
    if config["benchmarks"]["workbench"]["sample_size"] != 50:
        raise ExperimentConfigError("WorkBench sample size is fixed to 50 by this config version")
    if config["benchmarks"]["workbuddy_office"]["expected_task_count"] != 50:
        raise ExperimentConfigError("Office dataset count differs from the pinned contract")
    if config["benchmarks"]["workbuddy_office"]["selection"] != "all_canonical_tasks_no_sampling":
        raise ExperimentConfigError("Office v1.0 tasks must be used as a complete dataset")
    _validate_model_calls(config["model_calls"])


def _require_keys(value: Any, keys: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise ExperimentConfigError(f"{label} has missing or unknown fields")


def _require_exact(value: Any, expected: dict[str, Any], label: str) -> None:
    if value != expected:
        raise ExperimentConfigError(f"{label} differs from the versioned contract")


def _validate_exact_conditions(conditions: Any) -> None:
    if not isinstance(conditions, dict) or set(conditions) != {"A", "B", "C"}:
        raise ExperimentConfigError("conditions must contain exactly A, B, and C")
    a, b, c = (conditions[name] for name in ("A", "B", "C"))
    common = {"memory_method": "hg", "memory_call_mode": "split_hg"}
    expected_a = {"name": "control", **common, "h_enabled": True, "g_enabled": True,
                  "compression_policy": "jev_dynamic"}
    expected_b = {"name": "no_g", **common, "h_enabled": True, "g_enabled": False,
                  "compression_policy": "jev_dynamic"}
    expected_c = {"name": "fixed_step", **common, "h_enabled": True, "g_enabled": True,
                  "compression_policy": "fixed_step", "fixed_step_k": 5,
                  "fixed_step_unit": "completed_action_result_pairs"}
    for label, actual, expected in (("A", a, expected_a), ("B", b, expected_b), ("C", c, expected_c)):
        _require_exact(actual, expected, f"condition {label}")


def _validate_model_calls(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"actor", "memory", "jev"}:
        raise ExperimentConfigError("model_calls must define actor, memory, and jev")
    for role, required in {
        "actor": {"workbench_endpoint_class", "workbench_model", "workbench_strict_mode",
                  "workbench_max_output_tokens", "office_endpoint_class", "office_model",
                  "office_strict_mode", "office_max_output_tokens", "timeout_seconds", "max_retries"},
        "memory": {"endpoint_class", "model", "strict_mode", "max_output_tokens",
                   "timeout_seconds", "max_retries"},
        "jev": {"endpoint_class", "model", "strict_mode", "timeout_seconds", "max_retries"},
    }.items():
        _require_keys(value[role], required, f"model_calls.{role}")
    if value["actor"]["max_retries"] != 0 or value["memory"]["max_retries"] != 0 or value["jev"]["max_retries"] != 0:
        raise ExperimentConfigError("automatic model retries are fixed to zero")
    if value["actor"]["workbench_strict_mode"] != "provider_enforced_strict_tool_schema":
        raise ExperimentConfigError("Workbench Actor must use provider-enforced strict tool schema")
    if value["memory"]["strict_mode"] != "provider_enforced_json_schema":
        raise ExperimentConfigError("Memory must use provider-enforced JSON Schema")
    if value["jev"]["strict_mode"] != "not_applicable_existing_noul_protocol":
        raise ExperimentConfigError("JEV must retain its existing Noul protocol")


def _quotas(groups: dict[str, list[dict[str, Any]]], size: int) -> dict[str, int]:
    total = sum(len(rows) for rows in groups.values())
    exact = {key: size * len(rows) / total for key, rows in groups.items()}
    quota = {key: math.floor(value) for key, value in exact.items()}
    remainder = size - sum(quota.values())
    order = sorted(groups, key=lambda key: (-(exact[key] - quota[key]), key))
    for key in order[:remainder]:
        quota[key] += 1
    return quota


def _length_buckets(tasks: list[dict[str, Any]]) -> dict[str, str]:
    ordered = sorted(tasks, key=lambda row: (len(row["instruction"]), row["official_task_id"]))
    n = len(ordered)
    result = {}
    for index, row in enumerate(ordered):
        bucket = min(2, index * 3 // n)
        result[row["official_task_id"]] = ("short", "medium", "long")[bucket]
    return result


def select_workbench(tasks: list[dict[str, Any]], *, seed: int, size: int) -> list[dict[str, Any]]:
    if len(tasks) != 690 or not 0 < size <= len(tasks):
        raise ExperimentConfigError("unexpected WorkBench task population or sample size")
    length_bucket = _length_buckets(tasks)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        key = f"{task['source_domain']}|{length_bucket[task['official_task_id']]}"
        groups[key].append(task)
    quota = _quotas(groups, size)
    rng = random.Random(seed)
    selected = []
    for stratum in sorted(groups):
        members = sorted(groups[stratum], key=lambda row: row["official_task_id"])
        rng.shuffle(members)
        for row in members[:quota[stratum]]:
            selected.append({
                **row,
                "sampling": {
                    "seed": seed,
                    "stratum": stratum,
                    "stratum_population": len(groups[stratum]),
                    "stratum_quota": quota[stratum],
                    "reason": "seeded proportional draw within source_domain x instruction_length_tertile",
                },
            })
    return sorted(selected, key=lambda row: row["official_task_id"])


def select_office(tasks: list[Any], *, seed: int, size: int) -> list[dict[str, Any]]:
    if len(tasks) != 50 or size != 50:
        raise ExperimentConfigError("Office v1.0 must use all 50 canonical tasks")
    result = []
    for task in sorted(tasks, key=lambda item: item.task_id):
        metadata = task.task_config["metadata"]
        stratum = f"{metadata['category']}|{metadata['difficulty']}"
        result.append({
            "task_id": task.task_id,
            "category": metadata["category"],
            "difficulty": metadata["difficulty"],
            "sampling": {
                "seed": seed,
                "stratum": stratum,
                "stratum_population": sum(
                    item.task_config["metadata"]["category"] == metadata["category"]
                    and item.task_config["metadata"]["difficulty"] == metadata["difficulty"]
                    for item in tasks
                ),
                "stratum_quota": sum(
                    item.task_config["metadata"]["category"] == metadata["category"]
                    and item.task_config["metadata"]["difficulty"] == metadata["difficulty"]
                    for item in tasks
                ),
                "reason": "all canonical Office v1.0 tasks are included; stratum recorded, no outcome-based sampling",
            },
        })
    return result


def source_fingerprint(repo_root: str | Path) -> dict[str, str | None]:
    root = Path(repo_root).resolve()
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    diff = subprocess.run(["git", "-C", str(root), "diff", "HEAD", "--binary"],
                          capture_output=True, check=False)
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                            capture_output=True, check=False)
    if commit.returncode or diff.returncode or status.returncode:
        raise ExperimentConfigError("cannot fingerprint repository state")
    untracked_names = sorted(
        line[3:] for line in status.stdout.decode("utf-8", "replace").splitlines()
        if line.startswith("?? ")
    )
    return {
        "commit": commit.stdout.strip(),
        "tracked_worktree_sha256": hashlib.sha256(diff.stdout).hexdigest(),
        "untracked_paths_sha256": sha256_json(untracked_names),
    }


def build_run_snapshot(config: dict[str, Any], *, repo_root: str | Path,
                       config_path: str | Path, task_manifests: dict[str, Any]) -> dict[str, Any]:
    validate_experiment_config(config)
    config_hash = sha256_json(config)
    return {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "experiment_config_version": config["schema_version"],
        "experiment_config_path": str(config_path),
        "experiment_config_sha256": config_hash,
        "effective_config": config,
        "source": source_fingerprint(repo_root),
        "task_manifests": task_manifests,
        "runtime_overrides": {},
    }
