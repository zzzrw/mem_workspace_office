"""Fail-closed validation for a one-task WorkBuddy subset run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tomllib


SUBSETS = {"code", "web", "sec"}


def validate_subset_selection(
    *, subset: str, dataset_root: Path, selected_task: str,
    manifest: dict[str, Any], runtime: dict[str, Any], run_root: Path,
) -> dict[str, Any]:
    if subset not in SUBSETS:
        raise ValueError("subset must be code, web, or sec")
    dataset_root = dataset_root.resolve(strict=True)
    run_root = run_root.resolve(strict=True)
    if not run_root.name.startswith("workbuddy-subset-"):
        raise ValueError("run root must be unique to a WorkBuddy subset run")
    config = tomllib.loads((dataset_root / "dataset.toml").read_text())
    expected_id = f"wb-bench-{subset}-v1.0"
    if config.get("dataset", {}).get("id") != expected_id:
        raise ValueError("dataset id does not match the requested subset")
    raw_task_dir = dataset_root / "tasks" / selected_task
    if not raw_task_dir.is_dir():
        raise ValueError("selected task escapes the requested subset")
    task_dir = raw_task_dir.resolve(strict=True)
    if task_dir.parent != (dataset_root / "tasks").resolve(strict=True):
        raise ValueError("selected task escapes the canonical tasks directory")
    task = tomllib.loads((task_dir / "task.toml").read_text())
    if task.get("metadata", {}).get("category") is None:
        raise ValueError("selected task has no category metadata")
    if manifest.get("selected_tasks") != [selected_task]:
        raise ValueError("manifest must select exactly the requested task")
    selection = manifest.get("task_selection") or {}
    if selection.get("mode") != "name":
        raise ValueError("task selection must be name-based")
    manifest_dataset = manifest.get("dataset")
    if not isinstance(manifest_dataset, str) or Path(manifest_dataset).name != "tasks":
        raise ValueError("manifest dataset path is not a tasks directory")
    workbench_root = dataset_root.parent.parent
    repo_root = workbench_root.parent.parent
    raw_dataset = Path(manifest_dataset)
    candidates = [raw_dataset] if raw_dataset.is_absolute() else [
        workbench_root / raw_dataset, repo_root / raw_dataset,
    ]
    resolved_dataset = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), None)
    if resolved_dataset is None or not resolved_dataset.is_relative_to(workbench_root):
        raise ValueError("manifest dataset is outside the pinned WorkBuddy checkout")
    staged_config = resolved_dataset.parent / "dataset.toml"
    if not staged_config.is_file() or tomllib.loads(staged_config.read_text()).get("dataset", {}).get("id") != expected_id:
        raise ValueError("manifest dataset provenance belongs to another subset")
    if manifest.get("harness_name") != "cbc-agent" or manifest.get("harness_backend") != "local":
        raise ValueError("unexpected harness or backend")
    connection_mode = manifest.get("model_connection")
    if manifest.get("record_full_io") is not False:
        raise ValueError("subset run must not enable full I/O logging")
    if subset == "web":
        if connection_mode != "local_proxy":
            raise ValueError("Web judge requires the separately routed local proxy")
        judge = manifest.get("llm_judge") or {}
        if not judge.get("enabled") or judge.get("mode") != "in_container":
            raise ValueError("Web requires its official in-container LLM/VLM judge")
        verifier_env = ((runtime.get("verifier") or {}).get("env") or {})
        if not all(verifier_env.get(key) for key in (
                "WORKBUDDY_VERIFIER_LLM_BASE_URL",
                "WORKBUDDY_VERIFIER_LLM_API_KEY",
                "WORKBUDDY_VERIFIER_LLM_MODEL")):
            raise ValueError("Web verifier judge route is incomplete")
        connection = manifest.get("connection") or {}
        if not connection.get("proxy_url") or not manifest.get("model_route"):
            raise ValueError("Web agent strict route is not independently configured")
    elif subset == "sec":
        connection = manifest.get("connection") or {}
        if (connection_mode != "local_proxy"
                or not str(connection.get("proxy_url") or "").startswith("http://host.docker.internal:")
                or not manifest.get("model_route")):
            raise ValueError("Security must use its run-local strict proxy")
        if runtime.get("agents", [{}])[0].get("extra_allowed_hosts") != ["host.docker.internal"]:
            raise ValueError("Security agent must allow only its host gateway addition")
    elif connection_mode != "direct":
        raise ValueError("Code must use the private strict route")
    if runtime.get("n_attempts") != 1 or runtime.get("n_concurrent_trials") != 1:
        raise ValueError("subset smoke must use one attempt and one concurrent trial")
    jobs_dir = Path(str(runtime.get("jobs_dir", ""))).resolve()
    if not jobs_dir.is_relative_to(run_root):
        raise ValueError("Harbor output must remain under the unique run root")
    environment = runtime.get("environment") or {}
    if (environment.get("type") != "docker"
            or environment.get("import_path") !=
            "mem_demo.benchmarks.workbuddy_office.docker_compat:OfficeDockerEnvironment"
            or environment.get("delete") is not False
            or environment.get("keep_containers") is True):
        raise ValueError("unsafe or unadapted Docker environment")
    if task.get("verifier", {}).get("network_mode") == "host":
        raise ValueError("host-network verifier is prohibited")
    return {
        "subset": subset, "dataset_id": expected_id, "task_id": selected_task,
        "category": task["metadata"]["category"], "concurrency": 1,
        "attempts": 1, "model_connection": connection_mode,
        "judge_enabled": bool((runtime.get("llm_judge") or {}).get("enabled")),
    }
