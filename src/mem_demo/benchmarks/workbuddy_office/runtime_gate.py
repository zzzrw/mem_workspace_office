"""Fail-closed checks for a prepared Office-only Harbor job.

Call this after upstream resolves its manifest/runtime YAML, before starting
Harbor. A passing gate is not a substitute for a real scored task smoke.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .manifest import load_office_dataset


OFFICE_ENVIRONMENT = (
    "mem_demo.benchmarks.workbuddy_office.docker_compat:OfficeDockerEnvironment"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_office_run_root(path: Path, repo_root: Path) -> bool:
    if path.name.startswith("workbuddy-office-"):
        return True
    if path.parent.name != "trials" or not path.name[:4].isdigit():
        return False
    experiment = path.parent.parent
    return (experiment.name.startswith("workbuddy-office-ablation-") and
            experiment.is_relative_to(repo_root / "runs") and
            (experiment / "selection.json").is_file())


def validate_office_runtime(
    *,
    repo_root: Path,
    canonical_dataset: Path,
    run_root: Path,
    manifest: dict[str, Any],
    runtime: dict[str, Any],
    expected_image: str,
    selected_task: str | None = None,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Prove the resolved job cannot select a non-Office task.

    ``selected_task`` permits exactly the named smoke task; otherwise all 50
    Office IDs must be explicitly selected. The official runner treats an empty
    selected_tasks list as *unrestricted*, hence an explicit nonempty gate.
    """

    repo_root = repo_root.resolve(strict=True)
    run_root = run_root.resolve(strict=True)
    _require(_is_office_run_root(run_root, repo_root), "run root must be Office-owned")
    _require(run_root.is_relative_to(repo_root / "runs"), "run root must be under runs/")
    canonical = load_office_dataset(canonical_dataset, expected_count=50)
    canonical_root = Path(canonical.root).resolve(strict=True)
    source_root = (repo_root if source_root is None else source_root).resolve(strict=True)
    source_canonical_root = source_root / "upstream" / "workbuddy-bench" / "datasets" / "wb-bench-office-v1.0"
    _require(canonical_root.is_relative_to(repo_root / "upstream" / "workbuddy-bench" / "datasets"),
             "canonical Office dataset is outside the pinned upstream dataset tree")
    ids = {task.task_id for task in canonical.tasks}
    _require(len(ids) == 50, "Office IDs are not unique")
    _require(all(Path(task.path).name == task.task_id for task in canonical.tasks),
             "Office task ID and directory mismatch")
    expected = {selected_task} if selected_task is not None else ids
    _require(expected <= ids, "smoke task is not an Office ID")

    dataset_path = manifest.get("dataset")
    _require(isinstance(dataset_path, str) and bool(dataset_path), "manifest has no dataset")
    workbench_root = repo_root / "upstream" / "workbuddy-bench"
    source_workbench_root = source_root / "upstream" / "workbuddy-bench"
    tasks_path = _resolve_dataset_path(dataset_path, source_root, source_workbench_root)
    _require(tasks_path.name == "tasks", "resolved dataset must be the Office tasks directory")
    staged = load_office_dataset(tasks_path, expected_count=50)
    staged_ids = {task.task_id for task in staged.tasks}
    _require(staged_ids == ids and staged.dataset_config_sha256 == canonical.dataset_config_sha256,
             "staged dataset differs from the Office manifest")
    canonical_categories = {
        task.task_id: task.task_config["metadata"]["category"] for task in canonical.tasks
    }
    _require(all(
        task.task_config["metadata"]["category"] == canonical_categories[task.task_id]
        for task in staged.tasks
    ), "staged Office category changed")
    source = (manifest.get("decisions") or {}).get("dataset_staged_from")
    if tasks_path != canonical_root / "tasks":
        _require(isinstance(source, str) and
                 _resolve_dataset_path(source, source_root, source_workbench_root) == source_canonical_root / "tasks",
                 "staged dataset provenance does not point to canonical Office")
        _require(tasks_path.is_relative_to(source_workbench_root / ".workspace" / "tmp" / "staged") or
                 tasks_path.is_relative_to(source_root / ".workspace" / "tmp" / "staged"),
                 "staged Office dataset is outside the isolated staging root")

    selection = manifest.get("selected_tasks")
    _require(isinstance(selection, list) and len(selection) == len(expected) and set(selection) == expected,
             "selected_tasks must explicitly match the Office allowlist")
    _require((manifest.get("task_selection") or {}).get("mode") == "name",
             "Office selection must use explicit task names")
    _require(manifest.get("harness_name") == "cbc-agent", "unexpected harness")
    _require(manifest.get("harness_backend") == "local", "unexpected harness backend")
    _require(manifest.get("model_connection") == "direct", "Office model must call the strict bridge directly")
    _require(manifest.get("backend_model_name") == "office-strict",
             "Office must use the pinned strict bridge model route")
    _require(manifest.get("record_full_io") is False,
             "Office strict runs must not log full prompts or responses")

    _require(runtime.get("n_attempts") == 1, "Office must use one attempt per task")
    _require(runtime.get("n_concurrent_trials") == 1, "Office concurrency must be one")
    job_dir = runtime.get("jobs_dir")
    _require(isinstance(job_dir, str) and bool(job_dir), "runtime has no jobs_dir")
    job_path = Path(job_dir)
    if not job_path.is_absolute():
        job_path = workbench_root / job_path
    _require(job_path.resolve().is_relative_to(run_root),
             "Harbor output must be under this run root")
    datasets = runtime.get("datasets")
    _require(isinstance(datasets, list) and len(datasets) == 1 and
             isinstance(datasets[0], dict) and
            _resolve_dataset_path(str(datasets[0].get("path", "")), source_root, source_workbench_root) == tasks_path,
             "Harbor dataset differs from selected Office dataset")
    env = runtime.get("environment")
    _require(isinstance(env, dict), "runtime has no Docker environment")
    _require(env.get("type") == "docker" and env.get("import_path") == OFFICE_ENVIRONMENT,
             "runtime must use the isolated Office Docker adapter")
    _require(env.get("delete") is False and env.get("keep_containers") is not True,
             "runtime must compose-down each task without deleting images or volumes")
    mounts = env.get("mounts")
    _require(isinstance(mounts, list) and len(mounts) == 1 and mounts[0] == {
        "type": "image", "source": expected_image,
        "target": "/opt/codebuddy-code", "read_only": True,
    }, "unexpected harness mount; no extra host or writable mounts allowed")
    _require((run_root / "harness-root" / "bin" / "cbc").is_file(),
             "run-owned CBC harness export is missing")
    return {
        "subset": "office", "task_count": len(expected),
        "task_ids": sorted(expected), "dataset_config_sha256": canonical.dataset_config_sha256,
        "run_root": str(run_root), "jobs_dir": str(job_path.resolve()),
        "concurrency": 1, "attempts": 1, "delete_images_or_volumes": False,
    }


def _resolve_dataset_path(path: str, repo_root: Path, workbench_root: Path) -> Path:
    raw = Path(path)
    candidates = [raw] if raw.is_absolute() else [workbench_root / raw, repo_root / raw]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve(strict=True)
    raise ValueError("Office dataset path does not exist")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--canonical-dataset", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--selected-task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing gate report")
    report = validate_office_runtime(
        repo_root=args.repo_root, canonical_dataset=args.canonical_dataset,
        run_root=args.run_root, manifest=json.loads(args.manifest.read_text()),
        runtime=yaml.safe_load(args.runtime.read_text()), expected_image=args.expected_image,
        selected_task=args.selected_task,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"result": "passed", "task_count": report["task_count"],
                      "run_root": report["run_root"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
