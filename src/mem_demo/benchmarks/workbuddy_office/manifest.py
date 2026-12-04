"""Read and validate the WorkBuddy Office dataset without executing tasks.

The official runner owns Docker/Harbor lifecycle.  This module deliberately
only describes task inputs and output contracts so the main application can
prepare a run or inspect a dataset without starting a container.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


EXPECTED_DATASET_ID = "wb-bench-office-v1.0"
OFFICE_CATEGORIES = frozenset({"automation-workdir", "data-file-ops", "doc-ops"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_dataset_root(path: Path) -> Path:
    path = path.resolve()
    if path.is_file():
        path = path.parent
    if (path / "dataset.toml").is_file():
        return path
    if (path.parent / "dataset.toml").is_file() and path.name == "tasks":
        return path.parent
    raise ValueError(f"cannot find dataset.toml from {path}")


def _contained(root: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class OfficeTask:
    task_id: str
    path: str
    instruction: str
    task_config: dict[str, Any]
    instruction_path: str
    task_config_path: str
    dockerfile_path: str
    compose_path: str
    verifier_config_path: str
    grading_path: str
    judge_config_path: str
    workspace_archive: str
    tests_path: str


@dataclass(frozen=True)
class OfficeDataset:
    root: str
    dataset_config: dict[str, Any]
    dataset_config_sha256: str
    tasks: tuple[OfficeTask, ...]

    @property
    def task_count(self) -> int:
        return len(self.tasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "benchmark": "workbuddy",
            "subset": "office",
            "root": self.root,
            "dataset_config": self.dataset_config,
            "dataset_config_sha256": self.dataset_config_sha256,
            "task_count": self.task_count,
            "tasks": [asdict(task) for task in self.tasks],
        }


def _required_file(task_dir: Path, relative: str) -> Path:
    path = task_dir / relative
    if not path.is_file():
        raise ValueError(f"task {task_dir.name} is missing {relative}")
    return path


def load_office_dataset(path: str | Path, *, expected_count: int | None = None) -> OfficeDataset:
    """Load the Office archive layout and return a benchmark-neutral manifest.

    ``path`` may be the extracted dataset root or its ``tasks`` directory.
    No workspace archive is extracted and no Docker command is run.
    """

    root = _find_dataset_root(Path(path))
    dataset_path = root / "dataset.toml"
    dataset_config = tomllib.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_meta = dataset_config.get("dataset")
    if not isinstance(dataset_meta, dict):
        raise ValueError("dataset.toml must contain a [dataset] table")
    dataset_id = str(dataset_meta.get("id") or root.name)
    if dataset_id != EXPECTED_DATASET_ID:
        raise ValueError(f"expected {EXPECTED_DATASET_ID}, found {dataset_id}")

    tasks_root = root / "tasks"
    if not tasks_root.is_dir():
        raise ValueError(f"dataset is missing tasks directory: {tasks_root}")
    task_dirs = sorted(
        child for child in tasks_root.iterdir()
        if child.is_dir() and (child / "task.toml").is_file()
    )
    if not task_dirs:
        raise ValueError(f"dataset contains no task.toml files: {tasks_root}")
    if expected_count is not None and len(task_dirs) != expected_count:
        raise ValueError(f"expected {expected_count} Office tasks, found {len(task_dirs)}")

    declared_categories = dataset_config.get("stats", {}).get("categories")
    if not isinstance(declared_categories, dict) or set(declared_categories) != OFFICE_CATEGORIES:
        raise ValueError("dataset category declaration is not the Office category set")

    tasks: list[OfficeTask] = []
    seen: set[str] = set()
    for task_dir in task_dirs:
        task_config_path = _required_file(task_dir, "task.toml")
        instruction_path = _required_file(task_dir, "instruction.md")
        dockerfile_path = _required_file(task_dir, "environment/Dockerfile")
        compose_path = _required_file(task_dir, "environment/docker-compose.yaml")
        verifier_config_path = _required_file(task_dir, "tests/verifier.toml")
        judge_config_path = _required_file(task_dir, "tests/judge.yaml")
        workspace_archive = _required_file(task_dir, "environment/workspace.tar.gz")
        tests_path = task_dir / "tests"
        if not tests_path.is_dir():
            raise ValueError(f"task {task_dir.name} is missing tests/")
        grading_path = tests_path / "grading"
        if not grading_path.is_dir():
            raise ValueError(f"task {task_dir.name} is missing tests/grading/")
        task_config = tomllib.loads(task_config_path.read_text(encoding="utf-8"))
        metadata = task_config.get("metadata")
        category = metadata.get("category") if isinstance(metadata, dict) else None
        if category not in OFFICE_CATEGORIES:
            raise ValueError(f"task {task_dir.name} has non-Office category {category!r}")
        declared_id = metadata.get("task_id") if isinstance(metadata, dict) else None
        task_id = str(declared_id or task_dir.name)
        if not task_id or task_id in seen:
            raise ValueError(f"duplicate or empty task id: {task_id!r}")
        seen.add(task_id)
        if not all(_contained(root, item) for item in (
            task_dir, instruction_path, task_config_path, dockerfile_path,
            compose_path, verifier_config_path, judge_config_path,
            grading_path, workspace_archive, tests_path,
        )):
            raise ValueError(f"task {task_id} escapes dataset root")
        tasks.append(OfficeTask(
            task_id=task_id,
            path=str(task_dir.relative_to(root)),
            instruction=instruction_path.read_text(encoding="utf-8"),
            task_config=task_config,
            instruction_path=str(instruction_path.relative_to(root)),
            task_config_path=str(task_config_path.relative_to(root)),
            dockerfile_path=str(dockerfile_path.relative_to(root)),
            compose_path=str(compose_path.relative_to(root)),
            verifier_config_path=str(verifier_config_path.relative_to(root)),
            grading_path=str(grading_path.relative_to(root)),
            judge_config_path=str(judge_config_path.relative_to(root)),
            workspace_archive=str(workspace_archive.relative_to(root)),
            tests_path=str(tests_path.relative_to(root)),
        ))
    actual_categories = Counter(
        task.task_config["metadata"]["category"] for task in tasks
    )
    normalized_declared = {
        category: count for category, count in declared_categories.items() if count
    }
    if dict(actual_categories) != normalized_declared:
        raise ValueError(
            "Office category counts do not match dataset.toml: "
            f"declared={normalized_declared}, actual={dict(actual_categories)}"
        )
    return OfficeDataset(
        root=str(root),
        dataset_config=dataset_config,
        dataset_config_sha256=_sha256(dataset_path),
        tasks=tuple(tasks),
    )


def write_manifest(dataset: OfficeDataset, output: str | Path) -> None:
    """Write a new manifest, refusing to overwrite an existing artifact."""

    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dataset.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
