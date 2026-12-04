"""Validate the pinned WorkBuddy suite inventory before selecting trials."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

from .task_inputs import instruction_hashes


SUITE_COUNTS = {"code": 80, "office": 50, "sec": 60, "web": 70}


def official_inventory(dataset_root: Path) -> dict[str, dict]:
    """Return every canonical task ID, rejecting partial or inconsistent suites."""
    inventory = {}
    for suite, count in SUITE_COUNTS.items():
        root = dataset_root / f"wb-bench-{suite}-v1.0"
        dataset_file = root / "dataset.toml"
        raw = dataset_file.read_bytes()
        metadata = tomllib.loads(raw.decode("utf-8"))["dataset"]
        if metadata.get("id") != root.name or metadata.get("task_count") != count:
            raise ValueError(f"{suite}: dataset identity or declared count differs")
        tasks_root = root / "tasks"
        directories = sorted(p for p in tasks_root.iterdir() if p.is_dir())
        if len(directories) != count:
            raise ValueError(f"{suite}: expected {count} task directories, found {len(directories)}")
        ids = []
        task_hashes = {}
        for directory in directories:
            task_file = directory / "task.toml"
            task_bytes = task_file.read_bytes()
            task = tomllib.loads(task_bytes.decode("utf-8"))
            task_name = task.get("task", {}).get("name")
            if not isinstance(task_name, str) or task_name.rsplit("/", 1)[-1] != directory.name:
                raise ValueError(f"{suite}: task identity differs from directory {directory.name}")
            task_hashes[directory.name] = {
                "task_toml_sha256": hashlib.sha256(task_bytes).hexdigest(),
                "instructions": instruction_hashes(directory, task_bytes),
            }
            ids.append(directory.name)
        inventory[suite] = {
            "dataset_id": root.name,
            "dataset_sha256": hashlib.sha256(raw).hexdigest(),
            "task_count": count,
            "task_ids": ids,
            "task_hashes": task_hashes,
        }
    return inventory
