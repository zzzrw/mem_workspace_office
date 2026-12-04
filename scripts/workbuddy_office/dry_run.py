"""Create a WorkBuddy Office execution plan without invoking Docker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.inspect import audit_task
from mem_demo.benchmarks.workbuddy_office.manifest import load_office_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    dataset = load_office_dataset(args.dataset)
    selected = dataset.tasks[:args.limit]
    tasks = []
    for task in selected:
        audit = audit_task(Path(dataset.root) / task.path, task_id=task.task_id)
        tasks.append({
            "task_id": task.task_id,
            "instruction": task.instruction,
            "task_path": task.path,
            "workspace_archive": task.workspace_archive,
            "docker_audit": audit.to_dict(),
        })
    plan = {
        "schema_version": 1,
        "benchmark": "workbuddy",
        "subset": "office",
        "dataset_root": dataset.root,
        "selected_tasks": len(tasks),
        "docker_commands_run": [],
        "requires_explicit_runtime_approval": True,
        "tasks": tasks,
    }
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "selected_tasks": len(tasks)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
