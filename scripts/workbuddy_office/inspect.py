"""Print a read-only static Docker audit for the WorkBuddy Office dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.inspect import audit_task
from mem_demo.benchmarks.workbuddy_office.manifest import load_office_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = load_office_dataset(args.dataset)
    audits = [
        audit_task(Path(dataset.root) / task.path, task_id=task.task_id).to_dict()
        for task in dataset.tasks
    ]
    result = {
        "schema_version": 1,
        "benchmark": "workbuddy",
        "subset": "office",
        "dataset_root": dataset.root,
        "task_count": len(audits),
        "docker_commands_run": [],
        "audits": audits,
        "unsafe_task_count": sum(not row["safe_for_dry_run"] for row in audits),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise SystemExit(f"refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
