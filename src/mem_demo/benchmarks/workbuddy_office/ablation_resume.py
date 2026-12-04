"""Conservative recovery of a stopped WorkBuddy queue."""

from __future__ import annotations

import json
from pathlib import Path


def pending_trials(root: Path, trials: list[dict]) -> tuple[list[dict], list[dict]]:
    progress = root / "progress.jsonl"
    rows = []
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            rows.append(json.loads(line))
    expected = {item["index"]: item for item in trials}
    recorded = {}
    for row in rows:
        index = row["index"]
        if index not in expected or index in recorded:
            raise ValueError("unknown or repeated Trial progress index")
        trial = expected[index]
        if any(row[key] != trial[key] for key in ("condition", "suite", "task_id", "attempt_id")):
            raise ValueError("Trial progress identity differs from selection")
        if row.get("scored") is True:
            report_value = row.get("report")
            trial_root = root / "trials" / f"{index:04d}-{trial['condition']}-{trial['suite']}-{trial['task_id']}"
            if not isinstance(report_value, str) or Path(report_value) != trial_root / "report.json":
                raise ValueError("scored Trial report path differs from selection")
            try:
                report = json.loads(Path(report_value).read_text(encoding="utf-8"))
                score_paths = report["score_paths"]
                if not isinstance(score_paths, list) or not score_paths:
                    raise ValueError("missing score paths")
                for value in score_paths:
                    if not isinstance(value, str) or not Path(value).resolve(strict=True).is_relative_to(trial_root.resolve(strict=True)):
                        raise ValueError("score outside Trial")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RuntimeError("scored Trial artifacts changed; inspect before resuming") from exc
        recorded[index] = row
    pending = []
    for item in trials:
        index = item["index"]
        path = root / "trials" / f"{index:04d}-{item['condition']}-{item['suite']}-{item['task_id']}"
        log = root / "trial-logs" / f"{index:04d}-{item['condition']}-{item['suite']}-{item['task_id']}.log"
        if index not in recorded:
            if path.exists() or log.exists():
                raise RuntimeError(f"Trial {index} has artifacts without a settled progress row; inspect ownership before resuming")
            pending.append(item)
    return pending, rows
