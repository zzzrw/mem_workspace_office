"""Global WorkBuddy Trial scheduler; child controllers own Harbor resources."""

from __future__ import annotations

import json
import math
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable


def run_trials(trials: list[dict], root: Path, command_for: Callable[[dict], list[str]],
               *, workers: int = 4, launch: Callable = subprocess.run,
               stop_on: Callable[[dict], bool] | None = None) -> list[dict]:
    if workers != 4:
        raise ValueError("formal Trial concurrency must be exactly four")
    identities = [(item["condition"], item["suite"], item["task_id"])
                  for item in trials]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate condition/suite/task Trial")
    log_root = root / "trial-logs"
    log_root.mkdir(mode=0o700, exist_ok=True)
    indices = [item.get("index", index) for index, item in enumerate(trials)]
    if len(indices) != len(set(indices)) or any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("invalid Trial indices")

    def execute(index: int, item: dict) -> dict:
        condition, suite, task_id = item["condition"], item["suite"], item["task_id"]
        if (condition not in {"A", "B", "C"} or
                suite not in {"code", "office", "sec", "web"} or
                not task_id or any(c in task_id for c in "/\\") or
                task_id in {".", ".."}):
            raise ValueError("invalid Trial identity")
        path = log_root / f"{index:04d}-{condition}-{suite}-{task_id}.log"
        trial_root = root / "trials" / f"{index:04d}-{condition}-{suite}-{task_id}"
        started = time.time()
        code, error = None, None
        with path.open("x", encoding="utf-8") as stream:
            try:
                trial_root.mkdir(parents=True, mode=0o700, exist_ok=False)
                command = command_for({**item, "output": str(trial_root)})
                result = launch(command, stdout=stream, stderr=subprocess.STDOUT,
                                check=False)
                code, error = result.returncode, None
            except Exception as exc:
                code, error = None, type(exc).__name__
        report_path = trial_root / "report.json"
        report = None
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                error = error or "InvalidTrialReport"
        score_paths = report.get("score_paths") if isinstance(report, dict) else None
        scores_owned = False
        reward = None
        if isinstance(score_paths, list) and len(score_paths) in (1, 2):
            try:
                paths = [Path(value).resolve(strict=True) for value in score_paths]
                for score in paths:
                    score.relative_to(trial_root.resolve(strict=True))
                payload = json.loads(paths[0].read_text(encoding="utf-8"))
                scores_owned = paths[0].is_file() and isinstance(payload, dict)
                if suite == "sec" and len(paths) == 2:
                    reward = ((payload.get("verifier_result") or {}).get("rewards") or {}).get("reward")
                else:
                    reward = payload.get("reward")
                    if reward is None:
                        reward = (payload.get("rewards") or {}).get("reward")
                scores_owned = (scores_owned and isinstance(reward, (int, float))
                                and not isinstance(reward, bool) and math.isfinite(reward))
                if suite == "sec" and len(paths) == 2:
                    scores_owned = (scores_owned and paths[0].name == "result.json" and
                                    paths[1].name == "reward.txt" and
                                    paths[1].parent == paths[0].parent / "verifier" and
                                    isinstance(reward, (int, float)) and not isinstance(reward, bool) and
                                    float(paths[1].read_text(encoding="utf-8").strip()) == reward)
                else:
                    scores_owned = (scores_owned and len(paths) == 1 and
                                    paths[0].name == "score.json" and
                                    paths[0].parent.name == "verifier")
                trial_dir = paths[0].parent if len(paths) == 2 else paths[0].parent.parent
                # Every score path was already required to resolve beneath
                # this Trial root. Harbor may truncate long task IDs in its
                # attempt directory name, so require only a stable prefix.
                scores_owned = scores_owned and trial_dir.name.startswith(task_id[:12])
            except (OSError, ValueError, TypeError, AttributeError):
                scores_owned = False
        docker = report.get("docker") if isinstance(report, dict) else None
        # A low official reward is an ordinary task outcome, not a broken Trial.
        task_passed = bool(scores_owned and reward == 1.0)
        strict_ok = (suite != "office" or
                     (isinstance(report, dict) and
                      isinstance(report.get("strict_audit"), dict) and
                      report["strict_audit"].get("all_strict") is True))
        valid = bool(code in (0, 1) and isinstance(report, dict) and
                     report.get("task_id") == task_id and
                     report.get("condition") == condition and
                     report.get("suite", report.get("subset")) == suite and
                     report.get("scored") is True and
                     scores_owned and
                     isinstance(docker, dict) and docker.get("cleanup_passed") is True and
                     not report.get("error") and
                     not report.get("memory_close_error") and
                     not report.get("memory_error_types") and strict_ok)
        return {"index": index, "condition": condition, "suite": suite,
                "task_id": task_id, "attempt_id": item["attempt_id"],
                "exit_code": code, "error_type": error, "validated": valid,
                "task_passed": task_passed,
                "scored": report.get("scored") if isinstance(report, dict) else None,
                "cleanup_passed": docker.get("cleanup_passed") if isinstance(docker, dict) else None,
                "report_error": report.get("error") if isinstance(report, dict) else None,
                "score_owned": scores_owned,
                "report": str(report_path) if report is not None else None,
                "output": str(trial_root), "log": str(path),
                "started_at": started, "finished_at": time.time()}

    settled = []
    stopped = False
    pending_items = iter(enumerate(trials))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}

        def submit_one() -> bool:
            try:
                position, item = next(pending_items)
            except StopIteration:
                return False
            future = executor.submit(execute, indices[position], item)
            futures[future] = indices[position]
            return True

        for _ in range(workers):
            submit_one()
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future)
                row = future.result()
                settled.append(row)
                with (root / "progress.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if stop_on is not None and stop_on(row):
                    stopped = True
            if not stopped:
                for _ in done:
                    submit_one()
    return sorted(settled, key=lambda item: item["index"])
