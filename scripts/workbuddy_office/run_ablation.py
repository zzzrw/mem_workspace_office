"""Reproduce the archived WorkBuddy A/B/C Trial set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.ablation_queue import run_trials
from mem_demo.benchmarks.workbuddy_office.ablation_report import build_report
from mem_demo.benchmarks.workbuddy_office.ablation_resume import pending_trials
from mem_demo.benchmarks.workbuddy_office.ablation_selection import full_ablation_selection, split_smoke
from mem_demo.benchmarks.workbuddy_office.ablation_config import load_workbuddy_config
from mem_demo.benchmarks.workbuddy_office.hg_preflight import validate_hg_preflight
from mem_demo.benchmarks.workbuddy_office.source_snapshot import SourceIntegrityError, freeze_source, verify_source
from mem_demo.benchmarks.workbuddy_office.run_credentials import trial_environment
from mem_demo.benchmarks.workbuddy_office.task_inputs import instruction_hashes


REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / "upstream/workbuddy-bench/datasets"
ABC_CONFIG_DIR = REPO / "configs/experiments/archive/abc"
CONFIG = ABC_CONFIG_DIR / "workbuddy-memory-ablation.v1.json"
OFFICE_CONFIG = ABC_CONFIG_DIR / "workbuddy-office-ablation.v1.json"


def office_selection(selection: dict) -> dict:
    office = selection["inventory"]["office"]
    trials = [item for item in selection["trials"] if item["suite"] == "office"]
    if len(office["task_ids"]) != 50 or len(trials) != 150:
        raise ValueError("official Office selection must contain 50 IDs and 150 Trials")
    return {**selection, "suite_counts": {"office": 50}, "inventory": {"office": office},
            "trial_count": 150, "trials": trials}


def systemic_failure(row: dict) -> bool:
    if row["validated"]:
        return False
    if row.get("error_type") in {"SourceIntegrityError", "FileExistsError"}:
        return True
    if row["cleanup_passed"] is False or (row["scored"] is True and not row["score_owned"]):
        return True
    error = str(row.get("report_error") or "").lower()
    return any(marker in error for marker in (
        "strict schema unsupported", "unsupported generation api format",
        "provider must enforce strict json schema", "h/g strict memory configuration is incomplete",
        "route mismatch", "routing mismatch",
        "resource ownership", "cleanup check", "score chain",
        "expected one scored office trial", "expected one score",
        "expected one official security trial reward",
        "security trial result and verifier reward disagree",
    ))


def command_for(item: dict) -> list[str]:
    module = ("scripts.workbuddy_office.run_single_strict" if item["suite"] == "office"
              else "scripts.workbuddy_office.run_subset_single")
    command = [sys.executable, "-u", "-m", module]
    if item["suite"] != "office":
        command.extend(["--subset", item["suite"]])
    command.extend(["--task-id", item["task_id"], "--condition", item["condition"],
                    "--output", item["output"]])
    return command


def formal_trial_workers(config: dict) -> int:
    """Return the sole supported global Trial concurrency from the frozen config."""
    workers = config.get("max_concurrent_trials")
    if workers != 4:
        raise RuntimeError("formal WorkBuddy Trial concurrency must be exactly four")
    return workers


def verify_task_inputs(command: list[str], inventory: dict, datasets: Path) -> None:
    module = command[command.index("-m") + 1]
    suite = ("office" if module == "scripts.workbuddy_office.run_single_strict"
             else command[command.index("--subset") + 1])
    task_id = command[command.index("--task-id") + 1]
    expected = inventory[suite]["task_hashes"][task_id]
    task_root = datasets / f"wb-bench-{suite}-v1.0" / "tasks" / task_id
    try:
        task_bytes = (task_root / "task.toml").read_bytes()
        if (hashlib.sha256(task_bytes).hexdigest() != expected["task_toml_sha256"] or
                instruction_hashes(task_root, task_bytes) != expected["instructions"]):
            raise SourceIntegrityError("official task metadata or instruction changed")
    except OSError as exc:
        raise SourceIntegrityError("official task input unavailable") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--office-only", action="store_true")
    parser.add_argument("--conditions", nargs="+", choices=("A", "B", "C"))
    args = parser.parse_args()
    if args.dry_run and args.resume:
        parser.error("--dry-run and --resume are mutually exclusive")
    full_config = load_workbuddy_config(CONFIG)
    config_path = OFFICE_CONFIG if args.office_only else CONFIG
    config = load_workbuddy_config(config_path) if args.office_only else full_config
    workers = formal_trial_workers(config)
    runtime_env = trial_environment(REPO, dict(os.environ), config["providers"]) if not args.dry_run else dict(os.environ)
    if not args.dry_run and config["status"] != "ready":
        raise RuntimeError("WorkBuddy config is preflight-only; formal execution is not authorized by this config version")
    selection = full_ablation_selection(DATASETS)
    if args.office_only:
        selection = office_selection(selection)
    if args.conditions:
        selected_conditions = tuple(dict.fromkeys(args.conditions))
        if not selected_conditions:
            raise ValueError("at least one condition is required")
        selection["conditions"] = list(selected_conditions)
        selection["trials"] = [item for item in selection["trials"]
                                 if item["condition"] in selected_conditions]
        selection["trial_count"] = len(selection["trials"])
    expected_trials = len(selection["conditions"]) * sum(config["suite_counts"].values())
    if selection["suite_counts"] != config["suite_counts"] or selection["trial_count"] != expected_trials:
        raise ValueError("official selection differs from WorkBuddy config")
    for condition in selection["conditions"]:
        if not args.dry_run:
            validate_hg_preflight(condition, env=runtime_env)
    if args.resume:
        root = args.resume.resolve(strict=True)
        if not root.is_relative_to((REPO / "runs").resolve()) or not root.is_dir():
            raise ValueError("resume root must be an existing WorkBuddy run")
        if json.loads((root / "selection.json").read_text()) != selection:
            raise ValueError("resume selection differs from official manifest")
        if json.loads((root / "effective-config.json").read_text()) != config:
            raise ValueError("resume config differs from frozen version")
        if json.loads((root / "source-identity.json").read_text())["config_sha256"] != hashlib.sha256(config_path.read_bytes()).hexdigest():
            raise ValueError("resume config hash differs")
    else:
        root = REPO / "runs" / (("workbuddy-office-ablation-" if args.office_only else "workbuddy-ablation-") +
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4))
        root.mkdir(mode=0o700, exist_ok=False)
        (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        (root / "effective-config.json").write_text(json.dumps(config, indent=2) + "\n")
        (root / "source-identity.json").write_text(json.dumps({
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "source_note": "working tree contains uncommitted files; git_head alone is not a frozen source snapshot",
        }, indent=2) + "\n")
    if args.dry_run:
        print(json.dumps({"selection": str(root / "selection.json"),
                          "trial_count": selection["trial_count"], "dry_run": True}))
        return 0
    frozen = root / "source" if args.resume else freeze_source(REPO, root)
    verify_source(root)
    child_env = {**runtime_env, "WB_OFFICE_WORKSPACE_ROOT": str(REPO),
                 "WB_OFFICE_FROZEN_SOURCE": str(frozen),
                 "WB_OFFICE_JEV_MAX_ATTEMPTS": str(config["jev_retry"]["max_attempts"]),
                 "WB_OFFICE_JEV_RETRY_BACKOFF_SECONDS": str(
                     config["jev_retry"]["initial_backoff_seconds"]
                 ),
                 "PYTHONPATH": f"{frozen / 'src'}:{frozen / 'upstream/workbuddy-bench/src'}"}
    subprocess.run([sys.executable, "-c",
                    "from mem_demo.benchmarks.workbuddy_office.hg_preflight import validate_hg_preflight; "
                    "[validate_hg_preflight(c) for c in ('A', 'B', 'C')]"],
                   cwd=frozen, env=child_env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def launch(command: list[str], **kwargs):
        verify_source(root)
        verify_task_inputs(command, selection["inventory"], DATASETS)
        return subprocess.run(command, cwd=frozen, env=child_env, **kwargs)

    trials = [{**item, "index": index} for index, item in enumerate(selection["trials"])]
    if args.office_only and args.conditions:
        smoke = [next(item for item in trials if item["condition"] == condition)
                 for condition in selection["conditions"]]
        smoke_indices = {item["index"] for item in smoke}
        remaining = [item for item in trials if item["index"] not in smoke_indices]
    elif args.office_only:
        smoke = [next(item for item in trials if item["condition"] == condition)
                 for condition in selection["conditions"]]
        smoke_indices = {item["index"] for item in smoke}
        remaining = [item for item in trials if item["index"] not in smoke_indices]
    else:
        smoke, remaining = split_smoke(trials)
    pending, recorded = pending_trials(root, trials)
    pending_indices = {item["index"] for item in pending}
    smoke_indices = {item["index"] for item in smoke}
    remaining_indices = {item["index"] for item in remaining}
    smoke_rows = [row for row in recorded if row["index"] in smoke_indices]
    smoke_pending = [item for item in smoke if item["index"] in pending_indices]
    if smoke_pending:
        smoke_rows += run_trials(smoke_pending, root, command_for, workers=workers,
                                 launch=launch, stop_on=systemic_failure)
    if len(smoke_rows) != len(smoke) or any(not row["validated"] for row in smoke_rows):
        rows = recorded + [row for row in smoke_rows if row["index"] not in {item["index"] for item in recorded}]
        stop_reason = "smoke_failed"
    else:
        remaining_rows = [row for row in recorded if row["index"] in remaining_indices]
        remaining_pending = [item for item in remaining if item["index"] in pending_indices]
        remaining_rows += run_trials(remaining_pending, root, command_for, workers=workers,
                                     launch=launch, stop_on=systemic_failure)
        rows = smoke_rows + remaining_rows
        stop_reason = "systemic_failure" if len(remaining_rows) < len(remaining) else None
    summary = {"selected": len(rows), "validated": sum(row["validated"] for row in rows),
               "failed_or_unverified": sum(not row["validated"] for row in rows),
               "total_expected": selection["trial_count"], "stop_reason": stop_reason}
    report_number = 1
    while (root / f"summary-{report_number:04d}.json").exists() or (root / f"paired-report-{report_number:04d}.json").exists():
        report_number += 1
    (root / f"summary-{report_number:04d}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / f"paired-report-{report_number:04d}.json").write_text(
        json.dumps(build_report(selection, rows), indent=2) + "\n")
    print(json.dumps({"root": str(root), **summary}))
    return 0 if summary["validated"] == selection["trial_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
