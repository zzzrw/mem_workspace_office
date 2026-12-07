"""Run one gated Office trial with a private DeepSeek /beta strict bridge.

Run under the pinned WorkBuddy Python environment on direct180. No credential
value is written to a config, command line, or log by this controller.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

from mem_demo.benchmarks.workbuddy_office.environment import office_python
from mem_demo.benchmarks.workbuddy_office.delivery_report_check import CHECK_ENV, DELIVERY_TASK

from mem_demo.benchmarks.workbuddy_office.docker_compat import (
    _docker_snapshot,
    _project_resources,
    export_harness_image_root,
)
from mem_demo.benchmarks.workbuddy_office.manifest import load_office_dataset
from mem_demo.benchmarks.workbuddy_office.hg_preflight import validate_hg_preflight
from mem_demo.benchmarks.workbuddy_office.runtime_gate import validate_office_runtime
from mem_demo.benchmarks.workbuddy_office.strict_proxy import OFFICE_MAX_TOKENS
from mem_demo.credentials import load_credentials, resolve_credential
from workbuddy_bench.runner.prepare_job import compose_job_config
from workbuddy_bench.runner.resolve_manifest import resolve_and_write
from workbuddy_bench.runner.validate_model import validate_from_manifest


REPO = Path(os.environ["WB_OFFICE_WORKSPACE_ROOT"]).resolve() if os.environ.get("WB_OFFICE_WORKSPACE_ROOT") else Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ["WB_OFFICE_FROZEN_SOURCE"]).resolve() if os.environ.get("WB_OFFICE_FROZEN_SOURCE") else REPO
UPSTREAM = SOURCE / "upstream/workbuddy-bench"
DATASET = UPSTREAM / "datasets/wb-bench-office-v1.0"
CANONICAL_DATASET = REPO / "upstream/workbuddy-bench/datasets/wb-bench-office-v1.0"
TASK = "analyst-forecast-extract-L3-018"
IMAGE = "workbuddy-office/cbc-2.109.3:20261128-031958-cef39f57"
PYTHON = office_python()
KEY_FILE = REPO / "configs/credentials.local.json"
DEFAULT_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEFAULT_ACTOR_MODEL = "deepseek-chat"
DEFAULT_UPSTREAM_URL = "https://api.deepseek.com/beta/chat/completions"
_API_KEY_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_upstream_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("upstream URL must not contain embedded credentials")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("upstream URL has invalid port") from None
    if parsed.scheme == "https" and bool(parsed.hostname):
        return url
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return url
    raise ValueError("upstream URL must use https:// with a host or loopback http://")


def _resolve_upstream_settings(env: dict[str, str] | None = None) -> tuple[str, str, str]:
    """Resolve (api_key_env, actor_model, upstream_url) from environment with safe defaults."""
    source = os.environ if env is None else env
    api_key_env = (source.get("WB_OFFICE_API_KEY_ENV") or "").strip() or DEFAULT_API_KEY_ENV
    if not _API_KEY_ENV_RE.fullmatch(api_key_env):
        raise ValueError("WB_OFFICE_API_KEY_ENV must match ^[A-Za-z_][A-Za-z0-9_]*$")
    actor_model = (source.get("WB_OFFICE_DEEPSEEK_MODEL") or "").strip() or DEFAULT_ACTOR_MODEL
    upstream_url = _validate_upstream_url(
        (source.get("WB_OFFICE_UPSTREAM_URL") or "").strip() or DEFAULT_UPSTREAM_URL
    )
    return api_key_env, actor_model, upstream_url


def _run(command: list[str], *, env: dict[str, str], log: Path) -> None:
    with log.open("ab") as stream:
        process = subprocess.Popen(command, cwd=UPSTREAM, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT)
        try:
            code = process.wait()
        except BaseException:
            # Do not orphan Harbor if the parent is interrupted. Harbor owns
            # the trial-specific Compose teardown; give it time to finish.
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                raise RuntimeError("Harbor did not exit after TERM; inspect exact PID and owned resources")
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", 0))
        return sock.getsockname()[1]


def _replace_base_image(dockerfile: str, replacement: str) -> str:
    import re

    matches = list(re.finditer(
        r"(?m)^([ \t]*)FROM (?:python:3\.12-slim|public\.ecr\.aws/docker/library/python:3\.12-slim)[ \t]*$",
        dockerfile))
    if len(matches) != 1 or len(re.findall(r"(?m)^[ \t]*FROM[ \t]+", dockerfile)) != 1:
        raise ValueError("unexpected Office base image; refusing staged override")
    match = matches[0]
    return dockerfile[:match.start()] + match.group(1) + f"FROM {replacement}" + dockerfile[match.end():]


def _prepare_config(root: Path, port: int, image: str, task_id: str, *,
                    max_turns: int | None = None) -> tuple[Path, Path]:
    config = root / "configs"
    shutil.copytree(UPSTREAM / "configs/bench", config / "bench")
    shutil.copytree(UPSTREAM / "configs/harnesses", config / "harnesses")
    (config / "models").mkdir()
    (config / "jobs").mkdir()
    defaults = config / "harnesses/codebuddy-code/_defaults.yaml"
    harness = yaml.safe_load(defaults.read_text())
    harness["harness"]["mount"]["images"] = {"local": image}
    if max_turns is not None:
        harness["harness"].setdefault("params", {})["CBC_MAX_TURNS"] = max_turns
    defaults.write_text(yaml.safe_dump(harness, sort_keys=False))
    version_file = config / "harnesses/codebuddy-code/versions/2.109.3.yaml"
    version = yaml.safe_load(version_file.read_text())
    preset_ref = version["harness"]["settings_file"]
    preset = json.loads((UPSTREAM / preset_ref).read_text())
    if preset.get("autoCompactEnabled") is not True:
        raise RuntimeError("unexpected CBC 2.109.3 compaction preset")
    preset["autoCompactEnabled"] = False
    private_preset = config / "harnesses/codebuddy-code/presets/settings/office-no-compact.json"
    private_preset.write_text(json.dumps(preset, indent=2) + "\n")
    version["harness"]["settings_file"] = str(private_preset)
    version_file.write_text(yaml.safe_dump(version, sort_keys=False))
    model = {"model": {"name": "office-strict", "protocols": ["openai"],
                       "backend_url_env": "CBC_BASE_URL", "backend_key_env": "CBC_API_KEY",
                       "params": {"thinking_enabled": True, "max_output_tokens": OFFICE_MAX_TOKENS}}}
    (config / "models/office-strict.yaml").write_text(yaml.safe_dump(model))
    job = {"model": "office-strict", "harness": "codebuddy-code/2.109.3",
           "dataset": "datasets/wb-bench-office-v1.0/tasks", "harness_backend": "local",
           "model_connection": "direct", "record_full_io": False,
           "jobs_dir": str(root / "results"), "n_attempts": 1,
           "task_selection": {"mode": "name", "names": [task_id]},
           "orchestrator_override": {"n_concurrent_trials": 1, "quiet": False},
           "environment_override": {
               "type": "docker",
               "import_path": "mem_demo.benchmarks.workbuddy_office.docker_compat:OfficeDockerEnvironment",
               "force_build": False, "delete": False, "keep_containers": False,
               "mounts": [{"type": "image", "source": image,
                           "target": "/opt/codebuddy-code", "read_only": True}],
           }}
    job_path = config / "jobs/office-single.yaml"
    job_path.write_text(yaml.safe_dump(job, sort_keys=False))
    return job_path, config / "models/office-strict.yaml"


def _confirm_cleanup(root: Path, before: dict[str, set[str]]) -> dict:
    after = _docker_snapshot()
    lifecycle = root / "docker-lifecycle.jsonl"
    rows = [json.loads(line) for line in lifecycle.read_text().splitlines()] if lifecycle.exists() else []
    observed = {row["compose_project"] for row in rows}
    remaining = {project: {kind: sorted(ids) for kind, ids in _project_resources(project).items()}
                 for project in observed}
    removed = {kind: sorted(before[kind] - after[kind]) for kind in before}
    new = {kind: sorted(after[kind] - before[kind]) for kind in before}
    return {"lifecycle_rows": len(rows), "projects": sorted(observed),
            "remaining": remaining, "removed": removed, "new": new,
            "cleanup_passed": bool(rows) and all(
                not any(row["unexpected_removed"].values())
                and not any(row["project_resources_remaining"].values())
                and not row["project_volumes_before_stop"] for row in rows
            ) and not any(any(r.values()) for r in remaining.values())}


def _apply_agent_timeout_override(runtime_path: Path, agent_timeout_sec: float) -> dict[str, Any]:
    """Inject agents[0].override_timeout_sec and agent_timeout_multiplier=1.0, then verify persistence."""
    if not isinstance(agent_timeout_sec, (int, float)) or isinstance(agent_timeout_sec, bool):
        raise ValueError("--agent-timeout-sec must be a positive finite number")
    timeout_val = float(agent_timeout_sec)
    if not math.isfinite(timeout_val) or timeout_val <= 0:
        raise ValueError("--agent-timeout-sec must be a positive finite number")

    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    if not isinstance(runtime, dict):
        raise ValueError(f"composed Harbor runtime config is not a mapping: {runtime_path}")
    agents = runtime.get("agents")
    if not isinstance(agents, list) or not agents or not isinstance(agents[0], dict):
        raise ValueError(f"composed Harbor runtime config is missing agents[0]: {runtime_path}")

    agents[0]["override_timeout_sec"] = timeout_val
    # Office bench defaults set timeout_multiplier=2.0, which Harbor otherwise
    # applies on top of override_timeout_sec (600 * 2.0 = 1200s). Pin only
    # agent_timeout_multiplier=1.0 so the verifier keeps timeout_multiplier.
    runtime["agent_timeout_multiplier"] = 1.0
    runtime_path.write_text(
        yaml.safe_dump(runtime, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    reloaded = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    reloaded_agents = reloaded.get("agents") if isinstance(reloaded, dict) else None
    if (
        not isinstance(reloaded_agents, list)
        or not reloaded_agents
        or not isinstance(reloaded_agents[0], dict)
        or reloaded_agents[0].get("override_timeout_sec") != timeout_val
        or reloaded.get("agent_timeout_multiplier") != 1.0
    ):
        raise RuntimeError(
            f"failed to persist agents[0].override_timeout_sec={timeout_val} "
            f"and agent_timeout_multiplier=1.0 in {runtime_path}"
        )

    try:
        from harbor.models.job.config import JobConfig
    except ImportError:
        JobConfig = None

    if JobConfig is not None:
        validated = JobConfig.model_validate(reloaded)
        if (
            not validated.agents
            or validated.agents[0].override_timeout_sec != timeout_val
            or validated.agent_timeout_multiplier != 1.0
        ):
            raise RuntimeError(
                f"Harbor JobConfig did not preserve agents[0].override_timeout_sec={timeout_val} "
                "and agent_timeout_multiplier=1.0"
            )

    return reloaded


def _read_jsonl_dicts(path: Path) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], 0
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [], 1
    rows: list[dict[str, Any]] = []
    parse_errors = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        if isinstance(item, dict):
            rows.append(item)
        else:
            parse_errors += 1
    return rows, parse_errors


def _harbor_trial_exception(results_dir: Path | None) -> str | None:
    if results_dir is None or not results_dir.is_dir():
        return None
    for path in sorted(results_dir.rglob("result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "trial_name" in data and data.get("exception_info"):
            exc_info = data["exception_info"]
            if isinstance(exc_info, dict):
                return str(exc_info.get("exception_type") or exc_info)
            return str(exc_info)
    return None


def _compute_normal_termination(
    *,
    trajectory_path: Path,
    audit_path: Path,
    has_error: bool,
    max_turns: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Determine whether the Office trial terminated normally without truncation/timeout/max_turns."""
    traj_exists = trajectory_path.is_file()
    audit_exists = audit_path.is_file()
    traj_rows, traj_parse_errors = _read_jsonl_dicts(trajectory_path)
    audit_rows, audit_parse_errors = _read_jsonl_dicts(audit_path)

    actor_steps = [row for row in traj_rows if row.get("event") == "actor_step"]
    ok_rows = [row for row in audit_rows if row.get("status") == "ok"]

    reconciliation_ok = traj_parse_errors == 0 and audit_parse_errors == 0
    last_finish_reason: str | None = None
    has_pending_tool_calls = False

    if actor_steps:
        actor_calls = max(len(actor_steps), len(ok_rows)) if audit_exists else len(actor_steps)
        cbc_turns = (
            max(
                sum(1 for row in actor_steps if not row.get("internal_virtual_round")),
                sum(1 for row in ok_rows if not row.get("internal_virtual_round")),
            )
            if audit_exists
            else sum(1 for row in actor_steps if not row.get("internal_virtual_round"))
        )
        last = actor_steps[-1]
        raw_reason = last.get("finish_reason")
        last_finish_reason = raw_reason if raw_reason is None else str(raw_reason)
        assistant_msg = last.get("assistant_message")
        tool_calls = assistant_msg.get("tool_calls") if isinstance(assistant_msg, dict) else None
        has_pending_tool_calls = bool(tool_calls)

        if audit_exists:
            if len(actor_steps) != len(ok_rows):
                reconciliation_ok = False
            else:
                for step_row, audit_row in zip(actor_steps, ok_rows):
                    step_raw_reason = step_row.get("finish_reason")
                    step_finish = step_raw_reason if step_raw_reason is None else str(step_raw_reason)
                    audit_raw_reason = audit_row.get("finish_reason")
                    audit_finish = audit_raw_reason if audit_raw_reason is None else str(audit_raw_reason)

                    step_msg = step_row.get("assistant_message")
                    step_calls = step_msg.get("tool_calls") if isinstance(step_msg, dict) else None
                    step_pending_tools = bool(step_calls)
                    audit_tool_names = audit_row.get("returned_tool_names")
                    audit_pending_tools = bool(audit_tool_names)

                    step_req_id = step_row.get("audit_request_id")
                    audit_req_id = audit_row.get("audit_request_id")
                    if (step_req_id is None) != (audit_req_id is None):
                        reconciliation_ok = False
                        break
                    if step_req_id is not None and step_req_id != audit_req_id:
                        reconciliation_ok = False
                        break
                    if bool(step_row.get("internal_virtual_round")) != bool(audit_row.get("internal_virtual_round")):
                        reconciliation_ok = False
                        break
                    if step_finish != audit_finish:
                        reconciliation_ok = False
                        break
                    if step_pending_tools != audit_pending_tools:
                        reconciliation_ok = False
                        break
                    if isinstance(step_calls, list) and isinstance(audit_tool_names, list):
                        step_names = [
                            c.get("function", {}).get("name")
                            for c in step_calls
                            if isinstance(c, dict) and isinstance(c.get("function"), dict)
                        ]
                        if step_names != audit_tool_names:
                            reconciliation_ok = False
                            break
    elif ok_rows:
        actor_calls = len(ok_rows)
        cbc_turns = sum(1 for row in ok_rows if not row.get("internal_virtual_round"))
        last = ok_rows[-1]
        raw_reason = last.get("finish_reason")
        last_finish_reason = raw_reason if raw_reason is None else str(raw_reason)
        has_pending_tool_calls = bool(last.get("returned_tool_names"))
        if traj_exists:
            # Trajectory file exists on disk but has zero actor_step rows while
            # audit recorded completed calls -> partial/lagging trajectory.
            reconciliation_ok = False
    else:
        actor_calls = 0
        cbc_turns = 0

    hit_max_turns = bool(
        max_turns is not None
        and (cbc_turns > max_turns or (cbc_turns == max_turns and has_pending_tool_calls))
    )
    normal_termination = bool(
        not has_error
        and reconciliation_ok
        and actor_calls >= 1
        and last_finish_reason == "stop"
        and not has_pending_tool_calls
        and not hit_max_turns
    )
    details: dict[str, Any] = {
        "actor_calls": actor_calls,
        "actor_finish_reason": last_finish_reason,
        "last_finish_reason": last_finish_reason,
        "has_pending_tool_calls": has_pending_tool_calls,
        "max_turns": max_turns,
        "hit_max_turns": hit_max_turns,
        "trajectory_audit_reconciled": reconciliation_ok,
    }
    return normal_termination, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", default=TASK)
    parser.add_argument("--condition", choices=("A", "B", "C"))
    parser.add_argument("--baseline", choices=("comem", "obs_masking", "acon", "acm"))
    parser.add_argument("--comem-k", type=int, default=4)
    parser.add_argument("--obs-mask-window", type=int, default=10)
    parser.add_argument("--acon-obs-threshold", type=int, default=4000)
    parser.add_argument("--acon-hist-threshold", type=int, default=16000)
    parser.add_argument("--acon-keep-recent", type=int, default=2)
    parser.add_argument("--acm-soft-hint-turns", type=int, default=6)
    parser.add_argument("--acm-keep-recent", type=int, default=0)
    parser.add_argument("--acm-max-virtual-rounds", type=int, default=4)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--agent-timeout-sec", type=float, default=600.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--delivery-report-check", action="store_true",
                        help="Give the Actor read-only feedback on the public delivery audit report")
    args = parser.parse_args()
    if args.delivery_report_check and args.task_id != DELIVERY_TASK:
        parser.error(f"--delivery-report-check is only supported for {DELIVERY_TASK}")
    if args.max_turns is not None and args.max_turns < 1:
        raise ValueError("--max-turns must be a positive integer")
    if not math.isfinite(args.agent_timeout_sec) or args.agent_timeout_sec <= 0:
        raise ValueError("--agent-timeout-sec must be a positive finite number")
    if args.condition and args.baseline:
        raise ValueError("cannot specify both --condition and --baseline")
    validate_hg_preflight(args.condition)
    if args.baseline == "comem":
        if args.comem_k < 1:
            parser.error("--comem-k must be positive")
    elif args.baseline == "obs_masking":
        if args.obs_mask_window < 1:
            parser.error("--obs-mask-window must be positive")
    elif args.baseline == "acon":
        if args.acon_obs_threshold < 1 or args.acon_hist_threshold < 1:
            parser.error("--acon-obs-threshold and --acon-hist-threshold must be positive")
        if args.acon_keep_recent < 0:
            parser.error("--acon-keep-recent must be non-negative")
    elif args.baseline == "acm":
        if args.acm_soft_hint_turns < 0:
            parser.error("--acm-soft-hint-turns must be non-negative")
        if args.acm_keep_recent < 0:
            parser.error("--acm-keep-recent must be non-negative")
        if args.acm_max_virtual_rounds < 1:
            parser.error("--acm-max-virtual-rounds must be positive")
    if args.baseline in {"comem", "acon", "acm"}:
        missing = [name for name in ("WB_OFFICE_MEMORY_BASE_URL", "WB_OFFICE_MEMORY_MODEL",
                                     "WB_OFFICE_MEMORY_API_KEY") if not os.environ.get(name)]
        if missing:
            raise RuntimeError(f"{args.baseline} configuration is incomplete: " + ", ".join(missing))
    task_id = args.task_id
    # Convert TERM to an exception so the child and bridge get their scoped
    # shutdown in the finally path rather than being orphaned.
    signal.signal(signal.SIGTERM, lambda _signum, _frame: (_ for _ in ()).throw(
        RuntimeError("Office single-task controller interrupted")))
    if not PYTHON.is_file() or not KEY_FILE.is_file():
        raise RuntimeError("pinned Python or authorized credential file unavailable")
    dataset = load_office_dataset(DATASET, expected_count=50)
    selected = [task for task in dataset.tasks if task.task_id == task_id]
    if len(selected) != 1:
        raise RuntimeError("task is not in the canonical Office dataset")
    target = selected[0]
    category = target.task_config["metadata"]["category"]
    api_key_env, actor_model, upstream_url = _resolve_upstream_settings()
    key = resolve_credential(api_key_env, load_credentials(KEY_FILE))
    if not isinstance(key, str) or not key.strip():
        raise RuntimeError(f"authorized credential unavailable for {api_key_env}")
    run_id = "strict-single-" + secrets.token_hex(8)
    root = args.output or REPO / "runs" / f"workbuddy-office-{run_id}"
    if args.output:
        root = root.resolve()
        if not root.is_relative_to(REPO / "runs") or not root.is_dir() or any(root.iterdir()):
            raise ValueError("Trial output must be an empty run-owned directory")
    else:
        root.mkdir(mode=0o700)
    port = _port()
    token = secrets.token_urlsafe(48)
    image = IMAGE
    endpoint_label = (
        "DeepSeek /beta strict"
        if upstream_url == DEFAULT_UPSTREAM_URL
        else "OpenAI-compatible strict"
    )
    (root / "run-metadata.json").write_text(json.dumps({
        "run_id": run_id, "task_id": task_id, "category": category,
        "image": image, "bridge_port": port, "endpoint": endpoint_label,
        "actor_model": actor_model, "upstream_url": upstream_url, "api_key_env": api_key_env,
        "agent_timeout_sec": args.agent_timeout_sec,
        "agent_timeout_multiplier": 1.0,
        "delivery_report_check": args.delivery_report_check,
    }, indent=2) + "\n")
    env = os.environ.copy()
    source_root = SOURCE
    env["PYTHONPATH"] = f"{source_root / 'src'}:{source_root / 'upstream/workbuddy-bench/src'}"
    env["CBC_BASE_URL"] = f"http://host.docker.internal:{port}/v1"
    env["CBC_API_KEY"] = token
    # The upstream resolver/validator and Harbor's agent factory read the
    # current process environment, not only the child process environment.
    os.environ["CBC_BASE_URL"] = env["CBC_BASE_URL"]
    os.environ["CBC_API_KEY"] = token
    env["WB_OFFICE_RUN_ROOT"] = str(root)
    env["WB_OFFICE_HARNESS_IMAGE"] = image
    env[CHECK_ENV] = str(int(args.delivery_report_check))
    env["WB_OFFICE_TASK_ID"] = task_id
    bridge_env = {**env, "DEEPSEEK_API_KEY": key, "WB_OFFICE_ROUTE": "office-strict",
                  "WB_OFFICE_DEEPSEEK_MODEL": actor_model,
                  "WB_OFFICE_UPSTREAM_URL": upstream_url,
                  "WB_OFFICE_ROUTE_TOKEN": token,
                  "WB_OFFICE_RUN_ID": run_id, "WB_OFFICE_TASK_ID": task_id,
                  "WB_OFFICE_ATTEMPT_ID": "1", "WB_OFFICE_SESSION_ID": run_id,
                  "WB_OFFICE_HISTORY_DIAGNOSTIC": str(root / "history-diagnostic.jsonl"),
                  "WB_OFFICE_HISTORY_TRACE": str(root / "history-trace.jsonl"),
                  "WB_OFFICE_TRAJECTORY_LOG": str(root / "trial-trajectory.jsonl"),
                  "WB_OFFICE_STRICT_AUDIT": str(root / "strict-audit.jsonl")}
    if args.condition:
        bridge_env.update({"WB_OFFICE_MEMORY_MODE": "hg",
                           "WB_OFFICE_CONDITION": args.condition,
                           "WB_OFFICE_TASK_INSTRUCTION": target.instruction,
                           "WB_OFFICE_FIXED_STEP_K": "5"})
        result_condition = args.condition
    elif args.baseline == "comem":
        bridge_env.update({"WB_OFFICE_MEMORY_MODE": "comem",
                           "WB_OFFICE_TASK_INSTRUCTION": target.instruction,
                           "WB_OFFICE_COMEM_K": str(args.comem_k)})
        result_condition = None
    elif args.baseline == "obs_masking":
        bridge_env.update({"WB_OFFICE_MEMORY_MODE": "obs_masking",
                           "WB_OFFICE_TASK_INSTRUCTION": target.instruction,
                           "WB_OFFICE_OBS_MASK_WINDOW": str(args.obs_mask_window)})
        result_condition = None
    elif args.baseline == "acon":
        bridge_env.update({"WB_OFFICE_MEMORY_MODE": "acon",
                           "WB_OFFICE_TASK_INSTRUCTION": target.instruction,
                           "WB_OFFICE_ACON_OBS_THRESHOLD": str(args.acon_obs_threshold),
                           "WB_OFFICE_ACON_HIST_THRESHOLD": str(args.acon_hist_threshold),
                           "WB_OFFICE_ACON_KEEP_RECENT": str(args.acon_keep_recent)})
        result_condition = None
    elif args.baseline == "acm":
        bridge_env.update({"WB_OFFICE_MEMORY_MODE": "acm",
                           "WB_OFFICE_TASK_INSTRUCTION": target.instruction,
                           "WB_OFFICE_ACM_SOFT_HINT_TURNS": str(args.acm_soft_hint_turns),
                           "WB_OFFICE_ACM_KEEP_RECENT": str(args.acm_keep_recent),
                           "WB_OFFICE_ACM_MAX_VIRTUAL_ROUNDS": str(args.acm_max_virtual_rounds)})
        result_condition = None
    else:
        bridge_env["WB_OFFICE_MEMORY_MODE"] = "passthrough"
        result_condition = None
    bridge = None
    before = None
    trial_started = time.monotonic()
    result: dict = {"run_root": str(root), "suite": "office", "task_id": task_id, "category": category,
                    "condition": result_condition, "baseline": args.baseline,
                    "actor_model": actor_model, "upstream_url": upstream_url, "api_key_env": api_key_env,
                    "agent_timeout_sec": args.agent_timeout_sec,
                    "agent_timeout_multiplier": 1.0,
                    "delivery_report_check": args.delivery_report_check}
    try:
        with (root / "bridge.log").open("wb") as stream:
            bridge = subprocess.Popen(
                [str(PYTHON), "-m", "uvicorn",
                 "mem_demo.benchmarks.workbuddy_office.strict_proxy:app",
                 "--host", "0.0.0.0", "--port", str(port), "--no-access-log"],
                cwd=source_root, env=bridge_env, stdout=stream, stderr=subprocess.STDOUT,
            )
        del key, bridge_env
        for _ in range(50):
            if bridge.poll() is not None:
                raise RuntimeError("strict bridge exited during startup")
            try:
                health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).json()
                if health == {"status": "ok", "mode": "deepseek-beta-strict"}:
                    break
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("strict bridge did not become healthy")
        job, model = _prepare_config(root, port, image, task_id, max_turns=args.max_turns)
        export_harness_image_root(image=image, run_id=run_id, run_root=root)
        manifest_path = resolve_and_write(
            instance_dir=root / "instance", job_config_path=job, model_config_path=model,
            instance_id=run_id, harness_backend="local", stage=True,
        )
        failures = validate_from_manifest(str(manifest_path))
        if failures:
            raise RuntimeError("model validation failed: " + "; ".join(failures))
        manifest = json.loads(manifest_path.read_text())
        settings = manifest.get("harness_runtime_config", {}).get("settings_json")
        if not isinstance(settings, dict) or settings.get("autoCompactEnabled") is not False:
            raise RuntimeError("CBC native auto-compaction was not disabled in resolved manifest")
        staged_tasks = (UPSTREAM / manifest["dataset"]).resolve(strict=True)
        staged_dockerfile = staged_tasks / task_id / "environment/Dockerfile"
        original_dockerfile = staged_dockerfile.read_text()
        replacement = "public.ecr.aws/docker/library/python:3.12-slim"
        try:
            staged_dockerfile.write_text(_replace_base_image(original_dockerfile, replacement))
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        (root / "base-image-override.json").write_text(json.dumps({
            "task_id": task_id, "original": "python:3.12-slim", "replacement": replacement,
            "scope": "staged Office task only",
        }, indent=2) + "\n")
        runtime_path = compose_job_config(job, root / "generated", configs_dir=root / "configs",
                                          manifest_path=manifest_path, harness_backend="local")
        runtime = _apply_agent_timeout_override(runtime_path, args.agent_timeout_sec)
        gate = validate_office_runtime(
            repo_root=REPO, canonical_dataset=CANONICAL_DATASET, run_root=root,
            manifest=manifest, runtime=runtime, expected_image=image, selected_task=task_id,
            source_root=SOURCE,
        )
        (root / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
        result["gate_passed"] = True
        print(json.dumps({"preflight": "passed", "run_root": str(root),
                          "task_ids": gate["task_ids"], "concurrency": 1}), flush=True)
        before = _docker_snapshot()
        # Use Harbor's official CLI directly with the already composed, gated
        # run-owned config. sharded_eval would recompose from upstream configs
        # and lose this run-private model slug/config directory.
        _run([str(PYTHON.parent / "harbor"), "run", "-c", str(runtime_path), "--path",
              str(staged_tasks), "-n", "1", "-i", task_id],
             env=env, log=root / "runner.log")
        scores = list((root / "results").rglob("verifier/score.json"))
        result["score_paths"] = [str(p) for p in scores]
        result["scores"] = [{k: data.get(k) for k in
                             ("reward", "overall", "test_status", "tests_passed", "tests_total")}
                            for data in (json.loads(p.read_text()) for p in scores)]
        if len(scores) != 1:
            raise RuntimeError(f"expected one scored Office trial, found {len(scores)}")
        audit_path = root / "strict-audit.jsonl"
        audit = [json.loads(line) for line in audit_path.read_text().splitlines()] if audit_path.exists() else []
        memory_errors = [row.get("error_type", "unknown") for row in audit
                         if row.get("status") == "memory_error"]
        if memory_errors:
            result["memory_error_types"] = sorted(set(memory_errors))
        from mem_demo.benchmarks.workbuddy_office.strict_audit import completed_calls
        completed_audit, retries = completed_calls(audit)
        if args.delivery_report_check:
            check_statuses = [row.get("delivery_report_check") for row in completed_audit]
            first_pass = next((index for index, status in enumerate(check_statuses, 1)
                               if status == "passed"), None)
            result["delivery_report_check_metrics"] = {
                "statuses": dict(Counter(status for status in check_statuses if status)),
                "first_pass_actor_call": first_pass,
                "actor_calls_after_first_pass": len(completed_audit) - first_pass if first_pass else None,
                "latency_ms": sum(row.get("delivery_report_check_ms", 0) for row in completed_audit),
            }
        result["strict_audit"] = {
            "calls": len(completed_audit), "retries": retries,
            "all_strict": bool(completed_audit) and all(
                row.get("status") == "ok" and row.get("all_tools_strict") is True
                and row.get("thinking") == "enabled" and row.get("max_tokens") == OFFICE_MAX_TOKENS
                for row in completed_audit
            ), "reasoning_passback": any(row.get("reasoning_content_passed_back") for row in completed_audit),
        }
        if not result["strict_audit"]["all_strict"]:
            raise RuntimeError("Office task did not use verified DeepSeek strict calls")
        result["scored"] = True
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if bridge is not None:
            if bridge.poll() is None:
                try:
                    close_response = httpx.post(
                        f"http://127.0.0.1:{port}/internal/session/close",
                        headers={"Authorization": f"Bearer {token}"}, timeout=10,
                    )
                    if close_response.status_code != 200:
                        result["memory_close_error"] = f"HTTP {close_response.status_code}"
                    elif args.condition or args.baseline:
                        metrics = close_response.json().get("memory_metrics")
                        if not isinstance(metrics, dict) or any(
                            type(metrics.get(key)) is not int or metrics[key] < 0
                            for key in ("completed_steps", "compression_count")
                        ):
                            result["memory_close_error"] = "invalid memory metrics"
                        elif args.baseline in {"comem", "obs_masking", "acon", "acm"} and metrics.get("execution_mode") != "synchronous":
                            result["memory_close_error"] = f"invalid {args.baseline} execution mode"
                        else:
                            result["memory_metrics"] = metrics
                except (httpx.HTTPError, ValueError, TypeError) as exc:
                    result["memory_close_error"] = type(exc).__name__
            if bridge.poll() is None:
                bridge.terminate()
            try:
                bridge.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # Only the Popen handle created by this controller is eligible.
                bridge.kill()
                bridge.wait(timeout=10)
        if before is not None:
            try:
                result["docker"] = _confirm_cleanup(root, before)
            except Exception as exc:
                result["cleanup_check_error"] = f"{type(exc).__name__}: {exc}"
        audit_path = root / "strict-audit.jsonl"
        if audit_path.exists():
            audit_rows_finally, _ = _read_jsonl_dicts(audit_path)
            ok_rows = [row for row in audit_rows_finally if row.get("status") == "ok"]
            if ok_rows:
                prompt_list = [r.get("prompt_tokens") for r in ok_rows if isinstance(r.get("prompt_tokens"), int)]
                prompt_tok = sum(prompt_list)
                comp_tok = sum(r.get("completion_tokens", 0) for r in ok_rows if isinstance(r.get("completion_tokens"), int))
                hit_tok = sum(r.get("prompt_cache_hit_tokens", 0) for r in ok_rows if isinstance(r.get("prompt_cache_hit_tokens"), int))
                miss_tok = sum(r.get("prompt_cache_miss_tokens", 0) for r in ok_rows if isinstance(r.get("prompt_cache_miss_tokens"), int))
                cache_split_calls = sum(
                    1
                    for r in ok_rows
                    if isinstance(r.get("prompt_tokens"), int)
                    and isinstance(r.get("prompt_cache_hit_tokens"), int)
                    and isinstance(r.get("prompt_cache_miss_tokens"), int)
                )
                actor_lat = sum(r.get("actor_latency_ms", 0) for r in ok_rows if isinstance(r.get("actor_latency_ms"), int))
                result["actor_usage"] = {
                    "ok_calls": len(ok_rows),
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "cache_hit_tokens": hit_tok,
                    "cache_miss_tokens": miss_tok,
                    "cache_hit_rate": round(hit_tok / prompt_tok, 4) if prompt_tok > 0 and cache_split_calls == len(ok_rows) else (round(hit_tok / (hit_tok + miss_tok), 4) if (hit_tok + miss_tok) > 0 else None),
                    "max_prompt_tokens": max(prompt_list) if prompt_list else 0,
                    "mean_prompt_tokens_per_call": round(prompt_tok / len(prompt_list), 1) if prompt_list else 0.0,
                    "usage_complete": bool(ok_rows) and cache_split_calls == len(ok_rows),
                    "cache_split_calls": cache_split_calls,
                }
                result.setdefault("timing", {})["actor_latency_ms_total"] = actor_lat
        wall_ms = int((time.monotonic() - trial_started) * 1000)
        timing = result.setdefault("timing", {})
        timing["trial_wall_time_ms"] = wall_ms
        mem_lat = (result.get("memory_metrics") or {}).get("memory_latency_ms_total")
        if isinstance(mem_lat, int):
            timing["memory_latency_ms_total"] = mem_lat
            timing["memory_latency_ratio"] = round(mem_lat / wall_ms, 4) if wall_ms > 0 else None
        harbor_exception = _harbor_trial_exception(root / "results")
        normal_termination, termination_details = _compute_normal_termination(
            trajectory_path=root / "trial-trajectory.jsonl",
            audit_path=root / "strict-audit.jsonl",
            has_error=bool(result.get("error") or harbor_exception),
            max_turns=args.max_turns,
        )
        if harbor_exception is not None:
            termination_details["harbor_exception"] = harbor_exception
        result["normal_termination"] = normal_termination
        result["actor_finish_reason"] = termination_details["actor_finish_reason"]
        result["termination_details"] = termination_details
        result["passed"] = bool(result.get("scored") and
                                result.get("docker", {}).get("cleanup_passed") and
                                not result.get("error") and not result.get("memory_close_error") and
                                not result.get("memory_error_types"))
        (root / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"report": str(root / "report.json"),
                          "passed": result["passed"], "error": result.get("error")}),
              flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
