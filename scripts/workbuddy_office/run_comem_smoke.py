#!/usr/bin/env python3
"""Parameterized CoMem smoke runner for WorkBuddy Office tasks.

Starts (and on exit stops) the local vLLM CoMem container, runs the selected
Office tasks with configurable CoMem prompt and decoding parameters, and writes
an incremental + final summary.json under runs/<run-id>/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
PYTHON = REPO / ".venv-office/bin/python"
DEFAULT_VLLM_START_SCRIPT = "/data3/zrw/models/start_comem_vllm.sh"
DEFAULT_COMEM_MODEL_DIR = "/data3/zrw/models/CoMem-GRPO-GLM-Qwen3-4B"

DEFAULT_TASKS = [
    "analyst-forecast-extract-L3-018",
    "contract-extract-L3-014",
    "stock-fund-return-compare-L3-010",
    "fund-product-table-normalize-L3-017",
]


def _ts() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _gpu_snapshot(gpu_id: int) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 5 and int(parts[0]) == gpu_id:
                return {
                    "gpu_id": gpu_id,
                    "total_mib": int(parts[1]),
                    "used_mib": int(parts[2]),
                    "free_mib": int(parts[3]),
                    "utilization": int(parts[4]),
                }
    except Exception as exc:
        return {"gpu_id": gpu_id, "error": str(exc)}
    return {"gpu_id": gpu_id, "error": "not_found"}


def _wait_vllm_health(port: int, timeout_s: int = 120) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"vLLM at {url} did not become healthy within {timeout_s}s")


def _verify_vllm_served_model(port: int, expected_model_name: str, timeout_s: int = 10) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"vLLM {url} returned HTTP {resp.status}")
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") if isinstance(payload, dict) else None
    served_ids = [
        item["id"]
        for item in (data or [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    if expected_model_name not in served_ids:
        raise RuntimeError(
            f"vLLM at {url} serves {served_ids!r}, expected {expected_model_name!r}"
        )


def _inspect_vllm_container(container_name: str) -> dict[str, Any] | None:
    try:
        raw = subprocess.check_output(
            ["docker", "inspect", container_name],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not parsed or not isinstance(parsed[0], dict):
        return None
    return parsed[0]


def _verify_existing_vllm_container(
    container_name: str,
    info: dict[str, Any],
    *,
    gpu_id: int,
    port: int,
    model_dir: str | None,
    served_name: str | None,
) -> None:
    host_cfg = info.get("HostConfig") or {}

    port_bindings = host_cfg.get("PortBindings") or {}
    bound_ports: set[str] = set()
    for entries in port_bindings.values():
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("HostPort"):
                    bound_ports.add(str(entry["HostPort"]))
    if str(port) not in bound_ports:
        raise RuntimeError(
            f"Existing vLLM container {container_name} binds host ports {sorted(bound_ports)!r}, "
            f"expected {port}"
        )

    device_requests = host_cfg.get("DeviceRequests") or []
    gpu_ids: set[str] = set()
    for req in device_requests:
        if isinstance(req, dict) and isinstance(req.get("DeviceIDs"), list):
            gpu_ids.update(str(dev) for dev in req["DeviceIDs"])
    if str(gpu_id) not in gpu_ids:
        raise RuntimeError(
            f"Existing vLLM container {container_name} uses GPUs {sorted(gpu_ids)!r}, "
            f"expected GPU {gpu_id}"
        )

    if model_dir is not None:
        mounts = info.get("Mounts") or []
        model_mount = next(
            (m for m in mounts if isinstance(m, dict) and m.get("Destination") == "/model"),
            None,
        )
        actual_source = model_mount.get("Source") if isinstance(model_mount, dict) else None
        if not actual_source or Path(str(actual_source)).resolve() != Path(model_dir).resolve():
            raise RuntimeError(
                f"Existing vLLM container {container_name} mounts {actual_source!r} at /model, "
                f"expected {model_dir!r}"
            )

    if served_name is not None:
        cmd_args = (info.get("Config") or {}).get("Cmd") or info.get("Args") or []
        actual_served: str | None = None
        if isinstance(cmd_args, list):
            for idx, arg in enumerate(cmd_args):
                if arg == "--served-model-name" and idx + 1 < len(cmd_args):
                    actual_served = str(cmd_args[idx + 1])
                    break
                if isinstance(arg, str) and arg.startswith("--served-model-name="):
                    actual_served = arg.split("=", 1)[1]
                    break
        if actual_served != served_name:
            raise RuntimeError(
                f"Existing vLLM container {container_name} serves {actual_served!r}, "
                f"expected {served_name!r}"
            )


def _ensure_vllm_started(
    container_name: str,
    gpu_id: int,
    port: int,
    *,
    vllm_start_script: str = DEFAULT_VLLM_START_SCRIPT,
    model_dir: str | None = None,
    served_name: str | None = None,
) -> bool:
    """Start container if not running. Returns True iff this invocation started it."""
    info = _inspect_vllm_container(container_name)
    status = ((info.get("State") or {}).get("Status") or "missing") if info is not None else "missing"
    effective_model_dir = (
        model_dir
        if model_dir is not None
        else (DEFAULT_COMEM_MODEL_DIR if vllm_start_script == DEFAULT_VLLM_START_SCRIPT else None)
    )

    if status == "running":
        _verify_existing_vllm_container(
            container_name, info, gpu_id=gpu_id, port=port,
            model_dir=effective_model_dir, served_name=served_name,
        )
        _log(f"vLLM container {container_name} is already running; waiting for health on :{port}")
        _wait_vllm_health(port)
        if served_name:
            _verify_vllm_served_model(port, served_name)
        return False

    try:
        if status != "missing":
            _verify_existing_vllm_container(
                container_name, info, gpu_id=gpu_id, port=port,
                model_dir=effective_model_dir, served_name=served_name,
            )
            _log(f"Starting existing vLLM container {container_name} (status={status})...")
            subprocess.check_call(["docker", "start", container_name])
        else:
            _log(f"Creating vLLM container {container_name} on GPU {gpu_id}, port {port}...")
            env = os.environ.copy()
            env.update({"GPU_ID": str(gpu_id), "PORT": str(port), "CONTAINER_NAME": container_name})
            if served_name:
                env["SERVED_NAME"] = served_name
            if model_dir:
                env["MODEL_DIR"] = model_dir
            subprocess.check_call(["bash", vllm_start_script], env=env)
    except BaseException:
        post_info = _inspect_vllm_container(container_name)
        post_status = (post_info.get("State") or {}).get("Status") if post_info is not None else None
        if post_status == "running":
            _stop_vllm(container_name)
        raise

    try:
        _wait_vllm_health(port)
        if served_name:
            _verify_vllm_served_model(port, served_name)
    except BaseException:
        _stop_vllm(container_name)
        raise

    _log(f"vLLM container {container_name} is healthy on http://127.0.0.1:{port}")
    return True


def _stop_vllm(container_name: str) -> bool:
    try:
        subprocess.check_call(["docker", "stop", container_name], stdout=subprocess.DEVNULL)
        _log(f"Stopped vLLM container {container_name}")
        return True
    except Exception as exc:
        _log(f"Warning: failed to stop {container_name}: {exc}")
        return False


def _extract_task_summary(task_id: str, task_dir: Path, returncode: int, timed_out: bool, wall_s: float) -> dict[str, Any]:
    report_path = task_dir / "report.json"
    item: dict[str, Any] = {
        "task_id": task_id,
        "run_dir": str(task_dir),
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_seconds": round(wall_s, 2),
    }
    if not report_path.is_file():
        item["status"] = "timeout_no_report" if timed_out else "failed_no_report"
        item["normal_termination"] = False
        return item

    report = json.loads(report_path.read_text(encoding="utf-8"))
    mem = report.get("memory_metrics") or {}
    reward: float | None = None
    scores = report.get("scores")
    if isinstance(scores, list) and scores and isinstance(scores[0], dict):
        raw_reward = scores[0].get("reward")
        if isinstance(raw_reward, (int, float)) and not isinstance(raw_reward, bool):
            reward_val = float(raw_reward)
            if math.isfinite(reward_val):
                reward = reward_val
    raw_normal = report.get("normal_termination")
    normal_termination: bool | None = (
        False
        if (timed_out or returncode != 0)
        else (raw_normal if isinstance(raw_normal, bool) else None)
    )
    item.update({
        "status": "timed_out" if timed_out else ("ok" if returncode == 0 else "error"),
        "reward": reward,
        "strict_audit_passed": (report.get("strict_audit") or {}).get("all_strict"),
        "cleanup_passed": (report.get("docker") or {}).get("cleanup_passed"),
        "normal_termination": normal_termination,
        "termination_details": report.get("termination_details"),
        "rejection_counts": mem.get("rejection_counts"),
        "input_truncation_count": mem.get("input_truncation_count"),
        "actor_usage": report.get("actor_usage"),
        "timing": report.get("timing"),
        "prompt_version": mem.get("prompt_version"),
        "temperature": mem.get("temperature"),
        "top_p": mem.get("top_p"),
        "top_k": mem.get("top_k"),
        "presence_penalty": mem.get("presence_penalty"),
        "completed_steps": mem.get("completed_steps"),
        "compression_count": mem.get("compression_count"),
        "rejected_summary_count": mem.get("rejected_summary_count"),
        "covered_turns": mem.get("covered_turns"),
        "memory_prompt_tokens": mem.get("memory_prompt_tokens"),
        "memory_completion_tokens": mem.get("memory_completion_tokens"),
        "memory_latency_ms_total": mem.get("memory_latency_ms_total"),
        "memory_failure_count": mem.get("memory_failure_count"),
    })
    if report.get("delivery_report_check"):
        item["delivery_report_check_metrics"] = report.get("delivery_report_check_metrics")
    return item


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", choices=("comem", "full"), default="comem", help="Run mode: comem or full (G0)")
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS, help="Office task IDs to run")
    ap.add_argument("--prompt-version", default="office-task-state", help="CoMem prompt version")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.0)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--repetition-detection", action="store_true", help="Enable vLLM repetition_detection")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--comem-k", type=int, default=4)
    ap.add_argument("--per-result-char-cap", type=int, default=None, help="Per-tool-result char cap for CoMem")
    ap.add_argument("--disable-thinking", action="store_true", help="Disable compressor thinking mode")
    ap.add_argument("--include-covered-steps", action="store_true", help="Include covered_steps header in summary")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--agent-timeout-sec", type=float, default=600.0, help="Harbor agents[0].override_timeout_sec")
    ap.add_argument("--trial-timeout-seconds", type=int, default=900)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--container-name", default="zrw-comem-vllm")
    ap.add_argument("--model-name", default="comem-qwen3-4b")
    ap.add_argument("--model-dir", default=None, help="Optional MODEL_DIR override for vLLM start script")
    ap.add_argument("--vllm-start-script", default=DEFAULT_VLLM_START_SCRIPT, help="Path to vLLM startup script")
    ap.add_argument("--no-manage-vllm", action="store_true", help="Do not start/stop vLLM container")
    ap.add_argument("--keep-vllm", action="store_true", help="Keep vLLM running after smoke completes")
    ap.add_argument("--stage0", action="store_true", help="Enforce Stage 0 dev-regression 4-task allowlist")
    ap.add_argument("--upstream-url", default=None, help="Optional upstream chat-completions URL")
    ap.add_argument("--actor-model", default=None, help="Optional Actor model name")
    ap.add_argument("--api-key-env", default=None, help="Optional credential key name in credentials.local.json")
    ap.add_argument("--run-dir", type=Path, default=None, help="Optional custom output dir under runs/")
    ap.add_argument("--delivery-report-check", action="store_true",
                    help="Give the Actor read-only feedback on the public delivery audit report")
    return ap


_API_KEY_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_upstream_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("--upstream-url must not contain embedded credentials")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("--upstream-url has invalid port") from None
    if parsed.scheme == "https" and bool(parsed.hostname):
        return cleaned
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return cleaned
    raise ValueError("--upstream-url must use https:// with a host or loopback http://")


def _validate_api_key_env(value: str) -> str:
    cleaned = value.strip()
    if not _API_KEY_ENV_RE.fullmatch(cleaned):
        raise ValueError("--api-key-env must match ^[A-Za-z_][A-Za-z0-9_]*$")
    return cleaned


def _validate_actor_model(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("--actor-model must be a non-empty string")
    return cleaned


def _build_task_command(task_id: str, task_dir: Path, args: argparse.Namespace) -> list[str]:
    cmd = [
        str(PYTHON),
        "-m",
        "scripts.workbuddy_office.run_single_strict",
        "--task-id",
        task_id,
    ]
    if args.baseline == "comem":
        cmd.extend([
            "--baseline",
            "comem",
            "--comem-k",
            str(args.comem_k),
        ])
    if getattr(args, "delivery_report_check", False):
        cmd.append("--delivery-report-check")
    cmd.extend([
        "--max-turns",
        str(args.max_turns),
        "--agent-timeout-sec",
        str(args.agent_timeout_sec),
        "--output",
        str(task_dir),
    ])
    return cmd


def _build_task_env(args: argparse.Namespace, *, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONPATH"] = f"{REPO / 'src'}:{REPO / 'upstream/workbuddy-bench/src'}"
    env["WB_OFFICE_ACTOR_FINISH_GUIDANCE"] = "0"
    env["WB_BENCH_SUBSET"] = "office"
    upstream_url = getattr(args, "upstream_url", None)
    if upstream_url is not None:
        env["WB_OFFICE_UPSTREAM_URL"] = _validate_upstream_url(str(upstream_url))
    else:
        env.pop("WB_OFFICE_UPSTREAM_URL", None)
    actor_model = getattr(args, "actor_model", None)
    if actor_model is not None:
        env["WB_OFFICE_DEEPSEEK_MODEL"] = _validate_actor_model(str(actor_model))
    else:
        env.pop("WB_OFFICE_DEEPSEEK_MODEL", None)
    api_key_env = getattr(args, "api_key_env", None)
    if api_key_env is not None:
        env["WB_OFFICE_API_KEY_ENV"] = _validate_api_key_env(str(api_key_env))
    else:
        env.pop("WB_OFFICE_API_KEY_ENV", None)
    if args.baseline == "full":
        for key in list(env):
            if key.startswith(("WB_OFFICE_MEMORY_", "WB_OFFICE_COMEM_")):
                env.pop(key, None)
        env["WB_OFFICE_MEMORY_MODE"] = "passthrough"
        return env

    env.update({
        "WB_OFFICE_MEMORY_BASE_URL": f"http://127.0.0.1:{args.port}",
        "WB_OFFICE_MEMORY_MODEL": args.model_name,
        "WB_OFFICE_MEMORY_API_KEY": "local",
        "WB_OFFICE_COMEM_PROMPT_VERSION": args.prompt_version,
        "WB_OFFICE_COMEM_MAX_TOKENS": str(args.max_tokens),
        "WB_OFFICE_COMEM_TEMPERATURE": str(args.temperature),
        "WB_OFFICE_COMEM_TOP_P": str(args.top_p),
        "WB_OFFICE_COMEM_TOP_K": str(args.top_k),
        "WB_OFFICE_COMEM_PRESENCE_PENALTY": str(args.presence_penalty),
        "WB_OFFICE_COMEM_REPETITION_DETECTION": "1" if args.repetition_detection else "0",
        "WB_OFFICE_COMEM_DISABLE_THINKING": "1" if args.disable_thinking else "0",
        "WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS": "1" if args.include_covered_steps else "0",
    })
    if args.repetition_penalty is not None:
        env["WB_OFFICE_COMEM_REPETITION_PENALTY"] = str(args.repetition_penalty)
    else:
        env.pop("WB_OFFICE_COMEM_REPETITION_PENALTY", None)
    if args.per_result_char_cap is not None:
        env["WB_OFFICE_COMEM_PER_RESULT_CHAR_CAP"] = str(args.per_result_char_cap)
    else:
        env.pop("WB_OFFICE_COMEM_PER_RESULT_CHAR_CAP", None)
    return env


def _task_passed(res: dict[str, Any], baseline: str) -> bool:
    if res.get("status") != "ok":
        return False
    if baseline == "full":
        return res.get("normal_termination") is True and res.get("reward") is not None
    return True


def _run_one_task(
    task_id: str,
    run_root: Path,
    base_env: dict[str, str],
    args: argparse.Namespace,
    *,
    stop_event: threading.Event | None = None,
    spawn_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    if stop_event is not None and stop_event.is_set():
        return {"task_id": task_id, "status": "cancelled", "normal_termination": False}

    prefix = f"gpu{args.gpu_id}" if args.baseline == "comem" else "full"
    task_dir = run_root / f"workbuddy-office-strict-single-{prefix}-{task_id}"
    if task_dir.exists() and any(task_dir.iterdir()):
        raise FileExistsError(f"Refusing to run into non-empty task_dir: {task_dir}")
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_root / f"controller-{task_id}.log"

    cmd = _build_task_command(task_id, task_dir, args)
    t0 = time.monotonic()
    timed_out = False
    with log_path.open("wb") as log_f:
        if spawn_lock is not None:
            with spawn_lock:
                if stop_event is not None and stop_event.is_set():
                    try:
                        task_dir.rmdir()
                    except OSError:
                        pass
                    return {"task_id": task_id, "status": "cancelled", "normal_termination": False}
                _log(f"START {task_id} -> {task_dir.name}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=REPO,
                    env=base_env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
        else:
            if stop_event is not None and stop_event.is_set():
                try:
                    task_dir.rmdir()
                except OSError:
                    pass
                return {"task_id": task_id, "status": "cancelled", "normal_termination": False}
            _log(f"START {task_id} -> {task_dir.name}")
            proc = subprocess.Popen(
                cmd,
                cwd=REPO,
                env=base_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
        try:
            rc = proc.wait(timeout=args.trial_timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _log(f"TIMEOUT {task_id} after {args.trial_timeout_seconds}s; sending SIGTERM for clean Harbor teardown")
            proc.terminate()
            try:
                rc = proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                _log(f"FORCE KILL {task_id} after 90s grace period")
                proc.kill()
                rc = proc.wait()
    wall_s = time.monotonic() - t0
    summary = _extract_task_summary(task_id, task_dir, rc, timed_out, wall_s)
    _log(
        f"DONE  {task_id} | status={summary.get('status')} reward={summary.get('reward')} "
        f"norm={summary.get('normal_termination')} comp={summary.get('compression_count')} "
        f"rej={summary.get('rejected_summary_count')} cov={summary.get('covered_turns')} "
        f"cleanup={summary.get('cleanup_passed')} wall={wall_s:.1f}s"
    )
    return summary


def main() -> int:
    ap = _build_parser()
    args = ap.parse_args()
    if args.delivery_report_check:
        from mem_demo.benchmarks.workbuddy_office.delivery_report_check import DELIVERY_TASK

        if args.tasks != [DELIVERY_TASK]:
            ap.error(f"--delivery-report-check requires --tasks {DELIVERY_TASK}")
    if args.per_result_char_cap is not None and args.per_result_char_cap < 1:
        ap.error("--per-result-char-cap must be a positive integer")
    if not math.isfinite(args.agent_timeout_sec) or args.agent_timeout_sec <= 0:
        ap.error("--agent-timeout-sec must be a positive finite number")
    if args.stage0:
        disallowed = [tid for tid in args.tasks if tid not in DEFAULT_TASKS]
        if disallowed:
            ap.error(
                f"--stage0 allows only dev-regression tasks {DEFAULT_TASKS}; got disallowed: {disallowed}"
            )
    if args.upstream_url is not None:
        try:
            args.upstream_url = _validate_upstream_url(args.upstream_url)
        except ValueError as exc:
            ap.error(str(exc))
    if args.actor_model is not None:
        try:
            args.actor_model = _validate_actor_model(args.actor_model)
        except ValueError as exc:
            ap.error(str(exc))
    if args.api_key_env is not None:
        try:
            args.api_key_env = _validate_api_key_env(args.api_key_env)
        except ValueError as exc:
            ap.error(str(exc))

    run_id = f"workbuddy-office-{args.baseline}-smoke-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    run_root = (args.run_dir or (REPO / "runs" / run_id)).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    summary_path = run_root / "summary.json"

    summary_doc: dict[str, Any] = {
        "run_id": run_root.name,
        "started_at": _ts(),
        "finished_at": None,
        "status": "running",
        "config": {
            "baseline": args.baseline,
            "tasks": args.tasks,
            "prompt_version": args.prompt_version,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "repetition_detection": args.repetition_detection,
            "max_tokens": args.max_tokens,
            "comem_k": args.comem_k,
            "per_result_char_cap": args.per_result_char_cap,
            "disable_thinking": args.disable_thinking,
            "include_covered_steps": args.include_covered_steps,
            "max_turns": args.max_turns,
            "agent_timeout_sec": args.agent_timeout_sec,
            "trial_timeout_seconds": args.trial_timeout_seconds,
            "concurrency": args.concurrency,
            "gpu_id": args.gpu_id,
            "port": args.port,
            "container_name": args.container_name,
            "model_name": args.model_name,
            "model_dir": args.model_dir,
            "vllm_start_script": args.vllm_start_script,
            "stage0": args.stage0,
            "upstream_url": args.upstream_url,
            "actor_model": args.actor_model,
            "api_key_env": args.api_key_env,
            "delivery_report_check": args.delivery_report_check,
        },
        "tasks": {},
    }
    lock = threading.Lock()

    def _save_summary() -> None:
        with lock:
            summary_path.write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _save_summary()
    _log(f"Smoke run root: {run_root}")
    if args.baseline == "full":
        _log(
            f"Config: baseline=full max_turns={args.max_turns} "
            f"agent_timeout_sec={args.agent_timeout_sec} concurrency={args.concurrency}"
        )
    else:
        _log(
            f"Config: baseline=comem prompt={args.prompt_version} T={args.temperature} top_p={args.top_p} "
            f"top_k={args.top_k} pp={args.presence_penalty} rep_pen={args.repetition_penalty} "
            f"rep_det={args.repetition_detection} max_tok={args.max_tokens} K={args.comem_k} "
            f"cap={args.per_result_char_cap} disable_thinking={args.disable_thinking} "
            f"covered_steps={args.include_covered_steps} max_turns={args.max_turns} "
            f"agent_timeout_sec={args.agent_timeout_sec} concurrency={args.concurrency}"
        )

    env = _build_task_env(args)

    stop_event = threading.Event()
    spawn_lock = threading.Lock()
    stop_requested = False

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        stop_event.set()
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    we_started_vllm = False
    try:
        if args.baseline == "comem":
            if not args.no_manage_vllm:
                we_started_vllm = _ensure_vllm_started(
                    args.container_name,
                    args.gpu_id,
                    args.port,
                    vllm_start_script=args.vllm_start_script,
                    model_dir=args.model_dir,
                    served_name=args.model_name,
                )
            else:
                _wait_vllm_health(args.port)
                _verify_vllm_served_model(args.port, args.model_name)

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
        fut_map: dict[concurrent.futures.Future[dict[str, Any]], str] = {}
        try:
            fut_map = {
                pool.submit(
                    _run_one_task,
                    tid,
                    run_root,
                    env,
                    args,
                    stop_event=stop_event,
                    spawn_lock=spawn_lock,
                ): tid
                for tid in args.tasks
            }
            for fut in concurrent.futures.as_completed(fut_map):
                tid = fut_map[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"task_id": tid, "status": "exception", "normal_termination": False, "error": repr(exc)}
                with lock:
                    summary_doc["tasks"][tid] = res
                _save_summary()
        except BaseException:
            stop_event.set()
            for fut in fut_map:
                fut.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        all_normal_terminated = (
            len(summary_doc["tasks"]) == len(args.tasks)
            and all(
                summary_doc["tasks"].get(tid, {}).get("normal_termination") is True
                for tid in args.tasks
            )
        )
        failed_tasks = [
            tid for tid in args.tasks
            if not _task_passed(summary_doc["tasks"].get(tid, {}), args.baseline)
        ]
        summary_doc["all_normal_terminated"] = all_normal_terminated
        summary_doc["failed_tasks"] = failed_tasks
        summary_doc["all_tasks_ok"] = len(failed_tasks) == 0 and len(summary_doc["tasks"]) == len(args.tasks)
        summary_doc["status"] = "completed" if summary_doc["all_tasks_ok"] else "completed_with_errors"
    except BaseException as exc:
        summary_doc["all_normal_terminated"] = False
        summary_doc["all_tasks_ok"] = False
        summary_doc["status"] = "interrupted" if stop_requested else "failed"
        summary_doc["error"] = repr(exc)
        raise
    finally:
        if args.baseline == "comem" and we_started_vllm and not args.no_manage_vllm and not args.keep_vllm:
            summary_doc["vllm_stopped"] = _stop_vllm(args.container_name)
        if args.baseline == "comem":
            summary_doc["final_gpu"] = _gpu_snapshot(args.gpu_id)
        summary_doc["finished_at"] = _ts()
        _save_summary()
        _log(f"Finished smoke run ({summary_doc['status']}). Summary written to {summary_path}")

    return 0 if summary_doc.get("all_tasks_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
