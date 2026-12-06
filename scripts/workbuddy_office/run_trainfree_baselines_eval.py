#!/usr/bin/env python3
"""Paired multi-group evaluation runner for train-free WorkBuddy Office baselines.

Runs selected baseline groups (``full``, ``obs_masking``, ``acon``, ``acm``)
across Office tasks (default: ``dev-regression`` 4 tasks), aggregates per-task
and group-level metrics (reward, normal termination, KV-cache effective input
cost units, memory overhead, wall time), and writes ``summary.json`` and
``comparison.md`` under ``--run-dir``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
PYTHON = REPO / ".venv-office/bin/python"

DEV_REGRESSION_TASKS = [
    "analyst-forecast-extract-L3-018",
    "contract-extract-L3-014",
    "stock-fund-return-compare-L3-010",
    "fund-product-table-normalize-L3-017",
]

VAL_CLOSED_LOOP_TASKS = [
    "portfolio-valuation-limits-L4-009",
    "warranty-recovery-allocation-L5-033",
    "handbook-notice-insert-L3L4-030",
    "delivery-package-readonly-diff",
]

OFFICE_TASKS_REL_DIR = Path("upstream/workbuddy-bench/datasets/wb-bench-office-v1.0/tasks")
_STAGED_RUN_ID_RE = re.compile(r"^strict-single-[0-9a-f]+$")

DEFAULT_UPSTREAM_URL = (
    "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
)
DEFAULT_ACTOR_MODEL = "deepseek-v4.1-flash"
DEFAULT_API_KEY_ENV = "MAAS_API_KEY"

PRESET_GROUPS: dict[str, dict[str, Any]] = {
    "full": {
        "name": "full",
        "baseline": "full",
        "extra_args": [],
    },
    "obs_masking_m6": {
        "name": "obs_masking_m6",
        "baseline": "obs_masking",
        "extra_args": ["--obs-mask-window", "6"],
    },
    "obs_masking_m10": {
        "name": "obs_masking_m10",
        "baseline": "obs_masking",
        "extra_args": ["--obs-mask-window", "10"],
    },
    "acon_o4k_h16k_r2": {
        "name": "acon_o4k_h16k_r2",
        "baseline": "acon",
        "extra_args": [
            "--acon-obs-threshold", "4000",
            "--acon-hist-threshold", "16000",
            "--acon-keep-recent", "2",
        ],
    },
    "acon_o6k_h24k_r2": {
        "name": "acon_o6k_h24k_r2",
        "baseline": "acon",
        "extra_args": [
            "--acon-obs-threshold", "6000",
            "--acon-hist-threshold", "24000",
            "--acon-keep-recent", "2",
        ],
    },
    "acon_o10k_h24k_r2": {
        "name": "acon_o10k_h24k_r2",
        "baseline": "acon",
        "extra_args": [
            "--acon-obs-threshold", "10000",
            "--acon-hist-threshold", "24000",
            "--acon-keep-recent", "2",
        ],
    },
    "acon_o16k_h48k_r4": {
        "name": "acon_o16k_h48k_r4",
        "baseline": "acon",
        "extra_args": [
            "--acon-obs-threshold", "16000",
            "--acon-hist-threshold", "48000",
            "--acon-keep-recent", "4",
        ],
    },
    "acon_o3k_h12k_r2": {
        "name": "acon_o3k_h12k_r2",
        "baseline": "acon",
        "extra_args": [
            "--acon-obs-threshold", "3000",
            "--acon-hist-threshold", "12000",
            "--acon-keep-recent", "2",
        ],
    },
    "acm_h8_r2": {
        "name": "acm_h8_r2",
        "baseline": "acm",
        "extra_args": [
            "--acm-soft-hint-turns", "8",
            "--acm-keep-recent", "2",
            "--acm-max-virtual-rounds", "4",
        ],
    },
    "acm_h6_r2": {
        "name": "acm_h6_r2",
        "baseline": "acm",
        "extra_args": [
            "--acm-soft-hint-turns", "6",
            "--acm-keep-recent", "2",
            "--acm-max-virtual-rounds", "4",
        ],
    },
    "acm_h10_r2": {
        "name": "acm_h10_r2",
        "baseline": "acm",
        "extra_args": [
            "--acm-soft-hint-turns", "10",
            "--acm-keep-recent", "2",
            "--acm-max-virtual-rounds", "4",
        ],
    },
}

_VALID_GROUP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _ts() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_all_office_task_ids(
    repo_root: Path = REPO,
    *,
    val_first: bool = True,
) -> list[str]:
    """Load all 50 canonical Office task IDs, optionally placing ``val-closed-loop`` first."""
    tasks_dir = repo_root / OFFICE_TASKS_REL_DIR
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Office tasks directory not found: {tasks_dir}")
    all_ids = sorted(p.name for p in tasks_dir.iterdir() if p.is_dir())
    if len(all_ids) != 50:
        raise ValueError(f"expected 50 Office tasks in {tasks_dir}, found {len(all_ids)}")
    if not val_first:
        return all_ids
    val_set = set(VAL_CLOSED_LOOP_TASKS)
    missing_val = [tid for tid in VAL_CLOSED_LOOP_TASKS if tid not in set(all_ids)]
    if missing_val:
        raise ValueError(f"missing val-closed-loop tasks in {tasks_dir}: {missing_val}")
    return list(VAL_CLOSED_LOOP_TASKS) + [tid for tid in all_ids if tid not in val_set]


def trial_output_dir(run_dir: Path, group_name: str, task_id: str) -> Path:
    """Build an Office-owned strict-single trial output directory under ``run_dir``."""
    if not _VALID_GROUP_NAME_RE.fullmatch(group_name):
        raise ValueError(f"invalid group name: {group_name!r}")
    return run_dir / group_name / f"workbuddy-office-strict-single-{group_name}-{task_id}"


def resolve_groups(
    *,
    group_names: list[str] | None = None,
    groups_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve group definitions from preset names and/or a JSON file."""
    specs: list[dict[str, Any]] = []
    if groups_file is not None:
        raw = json.loads(groups_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("groups JSON file must contain a non-empty list")
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("each group entry in JSON must be an object")
            specs.append(item)
    if group_names:
        for name in group_names:
            if name not in PRESET_GROUPS:
                raise ValueError(f"unknown preset group {name!r}; available: {sorted(PRESET_GROUPS)}")
            specs.append(dict(PRESET_GROUPS[name]))
    if not specs:
        specs = [
            dict(PRESET_GROUPS["full"]),
            dict(PRESET_GROUPS["obs_masking_m6"]),
            dict(PRESET_GROUPS["acon_o16k_h48k_r4"]),
            dict(PRESET_GROUPS["acm_h8_r2"]),
        ]
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for spec in specs:
        name = spec.get("name")
        baseline = spec.get("baseline")
        extra_args = spec.get("extra_args", [])
        if not isinstance(name, str) or not _VALID_GROUP_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid group name: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate group name: {name!r}")
        if baseline not in {"full", "obs_masking", "acon", "acm"}:
            raise ValueError(f"unsupported baseline {baseline!r} in group {name!r}")
        if not isinstance(extra_args, list) or not all(isinstance(x, str) for x in extra_args):
            raise ValueError(f"extra_args must be a list of strings in group {name!r}")
        seen.add(name)
        validated.append({
            "name": name,
            "baseline": baseline,
            "extra_args": list(extra_args),
        })
    return validated


def build_trial_command(
    *,
    python_bin: Path,
    task_id: str,
    group: dict[str, Any],
    output_dir: Path,
    max_turns: int,
    agent_timeout_sec: float,
) -> list[str]:
    """Build the ``run_single_strict`` command for one (group, task) trial."""
    cmd = [
        str(python_bin),
        "-m",
        "scripts.workbuddy_office.run_single_strict",
        "--task-id",
        task_id,
    ]
    baseline = group["baseline"]
    if baseline != "full":
        cmd.extend(["--baseline", baseline])
    cmd.extend(group.get("extra_args", []))
    cmd.extend([
        "--max-turns",
        str(max_turns),
        "--agent-timeout-sec",
        str(agent_timeout_sec),
        "--output",
        str(output_dir),
    ])
    return cmd


def build_trial_env(
    base_env: dict[str, str],
    *,
    repo_root: Path,
    group: dict[str, Any],
    upstream_url: str,
    actor_model: str,
    api_key_env: str,
    memory_base_url: str | None = None,
    memory_model: str | None = None,
    memory_api_key: str | None = None,
) -> dict[str, str]:
    """Build the child process environment for one trial."""
    env = dict(base_env)
    env["PYTHONPATH"] = f"{repo_root}:{repo_root / 'src'}:{repo_root / 'upstream/workbuddy-bench/src'}"
    env["WB_OFFICE_UPSTREAM_URL"] = upstream_url
    env["WB_OFFICE_DEEPSEEK_MODEL"] = actor_model
    env["WB_OFFICE_API_KEY_ENV"] = api_key_env
    if group["baseline"] in {"acon", "acm"}:
        if not memory_base_url or not memory_model or not memory_api_key:
            raise RuntimeError(
                f"Group {group['name']!r} ({group['baseline']}) requires "
                "memory_base_url, memory_model, and memory_api_key"
            )
        env["WB_OFFICE_MEMORY_BASE_URL"] = memory_base_url
        env["WB_OFFICE_MEMORY_MODEL"] = memory_model
        env["WB_OFFICE_MEMORY_API_KEY"] = memory_api_key
        env.setdefault("WB_OFFICE_MEMORY_DISABLE_THINKING", "1")
    return env


def _peak_prompt_stats_from_audit(run_dir: Path) -> tuple[int, float]:
    """Compute (max_prompt_tokens, mean_prompt_tokens_per_call) from ``strict-audit.jsonl``."""
    audit_path = run_dir / "strict-audit.jsonl"
    if not audit_path.is_file():
        return 0, 0.0
    vals: list[int] = []
    try:
        for raw_line in audit_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("status") != "ok":
                continue
            pt = row.get("prompt_tokens")
            if isinstance(pt, int) and not isinstance(pt, bool):
                vals.append(pt)
    except OSError:
        return 0, 0.0
    if not vals:
        return 0, 0.0
    return max(vals), round(sum(vals) / len(vals), 1)


def extract_task_record(
    *,
    group_name: str,
    baseline: str,
    task_id: str,
    run_dir: Path,
    report: dict[str, Any],
    returncode: int = 0,
    timed_out: bool = False,
) -> dict[str, Any]:
    """Extract normalized per-task metrics from ``run_single_strict``'s ``report.json``."""
    scores = report.get("scores")
    first_score = scores[0] if isinstance(scores, list) and scores and isinstance(scores[0], dict) else {}
    reward = first_score.get("reward")
    actor_usage = report.get("actor_usage") if isinstance(report.get("actor_usage"), dict) else {}
    termination = report.get("termination_details") if isinstance(report.get("termination_details"), dict) else {}
    timing = report.get("timing") if isinstance(report.get("timing"), dict) else {}
    strict_audit = report.get("strict_audit") if isinstance(report.get("strict_audit"), dict) else {}
    docker_info = report.get("docker") if isinstance(report.get("docker"), dict) else {}
    mem = report.get("memory_metrics") if isinstance(report.get("memory_metrics"), dict) else {}

    prompt_tokens = int(actor_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(actor_usage.get("completion_tokens", 0) or 0)
    hit_tokens = int(actor_usage.get("cache_hit_tokens", 0) or 0)
    miss_tokens = int(actor_usage.get("cache_miss_tokens", 0) or 0)
    effective_cost_units = round(miss_tokens + 0.1 * hit_tokens, 2)

    actor_calls = termination.get("actor_calls")
    if actor_calls is None:
        actor_calls = actor_usage.get("ok_calls", 0)
    actor_calls = int(actor_calls or 0)

    max_prompt_tokens = actor_usage.get("max_prompt_tokens")
    mean_prompt_per_call = actor_usage.get("mean_prompt_tokens_per_call")
    if not isinstance(max_prompt_tokens, int) or isinstance(max_prompt_tokens, bool):
        audit_max, audit_mean = _peak_prompt_stats_from_audit(run_dir)
        max_prompt_tokens = audit_max
        if not isinstance(mean_prompt_per_call, (int, float)) or isinstance(mean_prompt_per_call, bool):
            mean_prompt_per_call = audit_mean
    elif not isinstance(mean_prompt_per_call, (int, float)) or isinstance(mean_prompt_per_call, bool):
        mean_prompt_per_call = round(prompt_tokens / actor_calls, 1) if actor_calls > 0 else 0.0

    return {
        "group": group_name,
        "baseline": baseline,
        "task_id": task_id,
        "category": report.get("category"),
        "actor_model": report.get("actor_model"),
        "upstream_url": report.get("upstream_url"),
        "run_dir": str(run_dir),
        "returncode": returncode,
        "timed_out": timed_out,
        "passed": bool(report.get("passed")),
        "scored": bool(report.get("scored")),
        "normal_termination": bool(report.get("normal_termination")),
        "actor_finish_reason": report.get("actor_finish_reason"),
        "harbor_exception": termination.get("harbor_exception"),
        "reward": float(reward) if isinstance(reward, (int, float)) else None,
        "tests_passed": first_score.get("tests_passed"),
        "tests_total": first_score.get("tests_total"),
        "strict_audit_passed": bool(strict_audit.get("all_strict")),
        "cleanup_passed": bool(docker_info.get("cleanup_passed")),
        "actor_calls": actor_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit_tokens": hit_tokens,
        "cache_miss_tokens": miss_tokens,
        "cache_hit_rate": actor_usage.get("cache_hit_rate"),
        "max_prompt_tokens": int(max_prompt_tokens),
        "mean_prompt_tokens_per_call": float(mean_prompt_per_call),
        "effective_input_cost_units": effective_cost_units,
        "completed_steps": mem.get("completed_steps"),
        "compression_count": int(mem.get("compression_count", 0) or 0),
        "obs_compression_count": int(mem.get("obs_compression_count", 0) or 0),
        "hist_compression_count": int(mem.get("hist_compression_count", 0) or 0),
        "manage_context_count": int(mem.get("manage_context_count", 0) or 0),
        "query_memory_count": int(mem.get("query_memory_count", 0) or 0),
        "archive_count": int(mem.get("archive_count", 0) or 0),
        "covered_turns": mem.get("covered_turns"),
        "rejected_count": int(mem.get("rejected_count", 0) or 0),
        "memory_prompt_tokens": int(mem.get("memory_prompt_tokens", 0) or 0),
        "memory_completion_tokens": int(mem.get("memory_completion_tokens", 0) or 0),
        "memory_latency_ms_total": int(mem.get("memory_latency_ms_total", 0) or 0),
        "memory_failure_count": int(mem.get("memory_failure_count", 0) or 0),
        "memory_metrics": mem or None,
        "actor_latency_ms_total": int(timing.get("actor_latency_ms_total", 0) or 0),
        "trial_wall_time_ms": int(timing.get("trial_wall_time_ms", 0) or 0),
        "error": report.get("error"),
    }


def _aggregate_category_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [r["reward"] for r in records if isinstance(r.get("reward"), (int, float))]
    total_prompt = sum(int(r.get("prompt_tokens", 0) or 0) for r in records)
    total_hit = sum(int(r.get("cache_hit_tokens", 0) or 0) for r in records)
    total_miss = sum(int(r.get("cache_miss_tokens", 0) or 0) for r in records)
    return {
        "tasks_total": len(records),
        "passed_count": sum(1 for r in records if r.get("passed")),
        "normal_termination_count": sum(1 for r in records if r.get("normal_termination")),
        "mean_reward": round(sum(rewards) / len(rewards), 5) if rewards else None,
        "weighted_cache_hit_rate": round(total_hit / total_prompt, 4) if total_prompt > 0 else None,
        "effective_input_cost_units": round(total_miss + 0.1 * total_hit, 2),
        "total_compression_count": sum(int(r.get("compression_count", 0) or 0) for r in records),
    }


def aggregate_group_metrics(task_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute group-level summary metrics from per-task records."""
    rewards = [r["reward"] for r in task_records if isinstance(r.get("reward"), (int, float))]
    total_prompt = sum(int(r.get("prompt_tokens", 0) or 0) for r in task_records)
    total_hit = sum(int(r.get("cache_hit_tokens", 0) or 0) for r in task_records)
    total_miss = sum(int(r.get("cache_miss_tokens", 0) or 0) for r in task_records)
    peaks = [int(r.get("max_prompt_tokens", 0) or 0) for r in task_records if int(r.get("max_prompt_tokens", 0) or 0) > 0]

    cat_buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in task_records:
        cat = str(rec.get("category") or "unknown")
        cat_buckets.setdefault(cat, []).append(rec)
    by_category = {cat: _aggregate_category_bucket(cat_buckets[cat]) for cat in sorted(cat_buckets)}

    return {
        "tasks_total": len(task_records),
        "passed_count": sum(1 for r in task_records if r.get("passed")),
        "scored_count": sum(1 for r in task_records if r.get("scored")),
        "normal_termination_count": sum(1 for r in task_records if r.get("normal_termination")),
        "mean_reward": round(sum(rewards) / len(rewards), 5) if rewards else None,
        "total_actor_calls": sum(int(r.get("actor_calls", 0) or 0) for r in task_records),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": sum(int(r.get("completion_tokens", 0) or 0) for r in task_records),
        "total_cache_hit_tokens": total_hit,
        "total_cache_miss_tokens": total_miss,
        "weighted_cache_hit_rate": round(total_hit / total_prompt, 4) if total_prompt > 0 else None,
        "max_prompt_tokens_across_tasks": max(peaks) if peaks else 0,
        "mean_peak_prompt_tokens": round(sum(peaks) / len(peaks), 1) if peaks else 0.0,
        "effective_input_cost_units": round(total_miss + 0.1 * total_hit, 2),
        "compressed_tasks_count": sum(1 for r in task_records if int(r.get("compression_count", 0) or 0) > 0),
        "total_compression_count": sum(int(r.get("compression_count", 0) or 0) for r in task_records),
        "total_obs_compression_count": sum(int(r.get("obs_compression_count", 0) or 0) for r in task_records),
        "total_hist_compression_count": sum(int(r.get("hist_compression_count", 0) or 0) for r in task_records),
        "total_manage_context_count": sum(int(r.get("manage_context_count", 0) or 0) for r in task_records),
        "total_query_memory_count": sum(int(r.get("query_memory_count", 0) or 0) for r in task_records),
        "total_rejected_count": sum(int(r.get("rejected_count", 0) or 0) for r in task_records),
        "total_memory_failure_count": sum(int(r.get("memory_failure_count", 0) or 0) for r in task_records),
        "total_memory_prompt_tokens": sum(int(r.get("memory_prompt_tokens", 0) or 0) for r in task_records),
        "total_memory_completion_tokens": sum(int(r.get("memory_completion_tokens", 0) or 0) for r in task_records),
        "total_actor_latency_ms": sum(int(r.get("actor_latency_ms_total", 0) or 0) for r in task_records),
        "total_memory_latency_ms": sum(int(r.get("memory_latency_ms_total", 0) or 0) for r in task_records),
        "total_wall_ms": sum(int(r.get("trial_wall_time_ms", 0) or 0) for r in task_records),
        "by_category": by_category,
    }


def render_comparison_markdown(summary: dict[str, Any]) -> str:
    """Render a human-readable Markdown comparison table from ``summary.json``."""
    lines = [
        f"# Train-Free Office Baselines Paired Evaluation ({summary.get('run_dir', '')})",
        "",
        f"- Actor: `{summary['config']['actor_model']}` | Memory: `{summary['config'].get('memory_model') or 'N/A'}`",
        f"- Tasks ({len(summary['config']['tasks'])}): {', '.join(summary['config']['tasks'])}",
        "",
        "## Group Summary",
        "",
        "| Group | Baseline | Passed | Normal | Mean Reward | Actor Calls | Prompt Tokens | Completion Tokens | Cache Hit | Eff. Cost Units | Peak Ctx (Max/Mean) | Compressed Tasks / Count | Mem Tokens (P/C) | Mem Latency (s) | Wall Time (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group_name, gdata in summary.get("groups", {}).items():
        agg = gdata.get("aggregate", {})
        hit = agg.get("weighted_cache_hit_rate")
        hit_s = f"{hit * 100:.1f}%" if isinstance(hit, float) else "—"
        mr = agg.get("mean_reward")
        mr_s = f"{mr:.5f}" if isinstance(mr, float) else "—"
        peak_max = int(agg.get("max_prompt_tokens_across_tasks", 0) or 0)
        peak_mean = float(agg.get("mean_peak_prompt_tokens", 0.0) or 0.0)
        mem_p = int(agg.get("total_memory_prompt_tokens", 0) or 0)
        mem_c = int(agg.get("total_memory_completion_tokens", 0) or 0)
        lines.append(
            f"| `{group_name}` | `{gdata.get('baseline')}` "
            f"| {agg.get('passed_count', 0)}/{agg.get('tasks_total', 0)} "
            f"| {agg.get('normal_termination_count', 0)}/{agg.get('tasks_total', 0)} "
            f"| {mr_s} "
            f"| {agg.get('total_actor_calls', 0)} "
            f"| {agg.get('total_prompt_tokens', 0):,} "
            f"| {agg.get('total_completion_tokens', 0):,} "
            f"| {hit_s} "
            f"| {agg.get('effective_input_cost_units', 0):,.1f} "
            f"| {peak_max:,} / {peak_mean:,.0f} "
            f"| {agg.get('compressed_tasks_count', 0)} / {agg.get('total_compression_count', 0)} "
            f"| {mem_p:,} / {mem_c:,} "
            f"| {agg.get('total_memory_latency_ms', 0) / 1000:.1f} "
            f"| {agg.get('total_wall_ms', 0) / 1000:.1f} |"
        )

    cat_rows_exist = any(
        isinstance((gdata.get("aggregate") or {}).get("by_category"), dict)
        and (gdata.get("aggregate") or {}).get("by_category")
        for gdata in summary.get("groups", {}).values()
    )
    if cat_rows_exist:
        lines.extend([
            "",
            "## Breakdown by Category",
            "",
            "| Group | Category | Tasks | Passed | Normal | Mean Reward | Cache Hit | Eff. Cost Units | Compressions |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for group_name, gdata in summary.get("groups", {}).items():
            by_cat = (gdata.get("aggregate") or {}).get("by_category") or {}
            for cat_name, bucket in by_cat.items():
                hit = bucket.get("weighted_cache_hit_rate")
                hit_s = f"{hit * 100:.1f}%" if isinstance(hit, float) else "—"
                mr = bucket.get("mean_reward")
                mr_s = f"{mr:.5f}" if isinstance(mr, float) else "—"
                lines.append(
                    f"| `{group_name}` | `{cat_name}` "
                    f"| {bucket.get('tasks_total', 0)} "
                    f"| {bucket.get('passed_count', 0)} "
                    f"| {bucket.get('normal_termination_count', 0)} "
                    f"| {mr_s} "
                    f"| {hit_s} "
                    f"| {bucket.get('effective_input_cost_units', 0):,.1f} "
                    f"| {bucket.get('total_compression_count', 0)} |"
                )

    lines.extend(["", "## Per-Task Details", ""])
    lines.append(
        "| Group | Task | Reward | Normal | Calls | Prompt Tokens | Cache Hit | Peak Ctx | Miss Tokens | Compression | Mem Lat (s) | Wall (s) |"
    )
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group_name, gdata in summary.get("groups", {}).items():
        for task_id in summary["config"]["tasks"]:
            t = (gdata.get("tasks") or {}).get(task_id)
            if not t:
                continue
            rw = f"{t['reward']:.4f}" if isinstance(t.get("reward"), (int, float)) else "—"
            thit = t.get("cache_hit_rate")
            thit_s = f"{thit * 100:.1f}%" if isinstance(thit, (int, float)) else "—"
            lines.append(
                f"| `{group_name}` | `{task_id}` | {rw} | {t.get('normal_termination')} "
                f"| {t.get('actor_calls', 0)} | {t.get('prompt_tokens', 0):,} "
                f"| {thit_s} | {int(t.get('max_prompt_tokens', 0) or 0):,} "
                f"| {t.get('cache_miss_tokens', 0):,} | {t.get('compression_count', 0)} "
                f"| {t.get('memory_latency_ms_total', 0) / 1000:.1f} | {t.get('trial_wall_time_ms', 0) / 1000:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree even if extracted files lack write permission."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return

    def _chmod_and_retry(func: Any, target: str, _exc: Any) -> None:
        target_path = Path(target)
        try:
            os.chmod(target_path.parent, stat.S_IRWXU)
        except OSError:
            pass
        try:
            os.chmod(target_path, stat.S_IRWXU)
        except OSError:
            pass
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_chmod_and_retry)
    else:
        shutil.rmtree(path, onerror=_chmod_and_retry)


def cleanup_trial_ephemeral_artifacts(trial_dir: Path, repo_root: Path) -> dict[str, Any]:
    """Delete large reconstructible harness export artifacts after a trial completes.

    Deletes ONLY ``harness-rootfs.tar``, ``harness-root/``, and the trial's staged
    dataset copy under ``upstream/workbuddy-bench/.workspace/tmp/staged/<run_id>``
    (when ``run-metadata.json`` has a valid ``strict-single-<hex>`` ``run_id``).
    All audits, trajectories, scores, logs, and ACM archives are preserved.
    """
    removed: list[str] = []
    tar_path = trial_dir / "harness-rootfs.tar"
    if tar_path.is_file() or tar_path.is_symlink():
        tar_path.unlink()
        removed.append(str(tar_path))

    harness_root = trial_dir / "harness-root"
    if harness_root.is_dir() and not harness_root.is_symlink():
        _safe_rmtree(harness_root)
        removed.append(str(harness_root))

    meta_path = trial_dir / "run-metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        run_id = meta.get("run_id") if isinstance(meta, dict) else None
        if isinstance(run_id, str) and _STAGED_RUN_ID_RE.fullmatch(run_id):
            staged_root = (repo_root / "upstream/workbuddy-bench/.workspace/tmp/staged").resolve()
            candidate = (staged_root / run_id).resolve()
            if candidate.is_dir() and candidate.parent == staged_root:
                _safe_rmtree(candidate)
                removed.append(str(candidate))
    return {"removed": removed}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(text)
        tmp.flush()
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def _is_reusable_report(report: dict[str, Any]) -> bool:
    return bool(
        report.get("passed")
        and report.get("scored")
        and (report.get("strict_audit") or {}).get("all_strict")
    )


def _run_one_trial(
    *,
    python_bin: Path,
    repo_root: Path,
    run_dir: Path,
    group: dict[str, Any],
    task_id: str,
    max_turns: int,
    agent_timeout_sec: float,
    trial_timeout_sec: float,
    upstream_url: str,
    actor_model: str,
    api_key_env: str,
    memory_base_url: str | None,
    memory_model: str | None,
    memory_api_key: str | None,
    resume: bool,
    archive_dir: Path | None = None,
    cleanup_harness_export: bool = False,
) -> dict[str, Any]:
    staging_trial_dir = trial_output_dir(run_dir, group["name"], task_id)
    archive_trial_dir = trial_output_dir(archive_dir, group["name"], task_id) if archive_dir is not None else None

    if resume:
        candidates = (
            [archive_trial_dir, staging_trial_dir]
            if archive_trial_dir is not None
            else [staging_trial_dir]
        )
        for cand in candidates:
            if cand is None:
                continue
            cand_report_path = cand / "report.json"
            if cand_report_path.is_file():
                try:
                    existing = json.loads(cand_report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    existing = None
                if isinstance(existing, dict) and _is_reusable_report(existing):
                    _log(f"[{group['name']} | {task_id}] reusing existing passed/scored report -> {cand}")
                    return extract_task_record(
                        group_name=group["name"],
                        baseline=group["baseline"],
                        task_id=task_id,
                        run_dir=cand,
                        report=existing,
                    )

    if staging_trial_dir.exists():
        if resume:
            cleanup_trial_ephemeral_artifacts(staging_trial_dir, repo_root)
            _safe_rmtree(staging_trial_dir)
        elif any(staging_trial_dir.iterdir()):
            raise RuntimeError(f"Refusing to reuse non-empty trial directory without --resume: {staging_trial_dir}")
    staging_trial_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_trial_command(
        python_bin=python_bin,
        task_id=task_id,
        group=group,
        output_dir=staging_trial_dir,
        max_turns=max_turns,
        agent_timeout_sec=agent_timeout_sec,
    )
    env = build_trial_env(
        os.environ,
        repo_root=repo_root,
        group=group,
        upstream_url=upstream_url,
        actor_model=actor_model,
        api_key_env=api_key_env,
        memory_base_url=memory_base_url,
        memory_model=memory_model,
        memory_api_key=memory_api_key,
    )
    staging_log_path = run_dir / group["name"] / f"{task_id}.runner.log"
    staging_log_path.parent.mkdir(parents=True, exist_ok=True)
    _log(f"[{group['name']} | {task_id}] starting -> {staging_trial_dir}")
    started = time.monotonic()
    timed_out = False
    returncode = 0
    with staging_log_path.open("wb") as log_stream:
        try:
            proc = subprocess.run(
                cmd,
                cwd=repo_root,
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                timeout=trial_timeout_sec,
            )
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = -1
    wall_ms = int((time.monotonic() - started) * 1000)

    report_path = staging_trial_dir / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {
            "passed": False,
            "scored": False,
            "normal_termination": False,
            "error": f"missing report.json (returncode={returncode}, timed_out={timed_out})",
            "timing": {"trial_wall_time_ms": wall_ms},
        }

    if cleanup_harness_export:
        cleanup_trial_ephemeral_artifacts(staging_trial_dir, repo_root)

    final_dir = staging_trial_dir
    if archive_trial_dir is not None:
        archive_trial_dir.parent.mkdir(parents=True, exist_ok=True)
        if archive_trial_dir.exists():
            _safe_rmtree(archive_trial_dir)
        shutil.move(str(staging_trial_dir), str(archive_trial_dir))
        if staging_log_path.is_file():
            archive_log_path = archive_dir / group["name"] / f"{task_id}.runner.log"
            if archive_log_path.exists():
                archive_log_path.unlink()
            shutil.move(str(staging_log_path), str(archive_log_path))
        final_dir = archive_trial_dir

    record = extract_task_record(
        group_name=group["name"],
        baseline=group["baseline"],
        task_id=task_id,
        run_dir=final_dir,
        report=report,
        returncode=returncode,
        timed_out=timed_out,
    )
    _log(
        f"[{group['name']} | {task_id}] done: passed={record['passed']} "
        f"normal={record['normal_termination']} reward={record['reward']} "
        f"calls={record['actor_calls']} comp={record['compression_count']} "
        f"wall={record['trial_wall_time_ms'] / 1000:.1f}s"
    )
    return record


def merge_run_summaries(summary_paths: list[Path], output_dir: Path) -> dict[str, Any]:
    """Merge multiple group-level ``summary.json`` files into one unified summary & report."""
    if not summary_paths:
        raise ValueError("at least one summary.json path is required")
    loaded: list[dict[str, Any]] = []
    for path in summary_paths:
        if not path.is_file():
            raise FileNotFoundError(f"summary.json not found: {path}")
        loaded.append(json.loads(path.read_text(encoding="utf-8")))

    ordered_tasks: list[str] = []
    seen_tasks: set[str] = set()
    merged_groups: dict[str, Any] = {}
    merged_group_configs: list[dict[str, Any]] = []
    started_times: list[str] = []
    finished_times: list[str] = []
    all_completed = True

    first_cfg = loaded[0].get("config") if isinstance(loaded[0].get("config"), dict) else {}
    memory_base_url = None
    memory_model = None
    for s in loaded:
        cfg = s.get("config") if isinstance(s.get("config"), dict) else {}
        if memory_base_url is None and cfg.get("memory_base_url"):
            memory_base_url = cfg.get("memory_base_url")
        if memory_model is None and cfg.get("memory_model"):
            memory_model = cfg.get("memory_model")
        for tid in cfg.get("tasks") or []:
            if tid not in seen_tasks:
                seen_tasks.add(tid)
                ordered_tasks.append(tid)
        if s.get("started_at"):
            started_times.append(str(s["started_at"]))
        if s.get("status") != "completed":
            all_completed = False
        elif s.get("finished_at"):
            finished_times.append(str(s["finished_at"]))
        for gname, gdata in (s.get("groups") or {}).items():
            if gname in merged_groups:
                raise ValueError(f"duplicate group {gname!r} while merging summaries")
            merged_groups[gname] = gdata
            merged_group_configs.append({
                "name": gname,
                "baseline": gdata.get("baseline"),
                "extra_args": gdata.get("extra_args", []),
            })

    out_resolved = output_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {
        "run_dir": str(out_resolved),
        "started_at": min(started_times) if started_times else _ts(),
        "finished_at": max(finished_times) if (all_completed and finished_times) else None,
        "status": "completed" if all_completed else "running",
        "merged_from": [str(p.resolve()) for p in summary_paths],
        "config": {
            "tasks": ordered_tasks,
            "concurrency": first_cfg.get("concurrency"),
            "max_turns": first_cfg.get("max_turns"),
            "agent_timeout_sec": first_cfg.get("agent_timeout_sec"),
            "trial_timeout_sec": first_cfg.get("trial_timeout_sec"),
            "upstream_url": first_cfg.get("upstream_url"),
            "actor_model": first_cfg.get("actor_model"),
            "api_key_env": first_cfg.get("api_key_env"),
            "memory_base_url": memory_base_url,
            "memory_model": memory_model,
            "groups": merged_group_configs,
        },
        "groups": merged_groups,
    }
    _atomic_write_text(out_resolved / "summary.json", json.dumps(merged, indent=2) + "\n")
    _atomic_write_text(out_resolved / "comparison.md", render_comparison_markdown(merged))
    return merged


def _merge_group_configs(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in existing:
        name = item.get("name")
        if isinstance(name, str) and name:
            by_name[name] = dict(item)
            order.append(name)
    for item in incoming:
        name = item["name"]
        if name not in by_name:
            order.append(name)
        by_name[name] = dict(item)
    return [by_name[n] for n in order]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument(
        "--cleanup-harness-export",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Remove harness-rootfs.tar, harness-root/, and staged dataset copy after each trial (default: True with --archive-dir).",
    )
    parser.add_argument("--groups", nargs="+", help="Preset group names")
    parser.add_argument("--groups-json", type=Path, help="JSON file defining groups")
    parser.add_argument("--tasks", nargs="+", default=list(DEV_REGRESSION_TASKS))
    parser.add_argument("--all-office-tasks", action="store_true", help="Evaluate all 50 canonical Office tasks (val-closed-loop first).")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--agent-timeout-sec", type=float, default=600.0)
    parser.add_argument("--trial-timeout-sec", type=float, default=720.0)
    parser.add_argument("--upstream-url", default=os.environ.get("WB_OFFICE_UPSTREAM_URL", DEFAULT_UPSTREAM_URL))
    parser.add_argument("--actor-model", default=os.environ.get("WB_OFFICE_DEEPSEEK_MODEL", DEFAULT_ACTOR_MODEL))
    parser.add_argument("--api-key-env", default=os.environ.get("WB_OFFICE_API_KEY_ENV", DEFAULT_API_KEY_ENV))
    parser.add_argument("--memory-base-url", default=os.environ.get("WB_OFFICE_MEMORY_BASE_URL"))
    parser.add_argument("--memory-model", default=os.environ.get("WB_OFFICE_MEMORY_MODEL"))
    parser.add_argument("--memory-api-key", default=os.environ.get("WB_OFFICE_MEMORY_API_KEY"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge-summaries", nargs="+", type=Path, help="Merge multiple summary.json files into one unified summary & comparison report.")
    parser.add_argument("--merge-output", type=Path, help="Destination directory for --merge-summaries.")
    args = parser.parse_args(argv)

    if args.merge_summaries:
        if args.merge_output is None:
            parser.error("--merge-output is required when --merge-summaries is set")
        merged = merge_run_summaries(args.merge_summaries, args.merge_output)
        _log(f"Merged {len(args.merge_summaries)} summaries -> {Path(merged['run_dir']) / 'summary.json'}")
        return 0

    if args.run_dir is None:
        parser.error("--run-dir is required")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")

    tasks = load_all_office_task_ids(REPO, val_first=True) if args.all_office_tasks else list(args.tasks)
    groups = resolve_groups(group_names=args.groups, groups_file=args.groups_json)
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to((REPO / "runs").resolve()):
        raise ValueError(f"--run-dir must be inside {REPO / 'runs'}: {run_dir}")

    archive_dir = args.archive_dir.resolve() if args.archive_dir is not None else None
    cleanup_harness_export = (
        (archive_dir is not None)
        if args.cleanup_harness_export is None
        else bool(args.cleanup_harness_export)
    )

    if args.dry_run:
        plan = {
            "run_dir": str(run_dir),
            "archive_dir": str(archive_dir) if archive_dir is not None else None,
            "cleanup_harness_export": cleanup_harness_export,
            "tasks": tasks,
            "concurrency": args.concurrency,
            "groups": [
                {
                    **g,
                    "commands": [
                        build_trial_command(
                            python_bin=PYTHON,
                            task_id=task_id,
                            group=g,
                            output_dir=trial_output_dir(run_dir, g["name"], task_id),
                            max_turns=args.max_turns,
                            agent_timeout_sec=args.agent_timeout_sec,
                        )
                        for task_id in tasks
                    ],
                }
                for g in groups
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    output_root = archive_dir if archive_dir is not None else run_dir
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    comparison_path = output_root / "comparison.md"
    lock = threading.Lock()

    if args.resume and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["run_dir"] = str(output_root)
        summary["status"] = "running"
        summary["finished_at"] = None
        cfg = summary.setdefault("config", {})
        cfg["concurrency"] = args.concurrency
        cfg["max_turns"] = args.max_turns
        cfg["agent_timeout_sec"] = args.agent_timeout_sec
        cfg["trial_timeout_sec"] = args.trial_timeout_sec
        cfg["upstream_url"] = args.upstream_url
        cfg["actor_model"] = args.actor_model
        cfg["api_key_env"] = args.api_key_env
        if archive_dir is not None:
            cfg["archive_dir"] = str(archive_dir)
        if args.memory_base_url is not None:
            cfg["memory_base_url"] = args.memory_base_url
        if args.memory_model is not None:
            cfg["memory_model"] = args.memory_model
        cfg["groups"] = _merge_group_configs(cfg.get("groups") or [], groups)
    else:
        summary = {
            "run_dir": str(output_root),
            "staging_dir": str(run_dir) if archive_dir is not None else None,
            "started_at": _ts(),
            "finished_at": None,
            "status": "running",
            "config": {
                "tasks": list(tasks),
                "concurrency": args.concurrency,
                "max_turns": args.max_turns,
                "agent_timeout_sec": args.agent_timeout_sec,
                "trial_timeout_sec": args.trial_timeout_sec,
                "upstream_url": args.upstream_url,
                "actor_model": args.actor_model,
                "api_key_env": args.api_key_env,
                "memory_base_url": args.memory_base_url,
                "memory_model": args.memory_model,
                "archive_dir": str(archive_dir) if archive_dir is not None else None,
                "cleanup_harness_export": cleanup_harness_export,
                "groups": groups,
            },
            "groups": {},
        }

    def _flush_summary() -> None:
        summary["config"]["tasks"] = list(tasks)
        _atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
        _atomic_write_text(comparison_path, render_comparison_markdown(summary))

    for group in groups:
        gname = group["name"]
        group_entry = summary["groups"].setdefault(gname, {
            "name": gname,
            "baseline": group["baseline"],
            "extra_args": group["extra_args"],
            "tasks": {},
            "aggregate": {},
        })
        (run_dir / gname).mkdir(parents=True, exist_ok=True)
        if archive_dir is not None:
            (archive_dir / gname).mkdir(parents=True, exist_ok=True)
        with lock:
            _flush_summary()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            future_map = {
                pool.submit(
                    _run_one_trial,
                    python_bin=PYTHON,
                    repo_root=REPO,
                    run_dir=run_dir,
                    group=group,
                    task_id=task_id,
                    max_turns=args.max_turns,
                    agent_timeout_sec=args.agent_timeout_sec,
                    trial_timeout_sec=args.trial_timeout_sec,
                    upstream_url=args.upstream_url,
                    actor_model=args.actor_model,
                    api_key_env=args.api_key_env,
                    memory_base_url=args.memory_base_url,
                    memory_model=args.memory_model,
                    memory_api_key=args.memory_api_key,
                    resume=args.resume,
                    archive_dir=archive_dir,
                    cleanup_harness_export=cleanup_harness_export,
                ): task_id
                for task_id in tasks
            }
            for future in concurrent.futures.as_completed(future_map):
                task_id = future_map[future]
                record = future.result()
                with lock:
                    group_entry["tasks"][task_id] = record
                    ordered = [
                        group_entry["tasks"][tid]
                        for tid in tasks
                        if tid in group_entry["tasks"]
                    ]
                    group_entry["aggregate"] = aggregate_group_metrics(ordered)
                    _flush_summary()

    with lock:
        summary["status"] = "completed"
        summary["finished_at"] = _ts()
        _flush_summary()
    _log(f"Evaluation completed. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
