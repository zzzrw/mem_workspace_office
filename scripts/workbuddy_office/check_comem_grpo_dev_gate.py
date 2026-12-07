"""Apply the Stage 3.5 dev gate to completed G0 and GRPO Office smoke summaries."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any

from scripts.workbuddy_office.build_comem_sft_dataset import PROMPT_VERSION, atomic_write_json
from scripts.workbuddy_office.comem_grpo_reward import FROZEN_ACTOR
from scripts.workbuddy_office.run_comem_smoke import DEFAULT_TASKS


MAX_MEAN_REWARD_DROP = Decimal("0.05")
ACTOR_FIELDS = ("actor_model", "upstream_url", "api_key_env")
GRPO_CONFIG = {
    "baseline": "comem",
    "prompt_version": PROMPT_VERSION,
    "comem_k": 6,
    "per_result_char_cap": 12000,
    "max_tokens": 2048,
    "disable_thinking": True,
    "include_covered_steps": True,
}


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _config_matches(config: dict[str, Any], expected: dict[str, Any]) -> bool:
    return all(type(config.get(key)) is type(value) and config[key] == value for key, value in expected.items())


def _completed(summary: dict[str, Any]) -> bool:
    finished_at = summary.get("finished_at")
    return (
        summary.get("status") == "completed"
        and isinstance(finished_at, str) and bool(finished_at.strip())
        and summary.get("all_tasks_ok") is True
    )


def _exact_task_set(config: dict[str, Any], tasks: dict[str, Any]) -> bool:
    requested = config.get("tasks")
    return (
        isinstance(requested, list)
        and len(requested) == len(DEFAULT_TASKS)
        and all(isinstance(task_id, str) for task_id in requested)
        and set(requested) == set(tasks) == set(DEFAULT_TASKS)
    )


def _reward(value: Any) -> Decimal | None:
    if type(value) not in (int, float, Decimal):
        return None
    reward = Decimal(str(value))
    return reward if reward.is_finite() and math.isfinite(float(reward)) else None


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _trial(task_id: str, record: dict[str, Any], reward: Decimal | None) -> dict[str, Any]:
    status = record.get("status")
    return {
        "runner_status": status if isinstance(status, str) else None,
        "completed": record.get("task_id") == task_id and status == "ok",
        "normal_termination": record.get("normal_termination") is True,
        "reward": float(reward) if reward is not None else None,
    }


def evaluate(g0: dict[str, Any], grpo: dict[str, Any]) -> dict[str, Any]:
    g0_config, grpo_config = (_object(summary.get("config")) for summary in (g0, grpo))
    g0_tasks, grpo_tasks = (_object(summary.get("tasks")) for summary in (g0, grpo))
    rows, drops = {}, []
    for task_id in DEFAULT_TASKS:
        g0_record, grpo_record = (_object(tasks.get(task_id)) for tasks in (g0_tasks, grpo_tasks))
        g0_reward, grpo_reward = (_reward(record.get("reward")) for record in (g0_record, grpo_record))
        g0_trial = _trial(task_id, g0_record, g0_reward)
        grpo_trial = _trial(task_id, grpo_record, grpo_reward)
        grpo_trial.update(
            length_rejections=_count(_object(grpo_record.get("rejection_counts")).get("length")),
            memory_failures=_count(grpo_record.get("memory_failure_count")),
        )
        drop = None
        if g0_reward is not None and grpo_reward is not None:
            difference = g0_reward - grpo_reward
            if math.isfinite(float(difference)):
                drops.append(difference)
                drop = float(difference)
        rows[task_id] = {"g0": g0_trial, "grpo": grpo_trial, "reward_drop": drop}

    mean_drop = sum(drops) / len(DEFAULT_TASKS) if len(drops) == len(DEFAULT_TASKS) else None
    checks = {
        "g0_completed": _completed(g0) and all(row["g0"]["completed"] for row in rows.values()),
        "grpo_completed": _completed(grpo) and all(row["grpo"]["completed"] for row in rows.values()),
        "exact_dev_tasks": _exact_task_set(g0_config, g0_tasks) and _exact_task_set(grpo_config, grpo_tasks),
        "frozen_actor": all(tuple(config.get(key) for key in ACTOR_FIELDS) == FROZEN_ACTOR
                            for config in (g0_config, grpo_config)),
        "baseline_configs": _config_matches(g0_config, {"baseline": "full"})
                            and _config_matches(grpo_config, GRPO_CONFIG),
        "g0_normal_termination": all(row["g0"]["normal_termination"] for row in rows.values()),
        "grpo_normal_termination": all(row["grpo"]["normal_termination"] for row in rows.values()),
        "grpo_zero_length_rejections": all(row["grpo"]["length_rejections"] == 0 for row in rows.values()),
        "grpo_zero_memory_failures": all(row["grpo"]["memory_failures"] == 0 for row in rows.values()),
        "finite_rewards": len(drops) == len(DEFAULT_TASKS),
        "mean_reward_drop_at_most_0_05": mean_drop is not None and mean_drop <= MAX_MEAN_REWARD_DROP,
    }
    return {
        "stage": "3.5",
        "split": "dev-regression",
        "decision": "PASS" if all(checks.values()) else "FAIL",
        "mean_reward_drop": float(mean_drop) if mean_drop is not None else None,
        "max_mean_reward_drop": float(MAX_MEAN_REWARD_DROP),
        "checks": checks,
        "tasks": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("g0_summary", type=Path)
    parser.add_argument("grpo_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.g0_summary.resolve(), args.grpo_summary.resolve()):
        parser.error("output must be separate from the input summaries")

    summaries, errors = {}, {}
    for arm, path in (("g0", args.g0_summary), ("grpo", args.grpo_summary)):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
            if not isinstance(summary, dict):
                raise ValueError("summary must be a JSON object")
            summaries[arm] = summary
        except (OSError, ValueError) as exc:
            summaries[arm] = {}
            errors[arm] = str(exc)
    result = evaluate(summaries["g0"], summaries["grpo"])
    if errors:
        result["input_errors"] = errors
    atomic_write_json(args.output, result)
    failed = [name for name, passed in result["checks"].items() if not passed]
    print(f"Stage 3.5 {result['decision']} ({args.output})")
    if failed:
        print("Failed checks: " + ", ".join(failed))
    return int(result["decision"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
