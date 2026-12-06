"""Write GRPO metrics to TensorBoard during training or from saved run logs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def open_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError("Install TensorBoard in the GRPO environment to write event logs") from exc
    log_dir.mkdir(parents=True, exist_ok=False)
    return SummaryWriter(log_dir=str(log_dir))


def _is_scalar(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def add_scalars(writer: Any, prefix: str, metrics: Mapping[str, Any], step: int) -> None:
    for name, value in metrics.items():
        if _is_scalar(value):
            writer.add_scalar(f"{prefix}/{name}", value, step)


def add_rollout_scalars(
    writer: Any,
    group: dict[str, Any],
    step: int,
    audit: Sequence[dict[str, Any]] = (),
    *,
    prompt_tokens: int | None = None,
) -> None:
    rewards = group["rewards"]
    add_scalars(writer, "rollout", {
        "group_size": len(rewards),
        "reward_mean": mean(rewards),
        "reward_variance": group["reward_variance"],
        "zero_reward_variance": int(group["reward_variance"] == 0),
        "distinct_completions": group["distinct_completions"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens_mean": mean(group["completion_tokens"]),
        "truncated_fraction": 1 - mean(group["completion_ended"]),
        "reward_elapsed_s": group["reward_elapsed_s"],
    }, step)
    if audit:
        scored = [row for row in audit if row["status"] == "scored"]
        office = {
            "scored_fraction": len(scored) / len(audit),
            "rejected_summary_fraction": sum(row["status"] == "rejected_summary" for row in audit) / len(audit),
        }
        for field in ("reward", "official_reward", "binary_reward", "actor_latency_ms", "actor_prompt_tokens",
                      "actor_completion_tokens"):
            values = [row.get(field) for row in scored]
            if values and all(_is_scalar(value) for value in values):
                office[f"scored_{field}_mean"] = mean(values)
        stop_references = [row for row in audit if row.get("reference_finish_reason") == "stop"]
        if stop_references:
            office["stop_rate_on_stop_reference"] = mean(
                row.get("actor_finish_reason") == "stop" and row.get("mode_match") is True
                and row["status"] == "scored"
                for row in stop_references
            )
        add_scalars(writer, "office", office, step)


def _trainer_history(run_dir: Path) -> list[dict[str, Any]]:
    paths = [run_dir / "trainer_state.json", *run_dir.glob("checkpoint-*/trainer_state.json")]
    states = [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.is_file()]
    if not states:
        return []
    return max(states, key=lambda state: state["global_step"])["log_history"]


def _evaluation_scalars(evaluation_path: Path) -> dict[str, float]:
    result = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if result["status"] != "complete":
        raise ValueError("The closed-loop comparison must be complete")
    scalars = {}
    for field in ("reward", "actor_calls", "actor_prompt_tokens", "agent_wall_ms"):
        row = result["all_tasks"].get(field, {})
        for arm in ("g4", "g4_grpo"):
            value = row.get(arm)
            if _is_scalar(value):
                scalars[f"{field}/{arm}"] = value
    return scalars


def export_run(run_dir: Path, log_dir: Path, evaluation_path: Path | None = None) -> tuple[int, int]:
    """Use the single-boundary-per-step order and the complete candidate audit."""
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    audit_path = run_dir / "office_rewards.jsonl"
    audit = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()
             if line.strip()] if audit_path.is_file() else []
    history = _trainer_history(run_dir)
    groups = metrics["groups"]
    evaluation = _evaluation_scalars(evaluation_path) if evaluation_path is not None else {}

    with open_writer(log_dir) as writer:
        cursor = 0
        for step, group in enumerate(groups, start=1):
            group_audit = []
            if audit:
                next_cursor = cursor + len(group["rewards"])
                group_audit = audit[cursor:next_cursor]
                if len(group_audit) != len(group["rewards"]) or any(
                    row["example_id"] != group["example_id"] for row in group_audit
                ):
                    raise ValueError(f"Candidate audit does not match rollout group {step}")
                cursor = next_cursor
            prompt_tokens = metrics.get("prompt_lengths", {}).get(group["example_id"])
            add_rollout_scalars(writer, group, step, group_audit, prompt_tokens=prompt_tokens)
        for entry in history:
            step = entry["step"]
            scalars = {key: value for key, value in entry.items() if key != "step"}
            add_scalars(writer, "train", scalars, step)
        add_scalars(writer, "evaluation", evaluation, len(groups))
    return len(groups), sum("loss" in entry for entry in history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True, help="New directory for TensorBoard events")
    parser.add_argument("--evaluation", type=Path, help="Optional completed closed-loop comparison JSON")
    args = parser.parse_args()
    groups, optimizer_steps = export_run(args.run_dir, args.log_dir, args.evaluation)
    print(f"Exported {groups} rollout groups and {optimizer_steps} optimizer log entries to {args.log_dir}")


if __name__ == "__main__":
    main()
