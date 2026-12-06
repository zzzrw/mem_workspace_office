"""Unit tests for scripts.workbuddy_office.analyze_group_sampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.workbuddy_office import analyze_group_sampling as mod


def _make_scored_row(
    *,
    example_index: int,
    sample_index: int,
    example_id: str,
    reference_finish_reason: str = "tool_calls",
    valid_summary: bool = True,
    rejection_reason: str | None = None,
    adapted_reward: float = 0.0,
    official_reward: float = 0.0,
    binary_reward: float = 0.0,
    actor_finish_reason: str | None = "tool_calls",
    actor_tool_calls: list[dict[str, Any]] | None = None,
    summary_sha256: str | None = None,
    gen_prompt_tokens: int = 1000,
    gen_completion_tokens: int = 500,
    actor_prompt_tokens: int = 2000,
    actor_completion_tokens: int = 100,
) -> dict[str, Any]:
    if not valid_summary:
        status = "rejected_summary"
        actor_message = None
        actor_usage = None
        actor_finish_reason = None
        latency = None
    else:
        status = "scored"
        calls = actor_tool_calls if actor_tool_calls is not None else (
            []
            if actor_finish_reason == "stop"
            else [{"id": f"call_{sample_index}", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]
        )
        actor_message = {"role": "assistant", "content": "done" if actor_finish_reason == "stop" else "", "tool_calls": calls}
        actor_usage = {
            "prompt_tokens": actor_prompt_tokens,
            "completion_tokens": actor_completion_tokens,
            "total_tokens": actor_prompt_tokens + actor_completion_tokens,
        }
        latency = 420
    return {
        "example_index": example_index,
        "sample_index": sample_index,
        "example_id": example_id,
        "task_id": example_id.split("::", 1)[0],
        "boundary_seq": 32 if reference_finish_reason == "stop" else 14,
        "covered_turns": 24 if reference_finish_reason == "stop" else 6,
        "reference_finish_reason": reference_finish_reason,
        "prompt_tokens_dataset": gen_prompt_tokens,
        "generator_prompt_tokens": gen_prompt_tokens,
        "generator_completion_tokens": gen_completion_tokens,
        "summary_sha256": summary_sha256 or f"sha-{example_id}-{sample_index}",
        "valid_summary": valid_summary,
        "rejection_reason": rejection_reason,
        "status": status,
        "adapted_reward": adapted_reward,
        "official_reward": official_reward,
        "binary_reward": binary_reward,
        "action_match": binary_reward > 0.0,
        "mode_match": actor_finish_reason == reference_finish_reason if valid_summary else False,
        "tools_match": binary_reward > 0.0,
        "path_match": binary_reward > 0.0,
        "bash_match": binary_reward > 0.0,
        "actor_message": actor_message,
        "actor_finish_reason": actor_finish_reason,
        "actor_usage": actor_usage,
        "actor_latency_ms": latency,
        "scorer_git_sha": "abc123",
        "scorer_file_sha256": "def456",
    }


def test_validate_summary_completion_rules() -> None:
    summary, valid, reason = mod.validate_summary_completion("## Progress\n- Step 1 done.\n", "stop")
    assert valid is True
    assert reason is None
    assert "Step 1 done." in summary

    _, valid_len, reason_len = mod.validate_summary_completion("## Progress\n- Truncated", "length")
    assert valid_len is False
    assert reason_len == "length"

    _, valid_empty, reason_empty = mod.validate_summary_completion("   \n\t  ", "stop")
    assert valid_empty is False
    assert reason_empty == "empty"

    _, valid_frame, reason_frame = mod.validate_summary_completion("<summary>bad</summary>", "stop")
    assert valid_frame is False
    assert reason_frame == "summary_frame"

    _, valid_chat, reason_chat = mod.validate_summary_completion("ok <|im_end|>", "stop")
    assert valid_chat is False
    assert reason_chat == "summary_frame"


def test_split_examples_across_endpoints_11_prefixes() -> None:
    examples = [{"example_id": f"ex-{i}", "prompt_tokens": 10000 + i * 1000} for i in range(11)]
    endpoints = ["http://127.0.0.1:8136", "http://127.0.0.1:8137"]
    buckets = mod.split_examples_across_endpoints(examples, endpoints)
    assert len(buckets[endpoints[0]]) == 5
    assert len(buckets[endpoints[1]]) == 6
    assigned_indices = sorted(idx for rows in buckets.values() for idx, _ in rows)
    assert assigned_indices == list(range(11))

    with pytest.raises(ValueError):
        mod.split_examples_across_endpoints(examples, [])


def test_resample_boundary_zero_variance_and_exact_population() -> None:
    rows = [
        _make_scored_row(
            example_index=0,
            sample_index=i,
            example_id="crypto::seq14",
            adapted_reward=0.0,
            official_reward=0.0,
            binary_reward=0.0,
        )
        for i in range(16)
    ]
    g4 = mod.resample_boundary(rows, group_size=4, n_draws=500, seed=42)
    g16 = mod.resample_boundary(rows, group_size=16, n_draws=500, seed=42)
    assert g4["zero_variance_rate"] == 1.0
    assert g4["mean_reward_spread"] == 0.0
    assert g4["best_candidate_coverage"] == 1.0
    assert g16["exact_population"] is True
    assert g16["n_draws"] == 1
    assert g16["zero_variance_rate"] == 1.0

    with pytest.raises(ValueError):
        mod.resample_boundary(rows, group_size=17)


def test_resample_boundary_stop_emergence_and_monotonicity() -> None:
    # 2 valid stop completions out of 16 on a stop boundary.
    rows = []
    for i in range(16):
        is_stop = i < 2
        rows.append(
            _make_scored_row(
                example_index=1,
                sample_index=i,
                example_id="html-report-quadrant-ppt::0715f215::seq32::cov24",
                reference_finish_reason="stop",
                adapted_reward=10.0 if is_stop else 0.0,
                official_reward=10.0 if is_stop else 0.0,
                binary_reward=1.0 if is_stop else 0.0,
                actor_finish_reason="stop" if is_stop else "tool_calls",
            )
        )

    r4 = mod.resample_boundary(rows, group_size=4, n_draws=2000, seed=42)
    r8 = mod.resample_boundary(rows, group_size=8, n_draws=2000, seed=42)
    r16 = mod.resample_boundary(rows, group_size=16, n_draws=2000, seed=42)

    # Exact hypergeometric P(at least 1 stop) for 2/16:
    # G=4: 1 - C(14,4)/C(16,4) = 1 - 1001/1820 = 0.45
    # G=8: 1 - C(14,8)/C(16,8) = 1 - 3003/12870 = 0.766666...
    # G=16: 1.0
    assert r4["exact_stop_at_least_one_rate"] == pytest.approx(0.45, abs=1e-9)
    assert r8["exact_stop_at_least_one_rate"] == pytest.approx(1.0 - 3003 / 12870, abs=1e-9)
    assert r16["exact_stop_at_least_one_rate"] == 1.0

    assert r4["stop_at_least_one_rate"] == pytest.approx(0.45, abs=0.04)
    assert r8["stop_at_least_one_rate"] == pytest.approx(r8["exact_stop_at_least_one_rate"], abs=0.04)
    assert r16["stop_at_least_one_rate"] == 1.0

    # Zero-variance rate decreases monotonically from G=4 -> G=8 -> G=16.
    assert r4["zero_variance_rate"] > r8["zero_variance_rate"] > r16["zero_variance_rate"] == 0.0
    assert r4["mean_reward_spread"] < r8["mean_reward_spread"] < r16["mean_reward_spread"] == 10.0
    assert r4["best_candidate_coverage"] < r8["best_candidate_coverage"] < r16["best_candidate_coverage"] == 1.0

    # Seed determinism check.
    r4_repeat = mod.resample_boundary(rows, group_size=4, n_draws=2000, seed=42)
    assert r4 == r4_repeat


def test_analyze_scored_records_aggregates_and_usage() -> None:
    records = []
    # Boundary 0: tool_calls with 1 rejected + 15 valid (some varying rewards)
    for i in range(16):
        if i == 0:
            records.append(
                _make_scored_row(
                    example_index=0,
                    sample_index=i,
                    example_id="task-a::seq14::cov6",
                    valid_summary=False,
                    rejection_reason="length",
                )
            )
        else:
            records.append(
                _make_scored_row(
                    example_index=0,
                    sample_index=i,
                    example_id="task-a::seq14::cov6",
                    adapted_reward=8.5 if i % 2 == 0 else 4.0,
                    official_reward=8.0 if i % 2 == 0 else 3.0,
                    binary_reward=1.0 if i <= 4 else 0.0,
                )
            )
    # Boundary 1: stop boundary with 3 stops out of 16
    for i in range(16):
        is_stop = i < 3
        records.append(
            _make_scored_row(
                example_index=1,
                sample_index=i,
                example_id="task-b::seq32::cov24",
                reference_finish_reason="stop",
                adapted_reward=10.0 if is_stop else 0.0,
                official_reward=10.0 if is_stop else 0.0,
                binary_reward=1.0 if is_stop else 0.0,
                actor_finish_reason="stop" if is_stop else "tool_calls",
            )
        )

    report = mod.analyze_scored_records(records, group_sizes=(4, 8, 16), n_draws=500, seed=42)
    assert report["schema_version"] == "office-group16-analysis-v1"
    usage = report["usage_summary"]
    assert usage["total_completions"] == 32
    assert usage["valid_completions"] == 31
    assert usage["rejected_completions"] == 1
    assert usage["actor_api_calls"] == 31
    assert usage["actor_prompt_tokens_total"] == 31 * 2000
    assert usage["actor_completion_tokens_total"] == 31 * 100

    assert len(report["per_boundary"]) == 2
    b0, b1 = report["per_boundary"]
    assert b0["valid_count"] == 15
    assert b0["rejected_count"] == 1
    assert b0["rejection_reasons"] == {"length": 1}
    assert b1["actor_stop_count"] == 3
    assert b1["actor_stop_rate"] == pytest.approx(3 / 16)

    agg = report["aggregate_comparison"]["adapted_reward"]
    assert set(agg.keys()) == {"G=4", "G=8", "G=16"}
    assert agg["G=16"]["stop_boundary_at_least_one_stop_rate"] == 1.0
    assert agg["G=16"]["mean_zero_variance_rate"] == 0.0


def test_run_score_and_offline_rescore_with_mock_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_example = {
        "example_id": "mock-task::seq32::cov24",
        "task_id": "mock-task",
        "source_trajectory_sha256": "traj-sha",
        "prompt_sha256": "prompt-sha",
        "prompt_tokens": 1200,
        "boundary_seq": 32,
        "covered_turns": 24,
        "instruction": "Finish the report.",
        "history": [
            {"role": "user", "content": "Finish the report."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run shell",
                    "strict": True,
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"], "additionalProperties": False},
                },
            }
        ],
        "reference": {"role": "assistant", "content": "All done."},
        "reference_finish_reason": "stop",
    }

    monkeypatch.setattr(mod, "load_office_examples", lambda _: [fake_example])
    monkeypatch.setattr(mod, "build_actor_payload", lambda ex, s: {"model": mod.FROZEN_ACTOR_MODEL, "messages": [{"role": "user", "content": s}]})

    calls_made = {"count": 0}

    class FakeClient:
        def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
            calls_made["count"] += 1
            return {
                "choices": [{"message": {"role": "assistant", "content": "Completed."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 12, "total_tokens": 312},
                "_latency_ms": 150,
            }

    gen_path = tmp_path / "generations.jsonl"
    generations = [
        {
            "example_index": 0,
            "sample_index": 0,
            "example_id": fake_example["example_id"],
            "finish_reason": "stop",
            "raw_completion": "## Progress\n- Completed all deliverables.\n",
            "usage": {"prompt_tokens": 1200, "completion_tokens": 40, "total_tokens": 1240},
            "seed": 42,
        },
        {
            "example_index": 0,
            "sample_index": 1,
            "example_id": fake_example["example_id"],
            "finish_reason": "length",
            "raw_completion": "## Progress\n- Truncated",
            "usage": {"prompt_tokens": 1200, "completion_tokens": 1536, "total_tokens": 2736},
            "seed": 43,
        },
    ]
    gen_path.write_text("".join(json.dumps(r) + "\n" for r in generations), encoding="utf-8")

    scored_path = tmp_path / "scored.jsonl"
    scored = mod.run_score(
        office_data=tmp_path,
        generations_path=gen_path,
        output_path=scored_path,
        concurrency=2,
        max_requests=10,
        client_factory=FakeClient,
    )
    assert calls_made["count"] == 1  # Rejected summary did not call Actor
    assert len(scored) == 2
    assert scored[0]["status"] == "scored"
    assert scored[0]["binary_reward"] == 1.0
    assert scored[0]["adapted_reward"] == 10.0
    assert scored[0]["actor_message"]["content"] == "Completed."
    assert scored[1]["status"] == "rejected_summary"
    assert scored[1]["adapted_reward"] == 0.0

    # Offline rescore must preserve baseline_adapted_reward and make 0 API calls.
    rescored_path = tmp_path / "rescored.jsonl"
    rescored = mod.run_rescore(office_data=tmp_path, scored_path=scored_path, output_path=rescored_path)
    assert calls_made["count"] == 1
    assert len(rescored) == 2
    assert rescored[0]["baseline_adapted_reward"] == 10.0
    assert rescored[0]["adapted_reward"] == 10.0
    assert rescored[1]["status"] == "rejected_summary"

    # Offline rescore against a git ref also works without network calls.
    rescored_git_path = tmp_path / "rescored_git.jsonl"
    rescored_git = mod.run_rescore(
        office_data=tmp_path,
        scored_path=scored_path,
        output_path=rescored_git_path,
        baseline_git_ref="HEAD",
    )
    assert calls_made["count"] == 1
    assert rescored_git[0]["baseline_git_ref"] == "HEAD"
    assert rescored_git[0]["baseline_adapted_reward"] == 10.0
    assert rescored_git[1]["baseline_adapted_reward"] == 0.0
