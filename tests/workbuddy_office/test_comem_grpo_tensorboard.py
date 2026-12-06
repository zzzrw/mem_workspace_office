import json
import math
from unittest.mock import MagicMock

import pytest

from scripts.workbuddy_office import comem_grpo_tensorboard as tensorboard
from scripts.workbuddy_office import train_comem_grpo


def _sample_run(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    group = {
        "example_id": "office-a",
        "rewards": [10.0, 0.0],
        "reward_variance": 25.0,
        "distinct_completions": 2,
        "completion_tokens": [160, 200],
        "completion_ended": [True, False],
        "reward_elapsed_s": 1.0,
    }
    (run_dir / "metrics.json").write_text(json.dumps({"groups": [group], "prompt_lengths": {"office-a": 1000}}))
    reference = {"example_id": "office-a", "reference_finish_reason": "stop"}
    audit = [
        {**reference, "status": "scored", "reward": 10.0, "official_reward": 0.0, "binary_reward": 1.0,
         "actor_finish_reason": "stop", "mode_match": True},
        {**reference, "status": "rejected_summary", "reason": "length", "reward": 0.0},
    ]
    (run_dir / "office_rewards.jsonl").write_text("".join(json.dumps(row) + "\n" for row in audit))
    checkpoint = run_dir / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({
        "global_step": 1,
        "log_history": [{
            "step": 1,
            "loss": 0.125,
            "reward": 5.0,
            "ignored_text": "private",
            "ignored_bool": True,
            "ignored_nan": float("nan"),
        }],
    }))
    evaluation = tmp_path / "closed-loop-result.json"
    evaluation.write_text(json.dumps({"status": "complete", "all_tasks": {"reward": {"g4": 0.8, "g4_grpo": 0.9}}}))
    return run_dir, evaluation


def test_export_keeps_training_rollout_and_actor_denominators(tmp_path, monkeypatch):
    run_dir, evaluation = _sample_run(tmp_path)
    writer = MagicMock()
    writer.__enter__.return_value = writer
    monkeypatch.setattr(tensorboard, "open_writer", lambda _: writer)

    assert tensorboard.export_run(run_dir, tmp_path / "events", evaluation) == (1, 1)

    emitted = {(name, step): value for call in writer.add_scalar.call_args_list for name, value, step in [call.args]}
    assert emitted["rollout/reward_mean", 1] == 5.0
    assert emitted["rollout/truncated_fraction", 1] == 0.5
    assert emitted["office/scored_reward_mean", 1] == 10.0
    assert emitted["office/scored_official_reward_mean", 1] == 0.0
    assert emitted["office/stop_rate_on_stop_reference", 1] == 0.5
    assert ("office/scored_actor_prompt_tokens_mean", 1) not in emitted
    assert ("train/ignored_text", 1) not in emitted
    assert ("train/ignored_bool", 1) not in emitted
    assert ("train/ignored_nan", 1) not in emitted
    assert emitted["train/loss", 1] == 0.125
    assert emitted["evaluation/reward/g4_grpo", 1] == 0.9


def test_export_rejects_mismatched_audit_and_incomplete_evaluation(tmp_path, monkeypatch):
    run_dir, evaluation = _sample_run(tmp_path)
    writer = MagicMock()
    writer.__enter__.return_value = writer
    monkeypatch.setattr(tensorboard, "open_writer", lambda _: writer)

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"status": "running", "all_tasks": {}}))
    with pytest.raises(ValueError, match="complete"):
        tensorboard.export_run(run_dir, tmp_path / "events-1", incomplete)

    (run_dir / "office_rewards.jsonl").write_text(json.dumps({"example_id": "other", "status": "scored"}) + "\n")
    with pytest.raises(ValueError, match="does not match rollout group 1"):
        tensorboard.export_run(run_dir, tmp_path / "events-2", evaluation)


def test_train_cli_validates_tensorboard_dir(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    existing = tmp_path / "existing-tb"
    existing.mkdir()

    with pytest.raises(SystemExit):
        train_comem_grpo.main([
            "--model-dir", str(model_dir),
            "--output-dir", str(tmp_path / "out-1"),
            "--tensorboard-dir", str(existing),
        ])
    assert not (tmp_path / "out-1").exists()

    same_dir = tmp_path / "out-2"
    with pytest.raises(SystemExit):
        train_comem_grpo.main([
            "--model-dir", str(model_dir),
            "--output-dir", str(same_dir),
            "--tensorboard-dir", str(same_dir),
        ])
    assert not same_dir.exists()


def test_export_round_trips_real_tensorboard_events(tmp_path):
    pytest.importorskip("torch.utils.tensorboard")
    ea_mod = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")

    run_dir, evaluation = _sample_run(tmp_path)
    log_dir = tmp_path / "tb-events"
    assert tensorboard.export_run(run_dir, log_dir, evaluation) == (1, 1)

    event_files = list(log_dir.glob("events.out.tfevents.*"))
    assert len(event_files) == 1

    acc = ea_mod.EventAccumulator(str(log_dir))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {
        "rollout/reward_mean",
        "rollout/truncated_fraction",
        "office/scored_reward_mean",
        "office/stop_rate_on_stop_reference",
        "train/loss",
        "evaluation/reward/g4_grpo",
    }.issubset(tags)
    assert math.isclose(acc.Scalars("rollout/reward_mean")[0].value, 5.0, rel_tol=1e-6)
    assert math.isclose(acc.Scalars("train/loss")[0].value, 0.125, rel_tol=1e-6)
    assert math.isclose(acc.Scalars("evaluation/reward/g4_grpo")[0].value, 0.9, rel_tol=1e-6)

    with pytest.raises(FileExistsError):
        tensorboard.open_writer(log_dir)
