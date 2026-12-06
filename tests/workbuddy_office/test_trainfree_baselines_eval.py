"""Unit tests for scripts.workbuddy_office.run_trainfree_baselines_eval."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.workbuddy_office import run_trainfree_baselines_eval as eval_mod


def test_trial_output_dir_naming_and_validation(tmp_path):
    out = eval_mod.trial_output_dir(tmp_path, "obs_masking_m6", "contract-extract-L3-014")
    assert out.name == "workbuddy-office-strict-single-obs_masking_m6-contract-extract-L3-014"
    assert out.parent == tmp_path / "obs_masking_m6"
    with pytest.raises(ValueError, match="invalid group name"):
        eval_mod.trial_output_dir(tmp_path, "bad/group", "task-1")


def test_resolve_groups_presets_and_custom_json(tmp_path):
    defaults = eval_mod.resolve_groups()
    assert [g["name"] for g in defaults] == ["full", "obs_masking_m6", "acon_o4k_h16k_r2", "acm_h8_r2"]

    custom_file = tmp_path / "groups.json"
    custom_file.write_text(json.dumps([
        {"name": "acm_custom", "baseline": "acm", "extra_args": ["--acm-soft-hint-turns", "9", "--acm-keep-recent", "2"]},
    ]), encoding="utf-8")
    resolved = eval_mod.resolve_groups(group_names=["full"], groups_file=custom_file)
    assert [g["name"] for g in resolved] == ["acm_custom", "full"]

    with pytest.raises(ValueError, match="unknown preset group"):
        eval_mod.resolve_groups(group_names=["nonexistent"])
    with pytest.raises(ValueError, match="duplicate group name"):
        eval_mod.resolve_groups(group_names=["full", "full"])


def test_build_trial_command_and_env(tmp_path):
    cmd_full = eval_mod.build_trial_command(
        python_bin=Path("/py"),
        task_id="task-a",
        group=eval_mod.PRESET_GROUPS["full"],
        output_dir=tmp_path / "out",
        max_turns=60,
        agent_timeout_sec=600.0,
    )
    assert "--baseline" not in cmd_full
    assert "--task-id" in cmd_full and "task-a" in cmd_full

    cmd_acm = eval_mod.build_trial_command(
        python_bin=Path("/py"),
        task_id="task-b",
        group=eval_mod.PRESET_GROUPS["acm_h8_r2"],
        output_dir=tmp_path / "out2",
        max_turns=60,
        agent_timeout_sec=600.0,
    )
    assert "--baseline" in cmd_acm and "acm" in cmd_acm
    assert "--acm-soft-hint-turns" in cmd_acm and "--acm-keep-recent" in cmd_acm

    with pytest.raises(RuntimeError, match="requires"):
        eval_mod.build_trial_env(
            {},
            repo_root=tmp_path,
            group=eval_mod.PRESET_GROUPS["acon_o4k_h16k_r2"],
            upstream_url="https://example.com/v1/chat/completions",
            actor_model="deepseek-v4.1-flash",
            api_key_env="MAAS_API_KEY",
        )

    env = eval_mod.build_trial_env(
        {},
        repo_root=tmp_path,
        group=eval_mod.PRESET_GROUPS["acm_h8_r2"],
        upstream_url="https://example.com/v1/chat/completions",
        actor_model="deepseek-v4.1-flash",
        api_key_env="MAAS_API_KEY",
        memory_base_url="http://127.0.0.1:8145",
        memory_model="qwen35-4b",
        memory_api_key="local",
    )
    assert env["WB_OFFICE_MEMORY_DISABLE_THINKING"] == "1"
    assert env["WB_OFFICE_DEEPSEEK_MODEL"] == "deepseek-v4.1-flash"


def test_extract_task_record_and_aggregate_cost_units(tmp_path):
    report1 = {
        "passed": True,
        "scored": True,
        "normal_termination": True,
        "actor_finish_reason": "stop",
        "scores": [{"reward": 0.9, "tests_passed": 9, "tests_total": 10}],
        "strict_audit": {"all_strict": True},
        "docker": {"cleanup_passed": True},
        "actor_usage": {
            "ok_calls": 10,
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "cache_hit_tokens": 800,
            "cache_miss_tokens": 200,
            "cache_hit_rate": 0.8,
        },
        "memory_metrics": {
            "completed_steps": 8,
            "compression_count": 2,
            "covered_turns": 4,
            "rejected_count": 0,
            "memory_prompt_tokens": 500,
            "memory_completion_tokens": 50,
            "memory_latency_ms_total": 1500,
            "memory_failure_count": 0,
        },
        "timing": {"actor_latency_ms_total": 3000, "trial_wall_time_ms": 5000},
        "termination_details": {"actor_calls": 10, "harbor_exception": None},
    }
    report2 = {
        "passed": True,
        "scored": True,
        "normal_termination": False,
        "actor_finish_reason": "tool_calls",
        "scores": [{"reward": 0.7, "tests_passed": 7, "tests_total": 10}],
        "strict_audit": {"all_strict": True},
        "docker": {"cleanup_passed": True},
        "actor_usage": {
            "ok_calls": 20,
            "prompt_tokens": 2000,
            "completion_tokens": 200,
            "cache_hit_tokens": 1000,
            "cache_miss_tokens": 1000,
            "cache_hit_rate": 0.5,
        },
        "memory_metrics": {
            "completed_steps": 18,
            "compression_count": 0,
            "covered_turns": 0,
            "rejected_count": 1,
            "memory_prompt_tokens": 200,
            "memory_completion_tokens": 20,
            "memory_latency_ms_total": 500,
            "memory_failure_count": 0,
        },
        "timing": {"actor_latency_ms_total": 6000, "trial_wall_time_ms": 8000},
        "termination_details": {"actor_calls": 20, "harbor_exception": "AgentTimeoutError"},
    }
    r1 = eval_mod.extract_task_record(
        group_name="acon_o4k_h16k_r2", baseline="acon", task_id="t1", run_dir=tmp_path / "t1", report=report1,
    )
    r2 = eval_mod.extract_task_record(
        group_name="acon_o4k_h16k_r2", baseline="acon", task_id="t2", run_dir=tmp_path / "t2", report=report2,
    )
    assert r1["effective_input_cost_units"] == pytest.approx(280.0)
    assert r2["effective_input_cost_units"] == pytest.approx(1100.0)

    agg = eval_mod.aggregate_group_metrics([r1, r2])
    assert agg["tasks_total"] == 2
    assert agg["passed_count"] == 2
    assert agg["normal_termination_count"] == 1
    assert agg["mean_reward"] == pytest.approx(0.8)
    assert agg["total_actor_calls"] == 30
    assert agg["total_prompt_tokens"] == 3000
    assert agg["weighted_cache_hit_rate"] == pytest.approx(0.6)
    assert agg["effective_input_cost_units"] == pytest.approx(1380.0)
    assert agg["compressed_tasks_count"] == 1
    assert agg["total_compression_count"] == 2
    assert agg["total_rejected_count"] == 1
    assert agg["total_memory_latency_ms"] == 2000


def test_main_dry_run_and_mocked_execution(tmp_path, monkeypatch, capsys):
    fake_repo = tmp_path / "repo"
    (fake_repo / "runs").mkdir(parents=True)
    monkeypatch.setattr(eval_mod, "REPO", fake_repo)
    monkeypatch.setattr(eval_mod, "PYTHON", fake_repo / ".venv-office/bin/python")

    run_dir = fake_repo / "runs" / "eval-test-1"
    rc = eval_mod.main([
        "--run-dir", str(run_dir),
        "--groups", "full", "obs_masking_m6",
        "--tasks", "task-1",
        "--dry-run",
    ])
    assert rc == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert len(dry_payload["groups"]) == 2

    def fake_subprocess_run(cmd, **_kwargs):
        out_idx = cmd.index("--output") + 1
        out_dir = Path(cmd[out_idx])
        (out_dir / "report.json").write_text(json.dumps({
            "passed": True,
            "scored": True,
            "normal_termination": True,
            "actor_finish_reason": "stop",
            "scores": [{"reward": 0.95, "tests_passed": 19, "tests_total": 20}],
            "strict_audit": {"all_strict": True},
            "docker": {"cleanup_passed": True},
            "actor_usage": {
                "ok_calls": 10,
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "cache_hit_tokens": 800,
                "cache_miss_tokens": 200,
                "cache_hit_rate": 0.8,
            },
            "timing": {"actor_latency_ms_total": 1000, "trial_wall_time_ms": 2000},
            "termination_details": {"actor_calls": 10},
        }), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    rc2 = eval_mod.main([
        "--run-dir", str(run_dir),
        "--groups", "full", "obs_masking_m6",
        "--tasks", "task-1",
        "--concurrency", "2",
    ])
    assert rc2 == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["groups"]["full"]["aggregate"]["mean_reward"] == pytest.approx(0.95)
    assert (run_dir / "comparison.md").is_file()
