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
    assert [g["name"] for g in defaults] == ["full", "obs_masking_m6", "acon_o16k_h48k_r4", "acm_h8_r2"]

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
    assert env["WB_OFFICE_ACTOR_FINISH_GUIDANCE"] == "0"
    assert env["WB_OFFICE_UPSTREAM_TIMEOUT_SECONDS"] == "300"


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

    def fake_popen(cmd, **_kwargs):
        out_idx = cmd.index("--output") + 1
        out_dir = Path(cmd[out_idx])
        (out_dir / "strict-audit.jsonl").write_text('{"status": "ok"}\n', encoding="utf-8")
        (out_dir / "trial-trajectory.jsonl").write_text('{"event": "actor_step"}\n', encoding="utf-8")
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

        class _FakeProc:
            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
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


def test_load_all_office_task_ids_and_peak_prompt_fallback(tmp_path):
    tasks_dir = tmp_path / eval_mod.OFFICE_TASKS_REL_DIR
    tasks_dir.mkdir(parents=True)
    for tid in eval_mod.VAL_CLOSED_LOOP_TASKS:
        (tasks_dir / tid).mkdir()
    for i in range(46):
        (tasks_dir / f"extra-task-{i:02d}").mkdir()

    loaded = eval_mod.load_all_office_task_ids(tmp_path, val_first=True)
    assert len(loaded) == 50
    assert loaded[:4] == eval_mod.VAL_CLOSED_LOOP_TASKS
    assert loaded[4:] == sorted(f"extra-task-{i:02d}" for i in range(46))

    # Peak prompt stats fallback from strict-audit.jsonl when absent from actor_usage
    trial_dir = tmp_path / "trial-fallback"
    trial_dir.mkdir()
    (trial_dir / "strict-audit.jsonl").write_text(
        "\n".join([
            json.dumps({"status": "ok", "prompt_tokens": 1200}),
            json.dumps({"status": "upstream_retry", "prompt_tokens": 99999}),
            json.dumps({"status": "ok", "prompt_tokens": 2400}),
        ]) + "\n",
        encoding="utf-8",
    )
    rec = eval_mod.extract_task_record(
        group_name="acm_h8_r2",
        baseline="acm",
        task_id="t-fb",
        run_dir=trial_dir,
        report={
            "category": "doc-ops",
            "actor_model": "deepseek-v4.1-flash",
            "upstream_url": "https://example.com/v1",
            "passed": True,
            "scored": True,
            "normal_termination": True,
            "scores": [{"reward": 0.85, "tests_passed": 17, "tests_total": 20}],
            "strict_audit": {"all_strict": True},
            "docker": {"cleanup_passed": True},
            "actor_usage": {
                "ok_calls": 2,
                "prompt_tokens": 3600,
                "completion_tokens": 120,
                "cache_hit_tokens": 2000,
                "cache_miss_tokens": 1600,
                "cache_hit_rate": 0.5556,
            },
            "memory_metrics": {
                "completed_steps": 5,
                "compression_count": 2,
                "obs_compression_count": 1,
                "hist_compression_count": 1,
                "manage_context_count": 2,
                "query_memory_count": 1,
                "archive_count": 2,
            },
        },
    )
    assert rec["category"] == "doc-ops"
    assert rec["max_prompt_tokens"] == 2400
    assert rec["mean_prompt_tokens_per_call"] == 1800.0
    assert rec["obs_compression_count"] == 1
    assert rec["manage_context_count"] == 2
    assert rec["query_memory_count"] == 1

    agg = eval_mod.aggregate_group_metrics([rec])
    assert agg["max_prompt_tokens_across_tasks"] == 2400
    assert agg["mean_peak_prompt_tokens"] == 2400.0
    assert agg["total_obs_compression_count"] == 1
    assert agg["total_hist_compression_count"] == 1
    assert agg["total_manage_context_count"] == 2
    assert agg["total_query_memory_count"] == 1
    assert agg["by_category"]["doc-ops"]["mean_reward"] == pytest.approx(0.85)


def test_cleanup_archive_resume_retry_and_merge(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    (fake_repo / "runs").mkdir(parents=True)
    staged_root = fake_repo / "upstream/workbuddy-bench/.workspace/tmp/staged"
    staged_root.mkdir(parents=True)
    monkeypatch.setattr(eval_mod, "REPO", fake_repo)
    monkeypatch.setattr(eval_mod, "PYTHON", fake_repo / ".venv-office/bin/python")

    archive_root = tmp_path / "external_data3" / "eval1"
    attempts = {"task-1": 0}

    def fake_popen(cmd, **_kwargs):
        out_dir = Path(cmd[cmd.index("--output") + 1])
        tid = cmd[cmd.index("--task-id") + 1]
        attempts[tid] = attempts.get(tid, 0) + 1
        rid = f"strict-single-000{attempts[tid]:x}"
        (out_dir / "run-metadata.json").write_text(json.dumps({"run_id": rid}), encoding="utf-8")
        (out_dir / "harness-rootfs.tar").write_bytes(b"tarbytes")
        (out_dir / "harness-root" / "bin").mkdir(parents=True)
        (out_dir / "harness-root" / "bin" / "cbc").write_text("x", encoding="utf-8")
        (staged_root / rid).mkdir()
        (staged_root / rid / "tmp.txt").write_text("staged", encoding="utf-8")
        (out_dir / "strict-audit.jsonl").write_text('{"status": "ok", "prompt_tokens": 1500}\n', encoding="utf-8")
        (out_dir / "trial-trajectory.jsonl").write_text('{"event": "actor_step"}\n', encoding="utf-8")

        # First attempt of task-1 fails; second passes.
        passed = attempts[tid] >= 2
        (out_dir / "report.json").write_text(json.dumps({
            "category": "data-file-ops",
            "actor_model": "deepseek-v4.1-flash",
            "upstream_url": "https://maas.example/v1",
            "passed": passed,
            "scored": passed,
            "normal_termination": passed,
            "scores": [{"reward": 0.9 if passed else 0.0, "tests_passed": 9 if passed else 0, "tests_total": 10}],
            "strict_audit": {"all_strict": passed},
            "docker": {"cleanup_passed": passed},
            "actor_usage": {
                "ok_calls": 4,
                "prompt_tokens": 4000,
                "completion_tokens": 200,
                "cache_hit_tokens": 3000,
                "cache_miss_tokens": 1000,
                "cache_hit_rate": 0.75,
                "max_prompt_tokens": 1500,
                "mean_prompt_tokens_per_call": 1000.0,
            },
            "timing": {"actor_latency_ms_total": 800, "trial_wall_time_ms": 1200},
        }), encoding="utf-8")
        rc = 0 if passed else 1

        class _FakeProc:
            def wait(self, timeout=None):
                return rc

            def terminate(self):
                pass

            def kill(self):
                pass

        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    staging_dir = fake_repo / "runs" / "stage-group1"
    rc1 = eval_mod.main([
        "--run-dir", str(staging_dir),
        "--archive-dir", str(archive_root / "full"),
        "--groups", "full",
        "--tasks", "task-1",
    ])
    assert rc1 == 0
    archived_trial = archive_root / "full" / "full" / "workbuddy-office-strict-single-full-task-1"
    assert (archived_trial / "report.json").is_file()
    assert (archived_trial / ".archive-complete.json").is_file()
    assert not (archived_trial / "harness-rootfs.tar").exists()
    assert not (archived_trial / "harness-root").exists()
    assert not (staged_root / "strict-single-0001").exists()
    assert not (staging_dir / "full" / "workbuddy-office-strict-single-full-task-1").exists()

    # Without --resume, refusing to overwrite existing archive
    with pytest.raises(RuntimeError, match="Refusing to overwrite existing archive"):
        eval_mod.main([
            "--run-dir", str(staging_dir),
            "--archive-dir", str(archive_root / "full"),
            "--groups", "full",
            "--tasks", "task-1",
        ])

    # Resume retries failed task-1 and atomically updates archive
    rc2 = eval_mod.main([
        "--run-dir", str(staging_dir),
        "--archive-dir", str(archive_root / "full"),
        "--groups", "full",
        "--tasks", "task-1",
        "--resume",
    ])
    assert rc2 == 0
    assert attempts["task-1"] == 2
    s1 = json.loads((archive_root / "full" / "summary.json").read_text(encoding="utf-8"))
    assert s1["groups"]["full"]["aggregate"]["passed_count"] == 1
    assert s1["groups"]["full"]["tasks"]["task-1"]["run_dir"] == str(archived_trial)

    # Resuming again reuses the passed + .archive-complete.json report without rerunning
    rc3 = eval_mod.main([
        "--run-dir", str(staging_dir),
        "--archive-dir", str(archive_root / "full"),
        "--groups", "full",
        "--tasks", "task-1",
        "--resume",
    ])
    assert rc3 == 0
    assert attempts["task-1"] == 2

    # Mismatched --max-turns on --resume must fail
    with pytest.raises(ValueError, match="Refusing --resume with mismatched"):
        eval_mod.main([
            "--run-dir", str(staging_dir),
            "--archive-dir", str(archive_root / "full"),
            "--groups", "full",
            "--tasks", "task-1",
            "--max-turns", "30",
            "--resume",
        ])

    # Removing .archive-complete.json causes --resume to treat destination as incomplete and retry
    (archived_trial / ".archive-complete.json").unlink()
    rc4 = eval_mod.main([
        "--run-dir", str(staging_dir),
        "--archive-dir", str(archive_root / "full"),
        "--groups", "full",
        "--tasks", "task-1",
        "--resume",
    ])
    assert rc4 == 0
    assert attempts["task-1"] == 3
    assert (archived_trial / ".archive-complete.json").is_file()

    # Second group summary to test --merge-summaries & memory metadata preservation
    second_summary_path = archive_root / "acon" / "summary.json"
    second_summary_path.parent.mkdir(parents=True)
    second_summary_path.write_text(json.dumps({
        "run_dir": str(archive_root / "acon"),
        "started_at": "2026-12-07T00:01:00+00:00",
        "finished_at": "2026-12-07T00:05:00+00:00",
        "status": "completed",
        "config": {
            "tasks": ["task-1"],
            "concurrency": 2,
            "max_turns": 60,
            "agent_timeout_sec": 600.0,
            "trial_timeout_sec": 720.0,
            "upstream_url": "https://maas.example/v1",
            "actor_model": "deepseek-v4.1-flash",
            "api_key_env": "MAAS_API_KEY",
            "memory_base_url": "http://127.0.0.1:8145",
            "memory_model": "qwen35-4b",
            "groups": [{"name": "acon_o16k_h48k_r4", "baseline": "acon", "extra_args": []}],
        },
        "groups": {
            "acon_o16k_h48k_r4": {
                "name": "acon_o16k_h48k_r4",
                "baseline": "acon",
                "extra_args": [],
                "tasks": {"task-1": s1["groups"]["full"]["tasks"]["task-1"]},
                "aggregate": s1["groups"]["full"]["aggregate"],
            }
        },
    }), encoding="utf-8")

    merged_out = archive_root / "merged"
    rc_merge = eval_mod.main([
        "--merge-summaries", str(archive_root / "full" / "summary.json"), str(second_summary_path),
        "--merge-output", str(merged_out),
    ])
    assert rc_merge == 0
    merged = json.loads((merged_out / "summary.json").read_text(encoding="utf-8"))
    assert list(merged["groups"]) == ["full", "acon_o16k_h48k_r4"]
    assert merged["config"]["memory_model"] == "qwen35-4b"
    assert merged["status"] == "completed"
    assert (merged_out / "comparison.md").is_file()


def test_safety_checks_graceful_timeout_and_unscored_audit_recovery(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    (fake_repo / "runs").mkdir(parents=True)
    monkeypatch.setattr(eval_mod, "REPO", fake_repo)
    monkeypatch.setattr(eval_mod, "PYTHON", fake_repo / ".venv-office/bin/python")

    # Overlapping staging and archive roots must fail closed
    with pytest.raises(ValueError, match="non-overlapping"):
        eval_mod.main([
            "--run-dir", str(fake_repo / "runs" / "same"),
            "--archive-dir", str(fake_repo / "runs" / "same"),
            "--groups", "full",
            "--tasks", "task-1",
        ])

    # Unscored report excludes verifier reward from reward mean; missing actor_usage recovers from audit
    tdir = tmp_path / "unscored-trial"
    tdir.mkdir()
    (tdir / "strict-audit.jsonl").write_text(
        json.dumps({
            "status": "ok",
            "prompt_tokens": 500,
            "completion_tokens": 40,
            "prompt_cache_hit_tokens": 400,
            "prompt_cache_miss_tokens": 100,
            "actor_latency_ms": 250,
        }) + "\n",
        encoding="utf-8",
    )
    unscored_rec = eval_mod.extract_task_record(
        group_name="full",
        baseline="full",
        task_id="t-unscored",
        run_dir=tdir,
        report={
            "passed": False,
            "scored": False,
            "scores": [{"reward": 1.0}],
            "strict_audit": {"all_strict": False},
        },
    )
    assert unscored_rec["reward"] is None
    assert unscored_rec["prompt_tokens"] == 500
    assert unscored_rec["usage_complete"] is True
    assert unscored_rec["max_prompt_tokens"] == 500

    # Graceful timeout calls terminate() before returning on wait()
    calls = []

    class _TimeoutProc:
        def __init__(self):
            self.wait_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            calls.append(("wait", timeout))
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired(cmd="x", timeout=timeout)
            return -15

        def terminate(self):
            calls.append(("terminate", None))

        def kill(self):
            calls.append(("kill", None))

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _TimeoutProc())
    log_file = tmp_path / "timeout.log"
    with log_file.open("wb") as stream:
        rc, timed_out, killed = eval_mod._run_subprocess_with_graceful_timeout(
            ["cmd"], cwd=tmp_path, env={}, log_stream=stream, timeout=1.0, term_grace_sec=5.0,
        )
    assert timed_out is True and killed is False and rc == -15
    assert ("terminate", None) in calls
    assert ("kill", None) not in calls
