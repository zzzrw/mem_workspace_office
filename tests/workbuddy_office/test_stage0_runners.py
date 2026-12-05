from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.workbuddy_office import run_comem_smoke, run_single_strict


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fake_container_info(
    *,
    status: str = "exited",
    gpu_id: str = "1",
    port: str = "8124",
    model_dir: str = "/data3/zrw/models/Qwen3.5-4B",
    served_name: str = "qwen35-4b",
) -> dict[str, Any]:
    return {
        "State": {"Status": status},
        "HostConfig": {
            "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": port}]},
            "DeviceRequests": [{"DeviceIDs": [gpu_id]}],
        },
        "Mounts": [{"Type": "bind", "Source": model_dir, "Destination": "/model"}],
        "Config": {"Cmd": ["--model", "/model", "--served-model-name", served_name]},
    }


class TestNormalTermination:
    def test_normal_stop_reconciled_with_audit(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "audit_request_id": "req-1",
                "finish_reason": "tool_calls",
                "assistant_message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": "{}"}}],
                },
            },
            {
                "event": "actor_step",
                "audit_request_id": "req-2",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Done."},
            },
        ])
        _write_jsonl(audit, [
            {"status": "ok", "audit_request_id": "req-1", "finish_reason": "tool_calls", "returned_tool_names": ["Bash"]},
            {"status": "ok", "audit_request_id": "req-2", "finish_reason": "stop", "returned_tool_names": []},
            {"status": "session_closed", "memory": {}},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj, audit_path=audit, has_error=False, max_turns=60
        )
        assert normal is True
        assert details == {
            "actor_calls": 2,
            "actor_finish_reason": "stop",
            "last_finish_reason": "stop",
            "has_pending_tool_calls": False,
            "max_turns": 60,
            "hit_max_turns": False,
            "trajectory_audit_reconciled": True,
        }

    def test_missing_finish_reason_is_rejected(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "assistant_message": {"role": "assistant", "content": "Completed."},
            },
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details["actor_finish_reason"] is None
        assert details["last_finish_reason"] is None
        assert details["has_pending_tool_calls"] is False

    def test_trajectory_lagging_behind_audit_fails_reconciliation(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "audit_request_id": "req-1",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Step 1."},
            },
        ])
        _write_jsonl(audit, [
            {"status": "ok", "audit_request_id": "req-1", "finish_reason": "stop", "returned_tool_names": []},
            {"status": "ok", "audit_request_id": "req-2", "finish_reason": "tool_calls", "returned_tool_names": ["Bash"]},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj, audit_path=audit, has_error=False, max_turns=60
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False
        assert details["actor_calls"] == 2

    def test_empty_existing_trajectory_with_audit_rows_fails_reconciliation(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        audit = tmp_path / "strict-audit.jsonl"
        traj.write_text("", encoding="utf-8")
        _write_jsonl(audit, [
            {"status": "ok", "audit_request_id": "req-1", "finish_reason": "stop", "returned_tool_names": []},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj, audit_path=audit, has_error=False, max_turns=60
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False

    def test_trajectory_audit_conflict_fails_reconciliation(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "audit_request_id": "req-1",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Done."},
            },
        ])
        _write_jsonl(audit, [
            {"status": "ok", "audit_request_id": "req-2", "finish_reason": "stop", "returned_tool_names": []},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj, audit_path=audit, has_error=False, max_turns=60
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False

    def test_corrupt_jsonl_line_fails_reconciliation(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        traj.write_text(
            json.dumps({
                "event": "actor_step",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Done."},
            }) + "\n{truncated json",
            encoding="utf-8",
        )
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "missing-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False

    def test_non_utf8_trajectory_fails_closed_without_crashing(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        traj.write_bytes(b"\xff\xfe\x80\x81invalid-utf8\n")
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "missing-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False

    def test_earlier_step_trajectory_audit_mismatch_fails_reconciliation(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "audit_request_id": "req-1",
                "finish_reason": "tool_calls",
                "assistant_message": {"role": "assistant", "tool_calls": [{"id": "c1"}]},
            },
            {
                "event": "actor_step",
                "audit_request_id": "req-2",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Done."},
            },
        ])
        _write_jsonl(audit, [
            # Earlier row conflicts with trajectory step 1 (different request id)
            {"status": "ok", "audit_request_id": "req-OTHER", "finish_reason": "tool_calls", "returned_tool_names": ["Bash"]},
            {"status": "ok", "audit_request_id": "req-2", "finish_reason": "stop", "returned_tool_names": []},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj, audit_path=audit, has_error=False, max_turns=60
        )
        assert normal is False
        assert details["trajectory_audit_reconciled"] is False

    def test_hit_max_turns_with_pending_tool_calls(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        steps = [
            {
                "event": "actor_step",
                "finish_reason": "tool_calls",
                "assistant_message": {
                    "role": "assistant",
                    "tool_calls": [{"id": f"c{i}", "function": {"name": "Read", "arguments": "{}"}}],
                },
            }
            for i in range(60)
        ]
        _write_jsonl(traj, steps)
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details == {
            "actor_calls": 60,
            "actor_finish_reason": "tool_calls",
            "last_finish_reason": "tool_calls",
            "has_pending_tool_calls": True,
            "max_turns": 60,
            "hit_max_turns": True,
            "trajectory_audit_reconciled": True,
        }

    def test_exact_max_turns_with_clean_stop_is_normal(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        steps = [
            {
                "event": "actor_step",
                "finish_reason": "tool_calls",
                "assistant_message": {"role": "assistant", "tool_calls": [{"id": "c1"}]},
            },
            {
                "event": "actor_step",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "All done."},
            },
        ]
        _write_jsonl(traj, steps)
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=False,
            max_turns=2,
        )
        assert normal is True
        assert details["hit_max_turns"] is False

    def test_exceeding_max_turns_is_not_normal(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        steps = [
            {"event": "actor_step", "finish_reason": "stop", "assistant_message": {"role": "assistant", "content": "ok"}}
            for _ in range(3)
        ]
        _write_jsonl(traj, steps)
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=False,
            max_turns=2,
        )
        assert normal is False
        assert details["hit_max_turns"] is True

    def test_length_finish_reason_is_not_normal(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "finish_reason": "length",
                "assistant_message": {"role": "assistant", "content": "truncated..."},
            },
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details["actor_finish_reason"] == "length"
        assert details["last_finish_reason"] == "length"
        assert details["has_pending_tool_calls"] is False
        assert details["hit_max_turns"] is False

    def test_error_or_timeout_forces_false(self, tmp_path: Path) -> None:
        traj = tmp_path / "trial-trajectory.jsonl"
        _write_jsonl(traj, [
            {
                "event": "actor_step",
                "finish_reason": "stop",
                "assistant_message": {"role": "assistant", "content": "Done."},
            },
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=traj,
            audit_path=tmp_path / "strict-audit.jsonl",
            has_error=True,
            max_turns=60,
        )
        assert normal is False
        assert details["actor_calls"] == 1
        assert details["last_finish_reason"] == "stop"

    def test_zero_actor_calls_is_not_normal(self, tmp_path: Path) -> None:
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=tmp_path / "missing-traj.jsonl",
            audit_path=tmp_path / "missing-audit.jsonl",
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details == {
            "actor_calls": 0,
            "actor_finish_reason": None,
            "last_finish_reason": None,
            "has_pending_tool_calls": False,
            "max_turns": 60,
            "hit_max_turns": False,
            "trajectory_audit_reconciled": True,
        }

    def test_fallback_to_strict_audit_ok_rows_when_trajectory_missing(self, tmp_path: Path) -> None:
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(audit, [
            {"status": "ok", "finish_reason": "tool_calls", "returned_tool_names": ["Read"]},
            {"status": "ok", "finish_reason": "stop", "returned_tool_names": []},
            {"status": "session_closed", "memory": {}},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=tmp_path / "missing-traj.jsonl",
            audit_path=audit,
            has_error=False,
            max_turns=60,
        )
        assert normal is True
        assert details["actor_calls"] == 2
        assert details["actor_finish_reason"] == "stop"
        assert details["has_pending_tool_calls"] is False

    def test_fallback_to_strict_audit_pending_tools(self, tmp_path: Path) -> None:
        audit = tmp_path / "strict-audit.jsonl"
        _write_jsonl(audit, [
            {"status": "ok", "finish_reason": "tool_calls", "returned_tool_names": ["Bash"]},
        ])
        normal, details = run_single_strict._compute_normal_termination(
            trajectory_path=tmp_path / "missing-traj.jsonl",
            audit_path=audit,
            has_error=False,
            max_turns=60,
        )
        assert normal is False
        assert details["has_pending_tool_calls"] is True
        assert details["last_finish_reason"] == "tool_calls"

    def test_harbor_trial_exception_detection(self, tmp_path: Path) -> None:
        trial_dir = tmp_path / "results" / "job1" / "task__abc"
        trial_dir.mkdir(parents=True)
        (trial_dir / "result.json").write_text(
            json.dumps({"trial_name": "task__abc", "exception_info": None}),
            encoding="utf-8",
        )
        assert run_single_strict._harbor_trial_exception(tmp_path / "results") is None

        (trial_dir / "result.json").write_text(
            json.dumps({
                "trial_name": "task__abc",
                "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "timed out"},
            }),
            encoding="utf-8",
        )
        assert run_single_strict._harbor_trial_exception(tmp_path / "results") == "AgentTimeoutError"


class TestHarborTimeoutInjection:
    def test_apply_agent_timeout_override_pins_multiplier_and_effective_deadline_is_600(
        self, tmp_path: Path
    ) -> None:
        runtime_path = tmp_path / "office-single.yaml"
        runtime_data = {
            "jobs_dir": str(tmp_path / "results"),
            "n_concurrent_trials": 1,
            "quiet": False,
            "n_attempts": 1,
            "timeout_multiplier": 2.0,
            "agents": [
                {
                    "import_path": "workbuddy_bench.agents.cbc_agent:CbcAgent",
                    "model_name": "office-strict",
                    "kwargs": {"CBC_MAX_TURNS": 60},
                }
            ],
            "datasets": [{"path": "datasets/wb-bench-office-v1.0/tasks"}],
        }
        runtime_path.write_text(yaml.safe_dump(runtime_data, sort_keys=False), encoding="utf-8")

        reloaded = run_single_strict._apply_agent_timeout_override(runtime_path, 600.0)
        assert reloaded["agents"][0]["override_timeout_sec"] == 600.0
        assert reloaded["agent_timeout_multiplier"] == 1.0
        assert reloaded["timeout_multiplier"] == 2.0

        on_disk = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        assert on_disk["agents"][0]["override_timeout_sec"] == 600.0
        assert on_disk["agent_timeout_multiplier"] == 1.0
        assert on_disk["timeout_multiplier"] == 2.0

        from harbor.models.job.config import JobConfig
        from harbor.trial.trial import Trial

        cfg = JobConfig.model_validate(on_disk)
        assert cfg.agents[0].override_timeout_sec == 600.0
        assert cfg.agent_timeout_multiplier == 1.0
        assert cfg.timeout_multiplier == 2.0

        # Verify Harbor's exact timeout calculation: agent gets 600.0s (not 1200.0s),
        # while verifier retains timeout_multiplier=2.0.
        dummy_trial = type(
            "_DummyTrial",
            (),
            {
                "config": type(
                    "_Cfg",
                    (),
                    {
                        "timeout_multiplier": cfg.timeout_multiplier,
                        "agent_timeout_multiplier": cfg.agent_timeout_multiplier,
                        "verifier_timeout_multiplier": cfg.verifier_timeout_multiplier,
                        "agent": cfg.agents[0],
                    },
                )(),
                "task": type(
                    "_Task",
                    (),
                    {"config": type("_TaskCfg", (), {"agent": type("_ACfg", (), {"timeout_sec": 300.0})()})()},
                )(),
                "_resolve_timeout_sec": Trial._resolve_timeout_sec,
            },
        )()
        effective_agent = Trial._compute_agent_timeout_sec(dummy_trial)
        effective_verifier = Trial._resolve_timeout_sec(
            dummy_trial,
            base_sec=300.0,
            max_sec=None,
            multiplier=cfg.verifier_timeout_multiplier,
        )
        assert effective_agent == 600.0
        assert effective_verifier == 600.0

    def test_apply_agent_timeout_override_custom_value(self, tmp_path: Path) -> None:
        runtime_path = tmp_path / "office-single.yaml"
        runtime_path.write_text(
            yaml.safe_dump({
                "timeout_multiplier": 2.0,
                "agents": [{"import_path": "workbuddy_bench.agents.cbc_agent:CbcAgent"}],
            }),
            encoding="utf-8",
        )
        reloaded = run_single_strict._apply_agent_timeout_override(runtime_path, 450.5)
        assert reloaded["agents"][0]["override_timeout_sec"] == 450.5
        assert reloaded["agent_timeout_multiplier"] == 1.0

    @pytest.mark.parametrize("bad_value", [0, -10.0, math.nan, math.inf, True])
    def test_apply_agent_timeout_override_rejects_invalid_timeout(self, tmp_path: Path, bad_value: Any) -> None:
        runtime_path = tmp_path / "office-single.yaml"
        runtime_path.write_text(
            yaml.safe_dump({"agents": [{"import_path": "workbuddy_bench.agents.cbc_agent:CbcAgent"}]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="--agent-timeout-sec"):
            run_single_strict._apply_agent_timeout_override(runtime_path, bad_value)

    def test_apply_agent_timeout_override_rejects_missing_agents(self, tmp_path: Path) -> None:
        runtime_path = tmp_path / "office-single.yaml"
        runtime_path.write_text(yaml.safe_dump({"agents": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="missing agents"):
            run_single_strict._apply_agent_timeout_override(runtime_path, 600.0)


class TestExtractTaskSummary:
    def test_extracts_real_report_json_fields(self, tmp_path: Path) -> None:
        task_dir = tmp_path / "task1"
        task_dir.mkdir()
        report = {
            "scores": [
                {
                    "reward": 0.8767,
                    "overall": 0.8767,
                    "test_status": "partial_pass",
                    "tests_passed": 263,
                    "tests_total": 300,
                }
            ],
            "strict_audit": {"calls": 8, "retries": 0, "all_strict": True, "reasoning_passback": True},
            "docker": {"lifecycle_rows": 1, "cleanup_passed": True},
            "normal_termination": True,
            "termination_details": {
                "actor_calls": 8,
                "actor_finish_reason": "stop",
                "last_finish_reason": "stop",
                "has_pending_tool_calls": False,
                "max_turns": 60,
                "hit_max_turns": False,
                "trajectory_audit_reconciled": True,
            },
            "memory_metrics": {
                "prompt_version": "office-task-state-v2",
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 1.0,
                "completed_steps": 12,
                "compression_count": 2,
                "rejected_summary_count": 1,
                "rejection_counts": {"length": 1, "repetition": 0},
                "input_truncation_count": 3,
                "covered_turns": 8,
                "memory_prompt_tokens": 12000,
                "memory_completion_tokens": 900,
                "memory_latency_ms_total": 4500,
                "memory_failure_count": 0,
            },
            "actor_usage": {
                "ok_calls": 8,
                "prompt_tokens": 153804,
                "completion_tokens": 10312,
                "cache_hit_tokens": 143232,
                "cache_miss_tokens": 10572,
                "cache_hit_rate": 0.9313,
            },
            "timing": {
                "actor_latency_ms_total": 40546,
                "trial_wall_time_ms": 72723,
                "memory_latency_ms_total": 4500,
                "memory_latency_ratio": 0.0619,
            },
        }
        (task_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")

        summary = run_comem_smoke._extract_task_summary("analyst-forecast-extract-L3-018", task_dir, 0, False, 72.723)
        assert summary["status"] == "ok"
        assert summary["reward"] == 0.8767
        assert summary["strict_audit_passed"] is True
        assert summary["cleanup_passed"] is True
        assert summary["normal_termination"] is True
        assert summary["rejection_counts"] == {"length": 1, "repetition": 0}
        assert summary["input_truncation_count"] == 3
        assert summary["actor_usage"] == report["actor_usage"]
        assert summary["timing"] == report["timing"]
        assert summary["compression_count"] == 2
        assert summary["covered_turns"] == 8

    def test_extracts_zero_reward_and_no_fallback_when_scores_missing(self, tmp_path: Path) -> None:
        task_zero = tmp_path / "task_zero"
        task_zero.mkdir()
        (task_zero / "report.json").write_text(
            json.dumps({
                "scores": [{"reward": 0.0}],
                "harbor": {"reward": 0.99},
                "strict_audit": {"all_strict": False},
                "docker": {"cleanup_passed": False},
                "normal_termination": False,
            }),
            encoding="utf-8",
        )
        summary = run_comem_smoke._extract_task_summary("t0", task_zero, 0, False, 10.0)
        assert summary["reward"] == 0.0

        task_missing = tmp_path / "task_missing"
        task_missing.mkdir()
        (task_missing / "report.json").write_text(
            json.dumps({"scores": [], "harbor": {"reward": 0.5}, "reward": 0.8}),
            encoding="utf-8",
        )
        summary_missing = run_comem_smoke._extract_task_summary("t1", task_missing, 0, False, 5.0)
        assert summary_missing["reward"] is None

        task_bad = tmp_path / "task_bad"
        task_bad.mkdir()
        (task_bad / "report.json").write_text(
            json.dumps({"scores": [{"reward": True}]}),
            encoding="utf-8",
        )
        assert run_comem_smoke._extract_task_summary("t_bool", task_bad, 0, False, 1.0)["reward"] is None

    def test_forces_normal_termination_false_on_timeout_or_nonzero_returncode(self, tmp_path: Path) -> None:
        task_dir = tmp_path / "task_err"
        task_dir.mkdir()
        (task_dir / "report.json").write_text(
            json.dumps({"scores": [{"reward": 1.0}], "normal_termination": True}),
            encoding="utf-8",
        )
        s_timeout = run_comem_smoke._extract_task_summary("t_to", task_dir, 0, True, 900.0)
        assert s_timeout["status"] == "timed_out"
        assert s_timeout["normal_termination"] is False

        s_rc = run_comem_smoke._extract_task_summary("t_rc", task_dir, 1, False, 30.0)
        assert s_rc["status"] == "error"
        assert s_rc["normal_termination"] is False

    def test_missing_report_json(self, tmp_path: Path) -> None:
        task_dir = tmp_path / "missing"
        task_dir.mkdir()
        s_timeout = run_comem_smoke._extract_task_summary("t2", task_dir, 143, True, 900.0)
        assert s_timeout["status"] == "timeout_no_report"
        assert s_timeout["normal_termination"] is False
        s_fail = run_comem_smoke._extract_task_summary("t2", task_dir, 1, False, 12.0)
        assert s_fail["status"] == "failed_no_report"
        assert s_fail["normal_termination"] is False


class TestSmokeRunnerCliAndBaseline:
    def test_comem_command_and_env_pins_actor_guidance_and_subset(self, tmp_path: Path) -> None:
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args([
            "--baseline", "comem",
            "--comem-k", "6",
            "--prompt-version", "office-task-state-v2",
            "--max-tokens", "2048",
            "--per-result-char-cap", "12000",
            "--disable-thinking",
            "--include-covered-steps",
            "--agent-timeout-sec", "600",
            "--max-turns", "60",
            "--port", "8124",
            "--model-name", "qwen35-4b",
            "--model-dir", "/data3/zrw/models/Qwen3.5-4B",
            "--vllm-start-script", "/tmp/custom_vllm.sh",
        ])
        task_dir = tmp_path / "workbuddy-office-strict-single-gpu0-task1"
        cmd = run_comem_smoke._build_task_command("task1", task_dir, args)
        assert "--baseline" in cmd
        assert cmd[cmd.index("--baseline") + 1] == "comem"
        assert "--comem-k" in cmd
        assert cmd[cmd.index("--comem-k") + 1] == "6"
        assert "--agent-timeout-sec" in cmd
        assert cmd[cmd.index("--agent-timeout-sec") + 1] == "600.0"

        inherited = {
            "PATH": "/usr/bin",
            "WB_OFFICE_ACTOR_FINISH_GUIDANCE": "1",
            "WB_BENCH_SUBSET": "code",
        }
        env = run_comem_smoke._build_task_env(args, base_env=inherited)
        assert env["WB_OFFICE_ACTOR_FINISH_GUIDANCE"] == "0"
        assert env["WB_BENCH_SUBSET"] == "office"
        assert env["WB_OFFICE_MEMORY_BASE_URL"] == "http://127.0.0.1:8124"
        assert env["WB_OFFICE_MEMORY_MODEL"] == "qwen35-4b"
        assert env["WB_OFFICE_COMEM_PROMPT_VERSION"] == "office-task-state-v2"
        assert env["WB_OFFICE_COMEM_MAX_TOKENS"] == "2048"
        assert env["WB_OFFICE_COMEM_PER_RESULT_CHAR_CAP"] == "12000"
        assert env["WB_OFFICE_COMEM_DISABLE_THINKING"] == "1"
        assert env["WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS"] == "1"

    def test_full_baseline_omits_comem_flags_strips_memory_env_and_pins_actor_env(self, tmp_path: Path) -> None:
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args([
            "--baseline", "full",
            "--max-turns", "60",
            "--agent-timeout-sec", "550",
        ])
        task_dir = tmp_path / "workbuddy-office-strict-single-full-task1"
        cmd = run_comem_smoke._build_task_command("task1", task_dir, args)
        assert "--baseline" not in cmd
        assert "--comem-k" not in cmd
        assert "--agent-timeout-sec" in cmd
        assert cmd[cmd.index("--agent-timeout-sec") + 1] == "550.0"

        inherited = {
            "PATH": "/usr/bin",
            "WB_OFFICE_ACTOR_FINISH_GUIDANCE": "1",
            "WB_BENCH_SUBSET": "web",
            "WB_OFFICE_MEMORY_BASE_URL": "http://127.0.0.1:8123",
            "WB_OFFICE_COMEM_K": "4",
            "WB_OFFICE_COMEM_DISABLE_THINKING": "1",
        }
        env = run_comem_smoke._build_task_env(args, base_env=inherited)
        assert env["WB_OFFICE_ACTOR_FINISH_GUIDANCE"] == "0"
        assert env["WB_BENCH_SUBSET"] == "office"
        assert env["WB_OFFICE_MEMORY_MODE"] == "passthrough"
        assert "WB_OFFICE_MEMORY_BASE_URL" not in env
        assert "WB_OFFICE_COMEM_K" not in env
        assert "WB_OFFICE_COMEM_DISABLE_THINKING" not in env

    def test_run_one_task_refuses_non_empty_task_dir(self, tmp_path: Path) -> None:
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args(["--baseline", "full"])
        task_dir = tmp_path / "workbuddy-office-strict-single-full-task1"
        task_dir.mkdir()
        (task_dir / "report.json").write_text("{}", encoding="utf-8")

        with pytest.raises(FileExistsError, match="non-empty task_dir"):
            run_comem_smoke._run_one_task("task1", tmp_path, {"PATH": "/usr/bin"}, args)

    def test_run_one_task_skips_spawn_when_stop_event_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args(["--baseline", "full"])
        stop_event = threading.Event()
        stop_event.set()

        def fail_popen(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Popen must not be called when stop_event is set")

        monkeypatch.setattr(subprocess, "Popen", fail_popen)
        res = run_comem_smoke._run_one_task(
            "task1",
            tmp_path,
            {"PATH": "/usr/bin"},
            args,
            stop_event=stop_event,
            spawn_lock=threading.Lock(),
        )
        assert res["status"] == "cancelled"
        assert res["normal_termination"] is False

    def test_ensure_vllm_started_passes_model_dir_and_verifies_served_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}
        verified: list[tuple[int, str]] = []

        monkeypatch.setattr(run_comem_smoke, "_inspect_vllm_container", lambda _name: None)

        def fake_check_call(cmd: list[str], *, env: dict[str, str] | None = None, **_kwargs: Any) -> int:
            captured["cmd"] = cmd
            captured["env"] = env
            return 0

        monkeypatch.setattr(subprocess, "check_call", fake_check_call)
        monkeypatch.setattr(run_comem_smoke, "_wait_vllm_health", lambda _port, timeout_s=120: None)
        monkeypatch.setattr(
            run_comem_smoke,
            "_verify_vllm_served_model",
            lambda port, model: verified.append((port, model)),
        )

        started = run_comem_smoke._ensure_vllm_started(
            "zrw-qwen35-4b-vllm",
            1,
            8124,
            vllm_start_script="/custom/start.sh",
            model_dir="/data3/zrw/models/Qwen3.5-4B",
            served_name="qwen35-4b",
        )
        assert started is True
        assert captured["cmd"] == ["bash", "/custom/start.sh"]
        assert captured["env"]["GPU_ID"] == "1"
        assert captured["env"]["PORT"] == "8124"
        assert captured["env"]["CONTAINER_NAME"] == "zrw-qwen35-4b-vllm"
        assert captured["env"]["MODEL_DIR"] == "/data3/zrw/models/Qwen3.5-4B"
        assert captured["env"]["SERVED_NAME"] == "qwen35-4b"
        assert verified == [(8124, "qwen35-4b")]

    def test_ensure_vllm_started_stops_container_if_health_check_fails_after_create(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stopped: list[str] = []
        monkeypatch.setattr(run_comem_smoke, "_inspect_vllm_container", lambda _name: None)
        monkeypatch.setattr(subprocess, "check_call", lambda _cmd, **_kwargs: 0)
        monkeypatch.setattr(
            run_comem_smoke,
            "_wait_vllm_health",
            lambda _port, timeout_s=120: (_ for _ in ()).throw(RuntimeError("health timeout")),
        )
        monkeypatch.setattr(run_comem_smoke, "_stop_vllm", lambda name: stopped.append(name) or True)

        with pytest.raises(RuntimeError, match="health timeout"):
            run_comem_smoke._ensure_vllm_started("zrw-new-vllm", 1, 8124, served_name="qwen35-4b")
        assert stopped == ["zrw-new-vllm"]

    def test_ensure_vllm_started_stops_container_if_interrupted_during_create(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stopped: list[str] = []
        calls = {"n": 0}

        def fake_inspect(_name: str) -> dict[str, Any] | None:
            calls["n"] += 1
            if calls["n"] == 1:
                return None
            return _fake_container_info(status="running")

        monkeypatch.setattr(run_comem_smoke, "_inspect_vllm_container", fake_inspect)
        monkeypatch.setattr(
            subprocess,
            "check_call",
            lambda _cmd, **_kwargs: (_ for _ in ()).throw(SystemExit(143)),
        )
        monkeypatch.setattr(run_comem_smoke, "_stop_vllm", lambda name: stopped.append(name) or True)

        with pytest.raises(SystemExit):
            run_comem_smoke._ensure_vllm_started("zrw-new-vllm", 1, 8124, served_name="qwen35-4b")
        assert stopped == ["zrw-new-vllm"]

    def test_ensure_vllm_started_checks_default_model_dir_when_omitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Container mounts Qwen3.5-4B, but caller omitted --model-dir with default start script
        # (which defaults to CoMem-GRPO-GLM-Qwen3-4B) -> must reject!
        info = _fake_container_info(
            status="running",
            gpu_id="0",
            port="8123",
            model_dir="/data3/zrw/models/Qwen3.5-4B",
            served_name="comem-qwen3-4b",
        )
        monkeypatch.setattr(run_comem_smoke, "_inspect_vllm_container", lambda _name: info)
        with pytest.raises(RuntimeError, match="mounts"):
            run_comem_smoke._ensure_vllm_started(
                "zrw-comem-vllm",
                0,
                8123,
                served_name="comem-qwen3-4b",
            )

    @pytest.mark.parametrize(
        "override_kwargs,match",
        [
            ({"model_dir": "/data3/zrw/models/CoMem-GRPO-GLM-Qwen3-4B"}, "mounts"),
            ({"served_name": "comem-qwen3-4b"}, "serves"),
            ({"gpu_id": "0"}, "uses GPUs"),
            ({"port": "8123"}, "binds host ports"),
        ],
    )
    def test_ensure_vllm_started_rejects_mismatched_existing_stopped_container(
        self,
        monkeypatch: pytest.MonkeyPatch,
        override_kwargs: dict[str, str],
        match: str,
    ) -> None:
        info = _fake_container_info(status="exited", **override_kwargs)
        monkeypatch.setattr(run_comem_smoke, "_inspect_vllm_container", lambda _name: info)

        def fail_start(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("docker start must not be called on mismatched container")

        monkeypatch.setattr(subprocess, "check_call", fail_start)
        with pytest.raises(RuntimeError, match=match):
            run_comem_smoke._ensure_vllm_started(
                "zrw-qwen35-4b-vllm",
                1,
                8124,
                model_dir="/data3/zrw/models/Qwen3.5-4B",
                served_name="qwen35-4b",
            )

    def test_verify_vllm_served_model_checks_models_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Resp:
            status = 200

            def __init__(self, body: dict[str, Any]) -> None:
                self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

            def read(self) -> bytes:
                return self._buf.read()

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

        monkeypatch.setattr(
            run_comem_smoke.urllib.request,
            "urlopen",
            lambda _url, timeout=10: _Resp({"data": [{"id": "qwen35-4b"}]}),
        )
        run_comem_smoke._verify_vllm_served_model(8124, "qwen35-4b")
        with pytest.raises(RuntimeError, match="expected 'comem-qwen3-4b'"):
            run_comem_smoke._verify_vllm_served_model(8124, "comem-qwen3-4b")

    def test_main_does_not_stop_preexisting_running_vllm_container(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "comem-reuse"
        monkeypatch.setattr(run_comem_smoke, "_ensure_vllm_started", lambda *_a, **_kw: False)
        monkeypatch.setattr(
            run_comem_smoke,
            "_stop_vllm",
            lambda _name: (_ for _ in ()).throw(AssertionError("must not stop pre-existing container")),
        )
        monkeypatch.setattr(run_comem_smoke, "_gpu_snapshot", lambda gpu_id: {"gpu_id": gpu_id})
        monkeypatch.setattr(
            run_comem_smoke,
            "_run_one_task",
            lambda tid, _root, _env, _args, **_kwargs: {
                "task_id": tid,
                "status": "ok",
                "reward": 0.9,
                "normal_termination": True,
            },
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "comem",
                "--tasks", "analyst-forecast-extract-L3-018",
                "--run-dir", str(run_dir),
            ],
        )
        assert run_comem_smoke.main() == 0
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert "vllm_stopped" not in summary
        assert summary["all_tasks_ok"] is True
        assert summary["all_normal_terminated"] is True

    def test_main_returns_nonzero_when_any_task_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "full-fail"
        monkeypatch.setattr(
            run_comem_smoke,
            "_run_one_task",
            lambda tid, _root, _env, _args, **_kwargs: {
                "task_id": tid,
                "status": "error" if tid == "t_bad" else "ok",
                "reward": None if tid == "t_bad" else 0.9,
                "normal_termination": False if tid == "t_bad" else True,
            },
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--tasks", "t_ok", "t_bad",
                "--run-dir", str(run_dir),
            ],
        )
        rc = run_comem_smoke.main()
        assert rc == 1
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "completed_with_errors"
        assert summary["all_tasks_ok"] is False
        assert summary["all_normal_terminated"] is False
        assert summary["failed_tasks"] == ["t_bad"]

    def test_main_full_baseline_requires_normal_termination_and_reward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "g0-disqualified"
        monkeypatch.setattr(
            run_comem_smoke,
            "_run_one_task",
            lambda tid, _root, _env, _args, **_kwargs: {
                "task_id": tid,
                "status": "ok",
                "reward": None if tid == "t_noreward" else 0.95,
                "normal_termination": False if tid == "t_nonorm" else True,
            },
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--tasks", "t_nonorm", "t_noreward",
                "--run-dir", str(run_dir),
            ],
        )
        rc = run_comem_smoke.main()
        assert rc == 1
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["all_tasks_ok"] is False
        assert summary["all_normal_terminated"] is False
        assert summary["failed_tasks"] == ["t_nonorm", "t_noreward"]

    def test_main_stage0_flag_rejects_disallowed_tasks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--stage0",
                "--tasks", "portfolio-valuation-limits-L4-009",
                "--run-dir", str(tmp_path / "stage0-bad"),
            ],
        )
        with pytest.raises(SystemExit) as excinfo:
            run_comem_smoke.main()
        assert excinfo.value.code == 2

    def test_main_full_baseline_skips_vllm_lifecycle_and_records_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "full-smoke"

        def fail_vllm(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("vLLM helper must not be called for --baseline full")

        monkeypatch.setattr(run_comem_smoke, "_ensure_vllm_started", fail_vllm)
        monkeypatch.setattr(run_comem_smoke, "_wait_vllm_health", fail_vllm)
        monkeypatch.setattr(run_comem_smoke, "_verify_vllm_served_model", fail_vllm)
        monkeypatch.setattr(run_comem_smoke, "_stop_vllm", fail_vllm)
        monkeypatch.setattr(run_comem_smoke, "_gpu_snapshot", fail_vllm)
        monkeypatch.setattr(
            run_comem_smoke,
            "_run_one_task",
            lambda tid, _root, _env, _args, **_kwargs: {
                "task_id": tid,
                "status": "ok",
                "reward": 0.9,
                "normal_termination": True,
            },
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--stage0",
                "--tasks", "analyst-forecast-extract-L3-018",
                "--agent-timeout-sec", "600",
                "--per-result-char-cap", "12000",
                "--disable-thinking",
                "--include-covered-steps",
                "--model-dir", "/data3/zrw/models/Qwen3.5-4B",
                "--vllm-start-script", "/tmp/start.sh",
                "--run-dir", str(run_dir),
            ],
        )

        rc = run_comem_smoke.main()
        assert rc == 0
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "completed"
        assert summary["all_tasks_ok"] is True
        assert summary["all_normal_terminated"] is True
        assert summary["config"]["baseline"] == "full"
        assert summary["config"]["stage0"] is True
        assert summary["config"]["agent_timeout_sec"] == 600.0
        assert summary["config"]["per_result_char_cap"] == 12000
        assert summary["config"]["disable_thinking"] is True
        assert summary["config"]["include_covered_steps"] is True
        assert summary["config"]["model_dir"] == "/data3/zrw/models/Qwen3.5-4B"
        assert summary["config"]["vllm_start_script"] == "/tmp/start.sh"
        assert "vllm_stopped" not in summary
        assert summary["tasks"]["analyst-forecast-extract-L3-018"]["normal_termination"] is True

    def test_run_one_task_logs_norm_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args(["--baseline", "full", "--trial-timeout-seconds", "30"])

        class _FakeProc:
            def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
                out_idx = cmd.index("--output") + 1
                task_dir = Path(cmd[out_idx])
                (task_dir / "report.json").write_text(
                    json.dumps({
                        "scores": [{"reward": 0.95}],
                        "strict_audit": {"all_strict": True},
                        "docker": {"cleanup_passed": True},
                        "normal_termination": True,
                    }),
                    encoding="utf-8",
                )

            def wait(self, timeout: float | None = None) -> int:
                return 0

        monkeypatch.setattr(subprocess, "Popen", _FakeProc)
        summary = run_comem_smoke._run_one_task(
            "analyst-forecast-extract-L3-018",
            tmp_path,
            {"PATH": "/usr/bin"},
            args,
        )
        assert summary["normal_termination"] is True
        captured = capsys.readouterr().out
        assert "norm=True" in captured


class TestUpstreamActorConfiguration:
    def test_resolve_upstream_settings_defaults_and_custom_maas(self) -> None:
        api_key_env, actor_model, upstream_url = run_single_strict._resolve_upstream_settings({})
        assert api_key_env == "DEEPSEEK_API_KEY"
        assert actor_model == "deepseek-chat"
        assert upstream_url == "https://api.deepseek.com/beta/chat/completions"

        maas_url = "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
        api_key_env, actor_model, upstream_url = run_single_strict._resolve_upstream_settings({
            "WB_OFFICE_API_KEY_ENV": "MAAS_API_KEY",
            "WB_OFFICE_DEEPSEEK_MODEL": "deepseek-v4-pro",
            "WB_OFFICE_UPSTREAM_URL": maas_url,
        })
        assert api_key_env == "MAAS_API_KEY"
        assert actor_model == "deepseek-v4-pro"
        assert upstream_url == maas_url

        # Loopback http allowed for local tests
        _, _, local_url = run_single_strict._resolve_upstream_settings({
            "WB_OFFICE_UPSTREAM_URL": "http://127.0.0.1:9000/v1/chat/completions",
        })
        assert local_url == "http://127.0.0.1:9000/v1/chat/completions"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://example.com/v1/chat/completions",
            "http://localhost.evil.com/v1/chat/completions",
            "ftp://api.deepseek.com/v1",
            "https://user:secret_tok_123@api.deepseek.com/v1/chat/completions",
            "https://api.deepseek.com:notaport/v1/chat/completions",
            "https://:443/v1/chat/completions",
        ],
    )
    def test_resolve_upstream_settings_rejects_insecure_url_without_echoing(self, bad_url: str) -> None:
        with pytest.raises(ValueError, match="upstream URL") as excinfo:
            run_single_strict._resolve_upstream_settings({"WB_OFFICE_UPSTREAM_URL": bad_url})
        assert "secret_tok_123" not in str(excinfo.value)
        assert bad_url not in str(excinfo.value)

    @pytest.mark.parametrize("bad_env", ["sk-not-an-env-name", "1BAD_NAME", "密钥_KEY"])
    def test_resolve_upstream_settings_rejects_invalid_api_key_env(self, bad_env: str) -> None:
        with pytest.raises(ValueError, match="WB_OFFICE_API_KEY_ENV") as excinfo:
            run_single_strict._resolve_upstream_settings({"WB_OFFICE_API_KEY_ENV": bad_env})
        assert bad_env not in str(excinfo.value)

    @pytest.mark.parametrize(
        "bad_args",
        [
            ["--upstream-url", "https://user:secret_tok_456@example.com/v1"],
            ["--upstream-url", "https://example.com:badport/v1"],
            ["--upstream-url", "https://:443/v1"],
            ["--actor-model", "   "],
            ["--api-key-env", "sk-secret-key"],
        ],
    )
    def test_smoke_main_rejects_invalid_upstream_cli_args_without_echoing_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bad_args: list[str]
    ) -> None:
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                *bad_args,
                "--run-dir", str(tmp_path / "bad-cli"),
            ],
        )
        with pytest.raises(SystemExit) as excinfo:
            run_comem_smoke.main()
        assert excinfo.value.code == 2
        stderr = capsys.readouterr().err
        assert "secret_tok_456" not in stderr
        assert "sk-secret-key" not in stderr

    @pytest.mark.parametrize("baseline", ["full", "comem"])
    def test_smoke_build_task_env_forwards_and_clears_upstream_flags(self, baseline: str) -> None:
        maas_url = "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
        parser = run_comem_smoke._build_parser()
        args = parser.parse_args([
            "--baseline", baseline,
            "--upstream-url", maas_url,
            "--actor-model", "deepseek-v4-pro",
            "--api-key-env", "MAAS_API_KEY",
        ])
        env = run_comem_smoke._build_task_env(args, base_env={"PATH": "/usr/bin"})
        assert env["WB_OFFICE_UPSTREAM_URL"] == maas_url
        assert env["WB_OFFICE_DEEPSEEK_MODEL"] == "deepseek-v4-pro"
        assert env["WB_OFFICE_API_KEY_ENV"] == "MAAS_API_KEY"

        # Omitting the flags strips inherited overrides to prevent cross-run leakage.
        default_args = parser.parse_args(["--baseline", baseline])
        clean_env = run_comem_smoke._build_task_env(
            default_args,
            base_env={
                "PATH": "/usr/bin",
                "WB_OFFICE_UPSTREAM_URL": maas_url,
                "WB_OFFICE_DEEPSEEK_MODEL": "deepseek-v4-pro",
                "WB_OFFICE_API_KEY_ENV": "MAAS_API_KEY",
            },
        )
        assert "WB_OFFICE_UPSTREAM_URL" not in clean_env
        assert "WB_OFFICE_DEEPSEEK_MODEL" not in clean_env
        assert "WB_OFFICE_API_KEY_ENV" not in clean_env

    def test_smoke_main_records_upstream_config_and_rejects_bad_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        maas_url = "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
        run_dir = tmp_path / "maas-full"
        monkeypatch.setattr(
            run_comem_smoke,
            "_run_one_task",
            lambda tid, _root, _env, _args, **_kwargs: {
                "task_id": tid,
                "status": "ok",
                "reward": 0.9,
                "normal_termination": True,
            },
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--stage0",
                "--tasks", "analyst-forecast-extract-L3-018",
                "--upstream-url", maas_url,
                "--actor-model", "deepseek-v4-pro",
                "--api-key-env", "MAAS_API_KEY",
                "--run-dir", str(run_dir),
            ],
        )
        assert run_comem_smoke.main() == 0
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["config"]["upstream_url"] == maas_url
        assert summary["config"]["actor_model"] == "deepseek-v4-pro"
        assert summary["config"]["api_key_env"] == "MAAS_API_KEY"

        monkeypatch.setattr(
            "sys.argv",
            [
                "run_comem_smoke.py",
                "--baseline", "full",
                "--upstream-url", "http://example.com/v1/chat/completions",
                "--run-dir", str(tmp_path / "bad-url"),
            ],
        )
        with pytest.raises(SystemExit) as excinfo:
            run_comem_smoke.main()
        assert excinfo.value.code == 2

