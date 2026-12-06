"""Unit tests for the WorkBuddy Office ACON train-free baseline."""

from __future__ import annotations

from copy import deepcopy
import json

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.acon_core import (
    ACON_HIST_GUIDELINE_DEFAULT,
    ACON_OBS_GUIDELINE_DEFAULT,
    ACONCompressor,
    OfficeACONCore,
)
from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_REJECTION_KEYS,
    COMEM_REPETITION_DETECTION,
)
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import TrialIdentity


def _identity(task_id: str = "task-1") -> TrialIdentity:
    return TrialIdentity(run_id="run-1", task_id=task_id, attempt_id="1", session_id="sess-1")


def _tool_turn(
    idx: int,
    result_text: str = "ok",
    *,
    tool_name: str = "Bash",
    thought: str = "",
) -> list[dict]:
    call_id = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": thought,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": f'{{"step": {idx}}}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": result_text},
    ]


class _FakeHttp:
    def __init__(self, responses: list[dict] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.responses = list(responses or [])

    def post(self, path: str, body: dict) -> dict:
        self.calls.append((path, body))
        if self.responses:
            return self.responses.pop(0)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "</think>\nCompressed facts: ok\nassistant\n```\n```"
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 18},
        }


class _FakeCompressor:
    def __init__(
        self,
        *,
        obs_fail: bool = False,
        hist_fail: bool = False,
        obs_override: dict | None = None,
        hist_override: dict | None = None,
    ) -> None:
        self.model = "fake-acon-model"
        self.obs_calls: list[dict] = []
        self.hist_calls: list[dict] = []
        self.obs_fail = obs_fail
        self.hist_fail = hist_fail
        self.obs_override = obs_override
        self.hist_override = hist_override

    def compress_observation(
        self,
        *,
        task_goal: str,
        recent_context: str,
        tool_name: str,
        observation: str,
    ) -> dict:
        self.obs_calls.append({
            "task_goal": task_goal,
            "recent_context": recent_context,
            "tool_name": tool_name,
            "observation": observation,
        })
        if self.obs_fail:
            raise RuntimeError("obs compressor timeout")
        base = {
            "summary": f"Obs#{len(self.obs_calls)}[{tool_name}]",
            "latency_ms": 15,
            "prompt_tokens": 80,
            "completion_tokens": 12,
            "finish_reason": "stop",
        }
        if self.obs_override:
            base.update(self.obs_override)
        return base

    def compress_history(self, *, task_goal: str, conversation: str) -> dict:
        self.hist_calls.append({
            "task_goal": task_goal,
            "conversation": conversation,
        })
        if self.hist_fail:
            raise RuntimeError("hist compressor unavailable")
        base = {
            "summary": f"Hist#{len(self.hist_calls)} ({len(conversation)} chars)",
            "latency_ms": 30,
            "prompt_tokens": 200,
            "completion_tokens": 40,
            "finish_reason": "stop",
        }
        if self.hist_override:
            base.update(self.hist_override)
        return base


def test_acon_compressor_payload_tail_sanitization_and_guidelines(tmp_path):
    http = _FakeHttp()
    compressor = ACONCompressor(
        http,
        "deepseek-chat",
        max_output_tokens=1024,
        repetition_detection=True,
        disable_thinking=True,
        temperature=0.0,
    )
    res_obs = compressor.compress_observation(
        task_goal="Summarize sales.xlsx",
        recent_context="[Step 1] read dir",
        tool_name="ReadFile",
        observation="row1\nrow2\nrow3",
    )
    assert res_obs["summary"] == "Compressed facts: ok"
    assert res_obs["prompt_tokens"] == 120
    assert res_obs["completion_tokens"] == 18
    assert res_obs["finish_reason"] == "stop"

    path, body = http.calls[0]
    assert path == "v1/chat/completions"
    assert body["model"] == "deepseek-chat"
    assert body["max_tokens"] == 1024
    assert body["temperature"] == 0.0
    assert body["repetition_detection"] == COMEM_REPETITION_DETECTION
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    prompt_text = body["messages"][0]["content"]
    assert ACON_OBS_GUIDELINE_DEFAULT in prompt_text
    assert "Summarize sales.xlsx" in prompt_text
    assert "ReadFile" in prompt_text
    assert "row1\nrow2\nrow3" in prompt_text

    res_hist = compressor.compress_history(
        task_goal="Summarize sales.xlsx",
        conversation="[Step 1]\nACTION: ...",
    )
    assert res_hist["summary"] == "Compressed facts: ok"
    hist_prompt = http.calls[1][1]["messages"][0]["content"]
    assert ACON_HIST_GUIDELINE_DEFAULT in hist_prompt
    assert "[Step 1]\nACTION: ..." in hist_prompt

    obs_file = tmp_path / "obs.txt"
    hist_file = tmp_path / "hist.txt"
    obs_file.write_text("Custom obs guideline\n", encoding="utf-8")
    hist_file.write_text("Custom hist guideline\n", encoding="utf-8")
    custom = ACONCompressor(
        http,
        "deepseek-chat",
        obs_guideline_path=obs_file,
        hist_guideline_path=str(hist_file),
        disable_thinking=False,
    )
    assert custom.obs_guideline == "Custom obs guideline"
    assert custom.hist_guideline == "Custom hist guideline"
    custom.compress_history(task_goal="Goal", conversation="Conv")
    assert "chat_template_kwargs" not in http.calls[2][1]
    assert "repetition_detection" not in http.calls[2][1]
    assert "Custom hist guideline" in http.calls[2][1]["messages"][0]["content"]


def test_acon_compressor_validation_and_guideline_errors(tmp_path):
    http = _FakeHttp()
    with pytest.raises(ValueError):
        ACONCompressor(http, "")
    with pytest.raises(ValueError):
        ACONCompressor(http, "model", max_output_tokens=0)
    with pytest.raises(ValueError):
        ACONCompressor(http, "model", max_output_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        ACONCompressor(http, "model", obs_guideline_path=tmp_path / "missing.txt")
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        ACONCompressor(http, "model", hist_guideline_path=empty_file)
    with pytest.raises(ValueError):
        ACONCompressor(http, "model", obs_guideline_path="  ")
    with pytest.raises(ValueError):
        ACONCompressor(http, "model", obs_guideline_path=tmp_path)


def test_acon_observation_compression_caching_and_ineffective_skip():
    comp = _FakeCompressor()
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Analyze report"),
        compressor=comp,
        obs_threshold_chars=50,
        hist_threshold_chars=10_000,
        keep_recent_turns=2,
    )
    ident = _identity()
    static = [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "Analyze report"},
    ]

    # Turn 1: large observation (> 50 chars); Turn 2: small observation (<= 50 chars).
    # CBC confirms turn 1 on request 2, turn 2 on request 3.
    large_obs = "X" * 120
    small_obs = "short-ok"
    msgs1 = static + _tool_turn(1, large_obs, tool_name="ReadTable")
    core.observe(ident, {"messages": msgs1}, request_hash="r1", sequence=1, previous_context="")
    assert comp.obs_calls == []  # pending confirmation

    msgs2 = msgs1 + _tool_turn(2, small_obs, tool_name="Bash")
    core.observe(ident, {"messages": msgs2}, request_hash="r2", sequence=2, previous_context="")
    assert len(comp.obs_calls) == 1
    assert comp.obs_calls[0]["tool_name"] == "ReadTable"
    assert comp.obs_calls[0]["observation"] == large_obs

    projected2 = core.project_request({"messages": msgs2}, sequence=2)
    assert core.projection_changed({"messages": msgs2}, projected2) is True
    assert projected2["messages"][:2] == static
    # Assistant message untouched, tool message replaced in-place.
    assert projected2["messages"][2] == msgs2[2]
    assert projected2["messages"][3]["role"] == "tool"
    assert projected2["messages"][3]["content"].startswith(
        "[ACON compressed observation (120 -> "
    )
    assert "Obs#1[ReadTable]" in projected2["messages"][3]["content"]
    # Pending turn 2 remains raw.
    assert projected2["messages"][4:] == msgs2[4:]

    # Confirm turn 2 (small): should NOT invoke obs compressor.
    msgs3 = msgs2 + _tool_turn(3, "Y" * 80, tool_name="Check")
    core.observe(ident, {"messages": msgs3}, request_hash="r3", sequence=3, previous_context="")
    assert len(comp.obs_calls) == 1

    # Confirm turn 3 with ineffective compression (len(compressed) >= len(raw_obs)).
    comp.obs_override = {"summary": "Z" * 80}
    msgs4 = msgs3 + _tool_turn(4, "end", tool_name="Done")
    core.observe(ident, {"messages": msgs4}, request_hash="r4", sequence=4, previous_context="")
    assert len(comp.obs_calls) == 2
    projected4 = core.project_request({"messages": msgs4}, sequence=4)
    # Turn 3 stays raw because compressed was >= raw length.
    assert projected4["messages"][7]["content"] == "Y" * 80
    m = core.metrics()
    assert m["obs_compression_count"] == 1
    assert m["rejected_count"] == 1
    assert m["rejection_counts"]["ineffective_compression"] == 1
    assert m["memory_prompt_tokens"] == 160
    assert m["memory_completion_tokens"] == 24


def test_acon_history_compression_chaining_and_projection_placement():
    comp = _FakeCompressor()
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Build summary"),
        compressor=comp,
        obs_threshold_chars=80,
        hist_threshold_chars=450,
        keep_recent_turns=2,
    )
    ident = _identity()
    static = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Build summary"},
    ]
    msgs = list(static)
    for step in range(1, 7):
        obs = f"STEP{step}_DATA_" + ("A" * 110)
        msgs = msgs + _tool_turn(step, obs, tool_name="ToolX")
        body = {"messages": deepcopy(msgs)}
        update = core.observe(ident, body, request_hash=f"h{step}", sequence=step, previous_context="")

    # After step 6, 5 turns are confirmed (turns 0..4); turns[0:2] compressed at step 5 (464 chars > 450),
    # while turns[2:3] alone is below 450 so covered_turns remains 2.
    assert len(core.transitions) == 5
    assert update.covered_turns == 2
    assert len(comp.hist_calls) == 1
    # History compressor must have received cached compressed obs (not raw 110-char AAAA).
    assert "Obs#1[ToolX]" in comp.hist_calls[0]["conversation"]
    assert "A" * 110 not in comp.hist_calls[0]["conversation"]

    projected = core.project_request({"messages": msgs}, sequence=6)
    assert projected["messages"][:2] == static
    assert projected["messages"][2]["role"] == "user"
    assert projected["messages"][2]["content"].startswith(
        '<acon_compressed_history covered_steps="1..2">\n'
    )
    assert projected["messages"][2]["content"].endswith("\n</acon_compressed_history>")
    assert update.context == projected["messages"][2]["content"]
    # Turns 2..4 (covered_turns..confirmed-1) remain with cached obs; pending turn 5 stays raw.
    # Span indices in msgs: static(2) + 2 dropped turns(4) = index 6 onwards.
    assert len(projected["messages"]) == 2 + 1 + (len(msgs) - 2 - 4)
    assert "Obs#3[ToolX]" in projected["messages"][4]["content"]
    assert projected["messages"][-1]["content"].startswith("STEP6_DATA_")

    # Step 7 confirms turn 5 -> turns[2:4] exceeds 450 -> incremental chaining includes previous summary.
    prev_summary = core.history_summary
    msgs = msgs + _tool_turn(7, "STEP7_DATA_" + ("B" * 110), tool_name="ToolY")
    update7 = core.observe(
        ident, {"messages": deepcopy(msgs)}, request_hash="h7", sequence=7, previous_context=update.context,
    )
    assert update7.covered_turns == 4
    assert len(comp.hist_calls) == 2
    assert "Previous Compressed History (covering steps 1..2):" in comp.hist_calls[-1]["conversation"]
    assert prev_summary in comp.hist_calls[-1]["conversation"]
    assert "Obs#3[ToolX]" in comp.hist_calls[-1]["conversation"]

    # Deterministic sequence-indexed replay for sequence=6 still returns covered_turns=2 state!
    replay6 = core.project_request({"messages": msgs[:len(msgs) - 2]}, sequence=6)
    assert '<acon_compressed_history covered_steps="1..2">' in replay6["messages"][2]["content"]


def test_acon_history_does_not_retrigger_on_large_recent_turns_or_summary():
    comp = _FakeCompressor(hist_override={"summary": "S" * 500})
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        compressor=comp,
        obs_threshold_chars=10_000,
        hist_threshold_chars=250,
        keep_recent_turns=2,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}]
    # Two initial turns (first confirmed at step 2, second at step 3); third turn gives target_cover=1.
    # Make turns 1..2 exceed hist_threshold_chars so step 4 compresses turn 0 -> covered_turns=1.
    for step in range(1, 5):
        obs = ("L" * 300) if step in (1, 3) else "tiny"
        msgs = msgs + _tool_turn(step, obs)
        core.observe(ident, {"messages": deepcopy(msgs)}, request_hash=f"h{step}", sequence=step, previous_context="")
    assert core.covered_turns == 1
    assert core.hist_compression_count == 1

    # Next turn has a tiny compressible turn[1:2] while recent turns and history_summary are large (>250).
    # History compression must NOT re-fire.
    comp.hist_override = {"summary": "S2" * 300}
    msgs = msgs + _tool_turn(5, "tiny")
    core.observe(ident, {"messages": deepcopy(msgs)}, request_hash="h5", sequence=5, previous_context="")
    assert core.covered_turns == 1
    assert core.hist_compression_count == 1


@pytest.mark.parametrize(
    ("override", "rejection_reason", "rejection_bucket"),
    [
        ({"summary": "Truncated", "finish_reason": "length"}, "output_truncated", "length"),
        ({"summary": "Looped", "finish_reason": "repetition"}, "output_repetition", "repetition"),
        ({"summary": "Aborted", "finish_reason": "abort"}, "output_aborted", "abort"),
        ({"summary": "No finish", "finish_reason": None}, "missing_finish_reason", "missing_finish_reason"),
        ({"summary": "Filtered", "finish_reason": "content_filter"}, "unknown_finish_reason", "unknown_finish_reason"),
        ({"summary": "   ", "finish_reason": "stop"}, "empty_summary", "empty_summary"),
    ],
)
def test_acon_rejects_incomplete_or_empty_outputs_safely(
    override, rejection_reason, rejection_bucket, tmp_path, monkeypatch,
):
    trajectory = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    comp = _FakeCompressor(obs_override=override, hist_override=override)
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        compressor=comp,
        obs_threshold_chars=20,
        hist_threshold_chars=100,
        keep_recent_turns=1,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}]
    for step in range(1, 5):
        msgs = msgs + _tool_turn(step, "R" * 60)
        update = core.observe(ident, {"messages": msgs}, request_hash=f"h{step}", sequence=step, previous_context="")

    assert update.covered_turns == 0
    assert core.obs_cache == {}
    projected = core.project_request({"messages": msgs}, sequence=4)
    assert core.projection_changed({"messages": msgs}, projected) is False

    m = core.metrics()
    assert m["obs_compression_count"] == 0
    assert m["hist_compression_count"] == 0
    assert m["rejected_count"] >= 3
    assert m["rejection_counts"][rejection_bucket] >= 3
    events = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines()]
    assert any(e["method"] == "acon" and e["component"] == "observation" and e["rejection_reason"] == rejection_reason for e in events)
    assert any(e["method"] == "acon" and e["component"] == "history" and e["rejection_reason"] == rejection_reason for e in events)


def test_acon_unchanged_history_summary_rejected():
    comp = _FakeCompressor()
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        compressor=comp,
        obs_threshold_chars=10_000,
        hist_threshold_chars=100,
        keep_recent_turns=1,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}]
    for step in range(1, 4):
        msgs = msgs + _tool_turn(step, "D" * 80)
        core.observe(ident, {"messages": msgs}, request_hash=f"h{step}", sequence=step, previous_context="")
    assert core.covered_turns == 1
    first_summary = core.history_summary

    comp.hist_override = {"summary": first_summary}
    msgs = msgs + _tool_turn(4, "D" * 80)
    core.observe(ident, {"messages": msgs}, request_hash="h4", sequence=4, previous_context="")
    assert core.covered_turns == 1
    assert core.metrics()["rejection_counts"]["unchanged_summary"] == 1


def test_acon_fails_safe_on_compressor_exceptions_and_emits_events(tmp_path, monkeypatch):
    trajectory = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    comp = _FakeCompressor(obs_fail=True, hist_fail=True)
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        compressor=comp,
        obs_threshold_chars=20,
        hist_threshold_chars=100,
        keep_recent_turns=1,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}]
    for step in range(1, 4):
        msgs = msgs + _tool_turn(step, "E" * 80)
        update = core.observe(ident, {"messages": msgs}, request_hash=f"h{step}", sequence=step, previous_context="")

    assert update.covered_turns == 0
    assert core.obs_cache == {}
    assert core.close(ident) is None
    m = core.metrics()
    assert m["baseline"] == "acon"
    assert m["execution_mode"] == "synchronous"
    assert m["projection_policy"] == "acon_obs_and_history_compression"
    assert m["memory_model"] == "fake-acon-model"
    assert m["memory_failure_count"] >= 2
    assert m["memory_failure_types"] == ["RuntimeError"]
    expected_keys = set(COMEM_REJECTION_KEYS)
    assert set(m["rejection_counts"].keys()) == expected_keys
    # Mutating metrics dict must not mutate internal rejection_counts.
    m["rejection_counts"]["length"] = 999
    assert core.metrics()["rejection_counts"]["length"] == 0

    events = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines()]
    assert any(e["component"] == "observation" and e.get("error_type") == "RuntimeError" for e in events)
    assert any(e["component"] == "history" and e.get("error_type") == "RuntimeError" for e in events)


def test_acon_core_validation_errors():
    comp = _FakeCompressor()
    task = TaskSpec("workbuddy", "1.0", "task-1", "Task")
    with pytest.raises(ValueError):
        OfficeACONCore(task=task, compressor=comp, obs_threshold_chars=0)
    with pytest.raises(ValueError):
        OfficeACONCore(task=task, compressor=comp, hist_threshold_chars=0)
    with pytest.raises(ValueError):
        OfficeACONCore(task=task, compressor=comp, keep_recent_turns=-1)
    with pytest.raises(ValueError):
        OfficeACONCore(task=task, compressor=comp, max_input_chars=500)

    core = OfficeACONCore(task=task, compressor=comp)
    with pytest.raises(ValueError, match="identity mismatch"):
        core.observe(
            _identity("wrong-task"),
            {"messages": [{"role": "user", "content": "hi"}]},
            request_hash="h1",
            sequence=1,
            previous_context="",
        )


def test_acon_parallel_tool_calls_selective_observation_compression():
    comp = _FakeCompressor()
    core = OfficeACONCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Parallel reads"),
        compressor=comp,
        obs_threshold_chars=40,
        hist_threshold_chars=10_000,
        keep_recent_turns=1,
    )
    ident = _identity()
    parallel_turn = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "ReadCSV", "arguments": '{"path": "a.csv"}'},
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "StatFile", "arguments": '{"path": "b.csv"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "name": "ReadCSV", "content": "R" * 100},
        {"role": "tool", "tool_call_id": "call_b", "name": "StatFile", "content": "tiny"},
    ]
    msgs = [{"role": "user", "content": "go"}] + parallel_turn
    core.observe(ident, {"messages": msgs}, request_hash="r1", sequence=1, previous_context="")
    msgs2 = msgs + _tool_turn(2, "done")
    core.observe(ident, {"messages": msgs2}, request_hash="r2", sequence=2, previous_context="")

    assert len(comp.obs_calls) == 1
    assert comp.obs_calls[0]["tool_name"] == "ReadCSV"
    projected = core.project_request({"messages": msgs2}, sequence=2)
    assert "Obs#1[ReadCSV]" in projected["messages"][2]["content"]
    assert projected["messages"][3]["content"] == "tiny"
