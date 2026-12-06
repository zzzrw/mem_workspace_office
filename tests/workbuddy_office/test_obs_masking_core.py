"""Unit tests for the WorkBuddy Office Observation Masking baseline."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.obs_masking_core import (
    OBS_MASK_DEFAULT_WINDOW,
    OfficeObsMaskingCore,
)
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import SessionMemoryMiddleware, TrialIdentity


def _identity(task_id: str = "task-1") -> TrialIdentity:
    return TrialIdentity(run_id="run-1", task_id=task_id, attempt_id="1", session_id="sess-1")


def _task(task_id: str = "task-1") -> TaskSpec:
    return TaskSpec("workbuddy", "1.0", task_id, "Task instruction")


def _tool_turn(
    idx: int,
    result_content: object = "ok",
    *,
    reasoning_content: str | None = None,
    assistant_content: str = "",
) -> list[dict]:
    call_id = f"call_{idx}"
    assistant: dict = {
        "role": "assistant",
        "content": assistant_content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "Bash", "arguments": f'{{"command": "echo {idx}"}}'},
            }
        ],
    }
    if reasoning_content is not None:
        assistant["reasoning_content"] = reasoning_content
    return [
        assistant,
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": "Bash",
            "content": result_content,
        },
    ]


def _parallel_tool_turn(idx: int, results: list[tuple[str, object]]) -> list[dict]:
    tool_calls = []
    tool_msgs = []
    for sub_idx, (tool_name, content) in enumerate(results, start=1):
        call_id = f"call_{idx}_{sub_idx}"
        tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": f'{{"step": {idx}, "sub": {sub_idx}}}'},
        })
        tool_msgs.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": content,
        })
    return [
        {
            "role": "assistant",
            "content": f"Running batch {idx}",
            "reasoning_content": f"Need {len(results)} calls",
            "tool_calls": tool_calls,
        },
        *tool_msgs,
    ]


def test_default_window_constant() -> None:
    assert OBS_MASK_DEFAULT_WINDOW == 10


@pytest.mark.parametrize("bad_window", [0, -1, -10, True, False, 1.5, "10", None])
def test_invalid_window_m_rejected(bad_window: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        OfficeObsMaskingCore(task=_task(), window_m=bad_window)  # type: ignore[arg-type]


def test_task_identity_mismatch_rejected() -> None:
    core = OfficeObsMaskingCore(task=_task("task-1"), window_m=2)
    with pytest.raises(ValueError, match="identity mismatch"):
        core.observe(
            _identity("task-2"),
            {"messages": [{"role": "user", "content": "hi"}]},
            request_hash="h1",
            sequence=1,
            previous_context="",
        )


def test_placeholder_formatting_single_multiline_and_non_str() -> None:
    assert OfficeObsMaskingCore._mask_placeholder("short output") == (
        "Previous output omitted for brevity."
    )
    assert OfficeObsMaskingCore._mask_placeholder("") == (
        "Previous output omitted for brevity."
    )
    assert OfficeObsMaskingCore._mask_placeholder(None) == (
        "Previous output omitted for brevity."
    )
    assert OfficeObsMaskingCore._mask_placeholder("single line\n") == (
        "Previous output omitted for brevity."
    )
    assert OfficeObsMaskingCore._mask_placeholder("line 1\nline 2\nline 3") == (
        "Previous 3 lines omitted for brevity."
    )
    structured = {"b": 2, "a": 1}
    assert OfficeObsMaskingCore._mask_placeholder(structured) == (
        "Previous output omitted for brevity."
    )
    assert OfficeObsMaskingCore._mask_placeholder({"text": "x\ny"}) == (
        "Previous output omitted for brevity."
    )


def test_window_boundary_and_verbatim_preservation() -> None:
    core = OfficeObsMaskingCore(task=_task(), window_m=2)
    ident = _identity()
    base = [
        {"role": "system", "content": "You are an office agent."},
        {"role": "user", "content": "Complete the quarterly report."},
    ]

    turn1 = _tool_turn(
        1,
        "line1\nline2\nline3\n" + "x" * 100,
        reasoning_content="Let me inspect step 1.",
        assistant_content="Running step 1.",
    )
    turn2 = _tool_turn(
        2,
        "y" * 80,
        reasoning_content="Now step 2.",
        assistant_content="Running step 2.",
    )
    turn3 = _tool_turn(
        3,
        "z" * 80,
        reasoning_content="Now step 3.",
        assistant_content="Running step 3.",
    )
    turn4 = _tool_turn(
        4,
        "latest output",
        reasoning_content="Now step 4.",
        assistant_content="Running step 4.",
    )

    # Sequence 1: 1 span -> pending, 0 confirmed
    msgs1 = base + turn1
    upd1 = core.observe(ident, {"messages": msgs1}, request_hash="h1", sequence=1, previous_context="")
    assert upd1.context == ""
    assert upd1.covered_turns == 0
    assert upd1.cursor == "0"
    proj1 = core.project_request({"messages": msgs1}, sequence=1)
    assert not core.projection_changed({"messages": msgs1}, proj1)

    # Sequence 2: 2 spans -> 1 confirmed (<= M=2)
    msgs2 = msgs1 + turn2
    upd2 = core.observe(ident, {"messages": msgs2}, request_hash="h2", sequence=2, previous_context="")
    assert upd2.cursor == "1"
    assert core.masked_turns == 0
    proj2 = core.project_request({"messages": msgs2}, sequence=2)
    assert not core.projection_changed({"messages": msgs2}, proj2)

    # Sequence 3: 3 spans -> 2 confirmed (== M=2, still untouched)
    msgs3 = msgs2 + turn3
    upd3 = core.observe(ident, {"messages": msgs3}, request_hash="h3", sequence=3, previous_context="")
    assert upd3.cursor == "2"
    assert core.masked_turns == 0
    proj3 = core.project_request({"messages": msgs3}, sequence=3)
    assert not core.projection_changed({"messages": msgs3}, proj3)

    # Sequence 4: 4 spans -> 3 confirmed (M + 1 = 3): turn 0 masked, turns 1..3 verbatim
    msgs4 = msgs3 + turn4
    orig4 = {"messages": deepcopy(msgs4)}
    upd4 = core.observe(ident, orig4, request_hash="h4", sequence=4, previous_context="")
    assert upd4.context == ""
    assert upd4.covered_turns == 0
    assert upd4.cursor == "3"
    assert core.masked_turns == 1

    proj4 = core.project_request(orig4, sequence=4)
    assert core.projection_changed(orig4, proj4)
    # Original must remain unmutated
    assert orig4["messages"][3]["content"] == turn1[1]["content"]

    p_msgs = proj4["messages"]
    assert len(p_msgs) == len(msgs4)
    # System and initial user preserved verbatim
    assert p_msgs[0] == base[0]
    assert p_msgs[1] == base[1]
    # Assistant message of masked turn 0 preserved verbatim (content, reasoning_content, tool_calls)
    assert p_msgs[2] == turn1[0]
    # Tool message of masked turn 0 has content masked, metadata preserved
    assert p_msgs[3]["role"] == "tool"
    assert p_msgs[3]["tool_call_id"] == "call_1"
    assert p_msgs[3]["name"] == "Bash"
    assert p_msgs[3]["content"] == "Previous 4 lines omitted for brevity."
    # Recent M turns (plus pending turn 4) preserved verbatim
    assert p_msgs[4:] == msgs4[4:]

    # Replay earlier sequence=2 remains unmasked
    replay2 = core.project_request({"messages": msgs2}, sequence=2)
    assert not core.projection_changed({"messages": msgs2}, replay2)
    assert replay2["messages"] == msgs2

    assert core.close(ident) is None


def test_parallel_tool_batches_cbc_confirmation_and_metrics(tmp_path, monkeypatch) -> None:
    trajectory = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))

    core = OfficeObsMaskingCore(task=_task(), window_m=1)
    ident = _identity()
    header = [{"role": "user", "content": "Batch task"}]

    long_single = "A" * 120
    long_multi = "row1\nrow2\nrow3\n" + "B" * 100
    t1 = _parallel_tool_turn(1, [("Read", long_single), ("Grep", long_multi)])
    t2 = _tool_turn(2, "second turn output")
    t3_interim = _tool_turn(3, "interim result")
    t3_final = _tool_turn(3, "final revised result")

    # Seq 1: t1 pending
    core.observe(ident, {"messages": header + t1}, request_hash="h1", sequence=1, previous_context="")
    assert core.metrics()["completed_steps"] == 0

    # Seq 2: t1 confirmed (len=1 == window_m=1, no mask yet), t2 pending
    core.observe(ident, {"messages": header + t1 + t2}, request_hash="h2", sequence=2, previous_context="")
    assert core.metrics()["completed_steps"] == 1
    assert core.metrics()["masked_turns"] == 0
    assert not trajectory.exists()

    # Seq 3: t2 confirmed -> len=2 > window_m=1 -> t1 (with 2 tool outputs) gets masked!
    # Also introduce t3_interim as pending.
    msgs3 = header + t1 + t2 + t3_interim
    core.observe(ident, {"messages": msgs3}, request_hash="h3", sequence=3, previous_context="")
    m3 = core.metrics()
    expected_p1 = "Previous output omitted for brevity."
    expected_p2 = "Previous 4 lines omitted for brevity."
    expected_saved = (len(long_single) - len(expected_p1)) + (len(long_multi) - len(expected_p2))
    assert m3 == {
        "baseline": "obs_masking",
        "execution_mode": "synchronous",
        "projection_policy": "obs_masking_sliding_window",
        "window_m": 1,
        "completed_steps": 2,
        "compression_count": 1,
        "masked_turns": 1,
        "masked_observations_count": 2,
        "chars_saved_total": expected_saved,
        "memory_latency_ms_total": 0,
        "memory_failure_count": 0,
    }

    proj3 = core.project_request({"messages": msgs3}, sequence=3)
    # Turn 1 assistant kept verbatim; both tool outputs masked
    assert proj3["messages"][1] == t1[0]
    assert proj3["messages"][2]["content"] == expected_p1
    assert proj3["messages"][2]["tool_call_id"] == "call_1_1"
    assert proj3["messages"][3]["content"] == expected_p2
    assert proj3["messages"][3]["tool_call_id"] == "call_1_2"
    # Turn 2 and pending Turn 3 kept verbatim
    assert proj3["messages"][4:] == t2 + t3_interim

    # Trajectory log emitted once for the masking transition
    events = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["event"] == "memory_event"
    assert events[0]["method"] == "obs_masking"
    assert events[0]["execution_mode"] == "synchronous"
    assert events[0]["sequence"] == 3
    assert events[0]["task_id"] == "task-1"
    assert events[0]["step"] == 2
    assert events[0]["masked_turns"] == 1
    assert events[0]["window_m"] == 1
    assert events[0]["masked_observations_count"] == 2
    assert events[0]["chars_saved_total"] == expected_saved

    # Seq 4: pending t3_interim was replaced by t3_final -> CBC pending-prefix rule
    # does NOT confirm t3 yet (completed_steps stays 2).
    msgs4 = header + t1 + t2 + t3_final
    core.observe(ident, {"messages": msgs4}, request_hash="h4", sequence=4, previous_context="")
    assert core.metrics()["completed_steps"] == 2
    assert core.metrics()["masked_turns"] == 1

    # Seq 5: t3_final now appears unchanged alongside t4 -> t3_final confirmed (len=3),
    # masking t2 as well.
    t4 = _tool_turn(4, "turn 4")
    msgs5 = msgs4 + t4
    core.observe(ident, {"messages": msgs5}, request_hash="h5", sequence=5, previous_context="")
    assert core.metrics()["completed_steps"] == 3
    assert core.metrics()["masked_turns"] == 2
    assert core.metrics()["compression_count"] == 2
    assert core.metrics()["masked_observations_count"] == 3

    # Sequence-indexed replay at seq=3 still has only 1 masked turn
    replay3 = core.project_request({"messages": msgs3}, sequence=3)
    assert replay3 == proj3
    # Sequence=5 has 2 masked turns
    proj5 = core.project_request({"messages": msgs5}, sequence=5)
    assert proj5["messages"][5]["content"] == "Previous output omitted for brevity."
    assert proj5["messages"][6:] == t3_final + t4


def test_history_backwards_and_mutation_rejected() -> None:
    core = OfficeObsMaskingCore(task=_task(), window_m=1)
    ident = _identity()
    header = [{"role": "user", "content": "Task"}]
    t1 = _tool_turn(1, "out-1")
    t2 = _tool_turn(2, "out-2")

    core.observe(ident, {"messages": header + t1}, request_hash="h1", sequence=1, previous_context="")
    core.observe(ident, {"messages": header + t1 + t2}, request_hash="h2", sequence=2, previous_context="")
    assert len(core.transitions) == 1

    # Fewer spans than confirmed transitions -> backwards
    with pytest.raises(ValueError, match="moved backwards"):
        core.observe(ident, {"messages": header}, request_hash="h3", sequence=3, previous_context="")

    # Mutated confirmed turn -> changed
    t1_mutated = _tool_turn(1, "tampered-1")
    with pytest.raises(ValueError, match="changed at turn 1"):
        core.observe(ident, {"messages": header + t1_mutated + t2}, request_hash="h4", sequence=4, previous_context="")

    # project_request when masked_turns > spans raises ValueError
    core.observe(ident, {"messages": header + t1 + t2 + _tool_turn(3, "out-3")}, request_hash="h5", sequence=5, previous_context="")
    assert core.masked_turns == 1
    with pytest.raises(ValueError, match="exceeds completed tool history"):
        core.project_request({"messages": header})


def test_session_middleware_preserves_messages_for_obs_masking() -> None:
    core = OfficeObsMaskingCore(task=_task(), window_m=1)
    middleware = SessionMemoryMiddleware(core, mode="context", recent_turns=1)
    ident = _identity()
    middleware.register("tok-1", ident)

    header = [{"role": "user", "content": "Task"}]
    t1 = _tool_turn(1, "first verbose output " * 10)
    t2 = _tool_turn(2, "second output")
    t3 = _tool_turn(3, "third output")

    r1 = middleware.process("tok-1", {"messages": header + t1})
    r2 = middleware.process("tok-1", {"messages": header + t1 + t2})
    r3 = middleware.process("tok-1", {"messages": header + t1 + t2 + t3})

    assert r1.audit.sequence == 1
    assert r2.audit.sequence == 2
    assert r3.audit.sequence == 3
    # covered_turns=0 ensures middleware does not prune raw turns before project_request
    assert len(r3.body["messages"]) == 1 + len(header + t1 + t2 + t3)
    projected = core.project_request({"messages": header + t1 + t2 + t3}, sequence=r3.audit.sequence)
    assert projected["messages"][2]["content"] == "Previous output omitted for brevity."
    assert projected["messages"][4]["content"] == "second output"
