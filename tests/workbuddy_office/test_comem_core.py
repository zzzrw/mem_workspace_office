"""Unit tests for the WorkBuddy Office CoMem-style synchronous baseline."""

from __future__ import annotations

import json
import re
from copy import deepcopy

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_PROMPT_V5,
    OfficeCoMemCore,
    OpenAICompatibleSummarizer,
    _format_turn,
)
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import TrialIdentity


def _identity(task_id: str = "task-1") -> TrialIdentity:
    return TrialIdentity(run_id="run-1", task_id=task_id, attempt_id="1", session_id="sess-1")


def _tool_turn(idx: int, result_text: str = "ok") -> list[dict]:
    call_id = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "Bash", "arguments": f'{{"command": "echo {idx}"}}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "Bash", "content": result_text},
    ]


class _FakeSummarizer:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[str] = []
        self.fail = fail

    def summarize(self, conversation: str) -> dict:
        self.calls.append(conversation)
        if self.fail:
            raise RuntimeError("upstream summarizer error")
        return {
            "summary": f"Summary #{len(self.calls)} of {len(conversation)} chars",
            "latency_ms": 42,
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "finish_reason": "stop",
        }


def test_comem_core_fails_closed_on_summarizer_error():
    summarizer = _FakeSummarizer(fail=True)
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        summarizer=summarizer,
        step_k=1,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}] + _tool_turn(1, "out-1")
    core.observe(ident, {"messages": msgs}, request_hash="h1", sequence=1, previous_context="")
    msgs = msgs + _tool_turn(2, "out-2")
    core.observe(ident, {"messages": msgs}, request_hash="h2", sequence=2, previous_context="")
    msgs = msgs + _tool_turn(3, "out-3")
    with pytest.raises(RuntimeError, match="upstream summarizer error"):
        core.observe(ident, {"messages": msgs}, request_hash="h3", sequence=3, previous_context="")
    m = core.metrics()
    assert m["memory_failure_count"] == 1
    assert m["memory_failure_types"] == ["RuntimeError"]
    assert m["covered_turns"] == 0
    summarizer.fail = False
    assert core.observe(
        ident, {"messages": msgs}, request_hash="h3", sequence=3, previous_context="",
    ).covered_turns == 1


@pytest.mark.parametrize(
    ("response", "rejection_reason"),
    [
        ({"summary": "Unfinished replacement", "finish_reason": "length"}, "output_truncated"),
        ({"summary": "Summary #1", "finish_reason": "stop"}, "unchanged_summary"),
    ],
)
def test_comem_keeps_raw_history_until_next_accepted_summary(
    response, rejection_reason, tmp_path, monkeypatch,
):
    class Summarizer(_FakeSummarizer):
        def summarize(self, conversation):
            result = super().summarize(conversation)
            if len(self.calls) == 2:
                return {**result, **response}
            return {**result, "summary": f"Summary #{len(self.calls)}"}

    trajectory = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    summarizer = Summarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        summarizer=summarizer,
        step_k=2,
    )
    messages = [{"role": "user", "content": "start"}]
    for step in range(1, 10):
        messages.extend(_tool_turn(step, f"out-{step}"))
        body = {"messages": messages}
        update = core.observe(
            _identity(), body, request_hash=f"h{step}", sequence=step, previous_context="",
        )
        if step in (7, 8):
            projected = core.project_request(body, sequence=step)["messages"]
            assert update.covered_turns == 2
            assert len(summarizer.calls) == 2
            assert projected[1]["content"] == "<summary>\nSummary #1\n</summary>"
            assert projected[2:] == messages[5:]

    assert update.covered_turns == 6
    assert "out-3" in summarizer.calls[2]
    assert core.metrics()["rejected_summary_count"] == 1
    events = [json.loads(line) for line in trajectory.read_text().splitlines()]
    assert [event["covered_turns"] for event in events] == [2, 2, 6]
    assert events[1]["target_covered_turns"] == 4
    assert events[1]["rejection_reason"] == rejection_reason
    assert events[1]["finish_reason"] == response["finish_reason"]


def test_comem_bridge_uses_configurable_output_and_queue_timeout(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office.strict_proxy import _comem_core

    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:8123")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "test-model")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "test-key")
    monkeypatch.setenv("WB_OFFICE_TASK_INSTRUCTION", "Task")
    monkeypatch.delenv("WB_OFFICE_COMEM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_REQUEST_TIMEOUT_SECONDS", raising=False)

    default = _comem_core(_identity()).summarizer
    assert default.max_output_tokens == 8192
    assert default.http.timeout_seconds == 600

    monkeypatch.setenv("WB_OFFICE_COMEM_MAX_TOKENS", "2048")
    monkeypatch.setenv("WB_OFFICE_COMEM_REQUEST_TIMEOUT_SECONDS", "180")
    overridden = _comem_core(_identity()).summarizer
    assert overridden.max_output_tokens == 2048
    assert overridden.http.timeout_seconds == 180


def test_format_turn_preserves_structured_thought_and_content():
    assistant, result = _tool_turn(1)
    assistant["reasoning_content"] = {"z": "推理", "a": 1}
    assistant["content"] = [{"type": "text", "text": "正文"}]

    rendered, delta = _format_turn(1, assistant, [result])

    assert '{"a": 1, "z": "推理"}\n\n[{"text": "正文", "type": "text"}]' in rendered
    assert delta == 0


def test_comem_counts_only_adopted_truncations(monkeypatch):
    class OverflowSummarizer(_FakeSummarizer):
        def summarize(self, conversation):
            self.fail = len(self.calls) == 1
            return super().summarize(conversation)

    summarizer = OverflowSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Truncation"),
        summarizer=summarizer,
        step_k=1,
        per_result_char_cap=200,
    )
    serialize = core._serialize_conversation
    deltas = []

    def tracked_serialize(*args, **kwargs):
        result = serialize(*args, **kwargs)
        deltas.append(result[1])
        assert core.input_truncation_count == int(bool(summarizer.calls))
        return result

    monkeypatch.setattr(core, "_serialize_conversation", tracked_serialize)
    messages = [{"role": "user", "content": "start"}]
    for step in range(1, 5):
        messages += _tool_turn(step, "x" * 500)
        core.observe(
            _identity(), {"messages": messages}, request_hash=f"h{step}",
            sequence=step, previous_context="",
        )

    # Full input fits after the per-result cap. The second compression retries
    # with only the uncovered turn, so its rejected full input counts for zero.
    assert deltas == [1, 2, 1]
    assert len(summarizer.calls) == 3
    assert core.input_truncation_count == 2


def test_comem_rolls_back_multi_turn_confirmation_and_can_retry(tmp_path, monkeypatch):
    class BatchSummarizer(_FakeSummarizer):
        fail_on = {1, 3, 4, 5}

        def summarize(self, conversation):
            self.fail = len(self.calls) in self.fail_on
            return super().summarize(conversation)

    trajectory = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    summarizer = BatchSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Batch rollback"),
        summarizer=summarizer,
        step_k=1,
        per_result_char_cap=200,
    )
    messages = [{"role": "user", "content": "start"}]

    def observe(sequence):
        return core.observe(
            _identity(), {"messages": messages}, request_hash=f"h{sequence}",
            sequence=sequence, previous_context="",
        )

    for step in range(1, 4):
        messages += _tool_turn(step, "x" * 500)
        observe(step)
    messages += _tool_turn(4, "x" * 500) + _tool_turn(5, "x" * 500)
    # Change the pending third turn so turns 3–5 first become pending together.
    messages[6]["content"] = "y" * 500
    observe(4)
    snapshot = deepcopy({key: value for key, value in vars(core).items()
                         if key not in {"task", "summarizer", "memory_failures"}})
    previous_log = trajectory.read_text()

    with pytest.raises(RuntimeError, match="upstream summarizer error"):
        observe(5)

    assert len(summarizer.calls) == 6
    assert core.memory_failures == [{"step": 4, "error_type": "RuntimeError"}]
    assert {key: getattr(core, key) for key in snapshot} == snapshot
    assert trajectory.read_text() == previous_log

    update = observe(5)
    assert (update.cursor, update.covered_turns) == ("5", 4)
    assert core.compression_count == 4
    events = [json.loads(line) for line in trajectory.read_text().splitlines()]
    assert [event["step"] for event in events] == [2, 3, 4, 5]


def test_comem_core_rejects_history_tampering():
    summarizer = _FakeSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Task"),
        summarizer=summarizer,
        step_k=2,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}] + _tool_turn(1, "out-1")
    core.observe(ident, {"messages": msgs}, request_hash="h1", sequence=1, previous_context="")
    msgs2 = msgs + _tool_turn(2, "out-2")
    core.observe(ident, {"messages": msgs2}, request_hash="h2", sequence=2, previous_context="")

    tampered = [{"role": "user", "content": "start"}] + _tool_turn(1, "TAMPERED") + _tool_turn(2, "out-2")
    with pytest.raises(ValueError, match="changed at turn 1"):
        core.observe(ident, {"messages": tampered}, request_hash="h3", sequence=3, previous_context="")


def test_openai_compatible_summarizer_uses_v5_prompt():
    captured = {}

    class _FakeHttp:
        def post(self, path, body):
            captured["path"] = path
            captured["body"] = body
            return {
                "choices": [{"message": {"content": "  Fact-only summary  "}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }

    client = OpenAICompatibleSummarizer(_FakeHttp(), "deepseek-chat", max_output_tokens=2048)
    out = client.summarize("Turn 1: read file")
    assert captured["path"] == "v1/chat/completions"
    assert captured["body"]["model"] == "deepseek-chat"
    assert captured["body"]["max_tokens"] == 2048
    assert captured["body"]["messages"][0]["content"] == COMEM_PROMPT_V5.format(conversation="Turn 1: read file")
    assert out["summary"] == "Fact-only summary"
    assert out["prompt_tokens"] == 50
    assert out["completion_tokens"] == 10


def test_comem_prompt_v5_matches_upstream_verbatim():
    import ast
    from pathlib import Path

    upstream_file = (
        Path(__file__).resolve().parents[2]
        / "upstream/CoMem/training/agent_system/multi_turn_rollout"
        / "multi_agent_rollout_loop_sum_api_resp_recent_litellm_glm.py"
    )
    if not upstream_file.is_file():
        pytest.skip("upstream/CoMem checkout not present")
    tree = ast.parse(upstream_file.read_text(encoding="utf-8"))
    upstream_v5 = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "compressor_prompt_v5":
                    upstream_v5 = ast.literal_eval(node.value)
    assert upstream_v5 is not None
    assert COMEM_PROMPT_V5 == upstream_v5


@pytest.mark.parametrize("step_k", [1, 2, 4])
def test_comem_projection_preserves_lag_and_append_only_prefix(step_k):
    summarizer = _FakeSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Long L4 task"),
        summarizer=summarizer,
        step_k=step_k,
    )
    prefix = [{"role": "system", "content": "STATIC CBC SYSTEM\n "},
              {"role": "user", "content": "Initial task instruction"}]
    messages = prefix
    previous = []
    previous_cover = 0

    for visible in range(5 * step_k + 2):
        if visible:
            messages = messages + _tool_turn(visible, f"result-{visible:03d}")
        body = {"messages": messages}
        update = core.observe(
            _identity(), body, request_hash=f"h{visible}", sequence=visible + 1,
            previous_context="",
        )
        confirmed = max(0, visible - 1)
        cover = max(0, (confirmed // step_k - 1) * step_k)
        assert core.metrics()["completed_steps"] == confirmed
        assert update.covered_turns == cover
        assert len(summarizer.calls) == cover // step_k

        projected = core.project_request(body, sequence=visible + 1)["messages"]
        assert json.dumps(projected[:2]).encode() == json.dumps(prefix).encode()
        if cover:
            assert projected[2] == {"role": "user", "content": update.context}
            assert update.context.startswith("<summary>\n")
            assert projected[3:] == messages[2 + cover * 2:]
        else:
            assert projected == messages
        recent_start = max(0, confirmed - step_k)
        assert projected[-2 * (visible - recent_start):] == messages[-2 * (visible - recent_start):]

        if cover != previous_cover:
            conversation = summarizer.calls[-1]
            assert "SYSTEM PROMPT:\n```\nSTATIC CBC SYSTEM\n \n```" in conversation
            assert "INITIAL USER PROMPT:\n```\nInitial task instruction\n```" in conversation
            assert "THOUGHT:" in conversation and "ACTION:" in conversation
            assert _serialized_results(conversation) == list(range(1, cover + 1))
        elif visible:
            assert len(projected) > len(previous)
            assert json.dumps(projected[:len(previous)]).encode() == json.dumps(previous).encode()
        previous, previous_cover = projected, cover

    metrics = core.metrics()
    assert metrics["execution_mode"] == "synchronous"
    assert metrics["memory_prompt_tokens"] == 400
    assert metrics["memory_completion_tokens"] == 100
    assert metrics["memory_latency_ms_total"] == 168


def _serialized_results(conversation):
    return [int(index) for index in re.findall(r"result-(\d{3})", conversation)]


def test_comem_writes_generic_trajectory_memory_event(tmp_path, monkeypatch):
    traj_path = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(traj_path))
    summarizer = _FakeSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Log test"),
        summarizer=summarizer,
        step_k=1,
    )
    ident = _identity()
    msgs = [{"role": "user", "content": "start"}] + _tool_turn(1, "out-1")
    core.observe(ident, {"messages": msgs}, request_hash="h1", sequence=1, previous_context="")
    msgs = msgs + _tool_turn(2, "out-2")
    core.observe(ident, {"messages": msgs}, request_hash="h2", sequence=2, previous_context="")

    msgs = msgs + _tool_turn(3, "out-3")
    core.observe(ident, {"messages": msgs}, request_hash="h3", sequence=3, previous_context="")

    rows = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["event"] == "memory_event"
    assert rows[0]["method"] == "comem"
    assert rows[0]["covered_turns"] == 1
    assert rows[0]["step"] == 2
    assert rows[0]["sequence"] == 3
    assert rows[0]["execution_mode"] == "synchronous"
    assert "out-2" not in rows[0]["conversation_input"]
    assert "out-3" not in rows[0]["conversation_input"]
    assert "Summary #1" in rows[0]["summary"]
    assert "out-1" in rows[0]["conversation_input"]
    assert core.metrics()["max_memory_prompt_tokens"] == 100


@pytest.mark.parametrize("overflow", ["http", "char_budget", "tightened"])
def test_comem_fallbacks_exclude_recent_turns(overflow):
    class OverflowSummarizer(_FakeSummarizer):
        def summarize(self, conversation):
            self.fail = (
                len(self.calls) == 1 and overflow in {"http", "tightened"}
                or len(self.calls) == 2 and overflow == "tightened"
            )
            return super().summarize(conversation)

    summarizer = OverflowSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Overflow test"),
        summarizer=summarizer,
        step_k=2,
        max_input_chars=1500 if overflow == "char_budget" else 260_000,
    )
    messages = [{"role": "user", "content": "start"}]
    for step in range(1, 8):
        padding = "x" * 280 if overflow == "char_budget" else ""
        messages = messages + _tool_turn(step, f"result-{step:03d}{padding}")
        update = core.observe(
            _identity(), {"messages": messages}, request_hash=f"h{step}",
            sequence=step, previous_context="",
        )

    expected = [[1, 2]]
    if overflow != "char_budget":
        expected.append([1, 2, 3, 4])
    expected.append([3, 4])
    if overflow == "tightened":
        expected.append([1, 2, 3, 4])
    assert [_serialized_results(call) for call in summarizer.calls] == expected
    incremental = summarizer.calls[-2 if overflow == "tightened" else -1]
    assert "Previous Summary (covering steps 1..2):" in incremental
    assert update.covered_turns == 4
    assert core.project_request({"messages": messages})["messages"][2:] == messages[9:]
    metrics = core.metrics()
    assert metrics["compression_count"] == 2
    assert metrics["fallback_count"] == 1
    mode = "tightened_char_budget" if overflow == "tightened" else "incremental_summary"
    assert metrics["fallback_modes"] == [mode]
    assert metrics["memory_failure_count"] == 0


def test_strict_comem_replays_original_projection_and_audit(monkeypatch, tmp_path):
    import asyncio
    import httpx
    from httpx import AsyncClient

    from mem_demo.benchmarks.workbuddy_office import strict_proxy
    from mem_demo.benchmarks.workbuddy_office.strict_audit import completed_calls
    from mem_demo.session_middleware import SessionMemoryMiddleware

    summarizer = _FakeSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Replay"),
        summarizer=summarizer,
        step_k=1,
    )
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("test-route", _identity())
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda token: middleware)
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "test-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-key")
    audit_path = tmp_path / "strict-audit.jsonl"
    trajectory_path = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory_path))
    actor_messages = []
    usage = {"prompt_tokens": 50, "completion_tokens": 5, "prompt_cache_hit_tokens": 20}

    class FakeActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, *, json, headers):
            actor_messages.append(json["messages"])
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": "done"},
                             "finish_reason": "stop"}],
                "usage": usage,
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **kwargs: FakeActor())
    tools = [{"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {},
                                     "required": [], "additionalProperties": False},
    }} for name in sorted(strict_proxy.ALLOWED_TOOLS)]
    history = [{"role": "system", "content": "System"}, {"role": "user", "content": "Replay"}]
    bodies = [{"model": "office-strict", "tools": tools, "messages": history}]
    for index in range(1, 5):
        history = history + _tool_turn(index, f"private-result-{index}")
        bodies.append({**bodies[0], "messages": history})

    headers = {"Authorization": "Bearer test-route"}
    async def replay():
        transport = httpx.ASGITransport(app=strict_proxy.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for body in [*bodies, bodies[0], bodies[3]]:
                response = await client.post("/v1/chat/completions", json=body, headers=headers)
                assert response.status_code == 200
            close = await client.post("/internal/session/close", headers=headers)
            assert close.json()["memory_metrics"]["execution_mode"] == "synchronous"

    asyncio.run(replay())

    assert len(summarizer.calls) == 2
    assert actor_messages[-2:] == [actor_messages[0], actor_messages[3]]
    assert actor_messages[3] != actor_messages[4]
    audit_text = audit_path.read_text()
    rows, retries = completed_calls([json.loads(line) for line in audit_text.splitlines()])
    assert retries == 0
    assert len(rows) == len(actor_messages)
    for row in rows:
        assert row["prompt_tokens"] == 50
        assert row["completion_tokens"] == 5
        assert row["prompt_cache_hit_tokens"] == 20
        assert row["actor_latency_ms"] >= 0
    assert [row["memory"]["sequence"] for row in rows] == [1, 2, 3, 4, 5, 1, 4]
    assert rows[-2]["memory"]["memory"]["injected"] is False
    assert rows[-2]["memory"]["memory"]["context_hash"] is None
    assert rows[-1]["memory"]["memory"]["position"] == "after_static_prefix"
    assert rows[-1]["memory"]["memory"]["context_hash"] == rows[3]["memory"]["memory"]["context_hash"]
    assert "private-result" not in audit_text

    events = [json.loads(line) for line in trajectory_path.read_text().splitlines()]
    assert [event["sequence"] for event in events if event["event"] == "memory_event"] == [4, 5]
    actor_events = [event for event in events if event["event"] == "actor_step"]
    assert [event["projected_messages"] for event in actor_events] == actor_messages
    assert [event["duplicate"] for event in actor_events] == [False] * 5 + [True, True]
    assert [event["usage"] for event in actor_events] == [usage] * 7
