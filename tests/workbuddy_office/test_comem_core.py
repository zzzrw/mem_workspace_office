"""Unit tests for the WorkBuddy Office CoMem-style synchronous baseline."""

from __future__ import annotations

import json
import re
from copy import deepcopy

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_DEFAULT_PROMPT_VERSION,
    COMEM_PROMPTS,
    COMEM_PROMPT_V5,
    COMEM_REJECTION_KEYS,
    COMEM_REPETITION_DETECTION,
    OFFICE_TASK_STATE_PROMPT,
    OFFICE_TASK_STATE_V2_PROMPT,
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
    ("response", "rejection_reason", "rejection_bucket"),
    [
        ({"summary": "Unfinished replacement", "finish_reason": "length"}, "output_truncated", "length"),
        ({"summary": "Repeated replacement", "finish_reason": "repetition"}, "output_repetition", "repetition"),
        ({"summary": "Cancelled replacement", "finish_reason": "abort"}, "output_aborted", "abort"),
        ({"summary": "Missing finish reason", "finish_reason": None}, "missing_finish_reason", "missing_finish_reason"),
        ({"summary": "Filtered replacement", "finish_reason": "content_filter"}, "unknown_finish_reason", "unknown_finish_reason"),
        ({"summary": "Empty finish reason", "finish_reason": ""}, "unknown_finish_reason", "unknown_finish_reason"),
        ({"summary": "Summary #1", "finish_reason": "stop"}, "unchanged_summary", "unchanged_summary"),
    ],
)
def test_comem_keeps_raw_history_until_next_accepted_summary(
    response, rejection_reason, rejection_bucket, tmp_path, monkeypatch,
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
    metrics = core.metrics()
    assert metrics["rejected_summary_count"] == 1
    expected_counts = {key: 0 for key in COMEM_REJECTION_KEYS}
    expected_counts[rejection_bucket] = 1
    assert metrics["rejection_counts"] == expected_counts
    # Mutating metrics dict must not mutate internal rejection_counts.
    metrics["rejection_counts"][rejection_bucket] = 99
    assert core.metrics()["rejection_counts"] == expected_counts
    events = [json.loads(line) for line in trajectory.read_text().splitlines()]
    assert [event["covered_turns"] for event in events] == [2, 2, 6]
    assert events[1]["target_covered_turns"] == 4
    assert events[1]["rejection_reason"] == rejection_reason
    assert events[1]["finish_reason"] == response["finish_reason"]


def test_comem_bridge_uses_configurable_output_prompt_and_queue_timeout(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office.strict_proxy import _comem_core

    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:8123")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "test-model")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "test-key")
    monkeypatch.setenv("WB_OFFICE_TASK_INSTRUCTION", "Task")
    monkeypatch.delenv("WB_OFFICE_COMEM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_REQUEST_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_PROMPT_VERSION", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_REPETITION_DETECTION", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_DISABLE_THINKING", raising=False)
    monkeypatch.delenv("WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS", raising=False)

    default_core = _comem_core(_identity())
    default = default_core.summarizer
    assert default.max_output_tokens == 8192
    assert default.http.timeout_seconds == 600
    assert default.prompt_version == COMEM_DEFAULT_PROMPT_VERSION
    assert default.repetition_detection is False
    assert default.disable_thinking is False
    assert default_core.include_covered_steps is False
    default_metrics = default_core.metrics()
    assert default_metrics["disable_thinking"] is False
    assert default_metrics["include_covered_steps"] is False
    assert default_metrics["rejection_counts"] == {key: 0 for key in COMEM_REJECTION_KEYS}

    monkeypatch.setenv("WB_OFFICE_COMEM_MAX_TOKENS", "2048")
    monkeypatch.setenv("WB_OFFICE_COMEM_REQUEST_TIMEOUT_SECONDS", "180")
    monkeypatch.setenv("WB_OFFICE_COMEM_PROMPT_VERSION", "office-task-state-v2")
    monkeypatch.setenv("WB_OFFICE_COMEM_REPETITION_DETECTION", "1")
    monkeypatch.setenv("WB_OFFICE_COMEM_DISABLE_THINKING", "1")
    monkeypatch.setenv("WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS", "1")
    core = _comem_core(_identity())
    overridden = core.summarizer
    assert overridden.max_output_tokens == 2048
    assert overridden.http.timeout_seconds == 180
    assert overridden.prompt_version == "office-task-state-v2"
    assert overridden.disable_thinking is True
    assert core.include_covered_steps is True
    assert core.metrics()["prompt_version"] == "office-task-state-v2"
    assert core.metrics()["repetition_detection"] is True
    assert core.metrics()["disable_thinking"] is True
    assert core.metrics()["include_covered_steps"] is True

    monkeypatch.setenv("WB_OFFICE_COMEM_DISABLE_THINKING", "0")
    monkeypatch.setenv("WB_OFFICE_COMEM_INCLUDE_COVERED_STEPS", "0")
    disabled_core = _comem_core(_identity())
    assert disabled_core.summarizer.disable_thinking is False
    assert disabled_core.include_covered_steps is False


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


@pytest.mark.parametrize(("version", "template"), [
    (None, COMEM_PROMPT_V5),
    ("office-task-state", OFFICE_TASK_STATE_PROMPT),
    ("office-task-state-v2", OFFICE_TASK_STATE_V2_PROMPT),
])
def test_openai_compatible_summarizer_sends_configured_prompt(version, template):
    captured = {}

    class _FakeHttp:
        def post(self, path, body):
            captured["path"] = path
            captured["body"] = body
            return {
                "choices": [{"message": {"content": "  Fact-only summary  "}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }

    options = {"prompt_version": version} if version is not None else {}
    client = OpenAICompatibleSummarizer(_FakeHttp(), "deepseek-chat", max_output_tokens=2048, **options)
    out = client.summarize("Turn 1: read file")
    assert captured["path"] == "v1/chat/completions"
    assert captured["body"]["model"] == "deepseek-chat"
    assert captured["body"]["max_tokens"] == 2048
    assert captured["body"]["messages"][0]["content"] == template.format(conversation="Turn 1: read file")
    assert "repetition_detection" not in captured["body"]
    assert out["summary"] == "Fact-only summary"
    assert out["prompt_tokens"] == 50
    assert out["completion_tokens"] == 10


def test_summarizer_sends_vllm_repetition_detection_and_keeps_finish_reason():
    class FakeHttp:
        def post(self, path, body):
            assert body["repetition_detection"] == COMEM_REPETITION_DETECTION
            return {
                "choices": [{"message": {"content": None}, "finish_reason": "repetition"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 27},
            }

    client = OpenAICompatibleSummarizer(FakeHttp(), "comem-qwen3-4b", repetition_detection=True)
    result = client.summarize("Turn 1: read file")
    assert result["summary"] == ""
    assert result["finish_reason"] == "repetition"
    assert result["completion_tokens"] == 27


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


def test_summarizer_decoding_params_and_tail_sanitizer(monkeypatch):
    captured = {}

    class FakeHttp:
        def post(self, path, body):
            captured["body"] = body
            return {
                "choices": [{
                    "message": {
                        "content": "Progress\n- Done.\n```\nassistant\n```\n```\n```",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

    client = OpenAICompatibleSummarizer(
        FakeHttp(),
        "comem-qwen3-4b",
        prompt_version="office-task-state",
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        presence_penalty=1.0,
    )
    res = client.summarize("history")
    assert captured["body"]["temperature"] == 0.7
    assert captured["body"]["top_p"] == 0.8
    assert captured["body"]["top_k"] == 20
    assert captured["body"]["presence_penalty"] == 1.0
    assert "repetition_penalty" not in captured["body"]
    assert res["summary"] == "Progress\n- Done."

    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:8123")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "comem-qwen3-4b")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "local")
    monkeypatch.setenv("WB_OFFICE_TASK_INSTRUCTION", "Do task")
    monkeypatch.setenv("WB_OFFICE_COMEM_PROMPT_VERSION", "office-task-state")
    monkeypatch.setenv("WB_OFFICE_COMEM_TEMPERATURE", "0.7")
    monkeypatch.setenv("WB_OFFICE_COMEM_TOP_P", "0.8")
    monkeypatch.setenv("WB_OFFICE_COMEM_TOP_K", "20")
    monkeypatch.setenv("WB_OFFICE_COMEM_PRESENCE_PENALTY", "1.0")
    from mem_demo.benchmarks.workbuddy_office import strict_proxy
    core = strict_proxy._comem_core(TrialIdentity("run-1", "task-1", "1", "session-1"))
    metrics = core.metrics()
    assert metrics["temperature"] == 0.7
    assert metrics["top_p"] == 0.8
    assert metrics["top_k"] == 20
    assert metrics["presence_penalty"] == 1.0
    assert metrics["repetition_penalty"] is None


def test_office_task_state_v2_prompt_has_five_sections_and_preserves_v1():
    assert COMEM_PROMPTS["office-task-state"] == OFFICE_TASK_STATE_PROMPT
    assert COMEM_PROMPTS["office-task-state-v2"] == OFFICE_TASK_STATE_V2_PROMPT
    for section in ("Progress", "Artifacts", "Verified checks", "Open discrepancies", "Active constraints"):
        assert section in OFFICE_TASK_STATE_V2_PROMPT
    assert "at most 25 bullets" in OFFICE_TASK_STATE_V2_PROMPT
    assert "supersede earlier state" in OFFICE_TASK_STATE_V2_PROMPT
    assert "{conversation}" in OFFICE_TASK_STATE_V2_PROMPT
    assert "Verified checks" not in OFFICE_TASK_STATE_PROMPT


def test_summarizer_disable_thinking_and_empty_content_handling():
    captured_bodies = []

    class FakeHttp:
        def __init__(self, payload):
            self.payload = payload

        def post(self, path, body):
            captured_bodies.append(body)
            return self.payload

    ok_payload = {
        "choices": [{"message": {"content": "Summary text"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }
    default_client = OpenAICompatibleSummarizer(FakeHttp(ok_payload), "qwen35-4b")
    assert default_client.disable_thinking is False
    default_client.summarize("turn 1")
    assert "chat_template_kwargs" not in captured_bodies[-1]

    no_think_client = OpenAICompatibleSummarizer(
        FakeHttp(ok_payload), "qwen35-4b", disable_thinking=True,
    )
    assert no_think_client.disable_thinking is True
    no_think_client.summarize("turn 1")
    assert captured_bodies[-1]["chat_template_kwargs"] == {"enable_thinking": False}

    empty_stop = {
        "choices": [{"message": {"content": "   "}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 0},
    }
    with pytest.raises(RuntimeError, match="empty summary content"):
        OpenAICompatibleSummarizer(FakeHttp(empty_stop), "qwen35-4b").summarize("turn 1")

    for non_stop_reason in (None, "content_filter"):
        empty_non_stop = {
            "choices": [{"message": {"content": None}, "finish_reason": non_stop_reason}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 0},
        }
        res = OpenAICompatibleSummarizer(FakeHttp(empty_non_stop), "qwen35-4b").summarize("turn 1")
        assert res["summary"] == ""
        assert res["finish_reason"] is non_stop_reason


def test_comem_include_covered_steps_renders_header_and_preserves_replay():
    summarizer = _FakeSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Header test"),
        summarizer=summarizer,
        step_k=2,
        include_covered_steps=True,
    )
    assert core.metrics()["include_covered_steps"] is True
    prefix = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]
    messages = list(prefix)
    seq_bodies: dict[int, dict] = {}
    for step in range(1, 8):
        messages = messages + _tool_turn(step, f"out-{step}")
        body = {"messages": list(messages)}
        seq_bodies[step] = body
        update = core.observe(
            _identity(), body, request_hash=f"h{step}", sequence=step, previous_context="",
        )
        projected = core.project_request(body, sequence=step)["messages"]
        if step < 5:
            assert update.context == ""
            assert projected == body["messages"]
        elif step in (5, 6):
            assert update.covered_turns == 2
            assert update.context.startswith(
                '<summary covered_steps="1..2">\n'
                "[Historical handoff covering steps 1..2 only; subsequent tool calls below supersede earlier state.]\n"
            )
            assert update.context.endswith("\n</summary>")
            assert projected[2] == {"role": "user", "content": update.context}
        else:
            assert update.covered_turns == 4
            assert update.context.startswith(
                '<summary covered_steps="1..4">\n'
                "[Historical handoff covering steps 1..4 only; subsequent tool calls below supersede earlier state.]\n"
            )
            assert projected[2] == {"role": "user", "content": update.context}

    # Replaying sequence 5 still renders covered_steps="1..2", not 1..4.
    replayed = core.project_request(seq_bodies[5], sequence=5)["messages"]
    assert replayed[2]["content"].startswith(
        '<summary covered_steps="1..2">\n'
        "[Historical handoff covering steps 1..2 only; subsequent tool calls below supersede earlier state.]\n"
    )


def test_comem_rollback_restores_rejection_counts():
    class RejectThenFailSummarizer(_FakeSummarizer):
        def summarize(self, conversation):
            call_num = len(self.calls) + 1
            if call_num == 2:
                self.calls.append(conversation)
                return {
                    "summary": "partial",
                    "latency_ms": 10,
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "finish_reason": "length",
                }
            if call_num >= 3:
                self.calls.append(conversation)
                raise RuntimeError("boom on second boundary")
            return super().summarize(conversation)

    summarizer = RejectThenFailSummarizer()
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "Rollback rejections"),
        summarizer=summarizer,
        step_k=1,
    )
    messages = [{"role": "user", "content": "start"}]
    for step in range(1, 4):
        messages = messages + _tool_turn(step, f"out-{step}")
        core.observe(_identity(), {"messages": messages}, request_hash=f"h{step}", sequence=step, previous_context="")
    assert core.compression_count == 1
    assert core.metrics()["rejection_counts"]["length"] == 0

    # Replace pending turn 3 and append turns 4 & 5 so turns 3-4 confirm together on sequence 5.
    messages = messages[:-2] + _tool_turn(3, "changed-3") + _tool_turn(4, "out-4") + _tool_turn(5, "out-5")
    core.observe(_identity(), {"messages": messages}, request_hash="h4", sequence=4, previous_context="")
    with pytest.raises(RuntimeError, match="boom on second boundary"):
        core.observe(_identity(), {"messages": messages}, request_hash="h5", sequence=5, previous_context="")

    assert core.rejected_summary_count == 0
    assert core.metrics()["rejection_counts"] == {key: 0 for key in COMEM_REJECTION_KEYS}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("</think>\n\nProgress\n- Done.", "Progress\n- Done."),
        ("Progress\n- Done.\n</think>", "Progress\n- Done."),
        ("</think>\nProgress\n- Done.\n</think>\n</think>", "Progress\n- Done."),
        ("Progress\n- Done.\n</think>\n```\nassistant\n```\n```", "Progress\n- Done."),
        ("<think>kept</think>\nProgress\n- Done.", "<think>kept</think>\nProgress\n- Done."),
        ("<think>kept</think>\nProgress\n- Done.\n</think>", "<think>kept</think>\nProgress\n- Done."),
        ("<think>kept</think></think>", "<think>kept</think>"),
        ("foo</think><think>bar</think>", "foo</think><think>bar</think>"),
        ("foo</think><think>bar</think></think>", "foo</think><think>bar</think>"),
        ("  </think>  ", ""),
    ],
)
def test_sanitize_summary_tail_strips_unpaired_close_think_tags(raw, expected):
    from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import _sanitize_summary_tail

    assert _sanitize_summary_tail(raw) == expected


def test_summarizer_rejects_stop_response_containing_only_stray_close_think():
    class FakeHttp:
        def post(self, path, body):
            return {
                "choices": [{"message": {"content": "  </think>\n"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }

    client = OpenAICompatibleSummarizer(FakeHttp(), "qwen3.5-4b", disable_thinking=True)
    with pytest.raises(RuntimeError, match="empty summary content"):
        client.summarize("Turn 1")

