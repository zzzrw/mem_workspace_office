from __future__ import annotations

import threading
import time

import pytest

from mem_demo.session_middleware import (
    ClosedSessionError,
    DuplicateSessionError,
    StrictJsonMemoryCore,
    MemoryCoreError,
    MemoryUpdate,
    MEMORY_UPDATE_SCHEMA,
    SessionMemoryMiddleware,
    TrialIdentity,
    UnknownSessionError,
    canonical_request_hash,
    completed_tool_turns,
    committed_covered_turns,
    project_covered_history,
)


def test_completed_tool_turns_require_all_matching_results():
    prompt = {"role": "system", "content": "original instructions"}
    call = {"role": "assistant", "tool_calls": [{"id": "one"}, {"id": "two"}]}
    first = {"role": "tool", "tool_call_id": "one", "content": "a"}
    second = {"role": "tool", "tool_call_id": "two", "content": "b"}
    assert completed_tool_turns([prompt, call, first, second, {"role": "user"}]) == [(1, 4)]
    assert completed_tool_turns([prompt, call, first]) == []
    assert completed_tool_turns([prompt, call, first, first]) == []
    assert completed_tool_turns([prompt, call, first, {"role": "user"}, second]) == []
    assert completed_tool_turns([None, call, first, second]) == [(1, 4)]


def test_coverage_depends_on_enabled_stores_only():
    assert committed_covered_turns(5, 3, g_enabled=True) == 3
    assert committed_covered_turns(5, 0, g_enabled=False) == 5
    assert committed_covered_turns(0, 5, g_enabled=True) == 0
    with pytest.raises(ValueError):
        committed_covered_turns(5, -1, g_enabled=False)


def test_projection_requires_committed_coverage_and_preserves_recent_and_open_calls():
    system = {"role": "system", "content": "original"}
    user = {"role": "user", "content": "task"}
    first = [{"role": "assistant", "tool_calls": [{"id": "a"}]},
             {"role": "tool", "tool_call_id": "a", "content": "one"}]
    second = [{"role": "assistant", "tool_calls": [{"id": "b"}]},
              {"role": "tool", "tool_call_id": "b", "content": "two"}]
    open_call = {"role": "assistant", "tool_calls": [{"id": "c"}]}
    messages = [system, user, *first, *second, open_call]
    assert project_covered_history(messages, covered_turns=0, recent_turns=1) == (messages, 0)
    assert project_covered_history(messages, covered_turns=2, recent_turns=1) == (
        [system, user, *second, open_call], 1)
    with pytest.raises(ValueError, match="coverage exceeds"):
        project_covered_history(messages, covered_turns=3, recent_turns=0)


def test_committed_coverage_projects_actor_request_and_replay_is_identical():
    class CoveringCore(FakeCore):
        def observe(self, identity, request_body, *, request_hash, sequence, previous_context):
            return MemoryUpdate(context="H and G", covered_turns=1)

    middleware = SessionMemoryMiddleware(CoveringCore(), mode="context", recent_turns=0)
    middleware.register("token-a", identity("session-a"))
    request = body()
    request["messages"] += [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
    ]
    first = middleware.process("token-a", request)
    assert len(first.body["messages"]) == 2
    assert first.body["messages"][1] == request["messages"][0]
    assert middleware.process("token-a", request).body == first.body


def test_unclosed_tool_call_blocks_coverage_of_later_turns():
    open_call = {"role": "assistant", "tool_calls": [{"id": "missing"}]}
    later = [{"role": "assistant", "tool_calls": [{"id": "later"}]},
             {"role": "tool", "tool_call_id": "later", "content": "result"}]
    messages = [{"role": "user", "content": "task"}, open_call, *later]
    assert completed_tool_turns(messages) == []
    with pytest.raises(ValueError, match="coverage exceeds"):
        project_covered_history(messages, covered_turns=1, recent_turns=0)
    assert completed_tool_turns([{"role": "tool", "tool_call_id": "orphan"}, *later]) == []


class FakeCore:
    def __init__(self, *, delay: float = 0.0):
        self.delay = delay
        self.calls = []
        self.closed = []
        self.lock = threading.Lock()

    def observe(self, identity, request_body, *, request_hash, sequence, previous_context):
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.calls.append((identity.session_id, request_hash, sequence,
                               request_body["messages"][0]["content"], previous_context))
        return MemoryUpdate(context=f"context:{identity.session_id}:{sequence}",
                            cursor=f"cursor:{sequence}")

    def close(self, identity):
        with self.lock:
            self.closed.append(identity.session_id)


def identity(session_id: str) -> TrialIdentity:
    return TrialIdentity("run-1", f"task-{session_id}", "attempt-1", session_id)


def body(text: str = "hello") -> dict:
    return {"model": "cbc", "messages": [{"role": "user", "content": text}],
            "tools": [{"type": "function", "function": {"name": "Read"}}]}


def test_passthrough_is_control_safe_and_does_not_call_memory_core():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="passthrough")
    middleware.register("token-a", identity("session-a"))

    first = middleware.process("token-a", body())
    retry = middleware.process("token-a", body())

    assert first.body == body()
    assert retry.body == body()
    assert core.calls == []
    assert first.audit.injected is False
    assert retry.audit.duplicate is False
    assert retry.audit.sequence == 0


def test_context_is_injected_at_one_fixed_position_without_changing_tools():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))

    result = middleware.process("token-a", body())

    assert result.body["messages"][0]["role"] == "system"
    assert result.body["messages"][0]["content"].startswith("<MEMORY_CONTEXT>\ncontext:session-a:1")
    assert result.body["messages"][1:] == body()["messages"]
    assert result.body["tools"] == body()["tools"]
    assert result.audit.injection_position == "system_prefix"
    assert result.audit.context_hash


def test_two_sessions_can_interleave_without_crossing_memory_or_sequence():
    core = FakeCore(delay=0.01)
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))
    middleware.register("token-b", identity("session-b"))
    results = []

    def run(token, text):
        results.append(middleware.process(token, body(text)).audit)

    threads = [threading.Thread(target=run, args=("token-a", "a")),
               threading.Thread(target=run, args=("token-b", "b"))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted((audit.identity.session_id, audit.sequence) for audit in results) == [
        ("session-a", 1), ("session-b", 1)
    ]
    assert {row[0] for row in core.calls} == {"session-a", "session-b"}
    assert [row[2] for row in core.calls] == [1, 1]


def test_four_sessions_interleave_and_close_independently():
    core = FakeCore(delay=0.01)
    middleware = SessionMemoryMiddleware(core, mode="context")
    tokens = [f"token-{index}" for index in range(4)]
    for index, token in enumerate(tokens):
        middleware.register(token, identity(f"session-{index}"))

    results = [None] * 4

    def run(index):
        results[index] = middleware.process(tokens[index], body(f"task-{index}"))

    threads = [threading.Thread(target=run, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for index, result in enumerate(results):
        assert result.audit.identity.session_id == f"session-{index}"
        assert result.audit.sequence == 1
        assert f"context:session-{index}:1" in result.body["messages"][0]["content"]
    middleware.close(tokens[0])
    with pytest.raises(UnknownSessionError):
        middleware.process(tokens[0], body("late"))
    assert middleware.process(tokens[1], body("next")).audit.sequence == 2


def test_same_session_requests_are_serialized_and_duplicate_history_is_not_replayed():
    core = FakeCore(delay=0.01)
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))
    results = []

    def run(text):
        results.append(middleware.process("token-a", body(text)).audit.sequence)

    threads = [threading.Thread(target=run, args=("a",)),
               threading.Thread(target=run, args=("b",)),
               threading.Thread(target=run, args=("a",))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(results) == [1, 1, 2]
    assert len(core.calls) == 2


def test_retransmission_preserves_original_actor_context_after_later_update():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))
    first = middleware.process("token-a", body("first"))
    middleware.process("token-a", body("second"))
    replay = middleware.process("token-a", body("first"))
    assert replay.body == first.body
    assert replay.audit.sequence == first.audit.sequence == 1
    assert replay.audit.cursor == first.audit.cursor
    assert replay.audit.context_hash == first.audit.context_hash
    assert replay.audit.duplicate is True
    assert len(core.calls) == 2


def test_session_identity_and_close_are_fail_closed():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="context")
    session = identity("session-a")
    middleware.register("token-a", session)
    with pytest.raises(DuplicateSessionError):
        middleware.register("token-a", identity("session-b"))
    with pytest.raises(DuplicateSessionError):
        middleware.register("token-b", session)
    with pytest.raises(UnknownSessionError):
        middleware.process("unknown", body())

    audit = middleware.close("token-a")
    assert audit.memory_status == "closed"
    assert core.closed == ["session-a"]
    with pytest.raises(UnknownSessionError):
        middleware.process("token-a", body())


def test_close_is_idempotent_and_core_close_runs_once():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))
    middleware.process("token-a", body())
    first = middleware.close("token-a")
    second = middleware.close("token-a")
    assert first.memory_status == second.memory_status == "closed"
    assert first.duplicate is False
    assert second.duplicate is True
    assert second.sequence == first.sequence
    assert core.closed == ["session-a"]


def test_provider_error_does_not_advance_session_or_forward_request():
    class BrokenCore(FakeCore):
        def observe(self, *args, **kwargs):
            raise TimeoutError("provider unavailable")

    middleware = SessionMemoryMiddleware(BrokenCore(), mode="context")
    middleware.register("token-a", identity("session-a"))
    with pytest.raises(MemoryCoreError):
        middleware.process("token-a", body())


def test_existing_memory_block_is_rejected_and_hash_is_canonical():
    core = FakeCore()
    middleware = SessionMemoryMiddleware(core, mode="context")
    middleware.register("token-a", identity("session-a"))
    existing = body()
    existing["messages"].insert(0, {"role": "system", "content": "<MEMORY_CONTEXT>\nold\n</MEMORY_CONTEXT>"})
    with pytest.raises(Exception, match="already contains"):
        middleware.process("token-a", existing)
    assert core.calls == []
    assert canonical_request_hash({"b": 1, "a": 2}) == canonical_request_hash({"a": 2, "b": 1})


class FakeTransport:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, headers, body):
        self.calls.append((url, headers, body))
        return self.response


def test_strict_memory_core_sends_provider_enforced_schema_and_identity():
    transport = FakeTransport({"choices": [{"message": {
        "content": '{"context":"verified state","cursor":"evt-2"}'
    }}]})
    core = StrictJsonMemoryCore(url="https://memory.example/v1/chat/completions",
                                model="memory-model", api_key="secret",
                                transport=transport)
    result = core.observe(identity("session-a"), body(), request_hash="hash-a",
                          sequence=1, previous_context="old")

    assert result == MemoryUpdate(context="verified state", cursor="evt-2")
    _, headers, payload = transport.calls[0]
    assert headers["Authorization"] == "Bearer secret"
    schema = payload["response_format"]["json_schema"]
    assert payload["response_format"]["type"] == "json_schema"
    assert schema["strict"] is True
    assert schema["schema"] == MEMORY_UPDATE_SCHEMA
    assert payload["metadata"] == {**identity("session-a").as_dict(),
                                    "request_hash": "hash-a", "sequence": 1}
    assert payload["messages"][1]["content"].find('"previous_context": "old"') >= 0


@pytest.mark.parametrize("content", [
    '{"context":"ok","cursor":null,"extra":"reject"}',
    "not json",
])
def test_strict_memory_core_rejects_non_schema_response_without_fallback(content):
    transport = FakeTransport({"choices": [{"message": {"content": content}}]})
    core = StrictJsonMemoryCore(url="https://memory.example/v1/chat/completions",
                                model="memory-model", api_key="secret",
                                transport=transport)
    with pytest.raises(MemoryCoreError, match="schema validation"):
        core.observe(identity("session-a"), body(), request_hash="hash-a",
                     sequence=1, previous_context="")
