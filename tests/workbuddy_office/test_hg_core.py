from __future__ import annotations

import pytest
from concurrent.futures import ThreadPoolExecutor

from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore, RetryingOfficeJev
from mem_demo.clients import CallBudgetExhausted
from mem_demo.memory import MemoryCall
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import SessionMemoryMiddleware, TrialIdentity


class Memory:
    def __init__(self):
        self.roles = []

    def compress_h(self, task, memory, events, pending, diagnostics):
        self.roles.append("h")
        return MemoryCall.from_payload({"actions": [{"op": "WRITE_H", "value": "verified",
            "evidence_ids": [pending[-1]["event_ids"][-1]], "confidence": 1.0}]}, role="compress_h")

    def compress_g(self, task, memory, events, pending, diagnostics):
        self.roles.append("g")
        return MemoryCall.from_payload({"actions": []}, role="compress_g")


class Jev:
    def __init__(self):
        self.roles = []

    def judge_refresh_h(self, *args):
        self.roles.append("h")
        return {"probability": 1.0}

    def judge_refresh_g(self, *args):
        self.roles.append("g")
        return {"probability": 1.0}


def request(turns):
    messages = [{"role": "user", "content": "task"}]
    for index in range(turns):
        call_id = f"call-{index}"
        messages.extend([{"role": "assistant", "tool_calls": [{"id": call_id,
            "function": {"name": "Read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": f"result-{index}"}])
    return {"messages": messages}


@pytest.mark.parametrize("condition,turns,roles,covered", [
    ("A", 1, ["h", "g"], 0),
    ("B", 1, ["h"], 1),
    ("C", 5, ["h", "g"], 0),
])
def test_independent_conditions(condition, turns, roles, covered):
    memory, jev = Memory(), Jev()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=jev, condition=condition)
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    update = core.observe(identity, request(turns), request_hash="hash", sequence=1,
                          previous_context="")
    update = core.observe(identity, request(turns), request_hash="confirm", sequence=2,
                          previous_context=update.context)
    assert memory.roles == roles
    assert jev.roles == ([] if condition == "C" else roles)
    assert update.covered_turns == covered
    assert "verified" in update.context


def test_fixed_step_waits_for_completed_turns():
    memory = Memory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=None, condition="C")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    for turns in range(1, 5):
        assert core.observe(identity, request(turns), request_hash=str(turns),
                            sequence=turns, previous_context="").covered_turns == 0
    assert memory.roles == []


def test_jev_invalid_response_retries_within_fixed_limit(monkeypatch):
    class InvalidThenValid(Jev):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def judge_refresh_h(self, *args):
            self.calls += 1
            if self.calls < 3:
                raise ValueError("invalid Noul response")
            return {"probability": 0.0}

    monkeypatch.setattr("mem_demo.benchmarks.workbuddy_office.hg_core.time.sleep", lambda _: None)
    jev = RetryingOfficeJev(InvalidThenValid(), max_attempts=3)
    assert jev.judge_refresh_h() == {"probability": 0.0}
    assert jev.retry_count == 2
    assert jev.failure_types == []


def test_jev_retry_exhaustion_fails_closed_and_records_type(monkeypatch):
    class AlwaysInvalid(Jev):
        def judge_refresh_h(self, *args):
            raise ValueError("invalid response")

    monkeypatch.setattr("mem_demo.benchmarks.workbuddy_office.hg_core.time.sleep", lambda _: None)
    jev = RetryingOfficeJev(AlwaysInvalid(), max_attempts=2)
    with pytest.raises(ValueError, match="invalid response"):
        jev.judge_refresh_h()
    assert jev.retry_count == 1
    assert jev.failure_types == ["ValueError"]


def test_jev_budget_exhaustion_is_not_retried(monkeypatch):
    class Exhausted(Jev):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def judge_refresh_h(self, *args):
            self.calls += 1
            raise CallBudgetExhausted("budget")

    monkeypatch.setattr("mem_demo.benchmarks.workbuddy_office.hg_core.time.sleep", lambda _: None)
    client = Exhausted()
    jev = RetryingOfficeJev(client, max_attempts=3)
    with pytest.raises(CallBudgetExhausted):
        jev.judge_refresh_h()
    assert client.calls == 1
    assert jev.retry_count == 0


def test_fixed_step_does_not_skip_boundary_in_batched_history():
    memory = Memory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=None, condition="C")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    core.observe(identity, request(11), request_hash="batched", sequence=1,
                 previous_context="")
    core.observe(identity, request(11), request_hash="confirmed", sequence=2,
                 previous_context="")
    assert [(record["role"], record["step"]) for record in core.commits] == [
        ("compress_h", 5), ("compress_g", 5),
        ("compress_h", 10), ("compress_g", 10),
    ]


def test_replayed_history_does_not_rejudge_or_recommit():
    memory, jev = Memory(), Jev()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=jev, condition="B")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    first = core.observe(identity, request(1), request_hash="first", sequence=1,
                         previous_context="")
    second = core.observe(identity, request(1), request_hash="retry", sequence=2,
                          previous_context=first.context)
    assert second.cursor == "1" and first.cursor == "0"
    assert memory.roles == jev.roles == ["h"]
    assert len(core.transitions) == 1
    changed = request(1)
    assert core.observe(identity, request(1), request_hash="again", sequence=3,
                        previous_context=second.context) == second
    changed["messages"][-1]["content"] = "tampered"
    with pytest.raises(ValueError, match="history changed"):
        core.observe(identity, changed, request_hash="changed", sequence=3,
                     previous_context=first.context)

def test_interim_tool_results_require_stable_replay_before_memory_commit():
    memory = Memory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=Jev(), condition="B")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    interim = request(1)
    interim["messages"][-1]["content"] = "interim"
    first = core.observe(identity, interim, request_hash="first", sequence=1,
                         previous_context="")
    assert first.cursor == "0" and memory.roles == []
    stable = request(1)
    second = core.observe(identity, stable, request_hash="second", sequence=2,
                          previous_context=first.context)
    assert second.cursor == "0" and memory.roles == []
    third = core.observe(identity, stable, request_hash="third", sequence=3,
                         previous_context=second.context)
    assert third.cursor == "1" and memory.roles == ["h"]
    changed = request(1)
    changed["messages"][-1]["content"] = "tampered"
    with pytest.raises(ValueError, match="history changed"):
        core.observe(identity, changed, request_hash="fourth", sequence=4,
                     previous_context=third.context)


def test_reasoning_metadata_does_not_change_tool_history_identity():
    memory = Memory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=None, condition="C")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    first = request(1)
    core.observe(identity, first, request_hash="first", sequence=1,
                 previous_context="")
    replay = request(1)
    replay["messages"][1]["reasoning_content"] = "regenerated reasoning"
    replay["messages"][1]["tool_calls"][0]["id"] = "regenerated-call-id"
    replay["messages"][2]["tool_call_id"] = "regenerated-call-id"
    second = core.observe(identity, replay, request_hash="replay", sequence=2,
                          previous_context="")
    assert second.cursor == "1"
    assert len(core.transitions) == 1


def test_transport_wrappers_do_not_change_tool_history_identity():
    memory = Memory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=None, condition="C")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    first = request(1)
    core.observe(identity, first, request_hash="first", sequence=1,
                 previous_context="")
    replay = request(1)
    replay["messages"][1]["tool_calls"][0]["id"] = "regenerated-id"
    replay["messages"][1].update({
        "messageId": "provider-message",
        "traceId": "provider-trace",
        "requestModelName": "provider-model",
        "argumentsDisplayText": "display-only",
    })
    replay["messages"][2] = {
        "role": "tool", "content": "result-0", "tool_call_id": "regenerated-id",
        "messageId": "provider-result", "traceId": "provider-trace",
    }
    second = core.observe(identity, replay, request_hash="replay", sequence=2,
                          previous_context="")
    assert second.cursor == "1"
    assert len(core.transitions) == 1


def test_failed_memory_update_does_not_consume_history():
    class FlakyMemory(Memory):
        def compress_h(self, *args):
            if not self.roles:
                self.roles.append("failed")
                raise RuntimeError("provider failure")
            return super().compress_h(*args)

    memory = FlakyMemory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=Jev(), condition="B")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    update = core.observe(identity, request(1), request_hash="first", sequence=1,
                          previous_context="")
    update = core.observe(identity, request(1), request_hash="confirm", sequence=2,
                          previous_context=update.context)
    assert len(core.transitions) == 1
    assert len(core.turn_hashes) == 1
    assert core.store.h == "verified"
    assert update.covered_turns == 1
    assert core.memory_retry_count == 1
    assert core.memory_failures == []


def test_invalid_memory_action_rolls_back_and_can_retry():
    class InvalidOnce(Memory):
        def compress_h(self, task, memory, events, pending, diagnostics):
            if not self.roles:
                self.roles.append("invalid")
                return MemoryCall.from_payload({"actions": [{"op": "WRITE_H",
                    "value": "unsupported", "evidence_ids": ["not-public"],
                    "confidence": 1.0}]}, role="compress_h")
            return super().compress_h(task, memory, events, pending, diagnostics)

    memory = InvalidOnce()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=Jev(), condition="B")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    update = core.observe(identity, request(1), request_hash="first", sequence=1,
                          previous_context="")
    update = core.observe(identity, request(1), request_hash="confirm", sequence=2,
                          previous_context=update.context)
    assert update.covered_turns == 1
    assert len(core.transitions) == 1 and core.store.h == "verified"
    assert len(core.commits) == 1
    assert core.memory_retry_count == 1
    assert core.memory_failures == []


def test_g_failure_rolls_back_preceding_h_commit():
    class GFailedOnce(Memory):
        def compress_g(self, *args):
            if "g-failed" not in self.roles:
                self.roles.append("g-failed")
                raise RuntimeError("G provider failed")
            return super().compress_g(*args)

    memory = GFailedOnce()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=Jev(), condition="A")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    update = core.observe(identity, request(1), request_hash="first", sequence=1,
                          previous_context="")
    update = core.observe(identity, request(1), request_hash="confirm", sequence=2,
                          previous_context=update.context)
    assert len(core.transitions) == 1 and len(core.turn_hashes) == 1
    assert core.store.h == "verified" and core.store.g == ""
    assert core.store.h_covered_seq == 1 and core.store.g_covered_seq == 0
    assert len(core.commits) == 2
    assert update.covered_turns == 0
    assert core.memory_retry_count == 1
    assert core.memory_failures == []


def test_committed_h_and_g_replace_only_old_actor_history():
    class WritingMemory(Memory):
        def compress_g(self, task, memory, events, pending, diagnostics):
            self.roles.append("g")
            evidence = pending[-1]["event_ids"][-1]
            ledger = {"predicates": [{"id": "goal", "statement": "Finish task",
                       "status": "unverified", "detail": "Continue checking",
                       "evidence_ids": [evidence]}]}
            return MemoryCall.from_payload({"actions": [{"op": "WRITE_G",
                "value": ledger, "evidence_ids": [evidence], "confidence": 1.0}]},
                role="compress_g")

    memory = WritingMemory()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=Jev(), condition="A")
    middleware = SessionMemoryMiddleware(core, mode="context", recent_turns=1)
    middleware.register("token", TrialIdentity("run", "task-1", "1", "session-1"))
    first = middleware.process("token", request(1))
    assert len(first.body["messages"]) == 4
    confirmed = middleware.process("token", request(1), request_id="confirm")
    assert confirmed.audit.sequence == 2
    assert core.store.h_covered_seq == core.store.g_covered_seq == 1
    second = middleware.process("token", request(2))
    assert len(second.body["messages"]) == 4
    assert second.body["messages"][-1]["content"] == "result-1"
    assert "result-0" not in str(second.body)
    assert "verified" in second.body["messages"][0]["content"]
    assert middleware.process("token", request(2)).body == second.body


def test_four_trial_cores_interleave_without_shared_state():
    sessions = []
    for index in range(4):
        task_id = f"task-{index}"
        memory = Memory()
        core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", task_id, "task"),
                            memory_client=memory, jev=Jev(), condition="B")
        middleware = SessionMemoryMiddleware(core, mode="context", recent_turns=0)
        token = f"token-{index}"
        middleware.register(token, TrialIdentity("run", task_id, "1", f"session-{index}"))
        sessions.append((middleware, token, core, memory))

    def run(item):
        middleware, token, core, memory = item
        middleware.process(token, request(1))
        result = middleware.process(token, request(1), request_id="confirm")
        closed = middleware.close(token)
        return result.audit.identity.task_id, result.audit.sequence, core.store.h_covered_seq, \
            len(memory.roles), closed.identity.task_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, sessions))
    assert sorted(results) == [(f"task-{i}", 2, 1, 1, f"task-{i}") for i in range(4)]
    assert all(len(middleware.registry) == 0 for middleware, *_ in sessions)


def test_dynamic_gate_failure_is_classified_and_preserved_after_state_rollback(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import hg_core as hg_module

    monkeypatch.setattr(hg_module, "choose_store_compression", lambda **_kwargs: {
        "reason": "gate_fallback_forced",
        "fallback_reason": "request_body_guard",
        "body_chars_after": 100001,
        "body_guard_over_limit": True,
        "gate_error_types": [],
        "pending_event_ids": ["evt_result"],
        "covered_through_event_id": "evt_result",
        "compress": True,
    })
    core = OfficeHGCore(
        task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
        memory_client=Memory(), jev=Jev(), condition="A",
    )
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    first = core.observe(identity, request(1), request_hash="first", sequence=1,
                         previous_context="")
    with pytest.raises(RuntimeError, match="body_guard_over_limit:100001/100000"):
        core.observe(identity, request(1), request_hash="confirm", sequence=2,
                     previous_context=first.context)
    assert core.transitions == []
    assert len(core.gate_failures) == 1
    assert core.gate_failures[0]["reason"] == "gate_fallback_forced"


def test_office_gate_projection_drops_transport_fields_but_keeps_tool_semantics():
    from mem_demo.benchmarks.workbuddy_office.hg_core import _gate_messages

    messages = [{
        "role": "assistant", "content": "thinking summary", "reasoning": "private reasoning",
        "provider_metadata": {"request_id": "abc"}, "tool_calls": [{
            "id": "call-1", "type": "function", "index": 0, "provider_metadata": {"x": 1},
            "function": {"name": "Bash", "arguments": "{\"command\":\"ls\"}",
                         "provider_metadata": {"x": 2}},
        }],
    }, {
        "role": "tool", "tool_call_id": "call-1", "name": "Bash",
        "content": "result", "provider_metadata": {"trace_id": "xyz"},
    }]
    projected, omitted = _gate_messages(messages)

    assert projected[0] == {
        "role": "assistant", "content": "thinking summary", "tool_calls": [{
            "id": "call-1", "type": "function",
            "function": {"name": "Bash", "arguments": "{\"command\":\"ls\"}"},
        }],
    }
    assert projected[1] == {
        "role": "tool", "tool_call_id": "call-1", "name": "Bash", "content": "result",
    }
    assert omitted == 6
    assert messages[0]["reasoning"] == "private reasoning"


def test_gate_content_projection_recurses_through_structured_text_blocks():
    from mem_demo.benchmarks.workbuddy_office.hg_core import _clip_gate_content

    messages = [{"role": "tool", "content": [
        {"type": "text", "text": "a" * 5000},
        {"type": "image", "source": {"data": "b" * 4000}},
    ], "tool_call_id": "call-1"}]
    projected, count, chars = _clip_gate_content(messages, 1000)

    assert len(projected[0]["content"][0]["text"]) == 1000
    assert len(projected[0]["content"][1]["source"]["data"]) == 1000
    assert projected[0]["tool_call_id"] == "call-1"
    assert (count, chars) == (2, 7000)
    assert len(messages[0]["content"][0]["text"]) == 5000


def test_gate_pending_caps_action_arguments_and_results_without_mutating_memory_input():
    from copy import deepcopy
    from mem_demo.benchmarks.workbuddy_office.hg_core import _gate_pending

    pending = [{
        "step": 1,
        "event_ids": ["evt_a1", "evt_r1"],
        "action": {"role": "assistant", "reasoning": "transport", "tool_calls": [{
            "id": "call-1", "type": "function", "index": 0,
            "function": {"name": "Bash", "arguments": "x" * 4000,
                         "provider_metadata": {"trace": "ignored"}},
        }]},
        "result": [{"role": "tool", "tool_call_id": "call-1",
                    "content": [{"type": "text", "text": "y" * 5000}],
                    "provider_metadata": {"trace": "ignored"}}],
    }]
    original = deepcopy(pending)

    projected, omitted, truncated, chars = _gate_pending(pending, cap=1000)

    assert pending == original
    assert "reasoning" not in projected[0]["action"]
    assert "index" not in projected[0]["action"]["tool_calls"][0]
    assert "provider_metadata" not in projected[0]["action"]["tool_calls"][0]["function"]
    assert len(projected[0]["action"]["tool_calls"][0]["function"]["arguments"]) == 1000
    assert "provider_metadata" not in projected[0]["result"][0]
    assert len(projected[0]["result"][0]["content"][0]["text"]) == 1000
    assert omitted == 4
    assert truncated == 2
    assert chars == 7000


def test_hg_core_sends_projected_gate_pending_but_full_evidence_to_memory():
    from copy import deepcopy

    class CapturingMemory(Memory):
        def __init__(self):
            super().__init__()
            self.pending_seen = []

        def compress_h(self, task, memory, events, pending, diagnostics):
            self.pending_seen = deepcopy(pending)
            return super().compress_h(task, memory, events, pending, diagnostics)

    class CapturingJev(Jev):
        def judge_refresh_h(self, task, observation, memory, pending, diagnostics):
            self.pending_seen = deepcopy(pending)
            return {"probability": 1.0}

        def judge_refresh_g(self, task, observation, memory, pending, diagnostics):
            return {"probability": 1.0}

    body = request(1)
    body["messages"][1]["tool_calls"][0]["function"]["arguments"] = "x" * 5000
    body["messages"][2]["content"] = "y" * 6000
    memory, jev = CapturingMemory(), CapturingJev()
    core = OfficeHGCore(task=TaskSpec("workbuddy", "1.0", "task-1", "task"),
                        memory_client=memory, jev=jev, condition="B")
    identity = TrialIdentity("run", "task-1", "1", "session-1")
    first = core.observe(identity, body, request_hash="first", sequence=1,
                         previous_context="")
    core.observe(identity, body, request_hash="confirm", sequence=2,
                 previous_context=first.context)

    assert len(jev.pending_seen[0]["action"]["tool_calls"][0]["function"]["arguments"]) == 1000
    assert len(jev.pending_seen[0]["result"][0]["content"]) == 1000
    assert len(memory.pending_seen[0]["action"]["tool_calls"][0]["function"]["arguments"]) == 5000
    assert len(memory.pending_seen[0]["result"][0]["content"]) == 6000
    assert core.gate_projection_truncated_values >= 2
