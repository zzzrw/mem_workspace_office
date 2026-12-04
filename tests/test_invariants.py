from copy import deepcopy

import pytest

from mem_demo.clients import FakeActor, FakeJev, FakeMemory
from mem_demo.environments.fake import FakeEnvironment
from mem_demo.memory import MemoryStore, MemoryUpdate
from mem_demo.protocol import Action
from mem_demo.runner import RunConfig, run_episode


class SpyActor(FakeActor):
    def __init__(self):
        self.inputs = []

    def decide(self, task, observation, memory, recent):
        self.inputs.append(deepcopy((task, observation, memory, recent)))
        return super().decide(task, observation, memory, recent)


class InvalidMemory(FakeMemory):
    def compress(self, *args):
        return MemoryUpdate("bad", "bad", ["nonexistent"])


@pytest.mark.parametrize("method,expected", [("full", [0, 1, 2, 3]), ("window", [0, 1, 1, 1]), ("hg", [0, 1, 2, 3])])
def test_complete_transitions_and_failed_compression_are_lossless(method, expected):
    actor = SpyActor()
    r = run_episode(FakeEnvironment(done_after=4), actor, InvalidMemory(), FakeJev(),
                    task_id="t", config=RunConfig(method=method, compress_interval=1, recent_transitions=1))
    assert r.evaluation.success
    assert [len(x[3]) for x in actor.inputs] == expected
    for _, _, _, recent in actor.inputs:
        for t in recent:
            assert set(t) >= {"action", "before", "result"}


def test_successful_compression_clears_only_covered_context():
    actor = SpyActor()
    run_episode(FakeEnvironment(done_after=4), actor, FakeMemory(), FakeJev(), task_id="t",
                config=RunConfig(compress_interval=2))
    assert [len(x[3]) for x in actor.inputs] == [0, 1, 0, 1]
    assert actor.inputs[2][2]["h"]


def test_zero_window_means_no_history():
    actor = SpyActor()
    run_episode(FakeEnvironment(done_after=3), actor, FakeMemory(), FakeJev(), task_id="t",
                config=RunConfig(method="window", recent_transitions=0))
    assert all(not x[3] for x in actor.inputs)


def test_uncovered_since_uses_earlier_store_cursor():
    store = MemoryStore()
    store.advance_coverage("compress_h", seq=2, event_id=None)
    store.advance_coverage("compress_g", seq=1, event_id=None)
    transitions = [{"index": index} for index in range(3)]
    assert store.earliest_covered_seq() == 1
    assert store.uncovered_since(transitions) == transitions[1:]


def test_semantic_memory_cannot_cite_its_own_claim_as_evidence():
    store = MemoryStore()
    e = store.append("STEP_RESULT", {"messages": []})
    assert store.commit(MemoryUpdate("h", "g", [e.event_id]))[0]
    own_id = store.events[-1].event_id
    assert not store.commit(MemoryUpdate("self verified", "done", [own_id]))[0]


@pytest.mark.parametrize("h,g,evidence", [(None, None, ["evt_00001"]), (5, "g", ["evt_00001"]), ("", "g", ["evt_00001"]), ("h", "g", "evt_00001"), ("h", "g", ["missing"])])
def test_invalid_update_never_mutates_any_state(h, g, evidence):
    store = MemoryStore()
    store.append("STEP_RESULT", {})
    before = store.snapshot()
    assert not store.commit(MemoryUpdate(h, g, evidence))[0]
    assert store.snapshot() == before


def test_entire_batch_rolls_back_when_g_invalid_after_h_valid():
    store = MemoryStore(g_max_chars=2)
    store.append("STEP_RESULT", {})
    before = store.snapshot()
    assert not store.commit(MemoryUpdate("valid H", "too long", ["evt_00001"]))[0]
    assert store.snapshot() == before


def test_memory_exception_keeps_pending_context():
    class BadMemory:
        def compress(self, *args):
            raise ValueError("simulated provider exception")
    actor = SpyActor()
    r = run_episode(FakeEnvironment(done_after=3), actor, BadMemory(), None, task_id="t",
                    config=RunConfig(compress_interval=1))
    assert r.evaluation.success
    assert [len(x[3]) for x in actor.inputs] == [0, 1, 2]


def test_jev_only_sees_public_prefix_not_memory_updates():
    class SpyJev(FakeJev):
        def score_goal(self, task, candidate_g, events):
            assert all(e["type"] in {"ACTION", "STEP_RESULT", "INITIAL_OBSERVATION"} for e in events)
            assert all("outcome" not in e for e in events)
            return super().score_goal(task, candidate_g, events)
    r = run_episode(FakeEnvironment(), FakeActor(), FakeMemory(), SpyJev(), task_id="t",
                    config=RunConfig(compress_interval=1))
    assert len(r.jev_scores) == 2 and all("error" not in x for x in r.jev_scores)


def test_jev_exception_is_diagnostic_not_success_or_memory_rejection():
    class BadJev:
        def score_goal(self, *args):
            raise ValueError("secret provider body")
    r = run_episode(FakeEnvironment(), FakeActor(), FakeMemory(), BadJev(), task_id="t",
                    config=RunConfig(compress_interval=1))
    assert r.evaluation.success and r.memory["g"]
    assert r.jev_scores == [{"error": "ValueError"}, {"error": "ValueError"}]


def test_close_runs_after_actor_failure_and_max_steps_is_not_success():
    class CheckedEnv(FakeEnvironment):
        closed = False
        def close(self):
            self.closed = True
    class BadActor:
        def decide(self, *args):
            raise ValueError("not logged")
    env = CheckedEnv()
    r = run_episode(env, BadActor(), FakeMemory(), None, task_id="t")
    assert env.closed and r.stop_reason == "runtime_error" and not r.evaluation.success
    r = run_episode(CheckedEnv(done_after=100), FakeActor(), FakeMemory(), None, task_id="t", config=RunConfig(max_steps=1))
    assert r.stop_reason == "max_steps" and not r.evaluation.success


@pytest.mark.parametrize("data", [{"kind":"tool_call","name":"x","arguments":[]}, {"kind":"finish","answer":4}, {"kind":"command","text":None}, {"kind":"tools","actions":[]}])
def test_invalid_action_schema(data):
    with pytest.raises(ValueError):
        Action.from_dict(data)
