from copy import deepcopy
from dataclasses import asdict

import pytest

from mem_demo.clients import FakeActor, FakeJev, FakeMemory, TypeSafeJev
from mem_demo.config import DemoConfig, required_api_roles
from mem_demo.environments.fake import FakeEnvironment
from mem_demo.runner import RunConfig, run_episode
from mem_demo.protocol import TaskSpec, ObservationFrame
from test_invariants import SpyActor, InvalidMemory


class SequenceJev(FakeJev):
    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)
        self.inputs = []

    def judge_compression(self, task, observation, memory, recent):
        self.inputs.append(deepcopy((task, observation, memory, recent)))
        value = next(self.probabilities)
        if isinstance(value, Exception):
            raise value
        return {"probability": value}


def config(**kwargs):
    return RunConfig(compression_policy="jev", jev_min_pending_steps=1,
                     jev_g_score_enabled=False, **kwargs)


def test_wait_then_compress_changes_next_actor_context():
    actor, jev = SpyActor(), SequenceJev([0.1, 0.5, 0.1])
    r = run_episode(FakeEnvironment(done_after=4), actor, FakeMemory(), jev, task_id="t", config=config())
    assert r.evaluation.success
    assert [len(x[3]) for x in actor.inputs] == [0, 1, 0, 1]
    assert [d["reason"] for d in r.compression_decisions] == ["jev_wait", "jev_yes", "jev_wait", "episode_ended"]
    assert len(jev.inputs[1][3]) == 2
    assert jev.inputs[2][2]["h"]  # Next judgement sees committed memory.
    assert len([e for e in r.events if e["type"] == "MEMORY_UPDATE"]) == 4
    assert not r.jev_scores  # Disabling G diagnostics does not disable the trigger.


@pytest.mark.parametrize("failure", [ValueError("private provider body"), float("nan"), float("inf"), True, -1, 1.1, None])
def test_bad_judgement_keeps_history_and_old_memory(failure):
    actor, jev = SpyActor(), SequenceJev([failure, 0.1])
    r = run_episode(FakeEnvironment(done_after=3), actor, FakeMemory(), jev, task_id="t", config=config())
    assert r.evaluation.success
    assert [len(x[3]) for x in actor.inputs] == [0, 1, 2]
    assert r.memory["h"] and r.memory["g"]  # terminal flush is intentional
    assert r.compression_decisions[0]["reason"] == "jev_error"
    assert "private provider body" not in str(r.compression_decisions)


def test_failed_memory_update_does_not_drop_pending_after_jev_yes():
    actor, jev = SpyActor(), SequenceJev([0.9, 0.9])
    r = run_episode(FakeEnvironment(done_after=3), actor, InvalidMemory(), jev, task_id="t", config=config())
    assert [len(x[3]) for x in actor.inputs] == [0, 1, 2]
    assert len(jev.inputs[1][3]) == 2
    assert not r.memory["h"]


def test_minimum_and_check_interval_are_separate_from_compression_interval():
    jev = SequenceJev([0.1, 0.1])
    r = run_episode(FakeEnvironment(done_after=6), FakeActor(), FakeMemory(), jev, task_id="t",
                    config=RunConfig(compression_policy="jev", compress_interval=1,
                                     jev_min_pending_steps=2, jev_check_interval=2, jev_g_score_enabled=False))
    assert [len(x[3]) for x in jev.inputs] == [2, 4]
    assert [d["reason"] for d in r.compression_decisions] == ["minimum_pending", "jev_wait", "check_interval", "jev_wait", "check_interval", "episode_ended"]
    assert r.memory["h"]


@pytest.mark.parametrize("method", ["full", "window"])
def test_baselines_never_call_jev_trigger(method):
    jev = SequenceJev([])
    r = run_episode(FakeEnvironment(), FakeActor(), FakeMemory(), jev, task_id="t",
                    config=RunConfig(method=method, compression_policy="jev"))
    assert r.evaluation.success and not jev.inputs and not r.compression_decisions


def test_no_compression_calls_after_max_steps():
    jev = SequenceJev([])
    r = run_episode(FakeEnvironment(done_after=5), FakeActor(), FakeMemory(), jev, task_id="t",
                    config=config(max_steps=1))
    assert r.stop_reason == "max_steps" and not r.evaluation.success
    assert not jev.inputs and r.compression_decisions[0]["reason"] == "episode_ended"


def test_missing_jev_never_silently_uses_interval():
    r = run_episode(FakeEnvironment(), FakeActor(), FakeMemory(), None, task_id="t", config=config())
    assert not r.evaluation.success and r.stop_reason == "runtime_error"
    assert r.error == "ValueError"


def test_truncated_environment_never_calls_trigger_or_memory():
    class InvalidActor:
        def decide(self, *args):
            from mem_demo.protocol import Action
            return Action(kind="finish", answer="not a valid fake action")
    jev = SequenceJev([])
    r = run_episode(FakeEnvironment(), InvalidActor(), FakeMemory(), jev,
                    task_id="t", config=config())
    assert r.stop_reason == "invalid_action" and not r.evaluation.success
    assert not jev.inputs and not r.memory["h"]
    assert r.compression_decisions == []


def test_role_selection_requires_jev_for_trigger_without_g_diagnostics():
    assert required_api_roles(DemoConfig(benchmark="fake", run=config())) == ["actor", "memory", "jev"]
    assert required_api_roles(DemoConfig(benchmark="fake", run=RunConfig(jev_g_score_enabled=False))) == ["actor", "memory"]


@pytest.mark.parametrize("kwargs", [
    {"compression_policy": "unknown"}, {"jev_min_pending_steps": 0}, {"jev_check_interval": 0},
    {"jev_compress_threshold": 0}, {"jev_compress_threshold": True},
    {"jev_compress_threshold": float("nan")}, {"jev_compress_threshold": 1.1},
])
def test_invalid_trigger_configuration(kwargs):
    with pytest.raises(ValueError):
        RunConfig(**kwargs)


def test_native_jev_prompt_has_explicit_criteria_and_only_public_state():
    class Http:
        def post(self, path, payload):
            self.path, self.payload = path, deepcopy(payload)
            return {"model": "test", "answers": {"should_compress": {"type": "noul", "noul": 0.4}}}
    http = Http()
    client = TypeSafeJev(http, "test")
    task, obs = TaskSpec("fake", "1", "t", "public task"), ObservationFrame(messages=[])
    result = client.judge_compression(task, obs, {"h": "old H", "g": "open obligation"}, [])
    assert result["probability"] == 0.4 and result["prompt_version"] == "jev-compress-v1"
    assert http.path == "v1/systemone"
    question = http.payload["questions"]["should_compress"]
    assert question["type"] == "noul" and set(question["criteria"]) == {"true", "false"}
    assert http.payload["state"]["task"] == asdict(task)
    assert set(http.payload["state"]) == {"task", "observation", "memory", "recent", "context_stats"}
