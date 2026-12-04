from mem_demo.clients import FakeActor, FakeJev, FakeMemory
from mem_demo.environments.fake import FakeEnvironment
from mem_demo.memory import MemoryStore, MemoryUpdate
from mem_demo.runner import RunConfig, run_episode


def test_memory_commit_is_atomic_on_invalid_candidate() -> None:
    store = MemoryStore(h_max_chars=4, g_max_chars=4)
    event = store.append("STEP_RESULT", {"content": "visible"})
    assert store.commit(MemoryUpdate("ok", "yes", [event.event_id])) == (True, "ok")
    before = (store.h, store.g, len(store.events))
    assert store.commit(MemoryUpdate("too-long", "changed", [event.event_id]))[0] is False
    assert (store.h, store.g, len(store.events)) == before


def test_fake_episode_uses_dataset_independent_loop() -> None:
    result = run_episode(
        FakeEnvironment(done_after=2), FakeActor(), FakeMemory(), FakeJev(),
        task_id="demo-1", config=RunConfig(method="hg", compress_interval=1),
    )
    assert result.evaluation.success
    assert result.stop_reason == "goal_reached"
    assert result.memory["h"] == "events=5"
    assert result.jev_scores
    assert [event["event_id"] for event in result.events] == [f"evt_{n:05d}" for n in range(1, 10)]


def test_action_schema_rejects_unknown_kind() -> None:
    from mem_demo.protocol import Action

    try:
        Action.from_dict({"kind": "python", "code": "1+1"})
    except ValueError as exc:
        assert "unknown action kind" in str(exc)
    else:
        raise AssertionError("unknown actions must fail closed")
