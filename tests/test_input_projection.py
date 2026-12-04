from copy import deepcopy

from mem_demo.input_projection import (
    fit_gate_projection,
    fit_teacher_projection,
    project_transitions,
)


def transition(index, payload):
    return {
        "action": {"kind": "tool_call", "name": "x", "arguments": {"i": index}},
        "before": [{"role": "environment", "content": payload}],
        "result": [{"role": "environment", "content": payload}],
        "error": None,
        "event_ids": [f"evt_a{index}", f"evt_r{index}"],
    }


def test_actor_projection_drops_repeated_before_without_mutating_canonical():
    transitions = [transition(0, "initial"), transition(1, "one"), transition(2, "two")]
    before = deepcopy(transitions)

    projected = project_transitions(transitions, mode="actor")

    assert transitions == before
    assert "before" in projected.items[0]
    assert all("before" not in item for item in projected.items[1:])
    assert projected.metadata["before_omitted_count"] == 2
    assert projected.metadata["chars_after"] < projected.metadata["chars_before"]


def test_gate_projection_drops_duplicate_final_result_and_caps_messages():
    observation = [{"role": "environment", "content": "latest-" + "z" * 100}]
    transitions = [transition(0, "a" * 30), transition(1, "latest-" + "z" * 100)]
    before = deepcopy(transitions)

    projected = project_transitions(
        transitions, mode="gate", observation_messages=observation, per_message_cap=20,
    )

    assert transitions == before
    assert "result" not in projected.items[-1]
    assert projected.metadata["duplicate_result_omitted_count"] == 1
    assert projected.items[0]["before"][0]["content"] == "a" * 20
    assert projected.metadata["truncated_messages"] >= 2
    assert projected.metadata["truncated_chars"] > 0


def test_teacher_projection_pointer_and_events_round_trip():
    events = [
        {"event_id": "evt_a0", "type": "ACTION", "action": {"kind": "finish", "answer": "x"}},
        {"event_id": "evt_r0", "type": "STEP_RESULT", "messages": [{"role": "environment", "content": "ok"}]},
    ]
    original = [{
        "action": {"kind": "finish", "answer": "x"},
        "before": [{"role": "environment", "content": "initial"}],
        "result": [{"role": "environment", "content": "ok"}],
        "error": None,
        "event_ids": ["evt_a0", "evt_r0"],
    }]

    projected = project_transitions(original, mode="teacher")

    assert projected.metadata["pending_mode"] == "pointer"
    pointer = projected.items[0]
    assert pointer == {
        "action": {"kind": "finish", "answer": "x"},
        "error": None,
        "event_ids": ["evt_a0", "evt_r0"],
        "content_ref": "events",
    }
    by_id = {event["event_id"]: event for event in events}
    reconstructed = {
        "action": by_id[pointer["event_ids"][0]]["action"],
        "result": by_id[pointer["event_ids"][1]]["messages"],
    }
    assert reconstructed == {"action": original[0]["action"], "result": original[0]["result"]}


def test_gate_hard_guard_degrades_cap_and_reports_notes():
    observations = [{"role": "environment", "content": "o" * 5000}]
    pending = [transition(0, "p" * 5000), transition(1, "q" * 5000)]

    def body_builder(observation_messages, projected_pending, projection):
        return {
            "model": "jev",
            "state": {
                "observation": observation_messages,
                "pending": projected_pending,
                "projection": projection,
            },
            "questions": {"q": {"type": "noul"}},
        }

    fitted = fit_gate_projection(
        observations, pending,
        message_cap=1000, max_body_chars=3000, body_builder=body_builder,
    )

    assert fitted.body_chars_before > 3000
    assert fitted.body_chars_after <= 3000
    assert not fitted.over_limit
    assert fitted.degradation_notes
    assert fitted.degradation_notes[0].startswith("halve_gate_message_cap:1000->500")
    assert fitted.metadata["body_guard_triggered"] is True


def test_gate_hard_guard_reports_over_limit_when_minimum_cap_cannot_fit():
    observations = [{"role": "environment", "content": "o" * 100}]
    pending = [transition(0, "p" * 100)]

    def body_builder(observation_messages, projected_pending, projection):
        return {"observation": observation_messages, "pending": projected_pending,
                "projection": projection, "fixed": "x" * 500}

    fitted = fit_gate_projection(
        observations, pending,
        message_cap=100, max_body_chars=50, body_builder=body_builder,
    )

    assert fitted.over_limit
    assert fitted.body_chars_after > 50
    assert fitted.metadata["final_per_message_cap"] == 1


def test_all_projection_modes_share_lossless_canonical_input():
    observation = [{"role": "environment", "content": "step=3"}]
    transitions = []
    for index in range(3):
        before = [{"role": "environment", "content": f"step={index}"}]
        result = [{"role": "environment", "content": f"step={index + 1}"}]
        transitions.append({
            "action": {"kind": "finish", "answer": f"answer-{index}"},
            "before": before,
            "result": result,
            "error": None,
            "event_ids": [f"evt_a{index}", f"evt_r{index}"],
        })
    original = deepcopy(transitions)

    actor = project_transitions(transitions, mode="actor")
    gate = project_transitions(
        transitions, mode="gate", observation_messages=observation, per_message_cap=1000,
    )
    teacher = project_transitions(transitions, mode="teacher")

    assert transitions == original
    assert actor.metadata["chars_before"] == gate.metadata["chars_before"] == teacher.metadata["chars_before"]
    assert actor.metadata["mode"] == "actor"
    assert gate.metadata["mode"] == "gate"
    assert teacher.metadata["mode"] == "teacher"
    # Actor can reconstruct every omitted before from the previous result event.
    assert actor.items[0]["before"] == transitions[0]["before"]
    for index in range(1, len(transitions)):
        assert "before" not in actor.items[index]
        assert transitions[index - 1]["result"] == transitions[index]["before"]
    # Teacher leaves only the public event pointer, while events keep every body.
    assert all(item["content_ref"] == "events" for item in teacher.items)
    assert all("before" not in item and "result" not in item for item in teacher.items)


def test_teacher_body_guard_truncates_twenty_step_events_without_mutation():
    events = [{
        "event_id": "evt_initial", "type": "INITIAL_OBSERVATION",
        "messages": [{"role": "environment", "content": "i" * 8000}],
    }]
    pending_event_ids = []
    for step in range(20):
        action_id = f"evt_a{step:05d}"
        result_id = f"evt_r{step:05d}"
        pending_event_ids.extend([action_id, result_id])
        events.extend([
            {"event_id": action_id, "type": "ACTION", "step": step,
             "action": {"kind": "tool_call", "name": "fake.observe", "arguments": {}}},
            {"event_id": result_id, "type": "STEP_RESULT", "step": step,
             "messages": [{"role": "environment", "content": "x" * 8000}],
             "error": None, "terminated": step == 19, "truncated": False},
        ])
    canonical = deepcopy(events)

    fitted = fit_teacher_projection(
        events,
        event_ids=pending_event_ids,
        max_body_chars=10_000,
        body_builder=lambda projected: {
            "model": "teacher", "events": projected,
            "questions": {"keep": "unchanged"},
        },
    )

    assert events == canonical
    assert fitted.body_chars_before > 10_000
    assert fitted.body_chars_after <= 10_000
    assert not fitted.over_limit
    assert fitted.metadata["body_guard_triggered"] is True
    assert fitted.metadata["truncated_messages"] > 0
    assert fitted.metadata["truncated_chars"] > 0
    assert fitted.metadata["degradation_notes"]


def test_teacher_body_guard_scopes_events_when_message_caps_are_insufficient():
    events = [{"event_id": f"evt_{index:05d}", "type": "STEP_RESULT",
               "messages": [{"role": "environment", "content": "x" * 5000}]}
              for index in range(20)]
    referenced = [events[10]["event_id"]]

    fitted = fit_teacher_projection(
        events,
        event_ids=referenced,
        max_body_chars=3000,
        body_builder=lambda projected: {"events": projected, "fixed": "f" * 1000},
    )

    assert fitted.body_chars_after <= 3000
    assert fitted.metadata["scope"] == "referenced_plus_first_last"
    assert fitted.metadata["selected_event_count"] == 5
    assert fitted.metadata["dropped_event_count"] == 15
    assert "teacher_event_scope:referenced_plus_first_last" in fitted.metadata["degradation_notes"]
