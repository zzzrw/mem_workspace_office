import copy

import pytest

from mem_demo.g_ledger import render_g, validate_g_action_value
from mem_demo.memory import MemoryCall, MemoryStore


def grounded(status="verified"):
    return {"id": "create", "statement": "Create a new lead", "status": status,
            "detail": None, "evidence_ids": ["evt_00001"],
            "requirement": "Create a new lead",
            "evidence": [{"event_id": "evt_00001", "path": "/payload/result",
                          "quote": "Created lead 123"}]}


def validate(p, event_type="STEP_RESULT", result="Created lead 123"):
    return validate_g_action_value(
        {"predicates": [p]}, events=[{"event_id": "evt_00001", "type": event_type,
                                     "payload": {"result": result}}],
        action_evidence_ids=["evt_00001"], max_chars=900)


def test_source_excerpt_is_visible_and_action_alone_cannot_prove_completion():
    rendered = validate(grounded())
    assert rendered.valid
    assert "/payload/result: Created lead 123" in rendered.text
    with pytest.raises(ValueError, match="requires_result"):
        validate(grounded(), event_type="ACTION")


@pytest.mark.parametrize("field,value", [("quote", "All leads deleted"), ("path", "/missing")])
def test_fabricated_quote_or_location_is_rejected(field, value):
    p = grounded()
    p["evidence"][0][field] = value
    with pytest.raises(ValueError, match="invalid_location_or_quote"):
        validate(p)


def test_completed_evidence_is_not_silently_removed_to_fit_budget():
    p = grounded()
    rendered = render_g({"predicates": [p]}, max_chars=70)
    assert not rendered.valid
    assert "Created lead 123" in rendered.text
    assert rendered.done_compaction == "none"


def commit(store, predicates):
    return store.commit_call(MemoryCall.from_payload({"actions": [{
        "op": "WRITE_G", "value": {"predicates": predicates},
        "evidence_ids": ["evt_00001"], "confidence": .8}]}, role="compress_g"))


def test_original_create_obligation_cannot_be_replaced_with_exists_or_dropped():
    store = MemoryStore(goal="Create a new lead and assign it to Akira")
    store.append("STEP_RESULT", {"result": "Created lead 123"})
    p = grounded()
    assert commit(store, [p]).valid
    before = copy.deepcopy(store.g_ledger)
    changed = copy.deepcopy(p)
    changed["statement"] = "A lead exists"
    assert commit(store, [changed]).reason == "g_original_obligation_changed"
    changed = copy.deepcopy(p)
    changed["id"] = "exists"
    assert commit(store, [changed]).reason == "g_original_obligation_removed"
    assert store.g_ledger == before


def test_requirement_must_quote_the_actual_user_instruction():
    store = MemoryStore(goal="Create a new lead")
    store.append("STEP_RESULT", {"result": "Created lead 123"})
    p = grounded()
    p["requirement"] = "Reuse an existing lead"
    assert commit(store, [p]).reason == "g_requirement_not_in_instruction"


def test_unverified_obligation_can_retain_unknown_coverage_without_outcome_evidence():
    p = grounded("unverified")
    p["detail"] = "Returned subset processed; total coverage unknown"
    p["evidence"] = []
    assert validate(p).valid
    p["status"], p["detail"] = "verified", None
    with pytest.raises(ValueError, match="requires result evidence"):
        validate(p)


def test_office_flattened_view_and_escaped_json_pointer_resolve_to_original_payload():
    p = grounded()
    p["evidence"][0]["path"] = "/results/0/a~1b"
    result = validate_g_action_value(
        {"predicates": [p]}, events=[{"event_id": "evt_00001", "type": "STEP_RESULT",
                                     "payload": {"results": [{"a/b": "Created lead 123"}]}}],
        action_evidence_ids=["evt_00001"], max_chars=900)
    assert result.valid


def test_invalid_quote_keeps_previous_memory_and_coverage():
    store = MemoryStore(goal="Create a new lead")
    store.append("STEP_RESULT", {"result": "Created lead 123"})
    assert commit(store, [grounded()]).valid
    previous = store.g
    p = grounded()
    p["evidence"][0]["quote"] = "All leads deleted"
    assert not commit(store, [p]).valid
    assert store.g == previous
    assert store.g_covered_seq == 0
