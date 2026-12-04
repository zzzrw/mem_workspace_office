import hashlib
import json

import pytest

from mem_demo.g_ledger import normalize_g_payload, render_g, validate_g_action_value
from mem_demo.ldsmc_prompt import (
    COMPRESS_G_SYSTEM,
    COMPRESS_G_SYSTEM_SHA256,
    COMPRESS_H_SYSTEM,
    COMPRESS_H_SYSTEM_SHA256,
    LDSMC_SYSTEM,
    LDSMC_SYSTEM_CHARS,
    LDSMC_SYSTEM_SHA256,
    PROMPT_VERSION,
)
from mem_demo.memory import MemoryAction, MemoryCall, MemoryStore


def action(op="WRITE_H", value="state", evidence=("evt_00001",), confidence=.8):
    return {
        "op": op,
        "value": value,
        "evidence_ids": list(evidence),
        "confidence": confidence,
    }


def predicate(predicate_id, status, statement, evidence, *, detail=None):
    return {
        "id": predicate_id,
        "statement": statement,
        "status": status,
        "detail": detail,
        "evidence_ids": list(evidence),
    }


def ledger(*predicates):
    return {"predicates": list(predicates)}


G_LEDGER = ledger(
    predicate(
        "due_date", "unverified", "task due date is next Friday",
        ["evt_00001"],
        detail="set to 2023-12-01; 2023-12-08 is also plausible from 2023-11-30",
    ),
    predicate(
        "task_created", "verified", "backlog task created on Front end",
        ["evt_00001", "evt_00002"],
    ),
)
G_RENDERED = """UNRESOLVED
- Unverified — task due date is next Friday. set to 2023-12-01; 2023-12-08 is also plausible from 2023-11-30. (evt_00001)

DONE
- backlog task created on Front end. (evt_00001, evt_00002)"""


def test_pinned_ldsmc_system_is_verbatim_and_ledger_contract_is_appended():
    assert len(LDSMC_SYSTEM) == LDSMC_SYSTEM_CHARS == 4510
    assert hashlib.sha256(LDSMC_SYSTEM.encode()).hexdigest() == LDSMC_SYSTEM_SHA256
    assert COMPRESS_H_SYSTEM.startswith(LDSMC_SYSTEM)
    assert COMPRESS_G_SYSTEM.startswith(LDSMC_SYSTEM)
    assert "Manage only H" in COMPRESS_H_SYSTEM and "WRITE_G" in COMPRESS_H_SYSTEM
    assert "Manage only G" in COMPRESS_G_SYSTEM and "WRITE_H" in COMPRESS_G_SYSTEM
    h_assertion = (
        "An empty actions list asserts that the current H already represents every public event "
        "since H's coverage point; those raw events then no longer need to be carried forward. "
        "Return it only when you can make that assertion."
    )
    g_assertion = h_assertion.replace("current H", "current G").replace("since H's", "since G's")
    assert h_assertion in COMPRESS_H_SYSTEM
    assert g_assertion in COMPRESS_G_SYSTEM
    assert "G ledger contract:" in COMPRESS_G_SYSTEM
    assert "Return a complete predicate ledger, not Actor-facing prose." in COMPRESS_G_SYSTEM
    assert "Do not absorb an unfinished predicate into a general completion summary." in COMPRESS_G_SYSTEM
    assert "The runtime, not the teacher, renders the Actor-facing UNRESOLVED and DONE sections." in COMPRESS_G_SYSTEM
    assert "at most 70 Unicode characters" in COMPRESS_G_SYSTEM
    assert "at most 100 Unicode characters" in COMPRESS_G_SYSTEM
    assert "renders UNRESOLVED in full and never drops or truncates an unfinished predicate" in COMPRESS_G_SYSTEM
    assert "replaces DONE with a count summary" in COMPRESS_G_SYSTEM
    assert "Do not estimate or reason about rendered character counts." in COMPRESS_G_SYSTEM
    assert "Every non-empty action must contain exactly op, value, evidence_ids, and confidence." in COMPRESS_G_SYSTEM
    assert "unverified|verified|failed|blocked|unverified-substitution|not_applicable" in COMPRESS_G_SYSTEM
    assert "The action-level evidence_ids must equal the union of all predicate evidence_ids." in COMPRESS_G_SYSTEM
    assert '"display"' not in COMPRESS_G_SYSTEM
    assert PROMPT_VERSION == "ldsmc-system@839b57d7+split-hg-grounded-v4"
    assert hashlib.sha256(COMPRESS_H_SYSTEM.encode()).hexdigest() == COMPRESS_H_SYSTEM_SHA256
    assert hashlib.sha256(COMPRESS_G_SYSTEM.encode()).hexdigest() == COMPRESS_G_SYSTEM_SHA256


def test_memory_call_schema_v2_parses_one_role_action_and_keep():
    call = MemoryCall.from_payload({"actions": [action()]}, role="compress_h", raw_output="raw")
    assert call.action.op == "WRITE_H" and call.action.evidence_ids == ("evt_00001",)
    assert call.as_dict()["schema_version"] == 2 and call.raw_output == "raw"
    keep = MemoryCall.from_payload({"actions": []}, role="compress_g")
    assert keep.keep and keep.action is None


def test_g_normalization_unwraps_json_string_and_derives_action_evidence():
    value = ledger(predicate("goal", "verified", "goal done", ["evt_00001"]))
    payload = {"actions": [{
        "op": "WRITE_G",
        "value": json.dumps(value),
        "confidence": .8,
    }]}

    call = MemoryCall.from_payload(payload, role="compress_g", raw_output="raw")

    assert call.action.value == value
    assert call.action.evidence_ids == ("evt_00001",)
    assert call.normalized is True
    assert call.normalization_notes == (
        "value_string_to_object", "derive_evidence_union_from_predicates",
    )


def test_g_normalization_lifts_nested_action_fields_and_drops_other_value_keys():
    value = ledger(predicate("goal", "verified", "goal done", ["evt_00001"])) | {
        "evidence_ids": ["evt_00001"], "confidence": .7, "note": "duplicate wrapper",
    }
    payload = {"actions": [{"op": "WRITE_G", "value": value}]}

    call = MemoryCall.from_payload(payload, role="compress_g")

    assert call.action.evidence_ids == ("evt_00001",)
    assert call.action.confidence == .7
    assert call.action.value == ledger(
        predicate("goal", "verified", "goal done", ["evt_00001"])
    )
    assert call.normalization_notes == (
        "lift_evidence_ids_from_value", "lift_confidence_from_value", "drop_note",
    )


def test_g_normalization_reports_missing_confidence_without_guessing_it():
    payload = {"actions": [{
        "op": "WRITE_G",
        "value": ledger(predicate("goal", "verified", "goal done", ["evt_00001"])),
    }]}

    normalized, changed, notes = normalize_g_payload(payload)

    assert changed is True
    assert normalized["actions"][0]["evidence_ids"] == ["evt_00001"]
    assert "derive_evidence_union_from_predicates" in notes
    assert "confidence_missing" in notes
    with pytest.raises(ValueError, match="exactly op, value, evidence_ids, confidence"):
        MemoryCall.from_payload(payload, role="compress_g")


def test_g_normalization_does_not_mutate_the_model_payload():
    value = ledger(predicate("goal", "verified", "goal done", ["evt_00001"])) | {
        "evidence_ids": ["evt_00001"], "confidence": .7,
    }
    payload = {"actions": [{"op": "WRITE_G", "value": value}]}

    MemoryCall.from_payload(payload, role="compress_g")

    assert "evidence_ids" in payload["actions"][0]["value"]
    assert "confidence" not in payload["actions"][0]


def test_g_normalization_drops_unknown_top_level_keys_and_keeps_full_validation():
    payload = {
        "type": "json_object",
        "actions": [action("WRITE_G", ledger(
            predicate("goal", "verified", "goal done", ["evt_00001"])
        ))],
    }
    call = MemoryCall.from_payload(payload, role="compress_g")
    assert call.action.op == "WRITE_G"
    assert call.normalization_notes == ("drop_type",)
    assert call.normalized is True

    invalid = {
        "type": "json_object",
        "actions": [action("WRITE_G", ledger(
            predicate("goal", "verified", "goal done", ["evt_00001"])
        )) | {"confidence": 1.1}],
    }
    with pytest.raises(ValueError, match="confidence"):
        MemoryCall.from_payload(invalid, role="compress_g")


@pytest.mark.parametrize("payload", [
    {}, {"actions": None}, {"actions": [action(), action(value="second")]},
    {"actions": [action(op="WRITE_G")]},
    {"actions": [action(confidence=True)]},
    {"actions": [action(confidence=float("nan"))]},
    {"actions": [action(confidence=1.1)]},
    {"actions": [action(evidence=())]},
    {"actions": [action(evidence=("evt_00001", "evt_00001"))]},
    {"actions": [action() | {"extra": 1}]},
])
def test_memory_call_schema_rejects_wrong_role_or_malformed_action(payload):
    with pytest.raises(ValueError):
        MemoryCall.from_payload(payload, role="compress_h")


@pytest.mark.parametrize("bad_value", [
    "prose G",
    {"predicates": []},
    {"predicates": [predicate("bad id", "verified", "x", ["evt_00001"])]},
    {"predicates": [predicate("x", "verified", "x", [])]},
    {"predicates": [predicate("x", "unknown", "x", ["evt_00001"])]},
])
def test_g_action_requires_structured_and_shape_valid_ledger(bad_value):
    with pytest.raises(ValueError):
        MemoryCall.from_payload(
            {"actions": [action("WRITE_G", bad_value, evidence=("evt_00001",))]},
            role="compress_g",
        )


def test_ledger_duplicate_ids_are_rejected():
    duplicate = ledger(
        predicate("same", "verified", "one", ["evt_00001"]),
        predicate("same", "verified", "two", ["evt_00002"]),
    )
    with pytest.raises(ValueError, match="duplicated"):
        MemoryCall.from_payload(
            {"actions": [action("WRITE_G", duplicate, evidence=("evt_00001", "evt_00002"))]},
            role="compress_g",
        )


def test_per_call_commit_updates_only_its_store_and_records_call_metadata():
    store = MemoryStore(h_max_chars=20, g_max_chars=900)
    store.append("STEP_RESULT", {"messages": []})
    store.append("ACTION", {"step": 1, "action": {"kind": "finish", "answer": "done"}})
    h = store.commit_call(MemoryCall.from_payload({"actions": [action(value="visible state")]}, role="compress_h"))
    assert h.valid and h.outcome == "write" and store.h == "visible state" and store.g == ""
    g = store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", G_LEDGER, evidence=("evt_00001", "evt_00002"))]},
        role="compress_g",
    ))
    assert g.valid and store.g == G_RENDERED and store.g_ledger == G_LEDGER
    updates = [e for e in store.events if e.type == "MEMORY_UPDATE"]
    assert [(e.payload["call"], e.payload["op"], e.payload["valid"]) for e in updates] == [
        ("h", "WRITE_H", True), ("g", "WRITE_G", True),
    ]
    assert updates[-1].payload["ledger"] == G_LEDGER
    assert updates[-1].payload["rendered_value"] == G_RENDERED


def test_g_ledger_passes_validation_and_records_render_metadata():
    store = MemoryStore(h_max_chars=1200, g_max_chars=900)
    store.append("STEP_RESULT", {"messages": []})
    store.append("ACTION", {"step": 1, "action": {"kind": "finish", "answer": "done"}})
    commit = store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", G_LEDGER, evidence=("evt_00001", "evt_00002"))]},
        role="compress_g",
    ))
    rendered = render_g(G_LEDGER, 900)
    assert rendered.valid and rendered.text == G_RENDERED
    assert commit.valid and commit.outcome == "write"
    assert commit.ledger == G_LEDGER and commit.rendered_value == G_RENDERED
    assert commit.unresolved_count == 1 and commit.done_count == 1
    assert commit.rendered_chars == len(G_RENDERED)
    assert store.g == G_RENDERED


def test_g_call_still_permits_only_write_g_or_keep():
    with pytest.raises(ValueError, match="op does not match call role"):
        MemoryCall.from_payload(
            {"actions": [action("WRITE_H", G_LEDGER)]}, role="compress_g"
        )
    keep = MemoryCall.from_payload({"actions": []}, role="compress_g")
    assert keep.keep


def test_g_evidence_union_mismatch_and_memory_update_evidence_are_rejected():
    store = MemoryStore()
    store.append("STEP_RESULT", {"messages": []})
    with pytest.raises(ValueError, match="evidence_union_mismatch"):
        validate_g_action_value(
            G_LEDGER,
            events=[{"event_id": "evt_00001", "type": "STEP_RESULT"},
                    {"event_id": "evt_00002", "type": "ACTION"}],
            action_evidence_ids=["evt_00001"],
            max_chars=900,
        )
    keep = store.commit_call(MemoryCall.from_payload({"actions": []}, role="compress_g"))
    bad = ledger(predicate("self_claim", "verified", "self claim", [keep.event_id]))
    rejected = store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", bad, evidence=(keep.event_id,))]},
        role="compress_g",
    ))
    assert not rejected.valid and "g_evidence_not_public" in rejected.reason


def test_g_unresolved_over_900_keeps_old_g_ledger_cursor_and_pending():
    store = MemoryStore(h_max_chars=1200, g_max_chars=900)
    event = store.append("STEP_RESULT", {"messages": []})
    old_ledger = ledger(predicate("goal", "unverified", "goal remains", [event.event_id]))
    assert store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", old_ledger, evidence=(event.event_id,))]},
        role="compress_g",
    )).valid
    old_rendered = store.g
    store.advance_coverage("compress_g", seq=1, event_id=event.event_id)
    transitions = [{"transition": 0}, {"transition": 1}]
    pending_before = store.pending_since(transitions, "compress_g")
    oversized = ledger(predicate(
        "goal", "unverified", "x" * 900, [event.event_id],
    ))

    rejected = store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", oversized, evidence=(event.event_id,))]},
        role="compress_g",
    ))

    assert not rejected.valid and rejected.reason.startswith("g_unresolved_over_budget")
    assert store.g == old_rendered and store.g_ledger == old_ledger
    assert store.g_covered_seq == 1
    assert store.pending_since(transitions, "compress_g") == pending_before


def test_nonempty_action_still_requires_confidence_after_normalization():
    payload = action("WRITE_G", G_LEDGER, evidence=("evt_00001", "evt_00002"))
    del payload["confidence"]
    with pytest.raises(ValueError, match="exactly op, value, evidence_ids, confidence"):
        MemoryCall.from_payload({"actions": [payload]}, role="compress_g")


def test_nonempty_action_can_derive_evidence_union_after_normalization():
    payload = action("WRITE_G", G_LEDGER, evidence=("evt_00001", "evt_00002"))
    del payload["evidence_ids"]
    call = MemoryCall.from_payload({"actions": [payload]}, role="compress_g")
    assert call.action.evidence_ids == ("evt_00001", "evt_00002")
    assert call.normalized is True
    assert call.normalization_notes == ("derive_evidence_union_from_predicates",)


def test_h_and_g_budgets_and_commits_remain_independent():
    store = MemoryStore(h_max_chars=10, g_max_chars=900)
    event = store.append("STEP_RESULT", {"messages": []})
    assert not store.commit_call(MemoryCall.from_payload(
        {"actions": [action(value="H" * 11, evidence=(event.event_id,))]},
        role="compress_h",
    )).valid
    g_ledger = ledger(predicate("goal", "unverified", "goal remains", [event.event_id]))
    assert store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", g_ledger, evidence=(event.event_id,))]},
        role="compress_g",
    )).valid
    assert store.h == "" and store.g_ledger == g_ledger

    assert store.commit_call(MemoryCall.from_payload(
        {"actions": [action(value="H" * 10, evidence=(event.event_id,))]},
        role="compress_h",
    )).valid
    assert store.h == "H" * 10 and store.g_ledger == g_ledger


def test_invalid_g_side_does_not_rollback_valid_h_and_never_claims_valid_keep():
    store = MemoryStore(h_max_chars=20, g_max_chars=900)
    store.append("STEP_RESULT", {"messages": []})
    assert store.commit_call(MemoryCall.from_payload({"actions": [action(value="new H")]}, role="compress_h")).valid
    bad = ledger(predicate("goal", "unverified", "goal remains", ["evt_missing"]))
    invalid = store.commit_call(MemoryCall.from_payload(
        {"actions": [action("WRITE_G", bad, evidence=("evt_missing",))]},
        role="compress_g", raw_output="original output"))
    assert not invalid.valid and invalid.keep_kind == "keep_after_invalid"
    assert store.h == "new H" and store.g == "" and store.g_ledger is None
    event = store.events[-1]
    assert event.payload["keep_kind"] == "keep_after_invalid" and event.payload["valid"] is False
    assert all(e.payload.get("keep_kind") != "keep_valid" for e in store.events if e.payload.get("op") == "KEEP")


def test_valid_keep_is_auditable_and_memory_update_cannot_be_evidence():
    store = MemoryStore()
    event = store.append("STEP_RESULT", {"messages": []})
    assert store.commit_call(MemoryCall.from_payload(
        {"actions": [action(value="verified state", evidence=(event.event_id,))]},
        role="compress_h",
    )).valid
    keep = store.commit_call(MemoryCall.from_payload({"actions": []}, role="compress_h"))
    assert keep.outcome == "keep" and keep.keep_kind == "keep_valid"
    update_id = keep.event_id
    rejected = store.commit_call(MemoryCall.from_payload(
        {"actions": [action(value="self claim", evidence=(update_id,))]}, role="compress_h"))
    assert not rejected.valid and rejected.keep_kind == "keep_after_invalid"
    assert store.h == "verified state"


def test_empty_store_keep_is_valid_audited_and_guarded():
    store = MemoryStore()
    store.append("STEP_RESULT", {"messages": []})
    keep = store.commit_call(MemoryCall.from_payload({"actions": []}, role="compress_h"))
    assert keep.valid and keep.outcome == "keep"
    assert keep.keep_kind == "keep_on_empty_store"
    assert keep.reason == "empty_store_keep_guard"
    event = store.events[-1]
    assert event.payload == {
        "op": "KEEP", "call": "h", "role": "compress_h", "valid": True,
        "keep_kind": "keep_on_empty_store", "reason": "empty_store_keep_guard",
        "schema_version": 2,
    }


def test_confidence_is_range_checked_but_not_thresholded():
    store = MemoryStore()
    store.append("STEP_RESULT", {"messages": []})
    assert store.commit_call(MemoryCall.from_payload({"actions": [action(confidence=0)]}, role="compress_h")).valid
    assert store.commit_call(MemoryCall.from_payload({"actions": [action(confidence=1)]}, role="compress_h")).valid


def test_renderer_partitions_only_by_status_and_compacts_done_when_needed():
    mixed = ledger(
        predicate("gap", "blocked", "dependency is unresolved", ["evt_00001"], detail="waiting on a verified event"),
        predicate("done", "verified", "dependency completed", ["evt_00002"]),
    )
    rendered = render_g(mixed, 900)
    unresolved_section, done_section = rendered.text.split("\nDONE\n", 1)
    assert "dependency is unresolved" in unresolved_section
    assert "dependency completed" not in unresolved_section
    assert "dependency completed" in done_section
    assert "dependency is unresolved" not in done_section

    oversized_done = ledger(
        predicate("gap", "unverified", "goal remains", ["evt_00001"]),
        predicate("done", "verified", "x" * 700, ["evt_00002"]),
    )
    compacted = render_g(oversized_done, 450)
    assert compacted.valid and compacted.done_compacted
    assert compacted.done_compaction == "count"
    assert compacted.unresolved_count == 1 and compacted.done_count == 1
    assert "goal remains" in compacted.text
    assert "details remain in the canonical ledger" in compacted.text
    assert compacted.rendered_chars <= 450

    no_unresolved = ledger(predicate("done", "not_applicable", "branch not required", ["evt_00001"]))
    none_rendered = render_g(no_unresolved, 900)
    assert none_rendered.text.startswith("UNRESOLVED\n- None.\n\nDONE\n")
    assert none_rendered.done_compaction == "none"


def test_renderer_drops_done_evidence_before_using_count_summary():
    long_evidence = "evt_" + "x" * 80
    value = ledger(
        predicate("gap", "unverified", "goal remains", ["evt_00001"]),
        predicate("done", "verified", "completed work", [long_evidence]),
    )

    rendered = render_g(value, 150)

    assert rendered.valid and rendered.done_compacted
    assert rendered.done_compaction == "drop_evidence"
    assert "completed work" in rendered.done_text
    assert long_evidence not in rendered.done_text
    assert "details remain in the canonical ledger" not in rendered.text
    assert rendered.rendered_chars <= 150


def test_memory_commit_records_done_compaction_level():
    store = MemoryStore(g_max_chars=180)
    first = store.append("STEP_RESULT", {"messages": []})
    done_evidence = [store.append("STEP_RESULT", {"messages": []}).event_id for _ in range(12)]
    evidence = [first.event_id, *done_evidence]
    call = MemoryCall.from_payload({"actions": [{
        "op": "WRITE_G",
        "value": ledger(
            predicate("gap", "unverified", "goal remains", [first.event_id]),
            predicate("done", "verified", "completed work", done_evidence),
        ),
        "evidence_ids": evidence,
        "confidence": .8,
    }]}, role="compress_g")

    commit = store.commit_call(call)

    assert commit.valid and commit.done_compaction == "drop_evidence"
