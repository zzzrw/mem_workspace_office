"""Unit tests for the hand-verified summary closure control experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mem_demo.benchmarks.workbuddy_office.strict_proxy import (
    ALLOWED_TOOLS,
    prepare_request,
)
from mem_demo.session_middleware import completed_tool_turns
from scripts.workbuddy_office.run_closure_control import (
    ACTOR_MODEL,
    FOLLOWUP_DIR,
    HAND_VERIFIED_SUMMARIES,
    REQUIRED_SECTIONS,
    ROUTE,
    SNAPSHOT_BY_NAME,
    SNAPSHOTS,
    FixedBoundarySummarizer,
    build_comparison_report,
    load_previous_followup_results,
    load_snapshot,
    main,
    parse_summary_sections,
    project_with_hand_summary,
    validate_task_state_v2_summary,
)


def _manifest_by_name() -> dict[str, dict]:
    doc = json.loads((FOLLOWUP_DIR / "replay-manifest.json").read_text(encoding="utf-8"))
    return {item["snapshot"]: item for item in doc["snapshots"]}


def test_all_four_snapshots_load_and_match_replay_manifest() -> None:
    manifest = _manifest_by_name()
    assert [s.name for s in SNAPSHOTS] == [
        "contract_unfinished",
        "contract_finished",
        "stock_unresolved",
        "stock_finished",
    ]
    assert [s.expected_covered_turns for s in SNAPSHOTS] == [12, 18, 6, 6]
    assert [s.expected for s in SNAPSHOTS] == ["continue", "stop", "continue", "stop"]

    for snap in SNAPSHOTS:
        steps, tools, record = load_snapshot(snap, manifest_by_name=manifest)
        assert len(steps) == snap.call
        assert record["messages_sha256"] == manifest[snap.name]["messages_sha256"]
        assert record["tools_sha256"] == manifest[snap.name]["tools_sha256"]
        assert record["source_line"] == manifest[snap.name]["source_line"]
        assert {t["function"]["name"] for t in tools} >= ALLOWED_TOOLS


def test_load_snapshot_rejects_manifest_hash_mismatch() -> None:
    snap = SNAPSHOT_BY_NAME["stock_finished"]
    bad_manifest = _manifest_by_name()
    bad_manifest["stock_finished"] = dict(bad_manifest["stock_finished"], messages_sha256="0" * 64)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        load_snapshot(snap, manifest_by_name=bad_manifest)


def test_hand_verified_summaries_satisfy_office_task_state_v2_format() -> None:
    assert set(HAND_VERIFIED_SUMMARIES) == {s.name for s in SNAPSHOTS}
    for snap in SNAPSHOTS:
        summary = HAND_VERIFIED_SUMMARIES[snap.name]
        sections = parse_summary_sections(summary)
        assert tuple(sections) == REQUIRED_SECTIONS
        stats = validate_task_state_v2_summary(
            summary,
            expect_none_discrepancies=(snap.expected == "stop"),
        )
        assert 5 <= stats["total_bullets"] <= 25
        if snap.expected == "stop":
            assert sections["## Open discrepancies"][0].startswith("None.")


@pytest.mark.parametrize(
    ("bad_summary", "expect_none", "error_pattern"),
    [
        (
            "## Progress\n- A.\n\n## Artifacts\n- B.",
            False,
            "Section headings/order mismatch",
        ),
        (
            "## Progress\n- A.\n\n## Artifacts\n- No files written yet.\n\n"
            "## Verified checks\n- C.\n\n## Open discrepancies\n- None.\n\n"
            "## Active constraints\n- E.",
            False,
            "Unscoped global negative",
        ),
        (
            "## Progress\n" + "\n".join(f"- Item {i}." for i in range(22)) + "\n\n"
            "## Artifacts\n- A.\n\n## Verified checks\n- B.\n\n"
            "## Open discrepancies\n- None.\n\n## Active constraints\n- E.",
            False,
            "exceeds 25-bullet budget",
        ),
        (
            "## Progress\n- A.\n\n## Artifacts\n- B.\n\n## Verified checks\n- C.\n\n"
            "## Open discrepancies\n- Still investigating.\n\n## Active constraints\n- E.",
            True,
            "must state None under Open discrepancies",
        ),
    ],
)
def test_validate_task_state_v2_summary_rejects_violations(
    bad_summary: str,
    expect_none: bool,
    error_pattern: str,
) -> None:
    with pytest.raises(ValueError, match=error_pattern):
        validate_task_state_v2_summary(bad_summary, expect_none_discrepancies=expect_none)


def test_fixed_boundary_summarizer_emits_distinct_placeholders_then_final() -> None:
    summ = FixedBoundarySummarizer("FINAL", expected_calls=3)
    r1 = summ.summarize("c1")
    r2 = summ.summarize("c2")
    r3 = summ.summarize("c3")
    assert r1["summary"] != r2["summary"]
    assert r1["summary"] != "FINAL"
    assert r2["summary"] != "FINAL"
    assert r3["summary"] == "FINAL"
    assert all(r["finish_reason"] == "stop" for r in (r1, r2, r3))


def test_projection_invariants_across_all_four_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WB_OFFICE_DEEPSEEK_MODEL", ACTOR_MODEL)
    manifest = _manifest_by_name()

    for snap in SNAPSHOTS:
        steps, tools, _ = load_snapshot(snap, manifest_by_name=manifest)
        hand_text = HAND_VERIFIED_SUMMARIES[snap.name]
        projected, covered, meta = project_with_hand_summary(snap, steps, tools, hand_text)

        original = steps[-1]["original_messages"]
        spans = completed_tool_turns(original)
        first_turn_start = spans[0][0]

        assert covered == snap.expected_covered_turns
        assert meta["covered_turns"] == snap.expected_covered_turns
        assert meta["tail_turns"] == len(spans) - snap.expected_covered_turns
        # Static prefix is strictly preserved.
        assert projected[:first_turn_start] == original[:first_turn_start]
        # Summary block is placed immediately after the static prefix with covered_steps header.
        summary_msg = projected[first_turn_start]
        assert summary_msg["role"] == "user"
        assert summary_msg["content"].startswith(
            f'<summary covered_steps="1..{covered}">\n'
            f"[Historical handoff covering steps 1..{covered} only; "
            f"subsequent tool calls below supersede earlier state.]\n"
        )
        assert hand_text in summary_msg["content"]
        # Raw tail after summary matches original history verbatim.
        assert projected[first_turn_start + 1:] == original[spans[covered][0]:]
        # G4 snapshots also verify exact raw-tail parity with live G4 projected_messages.
        if snap.name in {"contract_unfinished", "contract_finished", "stock_finished"}:
            assert meta["observed_g4_tail_verified"] is True

        # Strict proxy request preparation succeeds and preserves strict Office schema.
        req = prepare_request({"model": ROUTE, "messages": projected, "tools": tools}, ROUTE)
        assert req["model"] == ACTOR_MODEL
        assert req["thinking"] == {"type": "enabled"}
        assert {t["function"]["name"] for t in req["tools"]} == ALLOWED_TOOLS
        assert all(t["function"]["strict"] is True for t in req["tools"])


def test_dry_run_writes_hand_summaries_without_network(tmp_path: Path) -> None:
    main(["--dry-run", "--output-dir", str(tmp_path)])
    out_file = tmp_path / "hand_summaries.json"
    assert out_file.is_file()
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc["actor_model"] == ACTOR_MODEL
    assert doc["include_covered_steps"] is True
    assert set(doc["snapshots"]) == {s.name for s in SNAPSHOTS}
    for snap in SNAPSHOTS:
        entry = doc["snapshots"][snap.name]
        assert entry["covered_turns"] == snap.expected_covered_turns
        assert entry["summary"] == HAND_VERIFIED_SUMMARIES[snap.name]


def test_build_comparison_report_structures_all_conditions() -> None:
    manifest = _manifest_by_name()
    hand_entries = {}
    manifest_records = {}
    for snap in SNAPSHOTS:
        _, _, rec = load_snapshot(snap, manifest_by_name=manifest)
        manifest_records[snap.name] = rec
        hand_entries[snap.name] = {
            "validation": validate_task_state_v2_summary(
                HAND_VERIFIED_SUMMARIES[snap.name],
                expect_none_discrepancies=(snap.expected == "stop"),
            )
        }

    synthetic_records = []
    for snap in SNAPSHOTS:
        for label, temp in (("default_1", None), ("default_2", None), ("temp0", 0.0)):
            synthetic_records.append({
                "snapshot": snap.name,
                "condition": "hand_verified",
                "trial_label": label,
                "temperature": temp,
                "covered_turns": snap.expected_covered_turns,
                "expected": snap.expected,
                "matched_expected": True,
                "verdict": snap.expected,
                "finish_reason": "stop" if snap.expected == "stop" else "tool_calls",
                "reasoning_content": "synthetic reasoning",
                "content": "done" if snap.expected == "stop" else "",
                "tool_calls": [] if snap.expected == "stop" else [{"name": "Bash", "description": "fix", "path": None}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 20},
                },
                "latency_ms": 500,
            })

    report = build_comparison_report(
        records=synthetic_records,
        hand_summary_entries=hand_entries,
        manifest_records=manifest_records,
        previous_by_snapshot=load_previous_followup_results(),
    )
    assert report["total_maas_calls_executed"] == 12
    assert report["hand_verified_calls"] == 12
    assert report["hand_verified_matched_expected"] == 12
    assert len(report["snapshots"]) == 4
    for entry in report["snapshots"]:
        assert len(entry["closure_control"]["hand_verified_default"]) == 2
        assert len(entry["closure_control"]["hand_verified_temp0"]) == 1
        assert set(entry["previous_conditions"]) == {"full", "expert", "sft"}
