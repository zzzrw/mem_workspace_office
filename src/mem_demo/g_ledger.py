"""Canonical G predicate ledger and deterministic Actor-facing renderer."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable

UNRESOLVED_STATUSES = frozenset({
    "unverified", "failed", "blocked", "unverified-substitution",
})
RESOLVED_STATUSES = frozenset({"verified", "not_applicable"})
G_STATUSES = UNRESOLVED_STATUSES | RESOLVED_STATUSES
STATUS_LABELS = {
    "unverified": "Unverified",
    "failed": "Failed",
    "blocked": "Blocked",
    "unverified-substitution": "Unverified-substitution",
}
PREDICATE_FIELDS = {
    "id", "statement", "status", "detail", "evidence_ids",
}
GROUNDED_FIELDS = {"requirement", "evidence"}
_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class GRender:
    text: str
    unresolved_text: str
    done_text: str
    unresolved_count: int
    done_count: int
    rendered_chars: int
    unresolved_chars: int
    ledger_chars: int
    done_compacted: bool
    valid: bool
    reason: str
    done_compaction: str = "none"


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_ledger_shape(value: Any) -> dict[str, Any]:
    """Validate the complete ledger schema without event-specific checks."""
    if not isinstance(value, dict) or set(value) != {"predicates"}:
        raise ValueError("G ledger value must contain only predicates")
    predicates = value["predicates"]
    if not isinstance(predicates, list) or not predicates:
        raise ValueError("G ledger predicates must be a nonempty list")
    ids: set[str] = set()
    for index, predicate in enumerate(predicates):
        prefix = f"G ledger predicate {index}"
        if not isinstance(predicate, dict) or set(predicate) not in (PREDICATE_FIELDS, PREDICATE_FIELDS | GROUNDED_FIELDS):
            raise ValueError(
                f"{prefix} must contain exactly id, statement, status, detail, evidence_ids"
            )
        predicate_id = predicate["id"]
        if not isinstance(predicate_id, str) or not _ID_PATTERN.fullmatch(predicate_id):
            raise ValueError(f"{prefix} id must be a short stable identifier")
        if predicate_id in ids:
            raise ValueError(f"G ledger predicate id is duplicated: {predicate_id}")
        ids.add(predicate_id)
        if not _nonempty_string(predicate["statement"]):
            raise ValueError(f"{prefix} statement must be a nonempty string")
        status = predicate["status"]
        if status not in G_STATUSES:
            raise ValueError(f"{prefix} has unsupported status")
        detail = predicate["detail"]
        if detail is not None and not _nonempty_string(detail):
            raise ValueError(f"{prefix} detail must be null or a nonempty string")
        if status in RESOLVED_STATUSES and detail is not None:
            raise ValueError(f"{prefix} resolved predicate must not use detail")
        evidence = predicate["evidence_ids"]
        if (not isinstance(evidence, list) or not evidence
                or any(not _nonempty_string(item) for item in evidence)):
            raise ValueError(f"{prefix} evidence_ids must be a nonempty string list")
        if len(evidence) != len(set(evidence)):
            raise ValueError(f"{prefix} evidence_ids must be unique")
        if "requirement" in predicate:
            if not _nonempty_string(predicate["requirement"]):
                raise ValueError("G requirement must quote the original instruction")
            refs = predicate["evidence"]
            if not isinstance(refs, list):
                raise ValueError("G evidence must be a list")
            for ref in refs:
                if (not isinstance(ref, dict) or set(ref) != {"event_id", "path", "quote"}
                        or any(not isinstance(ref[k], str) for k in ref)
                        or not ref["event_id"] or not ref["quote"]):
                    raise ValueError("G evidence requires event_id, JSON pointer path, and exact quote")
            if status in RESOLVED_STATUSES and not refs:
                raise ValueError("G resolved predicate requires result evidence")
    return value


def _predicate_evidence_union(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    for predicate in value:
        if not isinstance(predicate, dict):
            continue
        evidence = predicate.get("evidence_ids")
        if not isinstance(evidence, list):
            continue
        for event_id in evidence:
            if isinstance(event_id, str) and event_id and event_id not in seen:
                ordered.append(event_id)
                seen.add(event_id)
    return ordered


def normalize_g_payload(payload: Any) -> tuple[Any, bool, tuple[str, ...]]:
    """Mechanically relocate G fields without interpreting ledger content.

    This layer only unwraps a JSON-string value, lifts misplaced action fields,
    drops unknown top-level/value keys, and derives the action evidence union
    from predicate evidence. Predicate ids, statements, statuses, details, and
    evidence lists are never edited; semantic validation still runs afterwards.
    """
    normalized = deepcopy(payload)
    if not isinstance(normalized, dict):
        return normalized, False, ()
    notes: list[str] = []
    changed = False
    for key in list(normalized):
        if key == "actions":
            continue
        notes.append(f"drop_{key}")
        del normalized[key]
        changed = True
    actions = normalized.get("actions")
    if not isinstance(actions, list) or len(actions) != 1 or not isinstance(actions[0], dict):
        return normalized, changed, tuple(notes)
    action = actions[0]
    if action.get("op") != "WRITE_G":
        return normalized, changed, tuple(notes)

    value = action.get("value")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, dict):
            value = parsed
            action["value"] = value
            notes.append("value_string_to_object")
            changed = True

    if isinstance(value, dict):
        for key in list(value):
            if key == "predicates":
                continue
            if key in {"evidence_ids", "confidence"} and key not in action:
                action[key] = value[key]
                notes.append(f"lift_{key}_from_value")
            else:
                notes.append(f"drop_{key}")
            del value[key]
            changed = True

    predicates = value.get("predicates") if isinstance(value, dict) else None
    if "evidence_ids" not in action or action.get("evidence_ids") in (None, []):
        union = _predicate_evidence_union(predicates)
        if union:
            action["evidence_ids"] = union
            notes.append("derive_evidence_union_from_predicates")
            changed = True

    if "confidence" not in action:
        notes.append("confidence_missing")

    return normalized, changed, tuple(notes)


def ledger_evidence_ids(value: dict[str, Any]) -> tuple[str, ...]:
    validate_ledger_shape(value)
    ordered: list[str] = []
    seen: set[str] = set()
    for predicate in value["predicates"]:
        for event_id in predicate["evidence_ids"]:
            if event_id not in seen:
                ordered.append(event_id)
                seen.add(event_id)
    return tuple(ordered)


def _with_period(text: str) -> str:
    stripped = text.strip()
    return stripped if stripped.endswith((".", "!", "?")) else stripped + "."


def _evidence_suffix(evidence_ids: Iterable[str]) -> str:
    ids = list(evidence_ids)
    return f" ({', '.join(ids)})" if ids else ""


def _render_unresolved(predicate: dict[str, Any]) -> str:
    label = STATUS_LABELS[predicate["status"]]
    body = f"{_with_period(predicate['statement'])}"
    if predicate["detail"]:
        body += " " + _with_period(predicate["detail"])
    return f"- {label} — {body}{_evidence_suffix(predicate['evidence_ids'])}{_grounding_suffix(predicate)}"


def _grounding_suffix(predicate: dict[str, Any]) -> str:
    if "requirement" not in predicate:
        return ""
    refs = "; ".join(f"{r['event_id']}{r['path']}: {r['quote']}" for r in predicate["evidence"])
    return f" [Requirement: {predicate['requirement']}; Evidence: {refs or 'not yet observed'}]"


def _render_done(predicate: dict[str, Any]) -> str:
    body = _with_period(predicate["statement"])
    label = "Not applicable: " if predicate["status"] == "not_applicable" else ""
    return f"- {label}{body}{_evidence_suffix(predicate['evidence_ids'])}{_grounding_suffix(predicate)}"


def _render_done_without_evidence(predicate: dict[str, Any]) -> str:
    return f"- {_with_period(predicate['statement'])}"


def render_g(value: dict[str, Any], max_chars: int = 900) -> GRender:
    """Render a ledger with status, not teacher prose, deciding both sections."""
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("G render budget must be a positive integer")
    validate_ledger_shape(value)
    predicates = value["predicates"]
    unresolved = [item for item in predicates if item["status"] in UNRESOLVED_STATUSES]
    done = [item for item in predicates if item["status"] in RESOLVED_STATUSES]
    unresolved_lines = [_render_unresolved(item) for item in unresolved]
    unresolved_text = "UNRESOLVED\n" + ("\n".join(unresolved_lines) if unresolved_lines else "- None.")
    done_lines = [_render_done(item) for item in done]
    done_text = "DONE\n" + ("\n".join(done_lines) if done_lines else "- None.")
    text = unresolved_text + "\n\n" + done_text
    ledger_chars = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    unresolved_chars = len(unresolved_text)
    done_compaction = "none"

    if unresolved_chars > max_chars:
        return GRender(
            text=text, unresolved_text=unresolved_text, done_text=done_text,
            unresolved_count=len(unresolved), done_count=len(done),
            rendered_chars=len(text), unresolved_chars=unresolved_chars,
            ledger_chars=ledger_chars, done_compacted=False, valid=False,
            reason=(
                f"g_unresolved_over_budget: unresolved section is {unresolved_chars} "
                f"characters, over the {max_chars} budget"
            ),
            done_compaction=done_compaction,
        )

    if len(text) > max_chars and done and not any("requirement" in p for p in predicates):
        readable_done = "DONE\n" + "\n".join(
            _render_done_without_evidence(item) for item in done
        )
        readable_text = unresolved_text + "\n\n" + readable_done
        if len(readable_text) <= max_chars:
            done_text, text, done_compaction = readable_done, readable_text, "drop_evidence"
        else:
            done_text = (
                "DONE\n"
                f"- {len(done)} completed or not-applicable predicates; details remain in the canonical ledger."
            )
            text = unresolved_text + "\n\n" + done_text
            done_compaction = "count"

    if len(text) > max_chars:
        return GRender(
            text=text, unresolved_text=unresolved_text, done_text=done_text,
            unresolved_count=len(unresolved), done_count=len(done),
            rendered_chars=len(text), unresolved_chars=unresolved_chars,
            ledger_chars=ledger_chars, done_compacted=done_compaction != "none", valid=False,
            reason=(
                f"g_rendered_over_budget: rendered G is {len(text)} characters, "
                f"over the {max_chars} budget"
            ),
            done_compaction=done_compaction,
        )
    return GRender(
        text=text, unresolved_text=unresolved_text, done_text=done_text,
        unresolved_count=len(unresolved), done_count=len(done),
        rendered_chars=len(text), unresolved_chars=unresolved_chars,
        ledger_chars=ledger_chars, done_compacted=done_compaction != "none", valid=True,
        reason="ok",
        done_compaction=done_compaction,
    )


def validate_g_action_value(
    value: Any,
    *,
    events: Iterable[Any],
    action_evidence_ids: Iterable[str],
    max_chars: int,
) -> GRender:
    """Validate a WRITE_G ledger against its public prefix and outer evidence union."""
    if not isinstance(value, dict):
        raise ValueError("WRITE_G value must be a predicate ledger object")
    validate_ledger_shape(value)
    public_ids = set()
    sources = {}
    for event in events:
        event_id = event.get("event_id") if isinstance(event, dict) else getattr(event, "event_id", None)
        event_type = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
        if isinstance(event_id, str) and event_type in {"INITIAL_OBSERVATION", "ACTION", "STEP_RESULT"}:
            public_ids.add(event_id)
            sources[event_id] = (event_type, event if isinstance(event, dict) else event.as_dict())
    for predicate in value["predicates"]:
        for ref in predicate.get("evidence", []):
            source = sources.get(ref["event_id"])
            if source is None or source[0] not in {"INITIAL_OBSERVATION", "STEP_RESULT"}:
                raise ValueError("g_support_requires_result: ACTION alone cannot prove an outcome")
            if ref["event_id"] not in predicate["evidence_ids"]:
                raise ValueError("g_support_not_cited")
            item = source[1]
            try:
                pointer = ref["path"]
                if pointer and not pointer.startswith("/"):
                    raise ValueError("invalid JSON pointer")
                # Office exposes payload fields directly to the teacher, whereas its
                # immutable store keeps them under payload. Resolve that same view.
                if pointer and pointer.split("/")[1] not in item and "payload" in item:
                    item = item["payload"]
                for part in pointer.split("/")[1:] if pointer else []:
                    key = part.replace("~1", "/").replace("~0", "~")
                    item = item[int(key)] if isinstance(item, list) else item[key]
                text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                if ref["quote"] not in text:
                    raise ValueError("quote does not occur at source location")
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError("g_support_invalid_location_or_quote") from exc
    predicate_evidence = ledger_evidence_ids(value)
    if any(event_id not in public_ids for event_id in predicate_evidence):
        raise ValueError("g_evidence_not_public: predicate evidence must reference public environment events")
    outer = set(action_evidence_ids)
    if outer != set(predicate_evidence):
        raise ValueError("g_evidence_union_mismatch: action evidence_ids must equal the union of predicate evidence")
    return render_g(value, max_chars)
