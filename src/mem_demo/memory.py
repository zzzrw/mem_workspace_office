"""Memory schema, validation, and transactional stores.

The legacy ``MemoryUpdate`` joint commit is retained for upstream comparisons.
New online collection uses one ``MemoryCall`` per H or G role and commits each
call independently.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable

from .g_ledger import normalize_g_payload, validate_g_action_value, validate_ledger_shape
from .ldsmc_core import Memory, apply_action

MEMORY_SCHEMA_VERSION = 2
PUBLIC_EVIDENCE_TYPES = frozenset({"INITIAL_OBSERVATION", "STEP_RESULT", "ACTION"})
ROLE_OPS = {"compress_h": "WRITE_H", "compress_g": "WRITE_G"}
CALL_NAMES = {"compress_h": "h", "compress_g": "g"}


@dataclass(frozen=True)
class MemoryUpdate:
    """Legacy joint replacement retained for the ``joint`` call mode."""

    h: str | None = None
    g: str | None = None
    evidence_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryAction:
    op: str
    value: Any
    evidence_ids: tuple[str, ...]
    confidence: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryAction":
        required = {"op", "value", "evidence_ids", "confidence"}
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError("memory action must contain exactly op, value, evidence_ids, confidence")
        op = data["op"]
        if op not in {"WRITE_H", "WRITE_G"}:
            raise ValueError("memory action op must be WRITE_H or WRITE_G")
        value = deepcopy(data["value"])
        if op == "WRITE_H":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("WRITE_H value must be a nonempty string")
        else:
            validate_ledger_shape(value)
        evidence_ids = data["evidence_ids"]
        if (not isinstance(evidence_ids, list) or not evidence_ids
                or any(type(item) is not str or not item for item in evidence_ids)):
            raise ValueError("memory action evidence_ids must be a nonempty string list")
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("memory action evidence_ids must be unique")
        confidence = data["confidence"]
        if (type(confidence) not in (int, float) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1):
            raise ValueError("memory action confidence must be finite in [0, 1]")
        return cls(op=op, value=value, evidence_ids=tuple(evidence_ids), confidence=confidence)

    def as_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "value": deepcopy(self.value),
            "evidence_ids": list(self.evidence_ids),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class MemoryCall:
    """One schema-v2 teacher call: zero actions (KEEP) or one role action."""

    role: str
    actions: tuple[MemoryAction, ...] = ()
    raw_output: str = ""
    schema_version: int = MEMORY_SCHEMA_VERSION
    normalized: bool = False
    normalization_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ROLE_OPS:
            raise ValueError("unknown memory call role")
        if self.schema_version != MEMORY_SCHEMA_VERSION or type(self.schema_version) is not int:
            raise ValueError("memory call schema_version must be 2")
        if len(self.actions) > 1:
            raise ValueError("memory call permits at most one action")
        if self.actions and self.actions[0].op != ROLE_OPS[self.role]:
            raise ValueError("memory action op does not match call role")
        if type(self.raw_output) is not str:
            raise ValueError("raw_output must be a string")
        if type(self.normalized) is not bool:
            raise ValueError("normalized must be boolean")
        if (not isinstance(self.normalization_notes, tuple)
                or any(type(note) is not str or not note for note in self.normalization_notes)):
            raise ValueError("normalization_notes must be a tuple of nonempty strings")

    @property
    def action(self) -> MemoryAction | None:
        return self.actions[0] if self.actions else None

    @property
    def keep(self) -> bool:
        return not self.actions

    @classmethod
    def from_payload(cls, data: Any, *, role: str, raw_output: str = "") -> "MemoryCall":
        normalized, normalized_applied, normalization_notes = (
            normalize_g_payload(data) if role == "compress_g" else (data, False, ())
        )
        data = normalized
        if not isinstance(data, dict) or set(data) != {"actions"}:
            raise ValueError("memory output must be an object containing only actions")
        raw_actions = data["actions"]
        if not isinstance(raw_actions, list):
            raise ValueError("actions must be a list")
        if len(raw_actions) > 1:
            raise ValueError("each memory call permits at most one action")
        if raw_actions and isinstance(raw_actions[0], dict):
            op = raw_actions[0].get("op")
            if op in {"WRITE_H", "WRITE_G"} and op != ROLE_OPS[role]:
                raise ValueError("memory action op does not match call role")
        actions = tuple(MemoryAction.from_dict(item) for item in raw_actions)
        return cls(
            role=role,
            actions=actions,
            raw_output=raw_output,
            normalized=normalized_applied,
            normalization_notes=normalization_notes,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "role": self.role,
            "actions": [action.as_dict() for action in self.actions],
            "raw_output": self.raw_output,
            "normalized": self.normalized,
            "normalization_notes": list(self.normalization_notes),
        }


@dataclass(frozen=True)
class MemoryCommit:
    role: str
    outcome: str
    valid: bool
    reason: str
    op: str | None
    keep_kind: str | None
    event_id: str
    rendered_value: str | None = None
    ledger: dict[str, Any] | None = None
    rendered_chars: int | None = None
    unresolved_chars: int | None = None
    unresolved_count: int | None = None
    done_count: int | None = None
    done_compacted: bool | None = None
    done_compaction: str | None = None
    ledger_chars: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "outcome": self.outcome,
            "valid": self.valid,
            "reason": self.reason,
            "op": self.op,
            "keep_kind": self.keep_kind,
            "event_id": self.event_id,
            "rendered_value": self.rendered_value,
            "ledger": deepcopy(self.ledger),
            "rendered_chars": self.rendered_chars,
            "unresolved_chars": self.unresolved_chars,
            "unresolved_count": self.unresolved_count,
            "done_count": self.done_count,
            "done_compacted": self.done_compacted,
            "done_compaction": self.done_compaction,
            "ledger_chars": self.ledger_chars,
        }


def _event_type(event: Any) -> str | None:
    if isinstance(event, dict):
        value = event.get("type")
    else:
        value = getattr(event, "type", None)
    return value if isinstance(value, str) else None


def _event_id(event: Any) -> str | None:
    if isinstance(event, dict):
        value = event.get("event_id")
    else:
        value = getattr(event, "event_id", None)
    return value if isinstance(value, str) else None


def check_memory_action(
    action: MemoryAction,
    *,
    role: str,
    events: Iterable[Any],
    h_max_chars: int,
    g_max_chars: int,
) -> tuple[bool, str]:
    """Validate call-local constraints against the public prefix."""
    if role not in ROLE_OPS:
        return False, "unknown memory call role"
    event_list = list(events)
    if action.op != ROLE_OPS[role]:
        return False, "memory action op does not match call role"
    budget = h_max_chars if action.op == "WRITE_H" else g_max_chars
    if action.op == "WRITE_H":
        if len(action.value) > budget:
            return False, f"{action.op} value is {len(action.value)} characters, over the {budget} budget"
    else:
        try:
            render = validate_g_action_value(
                action.value,
                events=event_list,
                action_evidence_ids=action.evidence_ids,
                max_chars=budget,
            )
        except ValueError as exc:
            return False, str(exc)
        if not render.valid:
            return False, render.reason
    public = {
        event_id: event_type
        for event in event_list
        if (event_id := _event_id(event)) is not None
        and (event_type := _event_type(event)) in PUBLIC_EVIDENCE_TYPES
    }
    if any(event_id not in public for event_id in action.evidence_ids):
        return False, "evidence_ids must reference public environment events"
    return True, "ok"


class MemoryStore:
    def __init__(self, *, goal: str = "", h_max_chars: int = 1200, g_max_chars: int = 900) -> None:
        if h_max_chars <= 0 or g_max_chars <= 0:
            raise ValueError("memory budgets must be positive")
        self.h_max_chars, self.g_max_chars = h_max_chars, g_max_chars
        self.state = Memory(goal, budgets={"WRITE_H": h_max_chars, "WRITE_G": g_max_chars})
        self.h_covered_seq = 0
        self.g_covered_seq = 0
        self.h_covered_event_id: str | None = None
        self.g_covered_event_id: str | None = None

    @property
    def h(self) -> str:
        return self.state.H.get("value", "")

    @property
    def g(self) -> str:
        return self.state.G.get("value", "")

    @property
    def g_ledger(self) -> dict[str, Any] | None:
        value = self.state.G.get("ledger")
        return deepcopy(value) if isinstance(value, dict) else None

    @property
    def events(self):
        return self.state.E

    def append(self, event_type: str, payload: dict[str, Any]):
        return self.state.append(event_type, "", payload=deepcopy(payload))

    def snapshot(self) -> dict[str, Any]:
        return {
            "h": self.h,
            "g": self.g,
            "g_ledger": self.g_ledger,
            "h_covered_seq": self.h_covered_seq,
            "g_covered_seq": self.g_covered_seq,
            "h_covered_event_id": self.h_covered_event_id,
            "g_covered_event_id": self.g_covered_event_id,
            "events": [e.as_dict() for e in deepcopy(self.events)],
        }

    def pending_since(self, transitions: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
        if role == "compress_h":
            covered = self.h_covered_seq
        elif role == "compress_g":
            covered = self.g_covered_seq
        else:
            raise ValueError("unknown memory role")
        return deepcopy(transitions[covered:])

    def earliest_covered_seq(self, *, g_enabled: bool = True) -> int:
        """Return the prefix covered by both independent memory stores."""
        if type(g_enabled) is not bool:
            raise ValueError("g_enabled must be boolean")
        return min(self.h_covered_seq, self.g_covered_seq) if g_enabled else self.h_covered_seq

    def uncovered_since(self, transitions: list[dict[str, Any]], *,
                        g_enabled: bool = True) -> list[dict[str, Any]]:
        """Return raw transitions that at least one memory store has not absorbed."""
        return deepcopy(transitions[self.earliest_covered_seq(g_enabled=g_enabled):])

    def advance_coverage(self, role: str, *, seq: int, event_id: str | None) -> None:
        if type(seq) is not int or seq < 0 or (event_id is not None and type(event_id) is not str):
            raise ValueError("invalid memory coverage cursor")
        if role == "compress_h":
            if seq < self.h_covered_seq:
                raise ValueError("H coverage cursor cannot move backwards")
            self.h_covered_seq = seq
            self.h_covered_event_id = event_id
        elif role == "compress_g":
            if seq < self.g_covered_seq:
                raise ValueError("G coverage cursor cannot move backwards")
            self.g_covered_seq = seq
            self.g_covered_event_id = event_id
        else:
            raise ValueError("unknown memory role")

    def event_hash(self) -> str:
        return self.state.event_hash()

    def _record_invalid(self, role: str, reason: str, *, parsed_actions=(), raw_output="") -> MemoryCommit:
        payload = {
            "op": None,
            "call": CALL_NAMES[role],
            "role": role,
            "valid": False,
            "keep_kind": "keep_after_invalid",
            "reason": reason,
            "schema_version": MEMORY_SCHEMA_VERSION,
            "parsed_actions": list(parsed_actions),
            "raw_output_chars": len(raw_output),
        }
        event = self.state.append("MEMORY_UPDATE", f"invalid {role}", payload=payload)
        return MemoryCommit(role, "invalid", False, reason, None, "keep_after_invalid", event.event_id)

    def record_invalid_call(self, role: str, reason: str, *, raw_output: str = "", parsed_actions=()) -> MemoryCommit:
        if role not in ROLE_OPS:
            raise ValueError("unknown memory call role")
        return self._record_invalid(role, reason, parsed_actions=parsed_actions, raw_output=raw_output)

    def commit_call(self, call: MemoryCall) -> MemoryCommit:
        if not isinstance(call, MemoryCall):
            raise ValueError("commit_call requires a MemoryCall")
        if call.action is None:
            store_empty = not (self.h if call.role == "compress_h" else self.g)
            keep_kind = "keep_on_empty_store" if store_empty else "keep_valid"
            reason = "empty_store_keep_guard" if store_empty else "ok"
            payload = {
                "op": "KEEP",
                "call": CALL_NAMES[call.role],
                "role": call.role,
                "valid": True,
                "keep_kind": keep_kind,
                "reason": reason,
                "schema_version": MEMORY_SCHEMA_VERSION,
            }
            event = self.state.append("MEMORY_UPDATE", "valid KEEP", payload=payload)
            return MemoryCommit(call.role, "keep", True, reason, "KEEP", keep_kind, event.event_id)

        action = call.action
        if call.role == "compress_g":
            previous = {p["id"]: p for p in (self.g_ledger or {}).get("predicates", [])}
            current = {p["id"]: p for p in action.value["predicates"]}
            for predicate in current.values():
                requirement = predicate.get("requirement")
                if requirement is not None and requirement not in self.state.goal:
                    return self._record_invalid(call.role, "g_requirement_not_in_instruction")
                old = previous.get(predicate["id"])
                if old and "requirement" in old and (
                    requirement != old["requirement"] or predicate["statement"] != old["statement"]
                ):
                    return self._record_invalid(call.role, "g_original_obligation_changed")
            if any("requirement" in p and key not in current for key, p in previous.items()):
                return self._record_invalid(call.role, "g_original_obligation_removed")
        valid, reason = check_memory_action(
            action, role=call.role, events=self.events,
            h_max_chars=self.h_max_chars, g_max_chars=self.g_max_chars,
        )
        if not valid:
            return self._record_invalid(call.role, reason, parsed_actions=[action.as_dict()], raw_output=call.raw_output)

        staged = deepcopy(self.state)
        action_dict = action.as_dict() | {
            "call": CALL_NAMES[call.role],
            "role": call.role,
            "keep_kind": None,
            "schema_version": MEMORY_SCHEMA_VERSION,
        }
        valid, reason = apply_action(staged, action_dict)
        if not valid:
            return self._record_invalid(call.role, reason, parsed_actions=[action.as_dict()], raw_output=call.raw_output)
        event = staged.E[-1]
        payload = event.payload
        self.state = staged
        return MemoryCommit(
            call.role, "write", True, "ok", action.op, None, event.event_id,
            rendered_value=payload.get("rendered_value"),
            ledger=deepcopy(payload.get("ledger")),
            rendered_chars=payload.get("rendered_chars"),
            unresolved_chars=payload.get("unresolved_chars"),
            unresolved_count=payload.get("unresolved_count"),
            done_count=payload.get("done_count"),
            done_compacted=payload.get("done_compacted"),
            done_compaction=payload.get("done_compaction"),
            ledger_chars=payload.get("ledger_chars"),
        )

    def commit(self, update: MemoryUpdate) -> tuple[bool, str]:
        """Legacy atomic joint commit used only by ``memory_call_mode=joint``."""
        if not isinstance(update, MemoryUpdate):
            return False, "not a MemoryUpdate"
        if not isinstance(update.evidence_ids, list) or any(type(e) is not str for e in update.evidence_ids):
            return False, "evidence_ids must be strings"
        # A memory's own earlier claims are not independent event evidence.
        source_ids = {e.event_id for e in self.events if e.type in PUBLIC_EVIDENCE_TYPES}
        if not update.evidence_ids or not set(update.evidence_ids) <= source_ids:
            return False, "evidence_ids must reference public environment events"
        if update.h is None and update.g is None:
            return False, "empty update"
        staged = deepcopy(self.state)
        for op, value in (("WRITE_H", update.h), ("WRITE_G", update.g)):
            if value is None:
                continue
            valid, reason = apply_action(staged, {"op": op, "value": value, "evidence_ids": update.evidence_ids})
            if not valid:
                return False, reason
        self.state = staged
        return True, "ok"
