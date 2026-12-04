"""Non-mutating projections of canonical transitions for model inputs."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Literal


ProjectionMode = Literal["actor", "gate", "teacher"]


@dataclass(frozen=True)
class MessageProjection:
    messages: list[dict[str, Any]]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TransitionProjection:
    items: list[dict[str, Any]]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GateProjection:
    observation_messages: list[dict[str, Any]]
    pending: list[dict[str, Any]]
    metadata: dict[str, Any]
    body_chars_before: int
    body_chars_after: int
    degradation_notes: tuple[str, ...]
    over_limit: bool


@dataclass(frozen=True)
class TeacherProjection:
    events: list[dict[str, Any]]
    metadata: dict[str, Any]
    body_chars_before: int
    body_chars_after: int
    over_limit: bool


def json_chars(value: Any) -> int:
    """Match JsonHttpClient's request serialization character count."""
    return len(json.dumps(value, ensure_ascii=False))


_MODEL_PROJECTION_REPORT_FIELDS = {
    "body_chars_before",
    "body_chars_after",
    "body_guard_triggered",
    "max_body_chars",
}


def projection_for_model(projection: dict[str, Any]) -> dict[str, Any]:
    """Strip reporter-only sizing fields from projection metadata sent to a model."""
    return {
        key: deepcopy(value)
        for key, value in projection.items()
        if key not in _MODEL_PROJECTION_REPORT_FIELDS
    }


def project_message_contents(messages: list[dict[str, Any]], *, cap: int | None) -> MessageProjection:
    """Truncate string message content while preserving every message record."""
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError("message content cap must be a positive integer or null")
    result = deepcopy(messages)
    truncated_messages = 0
    truncated_chars = 0
    if cap is not None:
        for message in result:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                continue
            content = message["content"]
            if len(content) > cap:
                message["content"] = content[:cap]
                truncated_messages += 1
                truncated_chars += len(content) - cap
    return MessageProjection(result, {
        "per_message_cap": cap,
        "truncated_messages": truncated_messages,
        "truncated_chars": truncated_chars,
    })


def _project_message_list(value: Any, *, cap: int | None) -> tuple[Any, dict[str, Any]]:
    if not isinstance(value, list) or cap is None:
        return deepcopy(value), {"truncated_messages": 0, "truncated_chars": 0}
    projected = project_message_contents(value, cap=cap)
    return projected.messages, {
        "truncated_messages": projected.metadata["truncated_messages"],
        "truncated_chars": projected.metadata["truncated_chars"],
    }


def project_transitions(
    items: list[dict[str, Any]],
    *,
    mode: ProjectionMode,
    observation_messages: list[dict[str, Any]] | None = None,
    per_message_cap: int | None = None,
    keep_last_full: int = 0,
) -> TransitionProjection:
    """Project canonical action-result transitions without mutating the source.

    actor: omit repeated ``before`` payloads after the initial transition.
    gate: also omit the final ``result`` when it duplicates ``observation`` and
          optionally cap each retained message's string content.
    teacher: replace pending bodies with pointers to the already supplied
             public ``events``; ``keep_last_full`` may retain a deterministic
             number of trailing transitions verbatim for experiments.
    """
    if mode not in {"actor", "gate", "teacher"}:
        raise ValueError("projection mode must be actor, gate, or teacher")
    if type(keep_last_full) is not int or keep_last_full < 0:
        raise ValueError("keep_last_full must be a non-negative integer")
    if per_message_cap is not None and (type(per_message_cap) is not int or per_message_cap <= 0):
        raise ValueError("per_message_cap must be a positive integer or null")

    before_omitted = 0
    duplicate_results_omitted = 0
    truncated_messages = 0
    truncated_chars = 0
    result: list[dict[str, Any]] = []
    full_from = max(0, len(items) - keep_last_full)

    for index, original in enumerate(items):
        item = deepcopy(original)
        if mode == "teacher" and index < full_from:
            item = {
                key: deepcopy(item[key])
                for key in ("action", "error", "event_ids")
                if key in item
            }
            item["content_ref"] = "events"
            if "event_ids" not in item:
                raise ValueError("teacher pointer requires event_ids for event reconstruction")
        else:
            if index > 0 and "before" in item:
                del item["before"]
                before_omitted += 1
            if (mode == "gate" and index == len(items) - 1
                    and observation_messages is not None
                    and item.get("result") == observation_messages):
                del item["result"]
                duplicate_results_omitted += 1
            for key in ("before", "result"):
                if key in item:
                    item[key], notes = _project_message_list(item[key], cap=per_message_cap)
                    truncated_messages += notes["truncated_messages"]
                    truncated_chars += notes["truncated_chars"]
        result.append(item)

    if mode == "teacher":
        pending_mode = "pointer" if full_from == len(items) else "full" if full_from == 0 else "mixed"
        before_mode = "pointer" if full_from == len(items) else "full_last_only" if full_from == 0 else "mixed"
    else:
        pending_mode = "full"
        before_mode = "first_only"
    metadata = {
        "mode": mode,
        "before_mode": before_mode,
        "pending_mode": pending_mode,
        "content_ref": "events" if mode == "teacher" else None,
        "per_message_cap": per_message_cap,
        "keep_last_full": keep_last_full,
        "items_before": len(items),
        "items_after": len(result),
        "before_omitted_count": before_omitted,
        "duplicate_result_omitted_count": duplicate_results_omitted,
        "truncated_messages": truncated_messages,
        "truncated_chars": truncated_chars,
        "chars_before": json_chars(items),
        "chars_after": json_chars(result),
    }
    return TransitionProjection(result, metadata)


def fit_gate_projection(
    observation_messages: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    *,
    message_cap: int,
    max_body_chars: int,
    body_builder: Callable[[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]], dict[str, Any]],
    keep_last_full: int = 0,
) -> GateProjection:
    """Build a gate request context and degrade deterministically to fit its cap."""
    if type(message_cap) is not int or message_cap <= 0:
        raise ValueError("gate message cap must be a positive integer")
    if type(max_body_chars) is not int or max_body_chars <= 0:
        raise ValueError("max request body chars must be a positive integer")

    raw_body = body_builder(observation_messages, pending, {})
    current_cap = message_cap
    current_keep = keep_last_full
    notes: list[str] = []

    def build(cap: int, keep: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], int]:
        observation = project_message_contents(observation_messages, cap=cap)
        transition = project_transitions(
            pending, mode="gate", observation_messages=observation_messages,
            per_message_cap=cap, keep_last_full=keep,
        )
        metadata = {
            **transition.metadata,
            "observation_projection": observation.metadata,
            "initial_per_message_cap": message_cap,
            "final_per_message_cap": cap,
            "body_guard_triggered": False,
            "degradation_notes": list(notes),
        }
        body = body_builder(observation.messages, transition.items, metadata)
        return observation.messages, transition.items, metadata, json_chars(body)

    projected_observation, projected_pending, metadata, body_after = build(current_cap, current_keep)
    body_before = json_chars(raw_body)
    guard_triggered = body_after > max_body_chars

    while body_after > max_body_chars and current_cap > 1:
        new_cap = max(1, current_cap // 2)
        notes.append(f"halve_gate_message_cap:{current_cap}->{new_cap}")
        current_cap = new_cap
        projected_observation, projected_pending, metadata, body_after = build(current_cap, current_keep)

    if body_after > max_body_chars and current_keep > 0:
        notes.append(f"reduce_keep_last_full:{current_keep}->0")
        current_keep = 0
        projected_observation, projected_pending, metadata, body_after = build(current_cap, current_keep)

    metadata["body_guard_triggered"] = guard_triggered
    metadata["degradation_notes"] = list(notes)
    metadata["body_chars_before"] = body_before
    metadata["body_chars_after"] = body_after
    metadata["max_body_chars"] = max_body_chars
    return GateProjection(
        projected_observation,
        projected_pending,
        metadata,
        body_before,
        body_after,
        tuple(notes),
        body_after > max_body_chars,
    )


TEACHER_INITIAL_MESSAGE_CHAR_CAP = 8000
TEACHER_EVENT_EDGE_WINDOW = 2


def _project_event_messages(events: list[dict[str, Any]], *, cap: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Truncate only event message contents, preserving event records and ids."""
    projected = deepcopy(events)
    truncated_messages = 0
    truncated_chars = 0
    for event in projected:
        messages = event.get("messages") if isinstance(event, dict) else None
        if not isinstance(messages, list):
            continue
        projected_messages: list[Any] = []
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message = deepcopy(message)
                content = message["content"]
                if len(content) > cap:
                    message["content"] = content[:cap]
                    truncated_messages += 1
                    truncated_chars += len(content) - cap
            elif isinstance(message, str) and len(message) > cap:
                original_length = len(message)
                message = message[:cap]
                truncated_messages += 1
                truncated_chars += original_length - cap
            projected_messages.append(message)
        event["messages"] = projected_messages
    return projected, {
        "per_message_cap": cap,
        "truncated_messages": truncated_messages,
        "truncated_chars": truncated_chars,
    }


def _scope_events(events: list[dict[str, Any]], *, event_ids: list[str], edge_window: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep referenced events plus a deterministic first/last edge window."""
    wanted = set(event_ids)
    indexes = {index for index, event in enumerate(events)
               if isinstance(event, dict) and event.get("event_id") in wanted}
    indexes.update(range(min(edge_window, len(events))))
    indexes.update(range(max(0, len(events) - edge_window), len(events)))
    selected = [deepcopy(events[index]) for index in sorted(indexes)]
    selected_ids = {
        event.get("event_id") for event in selected
        if isinstance(event, dict) and event.get("event_id") is not None
    }
    return selected, {
        "scope": "referenced_plus_first_last",
        "edge_window": edge_window,
        "referenced_event_count": len(wanted & selected_ids),
        "selected_event_count": len(selected),
        "dropped_event_count": len(events) - len(selected),
    }


def fit_teacher_projection(
    events: list[dict[str, Any]],
    *,
    event_ids: list[str],
    max_body_chars: int,
    body_builder: Callable[[list[dict[str, Any]]], Any],
    initial_message_cap: int = TEACHER_INITIAL_MESSAGE_CHAR_CAP,
    edge_window: int = TEACHER_EVENT_EDGE_WINDOW,
) -> TeacherProjection:
    """Apply deterministic event-message and event-scope degradation for a teacher body.

    ``body_builder`` may return the exact serialized body size as an int or a
    JSON-serializable payload whose compact character count should be measured.
    """
    if type(max_body_chars) is not int or max_body_chars <= 0:
        raise ValueError("max request body chars must be a positive integer")
    if type(initial_message_cap) is not int or initial_message_cap <= 0:
        raise ValueError("teacher message cap must be a positive integer")
    if type(edge_window) is not int or edge_window < 1:
        raise ValueError("teacher edge window must be a positive integer")

    def body_chars(projected_events: list[dict[str, Any]]) -> int:
        value = body_builder(projected_events)
        if type(value) is int:
            if value < 0:
                raise ValueError("teacher body size must be non-negative")
            return value
        return json_chars(value)

    body_before = body_chars(events)
    if body_before <= max_body_chars:
        return TeacherProjection(deepcopy(events), {
            "body_guard_triggered": False,
            "degradation_notes": [],
            "body_chars_before": body_before,
            "body_chars_after": body_before,
            "max_body_chars": max_body_chars,
            "per_message_cap": None,
            "truncated_messages": 0,
            "truncated_chars": 0,
            "scope": "all",
            "selected_event_count": len(events),
            "dropped_event_count": 0,
        }, body_before, body_before, False)

    notes: list[str] = []
    current_cap = initial_message_cap
    projected_events, message_meta = _project_event_messages(events, cap=current_cap)
    body_after = body_chars(projected_events)
    notes.append(f"teacher_event_message_cap:{current_cap}")
    while body_after > max_body_chars and current_cap > 1:
        current_cap = max(1, current_cap // 2)
        projected_events, message_meta = _project_event_messages(events, cap=current_cap)
        body_after = body_chars(projected_events)
        notes.append(f"teacher_event_message_cap:{current_cap}")

    scope_meta: dict[str, Any] = {
        "scope": "all",
        "edge_window": edge_window,
        "referenced_event_count": len(set(event_ids)),
        "selected_event_count": len(events),
        "dropped_event_count": 0,
    }
    if body_after > max_body_chars:
        scoped_events, scope_meta = _scope_events(
            events, event_ids=event_ids, edge_window=edge_window)
        projected_events, message_meta = _project_event_messages(
            scoped_events, cap=current_cap)
        body_after = body_chars(projected_events)
        notes.append("teacher_event_scope:referenced_plus_first_last")

    metadata = {
        "body_guard_triggered": True,
        "degradation_notes": notes,
        "body_chars_before": body_before,
        "body_chars_after": body_after,
        "max_body_chars": max_body_chars,
        **message_meta,
        **scope_meta,
    }
    return TeacherProjection(
        projected_events,
        metadata,
        body_before,
        body_after,
        body_after > max_body_chars,
    )
