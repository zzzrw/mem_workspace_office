"""CBC request-history adapter for the existing split H/G memory protocol."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
import time
from typing import Any

from mem_demo.clients import CallBudgetExhausted
from mem_demo.compression import choose_store_compression
from mem_demo.memory import MemoryStore
from mem_demo.protocol import ObservationFrame, TaskSpec
from mem_demo.runner import RunConfig
from mem_demo.session_middleware import (
    MemoryUpdate, TrialIdentity, committed_covered_turns, completed_tool_turns,
)


class RetryingOfficeJev:
    """Retry transient/invalid dynamic gate responses without changing policy."""

    def __init__(self, client: Any, *, max_attempts: int = 3,
                 initial_backoff_seconds: float = 0.25) -> None:
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("JEV max_attempts must be positive")
        if (type(initial_backoff_seconds) not in (int, float)
                or initial_backoff_seconds < 0):
            raise ValueError("JEV retry backoff must be non-negative")
        self.client = client
        self.max_attempts = max_attempts
        self.initial_backoff_seconds = float(initial_backoff_seconds)
        self.retry_count = 0
        self.failure_types: list[str] = []

    def _call(self, name: str, *args: Any) -> dict[str, Any]:
        method = getattr(self.client, name)
        for attempt in range(1, self.max_attempts + 1):
            try:
                return method(*args)
            except CallBudgetExhausted:
                raise
            except (RuntimeError, ValueError, TypeError, KeyError) as exc:
                if attempt == self.max_attempts:
                    self.failure_types.append(type(exc).__name__)
                    raise
                self.retry_count += 1
                time.sleep(self.initial_backoff_seconds * (2 ** (attempt - 1)))
        raise AssertionError("unreachable JEV retry state")

    def judge_refresh_h(self, *args: Any) -> dict[str, Any]:
        return self._call("judge_refresh_h", *args)

    def judge_refresh_g(self, *args: Any) -> dict[str, Any]:
        return self._call("judge_refresh_g", *args)


def _gate_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove CBC/provider transport fields while preserving gate semantics."""
    projected: list[dict[str, Any]] = []
    omitted_fields = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("JEV observation contains a non-object message")
        role = message.get("role")
        if role == "assistant":
            allowed = {"role", "content", "tool_calls"}
        elif role == "tool":
            allowed = {"role", "content", "tool_call_id", "name"}
        else:
            allowed = {"role", "content"}
        clean = {key: deepcopy(value) for key, value in message.items() if key in allowed}
        omitted_fields += len(set(message) - allowed)
        if role == "assistant" and isinstance(clean.get("tool_calls"), list):
            clean_calls = []
            for call in clean["tool_calls"]:
                if not isinstance(call, dict):
                    raise ValueError("JEV observation contains an invalid tool call")
                function = call.get("function")
                if not isinstance(function, dict):
                    raise ValueError("JEV observation contains an invalid tool function")
                keep_call = {key: deepcopy(call[key]) for key in ("id", "type") if key in call}
                keep_call["function"] = {
                    key: deepcopy(function[key]) for key in ("name", "arguments")
                    if key in function
                }
                omitted_fields += len(set(call) - {"id", "type", "function"})
                omitted_fields += len(set(function) - {"name", "arguments"})
                clean_calls.append(keep_call)
            clean["tool_calls"] = clean_calls
        projected.append(clean)
    return projected, omitted_fields


def _clip_gate_value(value: Any, cap: int, counts: list[int]) -> Any:
    if isinstance(value, str):
        if len(value) > cap:
            counts[0] += 1
            counts[1] += len(value) - cap
            return value[:cap]
        return value
    if isinstance(value, list):
        return [_clip_gate_value(item, cap, counts) for item in value]
    if isinstance(value, dict):
        return {key: _clip_gate_value(item, cap, counts) for key, item in value.items()}
    return value


def _clip_gate_content(messages: list[dict[str, Any]], cap: int) -> tuple[list[dict[str, Any]], int, int]:
    clipped: list[dict[str, Any]] = []
    truncated_values = 0
    truncated_chars = 0
    for message in messages:
        counts = [0, 0]
        item = _clip_gate_value(deepcopy(message), cap, counts)
        truncated_values += counts[0]
        truncated_chars += counts[1]
        clipped.append(item)
    return clipped, truncated_values, truncated_chars


def _gate_transition_action(action: Any) -> tuple[Any, int]:
    if not isinstance(action, dict):
        return deepcopy(action), 0
    projected, omitted_fields = _gate_messages([action])
    return projected[0], omitted_fields


def _gate_pending(pending: list[dict[str, Any]], cap: int) -> tuple[list[dict[str, Any]], int, int, int]:
    """Project pending transitions for JEV without changing Memory evidence."""
    projected: list[dict[str, Any]] = []
    omitted_fields = 0
    truncated_values = 0
    truncated_chars = 0
    for transition in pending:
        item = deepcopy(transition)
        action, omitted = _gate_transition_action(item.get("action"))
        omitted_fields += omitted
        counts = [0, 0]
        item["action"] = _clip_gate_value(action, cap, counts)
        truncated_values += counts[0]
        truncated_chars += counts[1]

        results = item.get("result")
        if isinstance(results, list):
            clean_results, omitted = _gate_messages(results)
            omitted_fields += omitted
            clean_results, count, chars = _clip_gate_content(clean_results, cap)
            item["result"] = clean_results
            truncated_values += count
            truncated_chars += chars
        elif "result" in item:
            counts = [0, 0]
            item["result"] = _clip_gate_value(results, cap, counts)
            truncated_values += counts[0]
            truncated_chars += counts[1]
        projected.append(item)
    return projected, omitted_fields, truncated_values, truncated_chars


class OfficeHGCore:
    """One instance per Trial; the middleware serializes its observe calls."""

    def __init__(self, *, task: TaskSpec, memory_client: Any, jev: Any,
                 condition: str, fixed_step_k: int = 5,
                 h_max_chars: int = 1200, g_max_chars: int = 900,
                 jev_max_attempts: int = 3,
                 jev_retry_backoff_seconds: float = 0.25) -> None:
        if condition not in {"A", "B", "C"}:
            raise ValueError("unknown ablation condition")
        if type(fixed_step_k) is not int or fixed_step_k <= 0:
            raise ValueError("fixed_step_k must be positive")
        if condition != "C" and jev is None:
            raise ValueError("dynamic conditions require JEV")
        if condition != "C" and not isinstance(jev, RetryingOfficeJev):
            jev = RetryingOfficeJev(
                jev, max_attempts=jev_max_attempts,
                initial_backoff_seconds=jev_retry_backoff_seconds,
            )
        self.task, self.memory_client, self.jev = task, memory_client, jev
        self.gate_failures: list[dict[str, Any]] = []
        self.gate_projection_omitted_fields = 0
        self.gate_projection_truncated_values = 0
        self.gate_projection_truncated_chars = 0
        self.condition = condition
        self.store = MemoryStore(goal=task.instruction, h_max_chars=h_max_chars,
                                 g_max_chars=g_max_chars)
        self.config = RunConfig(method="hg", memory_call_mode="split_hg",
                                compression_policy="interval" if condition == "C" else "jev",
                                compress_interval=fixed_step_k, jev_min_pending_steps=1,
                                h_max_chars=h_max_chars, g_max_chars=g_max_chars)
        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self.decisions: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.memory_retry_count = 0
        self.memory_failures: list[dict[str, Any]] = []
        self.jev_failures: list[str] = []
        self.gate_errors: dict[str, list[str]] = {"compress_h": [], "compress_g": []}

    def observe(self, identity: TrialIdentity, request_body: dict[str, Any], *,
                request_hash: str, sequence: int, previous_context: str) -> MemoryUpdate:
        checkpoint = (deepcopy(self.store), deepcopy(self.transitions),
                      deepcopy(self.pending_hashes),
                      deepcopy(self.turn_hashes), deepcopy(self.gate_errors),
                      len(self.decisions), len(self.commits))
        try:
            return self._observe(identity, request_body, request_hash=request_hash,
                                 sequence=sequence, previous_context=previous_context)
        except Exception:
            (self.store, self.transitions, self.pending_hashes, self.turn_hashes,
             self.gate_errors) = checkpoint[:5]
            del self.decisions[checkpoint[5]:]
            del self.commits[checkpoint[6]:]
            raise

    def _observe(self, identity: TrialIdentity, request_body: dict[str, Any], *,
                 request_hash: str, sequence: int, previous_context: str) -> MemoryUpdate:
        if identity.task_id != self.task.task_id:
            raise ValueError("Trial task identity mismatch")
        messages = request_body["messages"]
        spans = completed_tool_turns(messages)
        self._write_history_trace(
            identity=identity, sequence=sequence,
            transition_count=len(self.transitions), messages=messages,
        )
        if len(spans) < len(self.transitions):
            raise ValueError(f"CBC tool history moved backwards ({len(spans)}<{len(self.transitions)})")
        hashes = [hashlib.sha256(json.dumps(self._stable_history(messages[start:end]), sort_keys=True,
                   ensure_ascii=False).encode("utf-8")).hexdigest() for start, end in spans]
        if hashes[:len(self.turn_hashes)] != self.turn_hashes:
            mismatch = next((index for index, pair in enumerate(zip(hashes, self.turn_hashes))
                             if pair[0] != pair[1]), 0)
            self._write_history_diagnostic(
                identity=identity,
                turn_index=mismatch,
                expected=self._stored_turn_messages(mismatch),
                actual=self._stable_history(messages[spans[mismatch][0]:spans[mismatch][1]]),
                expected_hash=self.turn_hashes[mismatch] if mismatch < len(self.turn_hashes) else None,
                actual_hash=hashes[mismatch] if mismatch < len(hashes) else None,
            )
            raise ValueError(f"CBC completed tool history changed at turn {mismatch + 1}")
        # CBC can initially replay a completed parallel tool batch with interim
        # results. Admit only a prefix confirmed unchanged by a later request.
        candidate = hashes[len(self.transitions):]
        confirmed = 0
        for old, new in zip(self.pending_hashes, candidate):
            if old != new:
                break
            confirmed += 1
        self.pending_hashes = candidate[confirmed:]
        if confirmed == 0:
            return MemoryUpdate(context=f"H:\n{self.store.h}\nG:\n{self.store.g}",
                                cursor=str(len(self.transitions)),
                                covered_turns=committed_covered_turns(
                                    self.store.h_covered_seq, self.store.g_covered_seq,
                                    g_enabled=self.condition != "B"))
        for index in range(len(self.transitions), len(self.transitions) + confirmed):
            start, end = spans[index]
            assistant, results = messages[start], messages[start + 1:end]
            action = self.store.append("ACTION", {"tool_calls": deepcopy(assistant["tool_calls"])})
            result = self.store.append("STEP_RESULT", {"tool_results": deepcopy(results)})
            self.transitions.append({"step": index + 1, "event_ids": [action.event_id, result.event_id],
                                     "action": deepcopy(assistant), "result": deepcopy(results)})
            self.turn_hashes.append(hashes[index])
            gate_messages, omitted = _gate_messages(
                deepcopy(messages[:end][-self.config.split_recent_cap:])
            )
            gate_messages, truncated_values, chars = _clip_gate_content(
                gate_messages, self.config.gate_message_char_cap
            )
            self.gate_projection_omitted_fields += omitted
            self.gate_projection_truncated_values += truncated_values
            self.gate_projection_truncated_chars += chars
            self._refresh(ObservationFrame(messages=gate_messages))
        context = f"H:\n{self.store.h}\nG:\n{self.store.g}"
        return MemoryUpdate(context=context, cursor=str(len(self.transitions)),
                            covered_turns=committed_covered_turns(
                                self.store.h_covered_seq, self.store.g_covered_seq,
                                g_enabled=self.condition != "B"))

    @classmethod
    def _stable_history(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Project CBC messages onto tool semantics, excluding transport metadata.

        CBC replays completed turns with provider/session metadata attached to
        both assistant and tool messages. IDs and reasoning are transport
        details here; tool names, arguments, roles, and result content remain
        part of the history identity and still detect tampering.
        """
        stable: list[dict[str, Any]] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            if not isinstance(message, dict):
                stable.append({"type": type(message).__name__})
                index += 1
                continue
            role = message.get("role")
            if role == "assistant":
                raw_calls = message.get("tool_calls", [])
                result_by_id = {}
                end = index + 1
                while end < len(messages) and isinstance(messages[end], dict) \
                        and messages[end].get("role") == "tool":
                    result_by_id[messages[end].get("tool_call_id")] = messages[end]
                    end += 1
                calls = []
                for call in raw_calls:
                    function = call.get("function") if isinstance(call, dict) else None
                    if isinstance(function, dict):
                        result = result_by_id.get(call.get("id"))
                        call_item = {
                            "name": function.get("name"),
                            "arguments": deepcopy(function.get("arguments")),
                            "result": cls._stable_tool_content(
                                result.get("content") if isinstance(result, dict) else None
                            ),
                        }
                        calls.append({
                            **call_item,
                        })
                item: dict[str, Any] = {"role": "assistant", "tool_calls": calls}
                content = message.get("content")
                if content not in (None, ""):
                    item["content"] = deepcopy(content)
                stable.append(item)
                index = end
                continue
            else:
                stable.append({"role": role, "content": deepcopy(message.get("content"))})
                index += 1
        return stable

    @classmethod
    def _stable_tool_content(cls, value: Any) -> Any:
        """Remove only wrapper metadata from a tool result, preserving content."""
        volatile = frozenset({
            "_meta", "agent", "argumentsDisplayText", "conversationRequestId",
            "messageId", "model", "requestModelId", "requestModelName", "traceId",
            "tool_call_id", "tool_use_id", "id",
        })
        if isinstance(value, dict):
            return {key: cls._stable_tool_content(item) for key, item in value.items()
                    if key not in volatile}
        if isinstance(value, list):
            normalized = [cls._stable_tool_content(item) for item in value]
            # CBC may replay an Anthropic-style text block as a plain string;
            # compare the semantic text payload, not its transport wrapper.
            if all(isinstance(item, str) for item in normalized):
                return "".join(normalized)
            if all(isinstance(item, dict) and set(item) <= {"type", "text"}
                   and item.get("type") == "text" for item in normalized):
                return "".join(item.get("text", "") for item in normalized)
            return normalized
        return deepcopy(value)

    def _stored_turn_messages(self, index: int) -> list[dict[str, Any]]:
        if index < 0 or index >= len(self.transitions):
            return []
        transition = self.transitions[index]
        return self._stable_history(
            [deepcopy(transition["action"]), *deepcopy(transition["result"])]
        )

    @staticmethod
    def _value_hash(value: Any) -> str:
        return hashlib.sha256(json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")).hexdigest()

    @classmethod
    def _history_signature(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Describe replay differences without persisting prompts or tool data."""
        signature: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                signature.append({"type": type(message).__name__})
                continue
            tools = message.get("tool_calls")
            tool_summary = []
            if isinstance(tools, list):
                for call in tools:
                    function = call.get("function") if isinstance(call, dict) else None
                    if function is None and isinstance(call, dict):
                        function = call
                    result = call.get("result") if isinstance(call, dict) else None
                    tool_summary.append({
                        "name": function.get("name") if isinstance(function, dict) else None,
                        "argument_hash": cls._value_hash(function.get("arguments"))
                        if isinstance(function, dict) and "arguments" in function else None,
                        "result_hash": cls._value_hash(result) if isinstance(call, dict) else None,
                        "result_shape": cls._content_shape(result) if isinstance(call, dict) else None,
                        "call_keys": sorted(call) if isinstance(call, dict) else [],
                    })
            signature.append({
                "role": message.get("role"),
                "keys": sorted(message),
                "field_hashes": {
                    key: cls._value_hash(value)
                    for key, value in message.items()
                    if key not in {"content", "tool_calls", "reasoning", "reasoning_content"}
                },
                "content_hash": cls._value_hash(message.get("content"))
                if "content" in message else None,
                "content_shape": cls._content_shape(message.get("content"))
                if "content" in message else None,
                "tool_calls": tool_summary,
            })
        return signature

    @classmethod
    def _content_shape(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, str):
            return {"type": "string", "length": len(value)}
        if isinstance(value, list):
            return {
                "type": "list", "length": len(value),
                "items": [cls._content_shape(item) for item in value[:32]],
            }
        if isinstance(value, dict):
            return {
                "type": "object", "keys": sorted(value),
                "value_shapes": {key: cls._content_shape(item) for key, item in value.items()},
            }
        return {"type": type(value).__name__}

    @classmethod
    def _write_history_diagnostic(
        cls, *, identity: TrialIdentity, turn_index: int,
        expected: list[dict[str, Any]], actual: list[dict[str, Any]],
        expected_hash: str | None, actual_hash: str | None,
    ) -> None:
        path = os.environ.get("WB_OFFICE_HISTORY_DIAGNOSTIC")
        if not path:
            return
        record = {
            "identity": identity.as_dict(),
            "turn_index": turn_index,
            "expected_hash": expected_hash,
            "actual_hash": actual_hash,
            "expected_message_count": len(expected),
            "actual_message_count": len(actual),
            "expected": cls._history_signature(expected),
            "actual": cls._history_signature(actual),
        }
        try:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError:
            # Diagnostics must never change the fail-closed history decision.
            return

    @classmethod
    def _write_history_trace(
        cls, *, identity: TrialIdentity, sequence: int,
        transition_count: int, messages: list[dict[str, Any]],
    ) -> None:
        """Record redacted per-request history metadata when explicitly enabled."""
        path = os.environ.get("WB_OFFICE_HISTORY_TRACE")
        if not path:
            return
        spans = completed_tool_turns(messages)
        record = {
            "identity": identity.as_dict(),
            "sequence": sequence,
            "transition_count": transition_count,
            "span_count": len(spans),
            "spans": [
                {"index": index, "signature": cls._history_signature(cls._stable_history(messages[start:end]))}
                for index, (start, end) in enumerate(spans)
            ],
        }
        try:
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError:
            return

    def _refresh(self, observation: ObservationFrame) -> None:
        for role in ("compress_h", "compress_g"):
            if role == "compress_g" and self.condition == "B":
                continue
            pending = self.store.pending_since(self.transitions, role)
            if not pending:
                continue
            gate_pending = pending
            if self.condition != "C":
                gate_pending, omitted, truncated_values, chars = _gate_pending(
                    pending, self.config.gate_message_char_cap
                )
                self.gate_projection_omitted_fields += omitted
                self.gate_projection_truncated_values += truncated_values
                self.gate_projection_truncated_chars += chars
            if self.condition == "C" and len(self.transitions) % self.config.compress_interval:
                continue
            memory = {"h": self.store.h, "g": self.store.g, "g_ledger": self.store.g_ledger}
            decision = choose_store_compression(
                role=role, task=self.task, observation=observation, memory=memory,
                pending=gate_pending, jev=self.jev, config=self.config,
                step=len(self.transitions), terminal=False, log=lambda *_args, **_kw: None,
                gate_error_types=self.gate_errors[role],
            )
            if decision["reason"] in {"jev_error", "gate_fallback_forced"}:
                self.gate_failures.append({
                    "role": role,
                    "step": len(self.transitions),
                    "reason": decision["reason"],
                    "fallback_reason": decision.get("fallback_reason"),
                    "error_type": decision.get("error"),
                    "gate_error_types": list(decision.get("gate_error_types", [])),
                    "body_chars_before": decision.get("body_chars_before"),
                    "body_chars_after": decision.get("body_chars_after"),
                    "body_guard_over_limit": decision.get("body_guard_over_limit", False),
                })
            if decision.get("reason") == "jev_error":
                self.jev_failures.append(str(decision.get("error") or "unknown"))
            if self.condition != "C" and decision["reason"] in {
                "jev_error", "gate_fallback_forced",
            }:
                fallback = decision.get("fallback_reason") or decision.get("error") or "unknown"
                if decision.get("body_guard_over_limit"):
                    detail = (f"body_guard_over_limit:{decision.get('body_chars_after')}/"
                              f"{self.config.max_request_body_chars}")
                else:
                    detail = str(fallback)
                raise RuntimeError(
                    f"Office dynamic gate failed ({decision['reason']}:{detail}); refusing fallback"
                )
            self.decisions.append(decision)
            self.gate_errors[role] = list(decision.get("gate_error_types") or [])
            if not decision["compress"]:
                continue
            diagnostics = {"trigger": decision["reason"], "step": len(self.transitions),
                           "pending_steps": len(pending),
                           "pending_event_ids": decision["pending_event_ids"],
                           "covered_through_event_id": decision["covered_through_event_id"]}
            method = (self.memory_client.compress_h if role == "compress_h"
                      else self.memory_client.compress_g)
            role_state = deepcopy(self.store)
            for attempt in range(1, 4):
                try:
                    events = [{"event_id": event.event_id, "type": event.type, **deepcopy(event.payload)}
                              for event in self.store.events if event.type in {"ACTION", "STEP_RESULT"}]
                    call = method(self.task, memory, events, deepcopy(pending), diagnostics)
                    commit = self.store.commit_call(call)
                    if not commit.valid:
                        reason = commit.reason if isinstance(commit.reason, str) else "unknown"
                        raise ValueError(f"local_validation:{reason}")
                    if commit.keep_kind != "keep_on_empty_store":
                        self.store.advance_coverage(role, seq=len(self.transitions),
                                                    event_id=decision["covered_through_event_id"])
                    self.commits.append({"role": role, "step": len(self.transitions),
                                         "attempt": attempt, **commit.as_dict()})
                    break
                except Exception as exc:
                    self.store = deepcopy(role_state)
                    if attempt < 3:
                        self.memory_retry_count += 1
                        continue
                    self.memory_failures.append({
                        "role": role, "step": len(self.transitions),
                        "attempts": attempt, "error_type": type(exc).__name__,
                        "error": str(exc)[:160],
                    })

    def close(self, identity: TrialIdentity) -> None:
        if identity.task_id != self.task.task_id:
            raise ValueError("Trial task identity mismatch")
