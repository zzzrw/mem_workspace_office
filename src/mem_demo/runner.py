"""Dataset-independent episode loop: no benchmark imports or private labels."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from .clients import ActorClient, CallBudgetExhausted, JevClient, MemoryClient, _g_target_chars
from .api_records import record_stage
from .compression import choose_compression, choose_store_compression
from .diagnostics import ResponseFailure
from .g_ledger import render_g
from .input_projection import (
    fit_teacher_projection,
    json_chars,
    project_transitions,
    projection_for_model,
)
from .memory import MemoryCall, MemoryCommit, MemoryStore
from .visual import visual_event_payload
from .protocol import EnvironmentAdapter, EvaluationResult


@dataclass(frozen=True)
class RunConfig:
    method: str = "hg"
    max_steps: int = 30
    compress_interval: int = 5
    compression_policy: str = "interval"
    g_enabled: bool = True
    jev_min_pending_steps: int = 2
    jev_check_interval: int = 1
    h_jev_min_pending_steps: int | None = None
    g_jev_min_pending_steps: int | None = None
    h_jev_check_interval: int | None = None
    g_jev_check_interval: int | None = None
    jev_compress_threshold: float = 0.5
    recent_transitions: int = 5
    split_recent_cap: int = 12
    gate_message_char_cap: int = 1000
    max_request_body_chars: int = 100000
    gate_error_force_flush: int = 2
    jev_g_score_enabled: bool = True
    memory_call_mode: str = "joint"
    h_max_chars: int = 1200
    g_max_chars: int = 900

    def __post_init__(self) -> None:
        if self.method not in {"full", "window", "hg"}:
            raise ValueError("method must be full, window, or hg")
        if self.compression_policy not in {"interval", "jev", "fixed_step"}:
            raise ValueError("compression_policy must be interval, jev, or fixed_step")
        if self.memory_call_mode not in {"joint", "split_hg"}:
            raise ValueError("memory_call_mode must be joint or split_hg")
        if type(self.jev_compress_threshold) not in (int, float) or not math.isfinite(self.jev_compress_threshold) or not 0 < self.jev_compress_threshold <= 1:
            raise ValueError("jev_compress_threshold must be finite in (0, 1]")
        for name in ("max_steps", "compress_interval", "h_max_chars", "g_max_chars", "jev_min_pending_steps", "jev_check_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("h_jev_min_pending_steps", "g_jev_min_pending_steps",
                     "h_jev_check_interval", "g_jev_check_interval"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or null")
        if type(self.recent_transitions) is not int or self.recent_transitions < 0:
            raise ValueError("recent_transitions must be a non-negative integer")
        for name in ("split_recent_cap", "gate_message_char_cap",
                     "max_request_body_chars", "gate_error_force_flush"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.jev_g_score_enabled) is not bool:
            raise ValueError("jev_g_score_enabled must be boolean")
        if type(self.g_enabled) is not bool:
            raise ValueError("g_enabled must be boolean")
        if not self.g_enabled and self.memory_call_mode != "split_hg":
            raise ValueError("G may be disabled only in split_hg mode")


@dataclass
class RunResult:
    task_id: str
    evaluation: EvaluationResult
    memory: dict[str, Any]
    events: list[dict[str, Any]]
    jev_scores: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "unknown"
    error: str | None = None
    compression_decisions: list[dict[str, Any]] = field(default_factory=list)
    memory_calls: list[dict[str, Any]] = field(default_factory=list)


def _event_dicts(store: MemoryStore, public_only: bool = False) -> list[dict[str, Any]]:
    events = [{"event_id": e.event_id, "type": e.type, **deepcopy(e.payload)} for e in store.events]
    return [e for e in events if e["type"] in {"INITIAL_OBSERVATION", "ACTION", "STEP_RESULT"}] if public_only else events


def _memory_source_state(store: MemoryStore) -> dict[str, Any]:
    return {
        "h": deepcopy(store.state.H),
        "g": deepcopy(store.state.G),
        "g_ledger": store.g_ledger,
        "h_covered_seq": store.h_covered_seq,
        "g_covered_seq": store.g_covered_seq,
        "h_covered_event_id": store.h_covered_event_id,
        "g_covered_event_id": store.g_covered_event_id,
    }


def _ledger_trace_fields(role: str, model_input: dict[str, Any], call: MemoryCall | None,
                         *, raw_output: str = "", valid: bool | None = None,
                         reason: str | None = None, g_max_chars: int = 900,
                         normalized: bool = False,
                         normalization_notes: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    fields = {
        "normalized": bool(call.normalized if call is not None else normalized),
        "normalization_notes": list(
            call.normalization_notes if call is not None else normalization_notes
        ),
        "previous_g_ledger": None,
        "teacher_g_ledger_raw": None,
        "g_ledger": None,
        "rendered_g": None,
        "unresolved_count": None,
        "done_count": None,
        "rendered_chars": None,
        "unresolved_chars": None,
        "ledger_chars": None,
        "done_compacted": None,
        "done_compaction": None,
        "validation": {"valid": valid, "reason": reason},
    }
    if role != "compress_g":
        return fields
    fields["previous_g_ledger"] = deepcopy(model_input.get("previous_g_ledger"))
    fields["teacher_g_ledger_raw"] = call.raw_output if call is not None else raw_output
    action = call.action if call is not None else None
    if action is None or not isinstance(action.value, dict):
        return fields
    fields["g_ledger"] = deepcopy(action.value)
    try:
        rendered = render_g(action.value, g_max_chars)
    except ValueError as exc:
        fields["validation"] = {"valid": False, "reason": str(exc)}
        return fields
    fields.update({
        "rendered_g": rendered.text,
        "unresolved_count": rendered.unresolved_count,
        "done_count": rendered.done_count,
        "rendered_chars": rendered.rendered_chars,
        "unresolved_chars": rendered.unresolved_chars,
        "ledger_chars": rendered.ledger_chars,
        "done_compacted": rendered.done_compacted,
        "done_compaction": rendered.done_compaction,
    })
    if valid is None:
        fields["validation"] = {"valid": rendered.valid, "reason": rendered.reason}
    return fields


def run_episode(env: EnvironmentAdapter, actor: ActorClient, memory_client: MemoryClient,
                jev: JevClient | None, *, task_id: str, seed: int = 0,
                config: RunConfig | None = None, trace=None, artifact_store=None) -> RunResult:
    config = config or RunConfig()
    store = MemoryStore(h_max_chars=config.h_max_chars, g_max_chars=config.g_max_chars)
    transitions: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    memory_calls: list[dict[str, Any]] = []
    memory_call_records: dict[str, Any] = {}
    unconsumed_calls: list[dict[str, Any]] = []
    stop_reason, error = "max_steps", None
    step, stage = None, "reset"

    def log(kind: str, **data):
        if trace:
            trace.write(kind, **deepcopy(data))

    def flush_events():
        if trace:
            trace.events(store.state)

    def mark_consumed(next_step: int, memory: dict[str, Any], recent: list[dict[str, Any]]) -> None:
        remaining = [record for record in unconsumed_calls if record["step"] >= next_step]
        for record in unconsumed_calls:
            if record["step"] >= next_step:
                continue
            if record["outcome"] == "write":
                consumed = memory.get("h" if record["role"] == "compress_h" else "g", "") == record["committed_value"]
            elif record["outcome"] == "keep":
                consumed = bool(record.get("coverage_advanced"))
            else:
                consumed = False
            record["consumed"] = consumed
            call_record = memory_call_records.get(record["sample_id"])
            if call_record is not None:
                commit = deepcopy(call_record.data.get("commit") or record.get("commit") or {})
                commit["consumed"] = consumed
                call_record.update(commit=commit)
            log("memory_consumption", step=next_step, sample_id=record["sample_id"],
                role=record["role"], consumed=consumed,
                pending_steps=len(store.pending_since(transitions, record["role"])),
                covered_through_event_id=(
                    store.h_covered_event_id if record["role"] == "compress_h"
                    else store.g_covered_event_id),
                actor_memory={"h": memory.get("h", ""), "g": memory.get("g", "")})
        unconsumed_calls[:] = remaining

    def split_call(role: str, model_input: dict[str, Any], memory: dict[str, Any], *,
                   projection: dict[str, Any] | None = None,
                   body_chars_before: int | None = None,
                   body_chars_after: int | None = None) -> tuple[dict[str, Any], bool]:
        nonlocal stage
        stage = role
        projection = deepcopy(projection or model_input.get("projection") or
                              (model_input.get("diagnostics") or {}).get("projection"))
        trace_meta = {
            "projection": deepcopy(projection),
            "body_chars_before": body_chars_before,
            "body_chars_after": body_chars_after,
        }
        log("memory_input", step=step, role=role, input=deepcopy(model_input),
            task=deepcopy(model_input["task"]), H=deepcopy(model_input["H"]), G=deepcopy(model_input["G"]),
            previous_g_ledger=deepcopy(model_input.get("previous_g_ledger")),
            previous_g_rendered=model_input.get("previous_g_rendered"),
            bootstrap_from_text=model_input.get("bootstrap_from_text"),
            events=deepcopy(model_input["events"]), pending=deepcopy(model_input["pending"]),
            diagnostics=deepcopy(model_input["diagnostics"]), **trace_meta)
        call = None
        try:
            if role == "compress_h":
                call = memory_client.compress_h(
                    task, memory, deepcopy(model_input["events"]),
                    deepcopy(model_input["pending"]), deepcopy(model_input["diagnostics"]))
            else:
                call = memory_client.compress_g(
                    task, memory, deepcopy(model_input["events"]),
                    deepcopy(model_input["pending"]), deepcopy(model_input["diagnostics"]))
        except CallBudgetExhausted:
            raise
        except ResponseFailure as exc:
            reason = exc.diagnostic.get("code", "memory_protocol_failure")
            raw_output = exc.diagnostic.get("assistant_text", "") if isinstance(exc.diagnostic.get("assistant_text"), str) else ""
            commit = store.record_invalid_call(role, reason, raw_output=raw_output)
            ledger_fields = _ledger_trace_fields(
                role, model_input, None, raw_output=raw_output, valid=False,
                reason=reason, g_max_chars=config.g_max_chars,
                normalized=bool(exc.diagnostic.get("normalized")),
                normalization_notes=exc.diagnostic.get("normalization_notes") or ())
            trace_commit = commit.as_dict() | ledger_fields
            log("memory_error", step=step, role=role, error=type(exc).__name__,
                diagnostic=exc.diagnostic, **trace_meta)
            record = {
                "schema_version": 2,
                "sample_id": f"{task_id}:{step}:{role}",
                "task_id": task_id,
                "step": step,
                "role": role,
                "trigger": model_input["diagnostics"].get("trigger"),
                "input": deepcopy(model_input),
                **trace_meta,
                "candidate": None,
                "raw_output": raw_output,
                "valid": False,
                "outcome": commit.outcome,
                "keep_kind": commit.keep_kind,
                "reason": reason,
                "commit": trace_commit,
                "committed_value": None,
                "pending_cleared": False,
                "coverage_advanced": False,
                "covered_through_event_id": None,
                "pending_event_ids": deepcopy(model_input["diagnostics"].get("pending_event_ids", [])),
                "consumed": None,
                **ledger_fields,
            }
            log("memory_candidate", step=step, role=role, candidate=None, raw_output=raw_output,
                valid=False, reason=reason, commit=trace_commit, keep_kind=commit.keep_kind,
                **ledger_fields, **trace_meta)
            record_ref = getattr(getattr(memory_client, "http", None), "last_call_record", None)
            if record_ref is not None:
                memory_call_records[record["sample_id"]] = record_ref
                record_ref.update(commit={**record["commit"], "consumed": None})
            memory_calls.append(record)
            unconsumed_calls.append(record)
            flush_events()
            return record, False

        if not isinstance(call, MemoryCall) or call.role != role:
            reason = "memory client returned wrong call role"
            commit = store.record_invalid_call(role, reason, raw_output=getattr(call, "raw_output", ""))
            raw_output = getattr(call, "raw_output", "")
            ledger_fields = _ledger_trace_fields(
                role, model_input, call if isinstance(call, MemoryCall) else None,
                raw_output=raw_output, valid=False, reason=reason,
                g_max_chars=config.g_max_chars)
            trace_commit = commit.as_dict() | ledger_fields
            log("memory_error", step=step, role=role, error="ValueError", reason=reason, **trace_meta)
            record = {
                "schema_version": 2,
                "sample_id": f"{task_id}:{step}:{role}",
                "task_id": task_id,
                "step": step,
                "role": role,
                "trigger": model_input["diagnostics"].get("trigger"),
                "input": deepcopy(model_input),
                **trace_meta,
                "candidate": call.as_dict() if isinstance(call, MemoryCall) else None,
                "raw_output": raw_output,
                "valid": False,
                "outcome": commit.outcome,
                "keep_kind": commit.keep_kind,
                "reason": reason,
                "commit": trace_commit,
                "committed_value": None,
                "pending_cleared": False,
                "coverage_advanced": False,
                "covered_through_event_id": None,
                "pending_event_ids": deepcopy(model_input["diagnostics"].get("pending_event_ids", [])),
                "consumed": None,
                **ledger_fields,
            }
            log("memory_candidate", step=step, role=role, candidate=record["candidate"], raw_output=raw_output,
                valid=False, reason=reason, commit=trace_commit, keep_kind=commit.keep_kind,
                **ledger_fields, **trace_meta)
            record_ref = getattr(getattr(memory_client, "http", None), "last_call_record", None)
            if record_ref is not None:
                memory_call_records[record["sample_id"]] = record_ref
                record_ref.update(commit={**record["commit"], "consumed": None})
            memory_calls.append(record)
            unconsumed_calls.append(record)
            flush_events()
            return record, False

        commit = store.commit_call(call)
        outcome = "write" if commit.outcome == "write" else ("keep" if commit.outcome == "keep" else "invalid")
        committed_value = store.h if role == "compress_h" else store.g
        ledger_fields = _ledger_trace_fields(
            role, model_input, call, raw_output=call.raw_output, valid=commit.valid,
            reason=commit.reason, g_max_chars=config.g_max_chars)
        trace_commit = commit.as_dict() | ledger_fields
        record = {
            "schema_version": 2,
            "sample_id": f"{task_id}:{step}:{role}",
            "task_id": task_id,
            "step": step,
            "role": role,
            "trigger": model_input["diagnostics"].get("trigger"),
            "input": deepcopy(model_input),
            **trace_meta,
            "candidate": call.as_dict(),
            "raw_output": call.raw_output,
            "valid": commit.valid,
            "outcome": outcome,
            "keep_kind": commit.keep_kind,
            "reason": commit.reason,
            "commit": trace_commit,
            "committed_value": committed_value if outcome == "write" else None,
            "pending_cleared": False,
            "coverage_advanced": False,
            "covered_through_event_id": None,
            "pending_event_ids": deepcopy(model_input["diagnostics"].get("pending_event_ids", [])),
            "consumed": None,
            **ledger_fields,
        }
        log("memory_candidate", step=step, role=role, candidate=call.as_dict(), raw_output=call.raw_output,
            valid=commit.valid, reason=commit.reason, commit=trace_commit, keep_kind=commit.keep_kind,
            **ledger_fields, **trace_meta)
        record_ref = getattr(getattr(memory_client, "http", None), "last_call_record", None)
        if record_ref is not None:
            memory_call_records[record["sample_id"]] = record_ref
            record_ref.update(commit={**record["commit"], "coverage_advanced": False,
                                       "pending_cleared": False, "consumed": None})
        memory_calls.append(record)
        unconsumed_calls.append(record)
        flush_events()
        return record, commit.valid

    try:
        if config.method == "hg" and config.compression_policy == "jev" and jev is None:
            raise ValueError("Jev compression policy requires a Jev client")
        task, observation = env.reset(task_id, seed=seed)
        def visual_payload(frame):
            payload = visual_event_payload(frame.attachments, artifact_store)
            if frame.visual_evidence:
                from .visual import collect_visual_evidence
                collect_visual_evidence([{**payload, "visual_evidence": frame.visual_evidence}])
                payload["visual_evidence"] = deepcopy(frame.visual_evidence)
            return payload
        gate_errors = {"compress_h": [], "compress_g": []}
        store.state.goal = task.instruction
        store.append("INITIAL_OBSERVATION", {"messages": observation.messages,
            **visual_payload(observation)})
        flush_events()
        for step in range(config.max_steps):
            memory = {"h": store.h, "g": store.g} if config.method == "hg" else {}
            if config.method == "full":
                recent = deepcopy(transitions)
            elif config.method == "hg" and config.memory_call_mode == "split_hg":
                uncovered_recent = store.uncovered_since(transitions, g_enabled=config.g_enabled)
                raw_recent = uncovered_recent[-config.split_recent_cap:]
                projected_recent = project_transitions(raw_recent, mode="actor")
                recent = projected_recent.items
                recent_projection = projected_recent.metadata
                recent_truncated = len(uncovered_recent) - len(raw_recent)
            elif config.method == "hg":
                recent = deepcopy(pending)
            else:
                recent = deepcopy(transitions[-config.recent_transitions:]) if config.recent_transitions else []
            if config.method == "hg":
                mark_consumed(step, memory, recent)
            actor_input = {
                "step": step,
                "task": asdict(task),
                "observation": asdict(observation),
                "memory": memory,
                "memory_sources": _memory_source_state(store) if config.method == "hg" else {},
                "recent": recent,
                "prompt_version": getattr(actor, "prompt_version", None),
            }
            if config.method == "hg" and config.memory_call_mode == "split_hg":
                actor_input["recent_truncated"] = recent_truncated
                actor_input["recent_projection"] = recent_projection
                actor_input["payload_chars_before"] = json_chars({
                    "task": asdict(task), "observation": asdict(observation),
                    "memory": memory, "recent": raw_recent,
                })
                actor_input["payload_chars_after"] = json_chars({
                    "task": asdict(task), "observation": asdict(observation),
                    "memory": memory, "recent": recent,
                })
                actor_body_chars = getattr(actor, "request_body_chars", None)
                if callable(actor_body_chars):
                    actor_input["body_chars_before"] = actor_body_chars(
                        task, observation, memory, raw_recent)
                    actor_input["body_chars_after"] = actor_body_chars(
                        task, observation, memory, recent)
                actor_input["recent_coverage"] = {
                    "length": len(recent),
                    "uncovered_length": len(uncovered_recent),
                    "cap": config.split_recent_cap,
                    "truncated": recent_truncated,
                    "h_covered_seq": store.h_covered_seq,
                    "g_covered_seq": store.g_covered_seq,
                    "min_covered_seq": store.earliest_covered_seq(),
                }
            log("actor_input", **actor_input)
            stage = "actor"
            action = actor.decide(task, deepcopy(observation), memory, recent)
            record_stage(getattr(actor, "http", None), commit={"action": action.as_dict(), "step": step})
            action_event = store.append("ACTION", {"step": step, "action": action.as_dict()})
            stage = "environment_step"
            result = env.step(action)
            result_visual = visual_payload(result.observation)
            result_event = store.append("STEP_RESULT", {"step": step, "messages": result.observation.messages,
                                                        **result_visual,
                                                        "error": result.error, "terminated": result.terminated,
                                                        "truncated": result.truncated})
            transition = {"action": action.as_dict(), "before": observation.messages,
                          "result": result.observation.messages, "error": result.error,
                          "event_ids": [action_event.event_id, result_event.event_id]}
            if observation.attachments:
                transition["before_attachments"] = visual_event_payload(observation.attachments, artifact_store)["attachments"]
            if result_visual:
                transition["result_attachments"] = result_visual["attachments"]
            transitions.append(deepcopy(transition))
            # Legacy joint mode uses this queue; split_hg derives each pending
            # stream independently from its own coverage cursor.
            pending.append(deepcopy(transition))
            observation = result.observation
            flush_events()
            if result.truncated:
                stop_reason = result.stop_reason or "truncated"
                error = result.error
                break
            if config.method == "hg":
                stage = "compression_decision"
                terminal = result.terminated or step + 1 == config.max_steps
                if config.memory_call_mode == "split_hg":
                    h_pending = store.pending_since(transitions, "compress_h")
                    h_decision = choose_store_compression(
                        role="compress_h", task=task, observation=observation,
                        memory={"h": store.h, "g": store.g}, pending=h_pending,
                        jev=jev, config=config, step=step, terminal=terminal, log=log,
                        gate_error_types=gate_errors["compress_h"])
                    decisions.append(h_decision)
                    gate_errors["compress_h"] = list(h_decision.get("gate_error_types") or [])
                    h_record = None
                    if h_decision["compress"]:
                        evidence = _event_dicts(store, public_only=True)
                        h_projection = project_transitions(h_pending, mode="teacher")
                        h_diagnostics = {
                            "trigger": h_decision["reason"], "step": step,
                            "pending_steps": len(h_pending),
                            "pending_chars": h_decision["pending_chars"],
                            "pending_event_ids": deepcopy(h_decision["pending_event_ids"]),
                            "covered_through_event_id": h_decision["covered_through_event_id"],
                        }
                        memory_body_chars = getattr(memory_client, "request_body_chars", None)
                        if callable(memory_body_chars):
                            def h_body(projected_events):
                                return memory_body_chars(
                                    task=task, memory={"h": store.h, "g": store.g},
                                    events=projected_events, pending=h_projection.items,
                                    diagnostics=h_diagnostics, role="compress_h")
                            h_event_projection = fit_teacher_projection(
                                evidence, event_ids=h_decision["pending_event_ids"],
                                max_body_chars=config.max_request_body_chars,
                                body_builder=h_body)
                        else:
                            h_event_projection = None
                        projected_evidence = (h_event_projection.events
                                              if h_event_projection is not None else evidence)
                        h_teacher_projection = deepcopy(h_projection.metadata)
                        h_diagnostics["projection"] = projection_for_model(h_teacher_projection)
                        if h_event_projection is not None:
                            h_teacher_projection["event_projection"] = deepcopy(
                                h_event_projection.metadata)
                            h_teacher_projection["body_guard_triggered"] = (
                                h_event_projection.metadata["body_guard_triggered"])
                            h_teacher_projection["degradation_notes"] = deepcopy(
                                h_event_projection.metadata["degradation_notes"])
                            h_teacher_projection["body_chars_before"] = h_event_projection.body_chars_before
                            h_teacher_projection["body_chars_after"] = h_event_projection.body_chars_after
                            h_teacher_projection["max_body_chars"] = config.max_request_body_chars
                        h_input = {
                            "task": asdict(task), "H": store.h, "G": store.g,
                            "events": deepcopy(projected_evidence), "pending": deepcopy(h_projection.items),
                            "diagnostics": h_diagnostics,
                        }
                        h_body_before = h_body_after = None
                        if callable(memory_body_chars):
                            h_body_before = memory_body_chars(
                                task=task, memory={"h": store.h, "g": store.g},
                                events=evidence, pending=h_pending,
                                diagnostics=h_diagnostics,
                                role="compress_h")
                            h_body_after = memory_body_chars(
                                task=task, memory={"h": store.h, "g": store.g},
                                events=projected_evidence, pending=h_projection.items,
                                diagnostics=h_diagnostics, role="compress_h")
                        if h_event_projection is not None and h_event_projection.over_limit:
                            h_valid = False
                            log("memory_error", step=step, role="compress_h",
                                error="TeacherBodyGuardExceeded", reason="request_body_guard",
                                projection=deepcopy(h_teacher_projection))
                        else:
                            h_record, h_valid = split_call(
                                "compress_h", h_input, {"h": store.h, "g": store.g},
                                projection=h_teacher_projection,
                                body_chars_before=h_body_before,
                                body_chars_after=h_body_after)
                        if h_valid and h_record["keep_kind"] != "keep_on_empty_store":
                            store.advance_coverage(
                                "compress_h", seq=len(transitions),
                                event_id=h_diagnostics["covered_through_event_id"])
                            h_record["coverage_advanced"] = True
                            h_record["covered_through_event_id"] = h_diagnostics["covered_through_event_id"]
                            h_record["pending_cleared"] = True
                            h_call = memory_call_records.get(h_record["sample_id"])
                            if h_call is not None:
                                h_call.update(commit={**h_record["commit"], "coverage_advanced": True,
                                                      "pending_cleared": True, "consumed": None})

                    # G's gate sees the H value committed by the immediately
                    # preceding H teacher call, while its pending stream remains
                    # independent from H coverage.
                    g_pending = store.pending_since(transitions, "compress_g")
                    if config.g_enabled:
                        g_decision = choose_store_compression(
                            role="compress_g", task=task, observation=observation,
                            memory={"h": store.h, "g": store.g}, pending=g_pending,
                            jev=jev, config=config, step=step, terminal=terminal, log=log,
                            gate_error_types=gate_errors["compress_g"])
                    else:
                        g_decision = {
                            "step": step, "role": "compress_g", "store": "g",
                            "policy": config.compression_policy, "pending_steps": len(g_pending),
                            "pending_event_ids": [event_id for item in g_pending
                                                  for event_id in item.get("event_ids", [])],
                            "compress": False, "reason": "condition_disabled",
                        }
                        log("compression_decision", **g_decision)
                    decisions.append(g_decision)
                    gate_errors["compress_g"] = list(g_decision.get("gate_error_types") or [])
                    g_record = None
                    if g_decision["compress"]:
                        evidence = _event_dicts(store, public_only=True)
                        g_projection = project_transitions(g_pending, mode="teacher")
                        g_diagnostics = {
                            "trigger": g_decision["reason"], "step": step,
                            "pending_steps": len(g_pending),
                            "pending_chars": g_decision["pending_chars"],
                            "pending_event_ids": deepcopy(g_decision["pending_event_ids"]),
                            "covered_through_event_id": g_decision["covered_through_event_id"],
                            "h_snapshot": {
                                "value": store.h,
                                "covered_seq": store.h_covered_seq,
                                "covered_event_id": store.h_covered_event_id,
                            },
                        }
                        previous_g_ledger = store.g_ledger
                        memory_body_chars = getattr(memory_client, "request_body_chars", None)
                        g_memory = {"h": store.h, "g": store.g, "g_ledger": previous_g_ledger}
                        if callable(memory_body_chars):
                            def g_body(projected_events):
                                return memory_body_chars(
                                    task=task, memory=g_memory,
                                    events=projected_events, pending=g_projection.items,
                                    diagnostics=g_diagnostics, role="compress_g")
                            g_event_projection = fit_teacher_projection(
                                evidence, event_ids=g_decision["pending_event_ids"],
                                max_body_chars=config.max_request_body_chars,
                                body_builder=g_body)
                        else:
                            g_event_projection = None
                        projected_evidence = (g_event_projection.events
                                              if g_event_projection is not None else evidence)
                        g_teacher_projection = deepcopy(g_projection.metadata)
                        g_diagnostics["projection"] = projection_for_model(g_teacher_projection)
                        if g_event_projection is not None:
                            g_teacher_projection["event_projection"] = deepcopy(
                                g_event_projection.metadata)
                            g_teacher_projection["body_guard_triggered"] = (
                                g_event_projection.metadata["body_guard_triggered"])
                            g_teacher_projection["degradation_notes"] = deepcopy(
                                g_event_projection.metadata["degradation_notes"])
                            g_teacher_projection["body_chars_before"] = g_event_projection.body_chars_before
                            g_teacher_projection["body_chars_after"] = g_event_projection.body_chars_after
                            g_teacher_projection["max_body_chars"] = config.max_request_body_chars
                        g_input = {
                            "task": asdict(task), "G": store.g, "H": store.h,
                            "previous_g_ledger": deepcopy(previous_g_ledger),
                            "previous_g_rendered": store.g,
                            "bootstrap_from_text": False,
                            "events": deepcopy(projected_evidence), "pending": deepcopy(g_projection.items),
                            "diagnostics": g_diagnostics,
                            "budget": {
                                "max_chars": config.g_max_chars,
                                "target_chars": _g_target_chars(config.g_max_chars),
                            },
                        }
                        g_body_before = g_body_after = None
                        if callable(memory_body_chars):
                            g_body_before = memory_body_chars(
                                task=task, memory=g_memory, events=evidence, pending=g_pending,
                                diagnostics=g_diagnostics,
                                role="compress_g")
                            g_body_after = memory_body_chars(
                                task=task, memory=g_memory, events=projected_evidence,
                                pending=g_projection.items, diagnostics=g_diagnostics,
                                role="compress_g")
                        if g_event_projection is not None and g_event_projection.over_limit:
                            g_valid = False
                            log("memory_error", step=step, role="compress_g",
                                error="TeacherBodyGuardExceeded", reason="request_body_guard",
                                projection=deepcopy(g_teacher_projection))
                        else:
                            g_record, g_valid = split_call(
                                "compress_g", g_input,
                                {"h": store.h, "g": store.g, "g_ledger": previous_g_ledger},
                                projection=g_teacher_projection,
                                body_chars_before=g_body_before,
                                body_chars_after=g_body_after)
                        if g_valid and g_record["keep_kind"] != "keep_on_empty_store":
                            store.advance_coverage(
                                "compress_g", seq=len(transitions),
                                event_id=g_diagnostics["covered_through_event_id"])
                            g_record["coverage_advanced"] = True
                            g_record["covered_through_event_id"] = g_diagnostics["covered_through_event_id"]
                            g_record["pending_cleared"] = True
                            g_call = memory_call_records.get(g_record["sample_id"])
                            if g_call is not None:
                                g_call.update(commit={**g_record["commit"], "coverage_advanced": True,
                                                      "pending_cleared": True, "consumed": None})

                    if h_record is not None or g_record is not None:
                        log("memory_boundary", step=step,
                            h_trigger=h_decision["reason"], g_trigger=g_decision["reason"],
                            h_outcome=h_record["outcome"] if h_record else "not_called",
                            g_outcome=g_record["outcome"] if g_record else "not_called",
                            h_coverage_advanced=bool(h_record and h_record["coverage_advanced"]),
                            g_coverage_advanced=bool(g_record and g_record["coverage_advanced"]),
                            h_keep_kind=h_record["keep_kind"] if h_record else None,
                            g_keep_kind=g_record["keep_kind"] if g_record else None,
                            h_pending_steps=len(store.pending_since(transitions, "compress_h")),
                            g_pending_steps=len(store.pending_since(transitions, "compress_g")),
                            h_covered_event_id=store.h_covered_event_id,
                            g_covered_event_id=store.g_covered_event_id)
                    if (config.g_enabled and g_record and g_record["outcome"] == "write"
                            and config.jev_g_score_enabled and jev is not None):
                        evidence = _event_dicts(store, public_only=True)
                        score_payload = getattr(jev, "score_goal_payload", None)
                        score_event_projection = None
                        projected_score_evidence = evidence
                        score_projection = None
                        if callable(score_payload):
                            score_event_projection = fit_teacher_projection(
                                evidence,
                                event_ids=g_decision["pending_event_ids"],
                                max_body_chars=config.max_request_body_chars,
                                body_builder=lambda projected_events: score_payload(
                                    task, store.g, projected_events),
                            )
                            projected_score_evidence = score_event_projection.events
                            score_projection = dict(score_event_projection.metadata)
                        if (score_event_projection is not None
                                and score_event_projection.over_limit):
                            score = {
                                "error": "ScoreGoalBodyGuardExceeded",
                                "reason": "request_body_guard",
                                "projection": deepcopy(score_projection),
                            }
                            scores.append(score)
                            log("jev_error", step=step, role="compress_g",
                                operation="score_goal", error=score["error"],
                                reason=score["reason"], projection=deepcopy(score_projection),
                                body_chars_before=score_event_projection.body_chars_before,
                                body_chars_after=score_event_projection.body_chars_after)
                        else:
                            log("jev_input", step=step, role="compress_g", task=asdict(task),
                                candidate_g=store.g, events=deepcopy(projected_score_evidence),
                                projection=deepcopy(score_projection),
                                body_chars_before=(
                                    score_event_projection.body_chars_before
                                    if score_event_projection is not None else None),
                                body_chars_after=(
                                    score_event_projection.body_chars_after
                                    if score_event_projection is not None else None))
                            try:
                                score = jev.score_goal(
                                    task, store.g, deepcopy(projected_score_evidence))
                            except Exception as exc:
                                score = {"error": type(exc).__name__}
                            scores.append(score)
                            log("jev_result", step=step, role="compress_g", result=score)
                    flush_events()
                else:
                    decision = choose_compression(
                        task=task, observation=observation, memory={"h": store.h, "g": store.g},
                        pending=pending, jev=jev, config=config, step=step,
                        terminal=terminal, log=log)
                    decisions.append(decision)
                    if decision["compress"]:
                        evidence = _event_dicts(store, public_only=True)
                        # Legacy joint path retained for upstream comparisons.
                        try:
                            log("memory_input", step=step, role="compress_joint", task=asdict(task),
                                memory={"h": store.h, "g": store.g}, events=evidence)
                            candidate = memory_client.compress(task, {"h": store.h, "g": store.g}, deepcopy(evidence))
                            valid, reason = store.commit(candidate)
                            log("memory_candidate", step=step, role="compress_joint", candidate=asdict(candidate),
                                valid=valid, reason=reason)
                            if valid:
                                pending.clear()
                            if valid and config.jev_g_score_enabled and jev is not None and candidate.g is not None:
                                log("jev_input", step=step, role="compress_joint", task=asdict(task),
                                    candidate_g=candidate.g, events=evidence)
                                try:
                                    score = jev.score_goal(task, candidate.g, deepcopy(evidence))
                                except Exception as exc:
                                    score = {"error": type(exc).__name__}
                                scores.append(score)
                                log("jev_result", step=step, role="compress_joint", result=score)
                        except CallBudgetExhausted:
                            raise
                        except Exception as exc:
                            details = {"diagnostic": exc.diagnostic} if isinstance(exc, ResponseFailure) else {}
                            log("memory_error", step=step, role="compress_joint", error=type(exc).__name__, **details)
                    flush_events()
            if result.terminated or result.truncated:
                stop_reason = result.stop_reason or ("terminated" if result.terminated else "truncated")
                error = result.error if result.truncated else None
                break
    except Exception as exc:
        error = type(exc).__name__
        stop_reason = "runtime_error"
        details = {"diagnostic": exc.diagnostic} if isinstance(exc, ResponseFailure) else {}
        log("runtime_error", error=error, step=step, stage=stage, **details)
    finally:
        for record in unconsumed_calls:
            if record.get("consumed") is None:
                record["consumed"] = False
                call_record = memory_call_records.get(record["sample_id"])
                if call_record is not None:
                    commit = deepcopy(call_record.data.get("commit") or record.get("commit") or {})
                    commit["consumed"] = False
                    call_record.update(commit=commit)
                log("memory_consumption", step=step, sample_id=record["sample_id"],
                    role=record["role"], consumed=False,
                    pending_steps=len(store.pending_since(transitions, record["role"])),
                    covered_through_event_id=(
                        store.h_covered_event_id if record["role"] == "compress_h"
                        else store.g_covered_event_id),
                    actor_memory=None, terminal=True)
        try:
            evaluation_failure = error or ("max_steps" if stop_reason == "max_steps" else "")
            evaluation = env.evaluate(evaluation_failure)
            if evaluation_failure:
                evaluation = EvaluationResult(False, evaluation.metrics, evaluation.evaluator_version, evaluation_failure)
        except Exception as exc:
            evaluation = EvaluationResult(False, error=f"evaluator:{type(exc).__name__}")
        finally:
            env.close()
    flush_events()
    return RunResult(task_id, evaluation, {"h": store.h, "g": store.g}, _event_dicts(store),
                     scores, stop_reason, error, decisions, memory_calls)


def result_json(result: RunResult) -> str:
    return json.dumps(asdict(result), ensure_ascii=False, indent=2)
