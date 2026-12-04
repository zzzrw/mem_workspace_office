"""Choose a compression boundary without modifying memory or dropping history."""
from __future__ import annotations

from dataclasses import asdict, replace
from copy import deepcopy
import math

from .clients import CallBudgetExhausted
from .input_projection import fit_gate_projection, json_chars, projection_for_model
from .prompts import (COMPRESSION_PROMPT_VERSION, REFRESH_G_PROMPT_VERSION,
                      REFRESH_G_QUESTION, REFRESH_H_PROMPT_VERSION,
                      REFRESH_H_QUESTION)


def choose_compression(*, task, observation, memory, pending, jev, config, step, terminal, log):
    decision = {"step": step, "policy": config.compression_policy,
                "pending_steps": len(pending), "compress": False}
    if config.compression_policy in {"interval", "fixed_step"}:
        boundary = "fixed_step" if config.compression_policy == "fixed_step" else "interval"
        reason = ("episode_ended" if terminal and config.compression_policy == "fixed_step"
                  else f"{boundary}_or_terminal" if len(pending) >= config.compress_interval or terminal
                  else f"{boundary}_wait")
        decision.update(compress=bool(pending) and (len(pending) >= config.compress_interval or terminal),
                        reason=reason)
    elif terminal:
        decision.update(compress=bool(pending), reason="episode_ended")
    elif len(pending) < config.jev_min_pending_steps:
        decision["reason"] = "minimum_pending"
    elif (len(pending) - config.jev_min_pending_steps) % config.jev_check_interval:
        decision["reason"] = "check_interval"
    else:
        decision.update(threshold=config.jev_compress_threshold, prompt_version=COMPRESSION_PROMPT_VERSION)
        log("compression_check_input", step=step, task=asdict(task), observation=asdict(observation),
            memory=memory, recent=pending, prompt_version=COMPRESSION_PROMPT_VERSION)
        try:
            judgement = jev.judge_compression(deepcopy(task), deepcopy(observation),
                                               deepcopy(memory), deepcopy(pending))
            probability = judgement.get("probability")
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("invalid compression probability")
            decision.update(probability=probability, compress=probability >= config.jev_compress_threshold,
                            reason="jev_yes" if probability >= config.jev_compress_threshold else "jev_wait")
        except CallBudgetExhausted:
            raise
        except Exception as exc:
            # Provider text may contain secrets. Keep all pending history on failure.
            decision.update(reason="jev_error", error=type(exc).__name__)
    log("compression_decision", **decision)
    return decision


def choose_store_compression(*, role, task, observation, memory, pending, jev, config,
                             step, terminal, log, gate_error_types=()):
    """Choose whether one memory store should be refreshed at this boundary."""
    if role not in {"compress_h", "compress_g"}:
        raise ValueError("store compression role must be compress_h or compress_g")
    store = "h" if role == "compress_h" else "g"
    min_pending = (config.h_jev_min_pending_steps if store == "h"
                   else config.g_jev_min_pending_steps)
    check_interval = (config.h_jev_check_interval if store == "h"
                      else config.g_jev_check_interval)
    min_pending = config.jev_min_pending_steps if min_pending is None else min_pending
    check_interval = config.jev_check_interval if check_interval is None else check_interval
    covered_event_id = pending[-1].get("event_ids", [None])[-1] if pending else None
    gate_pending = pending[-config.split_recent_cap:]
    previous_errors = list(gate_error_types)
    decision = {
        "step": step,
        "role": role,
        "store": store,
        "policy": config.compression_policy,
        "pending_steps": len(pending),
        "pending_chars": json_chars(pending),
        "pending_event_ids": [event_id for item in pending
                              for event_id in item.get("event_ids", [])],
        "gate_pending_steps": len(gate_pending),
        "gate_pending_chars": json_chars(gate_pending),
        "pending_truncated": len(pending) - len(gate_pending),
        "covered_through_event_id": covered_event_id,
        "gate_error_types": previous_errors,
        "compress": False,
    }
    if config.compression_policy in {"interval", "fixed_step"}:
        boundary = "fixed_step" if config.compression_policy == "fixed_step" else "interval"
        reason = ("episode_ended" if terminal and config.compression_policy == "fixed_step"
                  else f"{boundary}_or_terminal" if len(pending) >= config.compress_interval or terminal
                  else f"{boundary}_wait") if pending else "no_pending"
        decision.update(
            compress=bool(pending) and (len(pending) >= config.compress_interval or terminal),
            reason=reason,
        )
    elif terminal:
        decision.update(compress=bool(pending), reason="episode_ended" if pending else "no_pending")
    elif len(pending) < min_pending:
        decision["reason"] = "minimum_pending"
    elif (len(pending) - min_pending) % check_interval:
        decision["reason"] = "check_interval"
    else:
        if store == "h":
            question_key, question, version = "should_refresh_h", REFRESH_H_QUESTION, REFRESH_H_PROMPT_VERSION
        else:
            question_key, question, version = "should_refresh_g", REFRESH_G_QUESTION, REFRESH_G_PROMPT_VERSION
        base_diagnostics = {
            "trigger": "jev_check",
            "step": step,
            "pending_steps": len(gate_pending),
            "pending_chars": json_chars(gate_pending),
            "pending_event_ids": [event_id for item in gate_pending
                                  for event_id in item.get("event_ids", [])],
            "total_pending_steps": len(pending),
            "pending_truncated": decision["pending_truncated"],
            "covered_through_event_id": covered_event_id,
        }

        def build_body(observation_messages, projected_pending, projection):
            diagnostics = deepcopy(base_diagnostics)
            if projection:
                diagnostics["projection"] = projection_for_model(projection)
            state = {
                "store": store,
                "task": asdict(task),
                "observation": deepcopy(observation_messages),
                "memory": deepcopy(memory),
                "pending": deepcopy(projected_pending),
                "diagnostics": diagnostics,
                "context_stats": {
                    "pending_steps": len(projected_pending),
                    "pending_chars": json_chars(projected_pending),
                    "covered_through_event_id": covered_event_id,
                },
            }
            return {
                "model": getattr(jev, "model", None),
                "state": state,
                "questions": {question_key: question},
            }

        fitted = fit_gate_projection(
            observation.messages,
            gate_pending,
            message_cap=config.gate_message_char_cap,
            max_body_chars=config.max_request_body_chars,
            body_builder=build_body,
        )
        projection = dict(fitted.metadata)
        projected_observation = replace(observation, messages=fitted.observation_messages)
        diagnostics = deepcopy(base_diagnostics)
        diagnostics["projection"] = projection_for_model(projection)
        decision.update(
            projection=projection,
            body_chars_before=fitted.body_chars_before,
            body_chars_after=fitted.body_chars_after,
            threshold=config.jev_compress_threshold,
            prompt_version=version,
        )
        log("compression_check_input", step=step, role=role, store=store,
            task=asdict(task), observation=asdict(projected_observation), memory=deepcopy(memory),
            pending=deepcopy(fitted.pending), diagnostics=deepcopy(diagnostics),
            projection=deepcopy(projection), body_chars_before=fitted.body_chars_before,
            body_chars_after=fitted.body_chars_after, prompt_version=version)

        if fitted.over_limit:
            decision.update(
                compress=True,
                reason="gate_fallback_forced",
                fallback_reason="request_body_guard",
                body_guard_over_limit=True,
                gate_error_types=[],
            )
            log("compression_decision", **decision)
            return decision

        try:
            judge = jev.judge_refresh_h if store == "h" else jev.judge_refresh_g
            judgement = judge(deepcopy(task), deepcopy(projected_observation), deepcopy(memory),
                              deepcopy(fitted.pending), deepcopy(diagnostics))
            probability = judgement.get("probability")
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("invalid refresh probability")
            decision.update(probability=probability,
                            compress=probability >= config.jev_compress_threshold,
                            reason="jev_yes" if probability >= config.jev_compress_threshold else "jev_wait",
                            gate_error_types=[])
        except CallBudgetExhausted:
            raise
        except Exception as exc:
            current_errors = previous_errors + [type(exc).__name__]
            decision.update(gate_error_types=current_errors, error=type(exc).__name__)
            if len(current_errors) >= config.gate_error_force_flush:
                decision.update(
                    compress=True,
                    reason="gate_fallback_forced",
                    fallback_reason="gate_error_streak",
                    forced_after_errors=current_errors[-config.gate_error_force_flush:],
                    gate_error_types=[],
                )
            else:
                # Provider text may contain secrets. Keep this store's pending evidence on failure.
                decision["reason"] = "jev_error"
    log("compression_decision", **decision)
    return decision
