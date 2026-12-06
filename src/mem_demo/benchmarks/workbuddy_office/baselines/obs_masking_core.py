"""Observation Masking (train-free) memory baseline for WorkBuddy Office.

Implements the sliding-window Observation Masking method from *The Complexity
Trap* (JetBrains Research, arXiv:2508.21433): preserve the system prompt,
initial user prompt, all assistant reasoning/tool-call turns, and the most
recent ``M`` tool observations verbatim, while replacing older tool observation
contents in-place with a compact brevity placeholder.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore
from mem_demo.benchmarks.workbuddy_office.trajectory_log import append_trajectory_event
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import (
    MemoryUpdate,
    TrialIdentity,
    completed_tool_turns,
)


OBS_MASK_DEFAULT_WINDOW = 10


class OfficeObsMaskingCore:
    """Synchronous sliding-window Observation Masking adapter for WorkBuddy Office."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        window_m: int = OBS_MASK_DEFAULT_WINDOW,
    ) -> None:
        if type(window_m) is not int or window_m < 1:
            raise ValueError("Observation masking window_m must be a positive integer")
        self.task = task
        self.window_m = window_m

        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self._projection_states: dict[int, int] = {}
        self.masked_turns: int = 0
        self.masked_observations_count: int = 0
        self.chars_saved_total: int = 0
        self.compression_count: int = 0
        self.memory_latency_ms_total: int = 0
        self.memory_failures: list[dict[str, Any]] = []

    @staticmethod
    def _normalize_content(raw_content: Any) -> str:
        if raw_content is None:
            return ""
        if isinstance(raw_content, str):
            return raw_content
        return json.dumps(raw_content, ensure_ascii=False, sort_keys=True)

    @classmethod
    def _mask_placeholder(cls, raw_content: Any) -> str:
        text = cls._normalize_content(raw_content)
        lines = text.splitlines()
        if len(lines) > 1:
            return f"Previous {len(lines)} lines omitted for brevity."
        return "Previous output omitted for brevity."

    def observe(
        self,
        identity: TrialIdentity,
        request_body: dict[str, Any],
        *,
        request_hash: str,
        sequence: int,
        previous_context: str,
    ) -> MemoryUpdate:
        del request_hash, previous_context  # unused in deterministic observation masking
        if identity.task_id != self.task.task_id:
            raise ValueError("Trial task identity mismatch")
        messages = request_body["messages"]
        spans = completed_tool_turns(messages)
        if len(spans) < len(self.transitions):
            raise ValueError(
                f"CBC tool history moved backwards ({len(spans)}<{len(self.transitions)})"
            )
        hashes = [
            hashlib.sha256(
                json.dumps(
                    OfficeHGCore._stable_history(messages[start:end]),
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            for start, end in spans
        ]
        if hashes[:len(self.turn_hashes)] != self.turn_hashes:
            mismatch = next(
                (i for i, pair in enumerate(zip(hashes, self.turn_hashes)) if pair[0] != pair[1]),
                0,
            )
            raise ValueError(f"CBC completed tool history changed at turn {mismatch + 1}")

        # CBC pending-prefix confirmation rule: interim turns are only admitted
        # once confirmed unchanged in a subsequent request.
        candidate = hashes[len(self.transitions):]
        confirmed = 0
        for old, new in zip(self.pending_hashes, candidate):
            if old != new:
                break
            confirmed += 1
        first_confirmed = len(self.transitions)
        for index in range(first_confirmed, first_confirmed + confirmed):
            start, end = spans[index]
            assistant, results = messages[start], messages[start + 1:end]
            self.transitions.append({
                "step": index + 1,
                "action": deepcopy(assistant),
                "result": deepcopy(results),
            })
            self.turn_hashes.append(hashes[index])
        self.pending_hashes = candidate[confirmed:]

        new_masked_turns = max(0, len(self.transitions) - self.window_m)
        if new_masked_turns > self.masked_turns:
            for turn in self.transitions[self.masked_turns:new_masked_turns]:
                for result in turn["result"]:
                    raw_str = self._normalize_content(result.get("content", ""))
                    placeholder = self._mask_placeholder(raw_str)
                    self.masked_observations_count += 1
                    self.chars_saved_total += max(0, len(raw_str) - len(placeholder))
            self.compression_count += new_masked_turns - self.masked_turns
            self.masked_turns = new_masked_turns
            append_trajectory_event({
                "event": "memory_event",
                "method": "obs_masking",
                "execution_mode": "synchronous",
                "sequence": sequence,
                "task_id": self.task.task_id,
                "step": len(self.transitions),
                "masked_turns": self.masked_turns,
                "window_m": self.window_m,
                "masked_observations_count": self.masked_observations_count,
                "chars_saved_total": self.chars_saved_total,
            })

        self._projection_states[sequence] = self.masked_turns
        return MemoryUpdate(
            context="",
            cursor=str(len(self.transitions)),
            covered_turns=0,
        )

    def close(self, identity: TrialIdentity) -> None:
        return None

    def project_request(
        self,
        request_body: dict[str, Any],
        *,
        sequence: int | None = None,
    ) -> dict[str, Any]:
        """Mask tool observation contents in turns older than the recent window ``M``."""
        projected = deepcopy(request_body)
        masked_turns = (
            self.masked_turns if sequence is None else self._projection_states[sequence]
        )
        if masked_turns <= 0:
            return projected
        messages = projected.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Request body must contain a messages list")
        spans = completed_tool_turns(messages)
        if masked_turns > len(spans):
            raise ValueError(
                f"ObsMasking masked_turns ({masked_turns}) exceeds completed tool history ({len(spans)})"
            )
        for start, end in spans[:masked_turns]:
            for idx in range(start + 1, end):
                if isinstance(messages[idx], dict) and messages[idx].get("role") == "tool":
                    messages[idx]["content"] = self._mask_placeholder(
                        messages[idx].get("content", "")
                    )
        return projected

    def projection_changed(
        self,
        original: dict[str, Any],
        projected: dict[str, Any],
    ) -> bool:
        return projected.get("messages") != original.get("messages")

    def metrics(self) -> dict[str, Any]:
        return {
            "baseline": "obs_masking",
            "execution_mode": "synchronous",
            "projection_policy": "obs_masking_sliding_window",
            "window_m": self.window_m,
            "completed_steps": len(self.transitions),
            "compression_count": self.compression_count,
            "masked_turns": self.masked_turns,
            "masked_observations_count": self.masked_observations_count,
            "chars_saved_total": self.chars_saved_total,
            "memory_latency_ms_total": self.memory_latency_ms_total,
            "memory_failure_count": len(self.memory_failures),
        }
