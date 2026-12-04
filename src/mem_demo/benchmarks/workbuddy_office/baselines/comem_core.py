"""CoMem-style (synchronous) memory baseline adapter for WorkBuddy Office.

Uses the verbatim CoMem ``compressor_prompt_v5`` prompt from
``upstream/CoMem`` (commit b8acd6d549299ce1e1ad75642e76e0cf69428f19) over an
OpenAI-compatible chat-completions endpoint (DeepSeek official API or a local
vLLM server).

Note on reporting discipline: because ``SessionMemoryMiddleware.process()``
invokes ``observe()`` synchronously on the request path, this adapter reports
``execution_mode = "synchronous"`` and must be labeled ``CoMem-style
(synchronous)`` when reporting latency metrics.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import time
from typing import Any

from mem_demo.clients import JsonHttpClient
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import (
    MemoryUpdate,
    TrialIdentity,
    completed_tool_turns,
)
from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore
from mem_demo.benchmarks.workbuddy_office.trajectory_log import append_trajectory_event


COMEM_DEFAULT_MAX_OUTPUT_TOKENS = 8192


COMEM_PROMPT_V5 = (
    "You are a helpful assistant that summarizes conversations for another model to use. "
    "You need to make sure that the summary captures all important details from the "
    "conversation so that the other model can understand the context just like reading "
    "the full conversation.\n\n"
    "### Conversation:\n"
    "{conversation}\n\n"
    "Please provide a detailed summary of the above conversation. Make sure to include "
    "all necessary details for the other model to understand the context, especially "
    "entities, actions taken, and outcomes. But NEVER include any suggestions or "
    "recommendations for future actions—only summarize what has already occurred."
)


class OpenAICompatibleSummarizer:
    """OpenAI-compatible summarizer for CoMem (works with DeepSeek API or vLLM)."""

    def __init__(
        self,
        http: JsonHttpClient,
        model: str,
        *,
        max_output_tokens: int = COMEM_DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = 0.0,
        api_path: str = "v1/chat/completions",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("CoMem summarizer model must be a non-empty string")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.http = http
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = float(temperature)
        self.api_path = api_path

    def summarize(self, conversation: str) -> dict[str, Any]:
        prompt = COMEM_PROMPT_V5.format(conversation=conversation)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        started = time.monotonic()
        response = self.http.post(self.api_path, body)
        latency_ms = int((time.monotonic() - started) * 1000)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("CoMem summarizer returned invalid choices payload")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("CoMem summarizer returned invalid message payload")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("CoMem summarizer returned empty summary content")
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return {
            "summary": content.strip(),
            "latency_ms": latency_ms,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "finish_reason": choices[0].get("finish_reason"),
        }


def _clip_text(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    marker = "\n...[truncated]...\n"
    if limit <= len(marker):
        return text[:limit], True
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:], True


def _format_turn(step: int, assistant: dict[str, Any], results: list[dict[str, Any]],
                 *, per_result_char_cap: int = 8000) -> tuple[str, int]:
    """Render one completed CBC tool turn into plain text for CoMem summarization."""
    truncated = 0
    lines = [f"[Step {step}]"]

    def add_block(label: str, value: Any) -> None:
        nonlocal truncated
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        clipped, was_clipped = _clip_text(value, per_result_char_cap)
        truncated += int(was_clipped)
        lines.append(f"{label}:\n```\n{clipped}\n```")

    thought = assistant.get("reasoning_content") or assistant.get("reasoning") or ""
    content = assistant.get("content") or ""
    add_block("THOUGHT", "\n\n".join(
        part if isinstance(part, str) else json.dumps(part, ensure_ascii=False, sort_keys=True)
        for part in (thought, content) if part
    ))
    for call in assistant["tool_calls"]:
        add_block("ACTION", call)
    for result in results:
        # Preserve the association for parallel or out-of-order tool results.
        add_block(f"OBSERVATION ({result['tool_call_id']})", result.get("content", ""))
    return "\n".join(lines), truncated


class OfficeCoMemCore:
    """Synchronous CoMem-style MemoryCore adapter for WorkBuddy Bench Office."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        summarizer: Any,
        step_k: int = 4,
        max_input_chars: int = 260_000,
        per_result_char_cap: int = 32_000,
    ) -> None:
        if type(step_k) is not int or step_k < 1:
            raise ValueError("CoMem step_k must be a positive integer")
        if type(max_input_chars) is not int or max_input_chars < 1000:
            raise ValueError("CoMem max_input_chars must be >= 1000")
        self.task = task
        self.summarizer = summarizer
        self.step_k = step_k
        self.max_input_chars = max_input_chars
        self.per_result_char_cap = per_result_char_cap

        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self.summary: str = ""
        self._projection_states: dict[int, tuple[str, int]] = {}
        self.covered_turns: int = 0
        self.compression_count: int = 0
        self.rejected_summary_count: int = 0
        self.memory_prompt_tokens: int = 0
        self.memory_completion_tokens: int = 0
        self.max_memory_prompt_tokens: int = 0
        self.memory_latency_ms_total: int = 0
        self.input_truncation_count: int = 0
        self.fallback_count: int = 0
        self.fallback_modes: list[str] = []
        self.memory_failures: list[dict[str, Any]] = []

    def _render_context(self) -> str:
        if not self.summary:
            return ""
        return f"<summary>\n{self.summary}\n</summary>"

    def _serialize_conversation(self, prefix: list[dict[str, Any]], target_cover: int,
                                *, start_index: int = 0,
                                include_prev_summary: bool = False,
                                char_budget: int | None = None) -> tuple[str, int]:
        blocks = []
        for message in prefix:
            role = message.get("role")
            label = {"system": "SYSTEM PROMPT", "user": "INITIAL USER PROMPT"}.get(role)
            if label:
                content = message.get("content", "")
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False, sort_keys=True)
                blocks.append(f"{label}:\n```\n{content}\n```\n")
        header = "".join(blocks)
        if include_prev_summary and self.summary:
            header += f"\nPrevious Summary (covering steps 1..{self.covered_turns}):\n{self.summary}\n"
        blocks = []
        truncation_delta = 0
        for transition in self.transitions[start_index:target_cover]:
            text, truncated = _format_turn(
                transition["step"],
                transition["action"],
                transition["result"],
                per_result_char_cap=self.per_result_char_cap,
            )
            truncation_delta += truncated
            blocks.append(text)
        body = "\n\n".join(blocks)
        full = f"{header}\n{body}"
        if char_budget is None or len(full) <= char_budget:
            return full, truncation_delta
        # Leave room for observations even when the actor's system prompt is large.
        if len(header) >= char_budget // 2:
            header, _ = _clip_text(header, char_budget // 2)
        trimmed_body, _ = _clip_text(body, char_budget - len(header) - 1)
        return f"{header}\n{trimmed_body}", truncation_delta + 1

    def _summarize_with_fallback(
        self, prefix: list[dict[str, Any]], target_cover: int,
    ) -> tuple[dict[str, Any], str, str | None, int]:
        """Try full-prefix CoMem first; on overflow/HTTP error, degrade gracefully.

        Fallback order (explicitly audited in metrics & trajectory):
        1. If the raw full prefix already exceeds ``max_input_chars`` and a
           previous summary exists, prefer incremental summary (prev_summary +
           uncovered delta turns) over hard middle-clipping.
        2. Otherwise try full-prefix; on RuntimeError (e.g. vLLM 128K overflow),
           fall back to incremental summary, then 0.65x tightened char budget.
        """
        raw_full, full_delta = self._serialize_conversation(prefix, target_cover)
        if len(raw_full) > self.max_input_chars and self.summary and self.covered_turns > 0:
            inc_conv, inc_delta = self._serialize_conversation(
                prefix, target_cover, start_index=self.covered_turns,
                include_prev_summary=True, char_budget=self.max_input_chars,
            )
            try:
                res = self.summarizer.summarize(inc_conv)
                return res, inc_conv, "incremental_summary", inc_delta
            except RuntimeError:
                pass
        conversation, delta = (
            (raw_full, full_delta) if len(raw_full) <= self.max_input_chars
            else self._serialize_conversation(prefix, target_cover, char_budget=self.max_input_chars)
        )
        try:
            res = self.summarizer.summarize(conversation)
            return res, conversation, None, delta
        except RuntimeError:
            if self.summary and self.covered_turns > 0:
                inc_conv, inc_delta = self._serialize_conversation(
                    prefix, target_cover, start_index=self.covered_turns,
                    include_prev_summary=True, char_budget=self.max_input_chars,
                )
                try:
                    res = self.summarizer.summarize(inc_conv)
                    return res, inc_conv, "incremental_summary", inc_delta
                except RuntimeError:
                    pass
            tight_conv, tight_delta = self._serialize_conversation(
                prefix, target_cover, char_budget=int(self.max_input_chars * 0.65)
            )
            res = self.summarizer.summarize(tight_conv)
            return res, tight_conv, "tightened_char_budget", tight_delta

    def observe(
        self,
        identity: TrialIdentity,
        request_body: dict[str, Any],
        *,
        request_hash: str,
        sequence: int,
        previous_context: str,
    ) -> MemoryUpdate:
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

        # Same CBC pending-prefix confirmation rule as OfficeHGCore so interim
        # parallel tool batches are only admitted once confirmed unchanged.
        candidate = hashes[len(self.transitions):]
        confirmed = 0
        for old, new in zip(self.pending_hashes, candidate):
            if old != new:
                break
            confirmed += 1
        first_confirmed = len(self.transitions)
        hash_count = len(self.turn_hashes)
        memory_events = []
        # Confirmation can cross several compression boundaries in one request.
        checkpoint = (
            self.pending_hashes.copy(), self.summary, self.covered_turns,
            self.compression_count, self.rejected_summary_count,
            self.memory_prompt_tokens, self.memory_completion_tokens,
            self.max_memory_prompt_tokens, self.memory_latency_ms_total,
            self.fallback_count, len(self.fallback_modes), self.input_truncation_count,
            self._projection_states.copy(),
        ) if confirmed >= 2 else None
        for index in range(first_confirmed, first_confirmed + confirmed):
            start, end = spans[index]
            assistant, results = messages[start], messages[start + 1:end]
            self.transitions.append({
                "step": index + 1,
                "action": deepcopy(assistant),
                "result": deepcopy(results),
            })
            self.turn_hashes.append(hashes[index])

            target_cover = len(self.transitions) - self.step_k
            if target_cover > 0 and target_cover % self.step_k == 0:
                try:
                    result, conversation, fallback_mode, truncation_delta = self._summarize_with_fallback(
                        messages[:spans[0][0]], target_cover,
                    )
                    summary = result["summary"]
                    finish_reason = result.get("finish_reason")
                    p_tok = int(result.get("prompt_tokens", 0) or 0)
                    c_tok = int(result.get("completion_tokens", 0) or 0)
                    lat_ms = int(result.get("latency_ms", 0) or 0)
                except Exception as exc:
                    self.memory_failures.append({
                        "step": len(self.transitions),
                        "error_type": type(exc).__name__,
                    })
                    del self.transitions[first_confirmed:]
                    del self.turn_hashes[hash_count:]
                    if checkpoint is not None:
                        (
                            self.pending_hashes, self.summary, self.covered_turns,
                            self.compression_count, self.rejected_summary_count, self.memory_prompt_tokens,
                            self.memory_completion_tokens, self.max_memory_prompt_tokens,
                            self.memory_latency_ms_total, self.fallback_count, fallback_mode_count,
                            self.input_truncation_count, self._projection_states,
                        ) = checkpoint
                        del self.fallback_modes[fallback_mode_count:]
                    else:
                        self.pending_hashes = candidate[:confirmed]
                    raise
                rejection_reason = None
                if finish_reason == "length":
                    rejection_reason = "output_truncated"
                elif summary == self.summary:
                    rejection_reason = "unchanged_summary"
                if rejection_reason is None:
                    self.summary = summary
                    self.covered_turns = target_cover
                    self.compression_count += 1
                    self.input_truncation_count += truncation_delta
                    if fallback_mode is not None:
                        self.fallback_count += 1
                        self.fallback_modes.append(fallback_mode)
                else:
                    # Retain all raw turns since the last accepted summary.
                    self.rejected_summary_count += 1
                self.memory_prompt_tokens += p_tok
                self.memory_completion_tokens += c_tok
                self.max_memory_prompt_tokens = max(self.max_memory_prompt_tokens, p_tok)
                self.memory_latency_ms_total += lat_ms
                memory_events.append({
                    "event": "memory_event",
                    "method": "comem",
                    "execution_mode": "synchronous",
                    "sequence": sequence,
                    "task_id": self.task.task_id,
                    "step": len(self.transitions),
                    "covered_turns": self.covered_turns,
                    "target_covered_turns": target_cover,
                    "prompt_version": "comem-compressor-prompt-v5",
                    "model": getattr(self.summarizer, "model", None),
                    "fallback_mode": fallback_mode,
                    "conversation_input": conversation,
                    "summary": summary,
                    "finish_reason": finish_reason,
                    "rejection_reason": rejection_reason,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "latency_ms": lat_ms,
                })
        self.pending_hashes = candidate[confirmed:]

        context = self._render_context()
        self._projection_states[sequence] = (self.summary, self.covered_turns)
        for event in memory_events:
            append_trajectory_event(event)
        return MemoryUpdate(
            context=context,
            cursor=str(len(self.transitions)),
            covered_turns=self.covered_turns,
        )

    def close(self, identity: TrialIdentity) -> None:
        return None

    def project_request(
        self, request_body: dict[str, Any], *, sequence: int | None = None,
    ) -> dict[str, Any]:
        """Rewrite Actor messages per CoMem's KV-cache-preserving layout.

        1. Keep the static leading prefix (system + initial user task) untouched.
        2. Insert ``<summary>...</summary>`` after the static prefix (never inside
           ``messages[0]``).
        3. Prune only turns ``0 .. covered_turns - 1`` (which only changes at
           compression boundaries); keep all turns from ``covered_turns`` onward
           append-only so every non-compression step is a strict prefix extension.
        """
        projected = deepcopy(request_body)
        messages = projected.get("messages")
        summary, covered_turns = (
            (self.summary, self.covered_turns)
            if sequence is None else self._projection_states[sequence]
        )
        if not isinstance(messages, list) or not messages or not summary:
            return projected
        spans = completed_tool_turns(messages)
        if not spans or covered_turns <= 0:
            return projected
        if covered_turns > len(spans):
            raise ValueError("CoMem covered_turns exceeds completed tool history")
        first_turn_start = spans[0][0]
        static_prefix = messages[:first_turn_start]
        removable = spans[:covered_turns]
        removed = {idx for start, end in removable for idx in range(start, end)}
        tail = [
            msg for idx, msg in enumerate(messages[first_turn_start:], start=first_turn_start)
            if idx not in removed
        ]
        summary_msg = {"role": "user", "content": f"<summary>\n{summary}\n</summary>"}
        projected["messages"] = static_prefix + [summary_msg] + tail
        return projected

    def metrics(self) -> dict[str, Any]:
        return {
            "baseline": "comem",
            "execution_mode": "synchronous",
            "projection_policy": "comem_append_only_static_system",
            "prompt_version": "comem-compressor-prompt-v5",
            "memory_model": getattr(self.summarizer, "model", None),
            "step_k": self.step_k,
            "completed_steps": len(self.transitions),
            "compression_count": self.compression_count,
            "rejected_summary_count": self.rejected_summary_count,
            "max_output_tokens": getattr(self.summarizer, "max_output_tokens", None),
            "covered_turns": self.covered_turns,
            "summary_chars": len(self.summary),
            "memory_prompt_tokens": self.memory_prompt_tokens,
            "memory_completion_tokens": self.memory_completion_tokens,
            "max_memory_prompt_tokens": self.max_memory_prompt_tokens,
            "memory_latency_ms_total": self.memory_latency_ms_total,
            "input_truncation_count": self.input_truncation_count,
            "fallback_count": self.fallback_count,
            "fallback_modes": sorted(set(self.fallback_modes)),
            "memory_failure_count": len(self.memory_failures),
            "memory_failure_types": sorted({
                item["error_type"] for item in self.memory_failures
                if isinstance(item.get("error_type"), str)
            }),
        }
