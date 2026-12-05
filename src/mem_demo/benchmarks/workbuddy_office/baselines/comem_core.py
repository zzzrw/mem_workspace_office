"""CoMem-style (synchronous) memory baseline adapter for WorkBuddy Office.

The default is CoMem's ``compressor_prompt_v5`` from upstream commit
``b8acd6d549299ce1e1ad75642e76e0cf69428f19``. The Office task-state prompt is
also available over the same OpenAI-compatible chat-completions endpoint.

Note on reporting discipline: because ``SessionMemoryMiddleware.process()``
invokes ``observe()`` synchronously on the request path, this adapter reports
``execution_mode = "synchronous"`` and must be labeled ``CoMem-style
(synchronous)`` when reporting latency metrics.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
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
COMEM_DEFAULT_PROMPT_VERSION = "comem-compressor-prompt-v5"
COMEM_REPETITION_DETECTION = {"min_pattern_size": 1, "max_pattern_size": 64, "min_count": 8}
_INCOMPLETE_SUMMARY_REASONS = {
    "length": "output_truncated",
    "repetition": "output_repetition",
    "abort": "output_aborted",
}
COMEM_REJECTION_KEYS = (
    "length",
    "repetition",
    "abort",
    "missing_finish_reason",
    "unknown_finish_reason",
    "unchanged_summary",
)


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

OFFICE_TASK_STATE_PROMPT = (
    "Write a concise factual handoff so the next agent can resume the task without repeating work.\n\n"
    "Put the newest completed actions and observed results first. If a previous summary is "
    "included, use it as a source of older facts and keep only the older facts still needed. "
    "Regenerate the handoff from those facts.\n"
    "Use at most ten short bullets under Progress, Artifacts, Open discrepancies, and Active "
    "constraints. Omit an empty section. Stop once those sections are complete.\n"
    "Preserve the exact paths, errors, and key counts or totals needed for the next action. "
    "For tables, CSV, JSONL, ledgers, and tool logs, describe the result and where to verify it. "
    "Do not reproduce rows, logs, code, or lists of synthetic values. Include only a row "
    "identifier that pinpoints a consequential discrepancy.\n"
    "State each fact once. Say whether an artifact was created, inspected, or validated only "
    "if the tool evidence supports that status. Describe unresolved issues without proposing "
    "future steps. Return only the handoff.\n\n"
    "History to summarize:\n{conversation}\n\n"
    "Write the compact handoff. Start with the newest observed progress, and include each fact once."
)

OFFICE_TASK_STATE_V2_PROMPT = (
    "Write a concise factual handoff so the next agent can resume or finish the task without repeating work.\n\n"
    "Put the newest completed actions and observed results first. If a previous summary is "
    "included, use it as a source of older facts and keep only the older facts still needed. "
    "Regenerate the handoff from those facts.\n"
    "Scope every status strictly to the summarized steps: later un-summarized tool calls follow "
    "below this handoff and supersede earlier state. Never write unqualified global negatives "
    "(e.g. 'No files written yet' or 'Artifacts: None created'); always scope them as "
    "'As of these summarized steps, ...'.\n"
    "Use exactly these five sections in order: Progress, Artifacts, Verified checks, "
    "Open discrepancies, and Active constraints. Use short factual bullets (at most 25 bullets "
    "total across all sections); write `- None.` if a section has no items. Stop immediately "
    "once Active constraints is complete.\n"
    "In Verified checks, record concrete completed validations, their observed outcomes (counts, "
    "totals, pass/fail checks, exact file paths), and the evidence supporting them so passing "
    "checks are not repeated. Say whether an artifact was created, inspected, or validated only "
    "when the tool evidence directly supports that status.\n"
    "In Open discrepancies, list only concrete, evidence-backed unresolved issues as of the "
    "summarized steps. Do not list superseded draft claims or already-resolved items; distinguish "
    "an unavailable tool or checker (e.g. missing fc-list/soffice) from a failed check or missing data.\n"
    "Preserve exact file paths, errors, and key counts or totals needed to resume or conclude. "
    "For spreadsheets, tables, CSV, JSONL, ledgers, and tool logs, summarize schema, counts, "
    "and verification status with the file path; never dump raw table rows, tuples, logs, code, "
    "or long value lists. Include a row or record identifier only when pinpointing a specific "
    "consequential discrepancy.\n"
    "State each fact once. Describe unresolved issues objectively without proposing, suggesting, "
    "or recommending future steps. Return only the handoff.\n\n"
    "History to summarize:\n{conversation}\n\n"
    "Write the compact five-section handoff (Progress, Artifacts, Verified checks, "
    "Open discrepancies, Active constraints). Scope status strictly to these summarized steps, "
    "start with the newest observed progress, include each fact once, and stop when done."
)

COMEM_PROMPTS = {
    COMEM_DEFAULT_PROMPT_VERSION: COMEM_PROMPT_V5,
    "office-task-state": OFFICE_TASK_STATE_PROMPT,
    "office-task-state-v2": OFFICE_TASK_STATE_V2_PROMPT,
}


_TAIL_LEAK_RE = re.compile(
    r"(?:\n+(?:assistant|user)\s*\n+)?(?:\n*```[ \t]*)+$",
    re.IGNORECASE,
)
_LEADING_CLOSE_THINK_RE = re.compile(r"^\s*</think>\s*", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def _strip_unpaired_close_think(text: str) -> str:
    """Strip stray leading/trailing unpaired </think> tags without touching paired blocks."""
    cleaned = text.strip()
    while True:
        match = _LEADING_CLOSE_THINK_RE.match(cleaned)
        if not match:
            break
        cleaned = cleaned[match.end():].strip()
    while cleaned:
        depth = 0
        last_match: re.Match[str] | None = None
        last_unpaired_close = False
        for match in _THINK_TAG_RE.finditer(cleaned):
            last_match = match
            if match.group(0).lower() == "<think>":
                depth += 1
                last_unpaired_close = False
            elif depth > 0:
                depth -= 1
                last_unpaired_close = False
            else:
                last_unpaired_close = True
        if last_match is not None and last_unpaired_close and not cleaned[last_match.end():].strip():
            cleaned = cleaned[:last_match.start()].strip()
        else:
            break
    return cleaned


def _sanitize_summary_tail(text: str) -> str:
    """Strip stray unpaired </think> tags and trailing empty code-fence / leaked role-tag artifacts."""
    cleaned = _strip_unpaired_close_think(text)
    if not cleaned:
        return cleaned
    if re.search(r"\n(?:assistant|user)\s*\n```", cleaned, re.IGNORECASE) or cleaned.endswith("```\n```"):
        stripped = _TAIL_LEAK_RE.sub("", cleaned).strip()
        if stripped:
            cleaned = stripped
    while cleaned.endswith("\n```") and cleaned.count("```") % 2 == 1:
        stripped = cleaned[:-4].strip()
        if not stripped:
            break
        cleaned = stripped
    return _strip_unpaired_close_think(cleaned)


class OpenAICompatibleSummarizer:
    """OpenAI-compatible summarizer for CoMem (works with DeepSeek API or vLLM)."""

    def __init__(
        self,
        http: JsonHttpClient,
        model: str,
        *,
        max_output_tokens: int = COMEM_DEFAULT_MAX_OUTPUT_TOKENS,
        prompt_version: str = COMEM_DEFAULT_PROMPT_VERSION,
        repetition_detection: bool = False,
        disable_thinking: bool = False,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        api_path: str = "v1/chat/completions",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("CoMem summarizer model must be a non-empty string")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if prompt_version not in COMEM_PROMPTS:
            raise ValueError(f"Unknown CoMem prompt version: {prompt_version}")
        self.http = http
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.prompt_version = prompt_version
        self.repetition_detection = repetition_detection
        self.disable_thinking = bool(disable_thinking)
        self.temperature = float(temperature)
        self.top_p = None if top_p is None else float(top_p)
        self.top_k = None if top_k is None else int(top_k)
        self.presence_penalty = None if presence_penalty is None else float(presence_penalty)
        self.repetition_penalty = None if repetition_penalty is None else float(repetition_penalty)
        self.api_path = api_path

    def summarize(self, conversation: str) -> dict[str, Any]:
        prompt = COMEM_PROMPTS[self.prompt_version].format(conversation=conversation)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.top_k is not None:
            body["top_k"] = self.top_k
        if self.presence_penalty is not None:
            body["presence_penalty"] = self.presence_penalty
        if self.repetition_penalty is not None:
            body["repetition_penalty"] = self.repetition_penalty
        if self.repetition_detection:
            body["repetition_detection"] = dict(COMEM_REPETITION_DETECTION)
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        started = time.monotonic()
        response = self.http.post(self.api_path, body)
        latency_ms = int((time.monotonic() - started) * 1000)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("CoMem summarizer returned invalid choices payload")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("CoMem summarizer returned invalid message payload")
        finish_reason = choices[0].get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise RuntimeError("CoMem summarizer returned an invalid finish reason")
        content = message.get("content")
        summary = _sanitize_summary_tail(content) if isinstance(content, str) else ""
        if not summary:
            if finish_reason == "stop":
                raise RuntimeError("CoMem summarizer returned empty summary content")
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return {
            "summary": summary,
            "latency_ms": latency_ms,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "finish_reason": finish_reason,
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
        include_covered_steps: bool = False,
    ) -> None:
        if type(step_k) is not int or step_k < 1:
            raise ValueError("CoMem step_k must be a positive integer")
        if type(max_input_chars) is not int or max_input_chars < 1000:
            raise ValueError("CoMem max_input_chars must be >= 1000")
        self.task = task
        self.summarizer = summarizer
        self.prompt_version = getattr(summarizer, "prompt_version", COMEM_DEFAULT_PROMPT_VERSION)
        self.repetition_detection = getattr(summarizer, "repetition_detection", False)
        self.disable_thinking = bool(getattr(summarizer, "disable_thinking", False))
        self.step_k = step_k
        self.max_input_chars = max_input_chars
        self.per_result_char_cap = per_result_char_cap
        self.include_covered_steps = bool(include_covered_steps)

        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self.summary: str = ""
        self._projection_states: dict[int, tuple[str, int]] = {}
        self.covered_turns: int = 0
        self.compression_count: int = 0
        self.rejected_summary_count: int = 0
        self.rejection_counts: dict[str, int] = {key: 0 for key in COMEM_REJECTION_KEYS}
        self.memory_prompt_tokens: int = 0
        self.memory_completion_tokens: int = 0
        self.max_memory_prompt_tokens: int = 0
        self.memory_latency_ms_total: int = 0
        self.input_truncation_count: int = 0
        self.fallback_count: int = 0
        self.fallback_modes: list[str] = []
        self.memory_failures: list[dict[str, Any]] = []

    def _format_summary_block(self, summary: str, covered_turns: int) -> str:
        if self.include_covered_steps and covered_turns > 0:
            return (
                f'<summary covered_steps="1..{covered_turns}">\n'
                f"[Historical handoff covering steps 1..{covered_turns} only; "
                f"subsequent tool calls below supersede earlier state.]\n"
                f"{summary}\n"
                f"</summary>"
            )
        return f"<summary>\n{summary}\n</summary>"

    def _render_context(self) -> str:
        if not self.summary:
            return ""
        return self._format_summary_block(self.summary, self.covered_turns)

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
            self.rejection_counts.copy(),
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
                            self.compression_count, self.rejected_summary_count,
                            self.rejection_counts,
                            self.memory_prompt_tokens, self.memory_completion_tokens,
                            self.max_memory_prompt_tokens, self.memory_latency_ms_total,
                            self.fallback_count, fallback_mode_count,
                            self.input_truncation_count, self._projection_states,
                        ) = checkpoint
                        del self.fallback_modes[fallback_mode_count:]
                    else:
                        self.pending_hashes = candidate[:confirmed]
                    raise
                rejection_reason: str | None = None
                rejection_bucket: str | None = None
                if finish_reason is None:
                    rejection_reason = "missing_finish_reason"
                    rejection_bucket = "missing_finish_reason"
                elif finish_reason != "stop":
                    if finish_reason in _INCOMPLETE_SUMMARY_REASONS:
                        rejection_reason = _INCOMPLETE_SUMMARY_REASONS[finish_reason]
                        rejection_bucket = finish_reason
                    else:
                        rejection_reason = "unknown_finish_reason"
                        rejection_bucket = "unknown_finish_reason"
                elif summary == self.summary:
                    rejection_reason = "unchanged_summary"
                    rejection_bucket = "unchanged_summary"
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
                    assert rejection_bucket is not None
                    self.rejection_counts[rejection_bucket] += 1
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
                    "prompt_version": self.prompt_version,
                    "repetition_detection": self.repetition_detection,
                    "disable_thinking": self.disable_thinking,
                    "include_covered_steps": self.include_covered_steps,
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
        summary_msg = {
            "role": "user",
            "content": self._format_summary_block(summary, covered_turns),
        }
        projected["messages"] = static_prefix + [summary_msg] + tail
        return projected

    def metrics(self) -> dict[str, Any]:
        return {
            "baseline": "comem",
            "execution_mode": "synchronous",
            "projection_policy": "comem_append_only_static_system",
            "prompt_version": self.prompt_version,
            "repetition_detection": self.repetition_detection,
            "disable_thinking": self.disable_thinking,
            "include_covered_steps": self.include_covered_steps,
            "temperature": getattr(self.summarizer, "temperature", None),
            "top_p": getattr(self.summarizer, "top_p", None),
            "top_k": getattr(self.summarizer, "top_k", None),
            "presence_penalty": getattr(self.summarizer, "presence_penalty", None),
            "repetition_penalty": getattr(self.summarizer, "repetition_penalty", None),
            "memory_model": getattr(self.summarizer, "model", None),
            "step_k": self.step_k,
            "completed_steps": len(self.transitions),
            "compression_count": self.compression_count,
            "rejected_summary_count": self.rejected_summary_count,
            "rejection_counts": dict(self.rejection_counts),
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
