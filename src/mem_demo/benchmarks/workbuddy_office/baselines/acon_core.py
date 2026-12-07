"""ACON (Agent Context Optimization) train-free baseline for WorkBuddy Office.

Implements the dual-compressor architecture from *ACON: Optimizing Context
Compression for Long-horizon LLM Agents* (Microsoft Research, arXiv:2510.00615)
in train-free mode with Office-adapted natural-language guidelines:

1. Observation compressor (``compress_observation``): compresses individual
   large tool observations conditioned on task goal, recent context, and tool
   name, replacing them in-place in future requests.
2. History compressor (``compress_history``): incrementally compresses older
   turns beyond a recent raw-turn window into a resumable state summary block
   placed right after the static prompt prefix.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_REJECTION_KEYS,
    COMEM_REPETITION_DETECTION,
    _INCOMPLETE_SUMMARY_REASONS,
    _clip_text,
    _format_turn,
    _sanitize_summary_tail,
)
from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore
from mem_demo.benchmarks.workbuddy_office.trajectory_log import append_trajectory_event
from mem_demo.clients import JsonHttpClient
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import (
    MemoryUpdate,
    TrialIdentity,
    completed_tool_turns,
)


ACON_OBS_GUIDELINE_DEFAULT = (
    "You are the Observation Compressor for an Office task agent.\n"
    "Compress the single tool observation below while preserving every fact needed to continue and verify the task.\n"
    "Must preserve:\n"
    "- Exact file paths, sheet/table names, schemas, and column/header names\n"
    "- Key numbers, counts, totals, metrics, and specific record IDs tied to discrepancies\n"
    "- Exact error messages, tracebacks, exit codes, and verification pass/fail outcomes\n"
    "Must omit:\n"
    "- Verbose raw table rows, repeated log lines, directory listing noise, and boilerplate\n"
    "Constraints:\n"
    "- Report only facts directly observed in the tool output; never invent facts or propose future steps."
)

ACON_HIST_GUIDELINE_DEFAULT = (
    "You are the History Compressor for an Office task agent.\n"
    "Compress the interaction history below (including any previous compressed history) "
    "into a concise, resumable state summary.\n"
    "Must preserve:\n"
    "- Completed actions and their concrete outcomes\n"
    "- Created, modified, inspected, or verified artifact paths and their verification status\n"
    "- Key quantitative findings, totals, counts, and schemas\n"
    "- Observed errors, active constraints, and remaining open requirements\n"
    "Must omit:\n"
    "- Redundant exploration, superseded drafts, and already-resolved dead ends\n"
    "Constraints:\n"
    "- Summarize only what has already occurred; never invent facts or suggest future steps."
)


def _resolve_guideline(
    inline: str | None,
    path: Path | str | None,
    default: str,
    *,
    kind: str,
) -> str:
    """Resolve a compression guideline from an explicit file path, inline string, or default."""
    if path is not None:
        if isinstance(path, str) and not path.strip():
            raise ValueError(f"ACON {kind} guideline path must be non-empty")
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"ACON {kind} guideline file not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"ACON {kind} guideline path is not a file: {file_path}")
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"ACON {kind} guideline file is empty: {file_path}")
        return text
    if inline is not None:
        if not isinstance(inline, str) or not inline.strip():
            raise ValueError(f"ACON {kind} guideline must be a non-empty string")
        return inline.strip()
    return default


class ACONCompressor:
    """OpenAI-compatible dual compressor (observation + history) for ACON."""

    def __init__(
        self,
        http: JsonHttpClient,
        model: str,
        *,
        max_output_tokens: int = 2048,
        obs_guideline: str | None = None,
        hist_guideline: str | None = None,
        obs_guideline_path: Path | str | None = None,
        hist_guideline_path: Path | str | None = None,
        repetition_detection: bool = False,
        disable_thinking: bool = True,
        temperature: float = 0.0,
        api_path: str = "v1/chat/completions",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("ACON compressor model must be a non-empty string")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.http = http
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.obs_guideline = _resolve_guideline(
            obs_guideline, obs_guideline_path, ACON_OBS_GUIDELINE_DEFAULT, kind="observation",
        )
        self.hist_guideline = _resolve_guideline(
            hist_guideline, hist_guideline_path, ACON_HIST_GUIDELINE_DEFAULT, kind="history",
        )
        self.repetition_detection = bool(repetition_detection)
        self.disable_thinking = bool(disable_thinking)
        self.temperature = float(temperature)
        self.api_path = api_path

    def _call_compressor(self, prompt: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        if self.repetition_detection:
            body["repetition_detection"] = dict(COMEM_REPETITION_DETECTION)
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        started = time.monotonic()
        response = self.http.post(self.api_path, body)
        latency_ms = int((time.monotonic() - started) * 1000)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("ACON compressor returned invalid choices payload")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("ACON compressor returned invalid message payload")
        finish_reason = choices[0].get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise RuntimeError("ACON compressor returned an invalid finish reason")
        content = message.get("content")
        summary = _sanitize_summary_tail(content) if isinstance(content, str) else ""
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return {
            "summary": summary,
            "latency_ms": latency_ms,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "finish_reason": finish_reason,
        }

    def compress_observation(
        self,
        *,
        task_goal: str,
        recent_context: str,
        tool_name: str,
        observation: str,
    ) -> dict[str, Any]:
        """Compress a single large tool observation conditioned on goal and context."""
        prompt = (
            f"{self.obs_guideline}\n\n"
            f"### Task Goal:\n{task_goal}\n\n"
            f"### Recent Context:\n{recent_context or '(none)'}\n\n"
            f"### Tool Name:\n{tool_name}\n\n"
            f"### Tool Observation ({len(observation)} chars):\n"
            f"```\n{observation}\n```\n\n"
            "Return ONLY the compressed observation."
        )
        return self._call_compressor(prompt)

    def compress_history(
        self,
        *,
        task_goal: str,
        conversation: str,
    ) -> dict[str, Any]:
        """Compress older interaction history into a concise resumable state summary."""
        prompt = (
            f"{self.hist_guideline}\n\n"
            f"### Task Goal:\n{task_goal}\n\n"
            f"### Interaction History:\n{conversation}\n\n"
            "Return ONLY the compressed history state summary."
        )
        return self._call_compressor(prompt)


class OfficeACONCore:
    """Synchronous ACON MemoryCore adapter for WorkBuddy Bench Office."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        compressor: Any,
        obs_threshold_chars: int = 4000,
        hist_threshold_chars: int = 16000,
        keep_recent_turns: int = 2,
        max_input_chars: int = 240_000,
        per_result_char_cap: int = 32_000,
    ) -> None:
        if type(obs_threshold_chars) is not int or obs_threshold_chars < 1:
            raise ValueError("obs_threshold_chars must be a positive integer")
        if type(hist_threshold_chars) is not int or hist_threshold_chars < 1:
            raise ValueError("hist_threshold_chars must be a positive integer")
        if type(keep_recent_turns) is not int or keep_recent_turns < 0:
            raise ValueError("keep_recent_turns must be a non-negative integer")
        if type(max_input_chars) is not int or max_input_chars < 1000:
            raise ValueError("max_input_chars must be >= 1000")
        if type(per_result_char_cap) is not int or per_result_char_cap < 1:
            raise ValueError("per_result_char_cap must be a positive integer")

        self.task = task
        self.compressor = compressor
        self.obs_threshold_chars = obs_threshold_chars
        self.hist_threshold_chars = hist_threshold_chars
        self.keep_recent_turns = keep_recent_turns
        self.max_input_chars = max_input_chars
        self.per_result_char_cap = per_result_char_cap

        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self.obs_cache: dict[tuple[int, str], str] = {}
        self.history_summary: str = ""
        self.covered_turns: int = 0
        self._projection_states: dict[
            int, tuple[str, int, dict[tuple[int, str], str]]
        ] = {}

        self.obs_compression_count: int = 0
        self.hist_compression_count: int = 0
        self.rejected_count: int = 0
        self.rejection_counts: dict[str, int] = {key: 0 for key in COMEM_REJECTION_KEYS}
        self.memory_prompt_tokens: int = 0
        self.memory_completion_tokens: int = 0
        self.max_memory_prompt_tokens: int = 0
        self.memory_latency_ms_total: int = 0
        self.memory_failures: list[dict[str, Any]] = []

    @staticmethod
    def _is_accepted(
        finish_reason: Any,
        text: str,
        *,
        prev_text: str | None = None,
        orig_len: int | None = None,
    ) -> tuple[str | None, str | None]:
        """Validate compressor output; return ``(reason, bucket)`` or ``(None, None)``."""
        if finish_reason is None:
            return "missing_finish_reason", "missing_finish_reason"
        if finish_reason != "stop":
            if finish_reason in _INCOMPLETE_SUMMARY_REASONS:
                return _INCOMPLETE_SUMMARY_REASONS[finish_reason], finish_reason
            return "unknown_finish_reason", "unknown_finish_reason"
        if not isinstance(text, str) or not text.strip():
            return "empty_summary", "empty_summary"
        if prev_text is not None and text == prev_text:
            return "unchanged_summary", "unchanged_summary"
        if orig_len is not None and len(text) >= orig_len:
            return "ineffective_compression", "ineffective_compression"
        return None, None

    def _record_usage(self, result: dict[str, Any]) -> tuple[int, int, int]:
        p_tok = int(result.get("prompt_tokens", 0) or 0)
        c_tok = int(result.get("completion_tokens", 0) or 0)
        lat_ms = int(result.get("latency_ms", 0) or 0)
        self.memory_prompt_tokens += p_tok
        self.memory_completion_tokens += c_tok
        self.max_memory_prompt_tokens = max(self.max_memory_prompt_tokens, p_tok)
        self.memory_latency_ms_total += lat_ms
        return p_tok, c_tok, lat_ms

    def _record_rejection(self, bucket: str) -> None:
        self.rejected_count += 1
        self.rejection_counts[bucket] = self.rejection_counts.get(bucket, 0) + 1

    @staticmethod
    def _format_summary_block(summary: str, covered_turns: int) -> str:
        return (
            f'<acon_compressed_history covered_steps="1..{covered_turns}">\n'
            f"{summary}\n"
            f"</acon_compressed_history>"
        )

    def _render_context(self) -> str:
        if not self.history_summary or self.covered_turns <= 0:
            return ""
        return self._format_summary_block(self.history_summary, self.covered_turns)

    def _effective_results(
        self, turn_idx: int, results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        effective: list[dict[str, Any]] = []
        for result in results:
            call_id = result.get("tool_call_id")
            if isinstance(call_id, str) and (turn_idx, call_id) in self.obs_cache:
                updated = dict(result)
                updated["content"] = self.obs_cache[(turn_idx, call_id)]
                effective.append(updated)
            else:
                effective.append(result)
        return effective

    def _format_cached_turn(
        self, turn_idx: int, *, per_result_char_cap: int | None = None,
    ) -> str:
        transition = self.transitions[turn_idx]
        cap = self.per_result_char_cap if per_result_char_cap is None else per_result_char_cap
        text, _ = _format_turn(
            transition["step"],
            transition["action"],
            self._effective_results(turn_idx, transition["result"]),
            per_result_char_cap=cap,
        )
        return text

    def _build_recent_context(
        self, turn_idx: int, assistant: dict[str, Any], target_call_id: str | None,
    ) -> str:
        blocks = [
            self._format_cached_turn(idx, per_result_char_cap=min(self.per_result_char_cap, 2000))
            for idx in range(max(0, turn_idx - 2), turn_idx)
        ]
        action_lines = [f"[Current Step {turn_idx + 1}]"]
        thought = assistant.get("reasoning_content") or assistant.get("reasoning") or ""
        content = assistant.get("content") or ""
        if thought or content:
            joined = "\n\n".join(
                part if isinstance(part, str) else json.dumps(part, ensure_ascii=False, sort_keys=True)
                for part in (thought, content) if part
            )
            clipped, _ = _clip_text(joined, 1500)
            action_lines.append(f"THOUGHT:\n{clipped}")
        for call in assistant.get("tool_calls", []):
            if target_call_id is None or (isinstance(call, dict) and call.get("id") == target_call_id):
                serialized = json.dumps(call, ensure_ascii=False, sort_keys=True)
                clipped, _ = _clip_text(serialized, 1500)
                action_lines.append(f"ACTION:\n{clipped}")
        blocks.append("\n".join(action_lines))
        recent, _ = _clip_text("\n\n".join(blocks), min(6000, self.max_input_chars // 4))
        return recent

    def _compressible_history_chars(self, target_cover: int) -> int:
        return sum(
            len(self._format_cached_turn(idx))
            for idx in range(self.covered_turns, target_cover)
        )

    def _serialize_history(self, target_cover: int) -> str:
        header = (
            f"Previous Compressed History (covering steps 1..{self.covered_turns}):\n"
            f"{self.history_summary}\n"
            if self.history_summary and self.covered_turns > 0
            else ""
        )
        body = "\n\n".join(
            self._format_cached_turn(idx)
            for idx in range(self.covered_turns, target_cover)
        )
        full = f"{header}\n{body}" if header else body
        if len(full) <= self.max_input_chars:
            return full
        if header and len(header) >= self.max_input_chars // 2:
            header, _ = _clip_text(header, self.max_input_chars // 2)
        budget = max(1, self.max_input_chars - len(header) - (1 if header else 0))
        trimmed_body, _ = _clip_text(body, budget)
        return f"{header}\n{trimmed_body}" if header else trimmed_body

    @staticmethod
    def _tool_name_map(assistant: dict[str, Any]) -> dict[str, str]:
        names: dict[str, str] = {}
        for call in assistant.get("tool_calls", []):
            if not isinstance(call, dict):
                continue
            cid = call.get("id")
            fn = call.get("function")
            name = fn.get("name") if isinstance(fn, dict) else call.get("name")
            if isinstance(cid, str) and isinstance(name, str) and name.strip():
                names[cid] = name
        return names

    def _compress_turn_observations(
        self,
        *,
        turn_idx: int,
        assistant: dict[str, Any],
        results: list[dict[str, Any]],
        sequence: int,
        memory_events: list[dict[str, Any]],
    ) -> None:
        tool_names = self._tool_name_map(assistant)
        for result in results:
            call_id = result.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                continue
            raw_content = result.get("content", "")
            raw_obs = (
                raw_content if isinstance(raw_content, str)
                else json.dumps(raw_content, ensure_ascii=False, sort_keys=True)
            )
            if len(raw_obs) <= self.obs_threshold_chars:
                continue
            tool_name = tool_names.get(call_id, "tool")
            recent_context = self._build_recent_context(turn_idx, assistant, call_id)
            obs_budget = max(1000, self.max_input_chars - len(recent_context) - 4000)
            obs_input, _ = _clip_text(raw_obs, obs_budget)
            try:
                comp_res = self.compressor.compress_observation(
                    task_goal=self.task.instruction,
                    recent_context=recent_context,
                    tool_name=tool_name,
                    observation=obs_input,
                )
                compressed = comp_res.get("summary", "")
                finish_reason = comp_res.get("finish_reason")
                p_tok, c_tok, lat_ms = self._record_usage(comp_res)
            except Exception as exc:
                self.memory_failures.append({
                    "step": len(self.transitions),
                    "component": "observation",
                    "error_type": type(exc).__name__,
                })
                memory_events.append({
                    "event": "memory_event",
                    "method": "acon",
                    "component": "observation",
                    "execution_mode": "synchronous",
                    "sequence": sequence,
                    "task_id": self.task.task_id,
                    "step": len(self.transitions),
                    "turn_index": turn_idx,
                    "tool_call_id": call_id,
                    "tool_name": tool_name,
                    "raw_chars": len(raw_obs),
                    "model": getattr(self.compressor, "model", None),
                    "error_type": type(exc).__name__,
                    "rejection_reason": f"exception:{type(exc).__name__}",
                })
                continue

            rejection_reason, rejection_bucket = self._is_accepted(
                finish_reason, compressed, orig_len=len(raw_obs),
            )
            if rejection_reason is None:
                self.obs_cache[(turn_idx, call_id)] = (
                    f"[ACON compressed observation ({len(raw_obs)} -> {len(compressed)} chars)]\n"
                    f"{compressed}"
                )
                self.obs_compression_count += 1
            else:
                assert rejection_bucket is not None
                self._record_rejection(rejection_bucket)

            memory_events.append({
                "event": "memory_event",
                "method": "acon",
                "component": "observation",
                "execution_mode": "synchronous",
                "sequence": sequence,
                "task_id": self.task.task_id,
                "step": len(self.transitions),
                "turn_index": turn_idx,
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "raw_chars": len(raw_obs),
                "compressed_chars": len(compressed) if rejection_reason is None else None,
                "model": getattr(self.compressor, "model", None),
                "finish_reason": finish_reason,
                "rejection_reason": rejection_reason,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "latency_ms": lat_ms,
            })

    def _maybe_compress_history(
        self, *, sequence: int, memory_events: list[dict[str, Any]],
    ) -> None:
        target_cover = len(self.transitions) - self.keep_recent_turns
        if target_cover <= self.covered_turns:
            return
        active_chars = self._compressible_history_chars(target_cover)
        if active_chars <= self.hist_threshold_chars:
            return
        conversation = self._serialize_history(target_cover)
        try:
            comp_res = self.compressor.compress_history(
                task_goal=self.task.instruction,
                conversation=conversation,
            )
            summary = comp_res.get("summary", "")
            finish_reason = comp_res.get("finish_reason")
            p_tok, c_tok, lat_ms = self._record_usage(comp_res)
        except Exception as exc:
            self.memory_failures.append({
                "step": len(self.transitions),
                "component": "history",
                "error_type": type(exc).__name__,
            })
            memory_events.append({
                "event": "memory_event",
                "method": "acon",
                "component": "history",
                "execution_mode": "synchronous",
                "sequence": sequence,
                "task_id": self.task.task_id,
                "step": len(self.transitions),
                "covered_turns": self.covered_turns,
                "target_covered_turns": target_cover,
                "active_chars": active_chars,
                "model": getattr(self.compressor, "model", None),
                "error_type": type(exc).__name__,
                "rejection_reason": f"exception:{type(exc).__name__}",
            })
            return

        rejection_reason, rejection_bucket = self._is_accepted(
            finish_reason, summary, prev_text=self.history_summary or None,
        )
        if rejection_reason is None:
            self.history_summary = summary
            self.covered_turns = target_cover
            self.hist_compression_count += 1
        else:
            assert rejection_bucket is not None
            self._record_rejection(rejection_bucket)

        memory_events.append({
            "event": "memory_event",
            "method": "acon",
            "component": "history",
            "execution_mode": "synchronous",
            "sequence": sequence,
            "task_id": self.task.task_id,
            "step": len(self.transitions),
            "covered_turns": self.covered_turns,
            "target_covered_turns": target_cover,
            "active_chars": active_chars,
            "model": getattr(self.compressor, "model", None),
            "summary": summary,
            "finish_reason": finish_reason,
            "rejection_reason": rejection_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "latency_ms": lat_ms,
        })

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

        candidate = hashes[len(self.transitions):]
        confirmed = 0
        for old, new in zip(self.pending_hashes, candidate):
            if old != new:
                break
            confirmed += 1
        first_confirmed = len(self.transitions)
        memory_events: list[dict[str, Any]] = []

        for index in range(first_confirmed, first_confirmed + confirmed):
            start, end = spans[index]
            assistant, results = messages[start], messages[start + 1:end]
            turn_idx = len(self.transitions)
            self.transitions.append({
                "step": index + 1,
                "action": deepcopy(assistant),
                "result": deepcopy(results),
            })
            self.turn_hashes.append(hashes[index])

            self._compress_turn_observations(
                turn_idx=turn_idx,
                assistant=assistant,
                results=results,
                sequence=sequence,
                memory_events=memory_events,
            )
            self._maybe_compress_history(
                sequence=sequence,
                memory_events=memory_events,
            )

        self.pending_hashes = candidate[confirmed:]
        self._projection_states[sequence] = (
            self.history_summary,
            self.covered_turns,
            dict(self.obs_cache),
        )
        for event in memory_events:
            append_trajectory_event(event)
        return MemoryUpdate(
            context=self._render_context(),
            cursor=str(len(self.transitions)),
            covered_turns=self.covered_turns,
        )

    def close(self, identity: TrialIdentity) -> None:
        return None

    def project_request(
        self, request_body: dict[str, Any], *, sequence: int | None = None,
    ) -> dict[str, Any]:
        """Rewrite Actor messages with compressed history and cached observation replacements."""
        projected = deepcopy(request_body)
        messages = projected.get("messages")
        history_summary, covered_turns, obs_cache = (
            (self.history_summary, self.covered_turns, self.obs_cache)
            if sequence is None else self._projection_states[sequence]
        )
        if not isinstance(messages, list) or not messages:
            return projected
        spans = completed_tool_turns(messages)
        if not spans:
            return projected
        if covered_turns > len(spans):
            raise ValueError("ACON covered_turns exceeds completed tool history")

        first_turn_start = spans[0][0]
        static_prefix = messages[:first_turn_start]
        has_history = bool(history_summary and covered_turns > 0)
        removed = (
            {idx for start, end in spans[:covered_turns] for idx in range(start, end)}
            if has_history else set()
        )
        msg_to_turn = {
            msg_idx: turn_idx
            for turn_idx in range(covered_turns if has_history else 0, len(spans))
            for msg_idx in range(*spans[turn_idx])
        }

        tail: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages[first_turn_start:], start=first_turn_start):
            if idx in removed:
                continue
            if idx in msg_to_turn and isinstance(msg, dict) and msg.get("role") == "tool":
                call_id = msg.get("tool_call_id")
                if isinstance(call_id, str):
                    cached = obs_cache.get((msg_to_turn[idx], call_id))
                    if cached is not None:
                        msg["content"] = cached
            tail.append(msg)

        inserted = (
            [{
                "role": "user",
                "content": self._format_summary_block(history_summary, covered_turns),
            }]
            if has_history else []
        )
        projected["messages"] = static_prefix + inserted + tail
        return projected

    @staticmethod
    def projection_changed(original: dict[str, Any], projected: dict[str, Any]) -> bool:
        return projected.get("messages") != original.get("messages")

    def metrics(self) -> dict[str, Any]:
        return {
            "baseline": "acon",
            "execution_mode": "synchronous",
            "projection_policy": "acon_obs_and_history_compression",
            "obs_threshold_chars": self.obs_threshold_chars,
            "hist_threshold_chars": self.hist_threshold_chars,
            "keep_recent_turns": self.keep_recent_turns,
            "completed_steps": len(self.transitions),
            "obs_compression_count": self.obs_compression_count,
            "hist_compression_count": self.hist_compression_count,
            "compression_count": self.obs_compression_count + self.hist_compression_count,
            "rejected_count": self.rejected_count,
            "rejection_counts": dict(self.rejection_counts),
            "covered_turns": self.covered_turns,
            "summary_chars": len(self.history_summary),
            "memory_prompt_tokens": self.memory_prompt_tokens,
            "memory_completion_tokens": self.memory_completion_tokens,
            "max_memory_prompt_tokens": self.max_memory_prompt_tokens,
            "memory_latency_ms_total": self.memory_latency_ms_total,
            "memory_failure_count": len(self.memory_failures),
            "memory_failure_types": sorted({
                item["error_type"]
                for item in self.memory_failures
                if isinstance(item.get("error_type"), str)
            }),
            "memory_model": getattr(self.compressor, "model", None),
        }
