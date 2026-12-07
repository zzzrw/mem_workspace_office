"""ACM (Agentic Context Management for Long Horizon Tasks) baseline adapter.

Implements the train-free agentic context management baseline (CMU & Meta,
arXiv:2607.23809) for WorkBuddy Office:
- Two strict virtual tools (`manage_context`, `query_memory`) appended
  deterministically to the upstream tool list.
- Agent-initiated lossless archival of confirmed CBC tool-turn prefixes into
  structured `[summary_id: N]` summaries plus raw-turn archive storage.
- On-demand verbatim retrieval from prior archives via `query_memory`.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_REPETITION_DETECTION,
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


ACM_TOOL_NAMES = frozenset({"manage_context", "query_memory"})

ACM_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "manage_context",
            "description": (
                "Archive and compress completed working history since the last manage_context call. "
                "Call this alone (without workspace tools) when conversation history has accumulated "
                "multiple completed steps, bulky outputs, or exploration dead ends. Raw turns are saved "
                "losslessly to external memory and replaced with a structured summary prefixed by [summary_id: N]."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_memory",
            "description": (
                "Retrieve exact verbatim facts, numbers, paths, or outputs from a previously archived "
                "memory block. Only call this after manage_context has produced at least one [summary_id: N]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary_id": {
                        "type": "integer",
                        "description": "The integer summary_id N from a prior [summary_id: N] block.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Specific question, file path, metric, or detail to extract from the archived raw turns.",
                    },
                },
                "required": ["summary_id", "query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]

_ACM_GUIDANCE_MARKER = "[ACM Memory Tools]"
_ACM_SYSTEM_GUIDANCE = (
    f"{_ACM_GUIDANCE_MARKER}\n"
    "You have two memory-management tools in addition to workspace tools:\n"
    "- `manage_context()`: Archives completed earlier steps losslessly to external memory and "
    "replaces them in your working context with a compact structured summary tagged `[summary_id: N]`. "
    "Use it when completed steps or verbose outputs begin crowding your context.\n"
    "- `query_memory(summary_id, query)`: Retrieves exact verbatim paths, numbers, schemas, or "
    "tool outputs from an archived `[summary_id: N]` block. Only call `query_memory` after "
    "`manage_context` has created at least one `[summary_id: N]`.\n"
    "When managing context, call `manage_context` or `query_memory` alone (without workspace tools "
    "in the same turn)."
)

_ACM_FORCE_NO_VIRTUAL_MSG = (
    "Virtual memory-tool budget for this step is reached. Your next response MUST either call a "
    "workspace tool (`Read`, `Write`, `Edit`, `Bash`, `Glob`, `Grep`) or provide the final answer. "
    "Do NOT call `manage_context` or `query_memory` on this turn."
)

_ACM_SUMMARIZE_PROMPT = (
    "You are compacting steps {start_step}..{end_step} into archive [summary_id: {summary_id}] "
    "for an autonomous Office agent.\n\n"
    "Task goal:\n{task_goal}\n\n"
    "Archived raw turns (steps {start_step}..{end_step}):\n{conversation}\n\n"
    "Write concise factual bullets organized under these headings (omit empty sections):\n"
    "- Progress\n"
    "- Artifacts\n"
    "- Verified checks\n"
    "- Numbers/Counts\n"
    "- Errors/Constraints\n\n"
    "Preserve exact file paths, key counts/totals, verified check outcomes, and note what "
    "granular details (e.g. raw rows, logs, schemas, or full outputs) are stored in this archive "
    "and can be retrieved later via `query_memory(summary_id={summary_id}, query=...)`. "
    "State only facts directly observed in the turns above and do not recommend future actions."
)

_ACM_QUERY_PROMPT = (
    "Answer the following query strictly using ONLY the raw archived turns for "
    "[summary_id: {summary_id}]. Return exact paths, numbers, schemas, and verbatim quotes "
    "relevant to the query. If the requested detail is not present in this archive, state that "
    "clearly without guessing.\n\n"
    "Task goal:\n{task_goal}\n\n"
    "Query: {query}\n\n"
    "Archived raw turns ([summary_id: {summary_id}]):\n{archived_text}"
)


class ACMContextLLM:
    """OpenAI-compatible helper LLM for ACM archive summarization and querying."""

    def __init__(
        self,
        http: JsonHttpClient,
        model: str,
        *,
        max_output_tokens: int = 2048,
        repetition_detection: bool = False,
        disable_thinking: bool = True,
        temperature: float = 0.0,
        api_path: str = "v1/chat/completions",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("ACMContextLLM model must be a non-empty string")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.http = http
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.repetition_detection = bool(repetition_detection)
        self.disable_thinking = bool(disable_thinking)
        self.temperature = float(temperature)
        self.api_path = api_path

    def _chat(self, prompt: str) -> dict[str, Any]:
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
            raise RuntimeError("ACMContextLLM returned invalid choices payload")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("ACMContextLLM returned invalid message payload")
        finish_reason = choices[0].get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise RuntimeError("ACMContextLLM returned an invalid finish reason")
        content = message.get("content")
        text = _sanitize_summary_tail(content) if isinstance(content, str) else ""
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return {
            "text": text,
            "latency_ms": latency_ms,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "finish_reason": finish_reason,
        }

    def summarize_archive(
        self,
        *,
        task_goal: str,
        summary_id: int,
        start_step: int,
        end_step: int,
        conversation: str,
    ) -> dict[str, Any]:
        """Summarize steps start_step..end_step into structured factual bullets."""
        prompt = _ACM_SUMMARIZE_PROMPT.format(
            task_goal=task_goal,
            summary_id=summary_id,
            start_step=start_step,
            end_step=end_step,
            conversation=conversation,
        )
        return self._chat(prompt)

    def query_archive(
        self,
        *,
        task_goal: str,
        summary_id: int,
        query: str,
        archived_text: str,
    ) -> dict[str, Any]:
        """Retrieve exact verbatim facts from one raw archive block."""
        prompt = _ACM_QUERY_PROMPT.format(
            task_goal=task_goal,
            summary_id=summary_id,
            query=query,
            archived_text=archived_text,
        )
        return self._chat(prompt)


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class OfficeACMCore:
    """Synchronous ACM (Agentic Context Management) adapter for WorkBuddy Office."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        context_llm: Any,
        archive_dir: Path | str | None = None,
        soft_hint_turns: int = 6,
        keep_recent_turns: int = 0,
        max_virtual_rounds: int = 4,
        max_input_chars: int = 240_000,
        per_result_char_cap: int = 32_000,
    ) -> None:
        if type(soft_hint_turns) is not int or soft_hint_turns < 0:
            raise ValueError("ACM soft_hint_turns must be a non-negative integer")
        if type(keep_recent_turns) is not int or keep_recent_turns < 0:
            raise ValueError("ACM keep_recent_turns must be a non-negative integer")
        if type(max_virtual_rounds) is not int or max_virtual_rounds < 1:
            raise ValueError("ACM max_virtual_rounds must be a positive integer")
        if type(max_input_chars) is not int or max_input_chars < 1000:
            raise ValueError("ACM max_input_chars must be >= 1000")
        if type(per_result_char_cap) is not int or per_result_char_cap < 1:
            raise ValueError("ACM per_result_char_cap must be a positive integer")

        self.task = task
        self.context_llm = context_llm
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        self.soft_hint_turns = soft_hint_turns
        self.keep_recent_turns = keep_recent_turns
        self.max_virtual_rounds = max_virtual_rounds
        self.max_input_chars = max_input_chars
        self.per_result_char_cap = per_result_char_cap

        self.transitions: list[dict[str, Any]] = []
        self.turn_hashes: list[str] = []
        self.pending_hashes: list[str] = []
        self.archives: dict[int, dict[str, Any]] = {}
        self.archive_order: list[int] = []
        self.covered_turns: int = 0
        self.active_retrievals: list[dict[str, Any]] = []
        self._turn_virtual_feedback: dict[int, list[str]] = {}
        self._projection_states: dict[
            int, tuple[list[dict[str, Any]], int, list[dict[str, Any]]]
        ] = {}

        self.manage_context_count: int = 0
        self.query_memory_count: int = 0
        self.compression_count: int = 0
        self.rejected_count: int = 0
        self.memory_prompt_tokens: int = 0
        self.memory_completion_tokens: int = 0
        self.max_memory_prompt_tokens: int = 0
        self.memory_latency_ms_total: int = 0
        self.memory_failures: list[dict[str, Any]] = []

    def _summaries_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "summary_id": sid,
                "start_step": self.archives[sid]["start_step"],
                "end_step": self.archives[sid]["end_step"],
                "summary": self.archives[sid]["summary"],
            }
            for sid in self.archive_order
        ]

    @staticmethod
    def _render_summaries(summaries: list[dict[str, Any]]) -> str:
        return "\n\n".join(
            f"[summary_id: {item['summary_id']}] (steps {item['start_step']}..{item['end_step']})\n"
            f"{item['summary']}"
            for item in summaries
        )

    def _render_context(self) -> str:
        if not self.archive_order:
            return ""
        return self._render_summaries(self._summaries_snapshot())

    @staticmethod
    def _format_retrieval_line(item: dict[str, Any]) -> str:
        return f"[query_memory summary_id={item['summary_id']} query={item['query']!r}]\n{item['result']}"

    def _record_llm_usage(self, result: dict[str, Any]) -> tuple[int, int, int]:
        p_tok = int(result.get("prompt_tokens", 0) or 0)
        c_tok = int(result.get("completion_tokens", 0) or 0)
        lat_ms = int(result.get("latency_ms", 0) or 0)
        self.memory_prompt_tokens += p_tok
        self.memory_completion_tokens += c_tok
        self.max_memory_prompt_tokens = max(self.max_memory_prompt_tokens, p_tok)
        self.memory_latency_ms_total += lat_ms
        return p_tok, c_tok, lat_ms

    def observe(
        self,
        identity: TrialIdentity,
        request_body: dict[str, Any],
        *,
        request_hash: str,
        sequence: int,
        previous_context: str,
    ) -> MemoryUpdate:
        """Observe one incoming CBC request and admit confirmed completed tool turns."""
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

        # Admit only CBC-confirmed completed turns so interim parallel batches stay uncommitted.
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

        self._projection_states[sequence] = (
            self._summaries_snapshot(),
            self.covered_turns,
            deepcopy(self.active_retrievals),
        )
        return MemoryUpdate(
            context=self._render_context(),
            cursor=str(len(self.transitions)),
            covered_turns=self.covered_turns,
        )

    def augment_upstream_request(
        self,
        upstream: dict[str, Any],
        *,
        force_no_virtual: bool = False,
    ) -> None:
        """Attach deterministic ACM strict tools and guidance to an upstream request."""
        tools = upstream.get("tools")
        if not isinstance(tools, list):
            tools = []
            upstream["tools"] = tools
        existing_names = {
            tool.get("function", {}).get("name")
            for tool in tools
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
        }
        for tool in ACM_TOOLS:
            tool_name = tool["function"]["name"]
            if tool_name not in existing_names:
                tools.append(deepcopy(tool))
                existing_names.add(tool_name)

        messages = upstream.get("messages")
        if not isinstance(messages, list):
            messages = []
            upstream["messages"] = messages
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
            if _ACM_GUIDANCE_MARKER not in messages[0]["content"]:
                messages[0]["content"] = messages[0]["content"] + "\n\n" + _ACM_SYSTEM_GUIDANCE
        else:
            messages.insert(0, {"role": "system", "content": _ACM_SYSTEM_GUIDANCE})

        archivable = max(0, len(self.transitions) - self.keep_recent_turns - self.covered_turns)
        if self.soft_hint_turns > 0 and archivable >= self.soft_hint_turns and not force_no_virtual:
            messages.append({
                "role": "user",
                "content": (
                    f"[Context Management Checkpoint] {archivable} archivable completed tool turns have accumulated "
                    "since the last archive. If you still have substantial work remaining, call `manage_context` "
                    "alone NOW before your next workspace tool call to compact and archive older turns (raw turns "
                    "are saved losslessly and remain searchable via `query_memory`). If you are ready to give your "
                    "final answer now, finish directly without archiving."
                ),
            })
        if force_no_virtual:
            messages.append({"role": "user", "content": _ACM_FORCE_NO_VIRTUAL_MSG})

    def extract_virtual_tool_calls(
        self,
        assistant_msg: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Partition assistant tool_calls into `(virtual_calls, cbc_calls)`."""
        virtual_calls: list[dict[str, Any]] = []
        cbc_calls: list[dict[str, Any]] = []
        for call in assistant_msg.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if name in ACM_TOOL_NAMES:
                virtual_calls.append(call)
            else:
                cbc_calls.append(call)
        return virtual_calls, cbc_calls

    def _execute_manage_context(
        self,
        *,
        spans: list[tuple[int, int]],
        sequence: int,
    ) -> tuple[str, dict[str, Any]]:
        target_cover = max(
            self.covered_turns,
            min(len(self.transitions), len(spans)) - self.keep_recent_turns,
        )
        if target_cover <= self.covered_turns:
            msg = "No new completed tool turns to archive since the last manage_context call."
            return msg, {"tool": "manage_context", "status": "noop", "message": msg}

        summary_id = len(self.archives) + 1
        start_step = self.covered_turns + 1
        end_step = target_cover
        turns_slice = self.transitions[self.covered_turns:target_cover]
        formatted_turns = [
            _format_turn(
                t["step"],
                t["action"],
                t["result"],
                per_result_char_cap=self.per_result_char_cap,
            )[0]
            for t in turns_slice
        ]
        archived_text = "\n\n".join(formatted_turns)
        conv_input = archived_text
        if len(conv_input) > self.max_input_chars:
            conv_input, _ = _clip_text(conv_input, self.max_input_chars)

        try:
            result = self.context_llm.summarize_archive(
                task_goal=self.task.instruction,
                summary_id=summary_id,
                start_step=start_step,
                end_step=end_step,
                conversation=conv_input,
            )
        except Exception as exc:
            self.memory_failures.append({
                "sequence": sequence,
                "tool": "manage_context",
                "summary_id": summary_id,
                "error_type": type(exc).__name__,
            })
            self.rejected_count += 1
            msg = f"manage_context failed ({type(exc).__name__}); retained all raw turns."
            return msg, {"tool": "manage_context", "status": "error", "message": msg}

        p_tok, c_tok, lat_ms = self._record_llm_usage(result)
        finish_reason = result.get("finish_reason")
        raw_text = result.get("text")
        summary_text = raw_text.strip() if isinstance(raw_text, str) else ""
        if finish_reason != "stop" or not summary_text:
            self.rejected_count += 1
            msg = f"manage_context rejected (finish_reason={finish_reason!r}); retained all raw turns."
            return msg, {"tool": "manage_context", "status": "rejected", "message": msg}

        self.archives[summary_id] = {
            "summary_id": summary_id,
            "start_step": start_step,
            "end_step": end_step,
            "covered_turns": target_cover,
            "archived_text": archived_text,
            "summary": summary_text,
            "created_at_sequence": sequence,
        }
        self.archive_order.append(summary_id)
        if self.archive_dir is not None:
            _atomic_write_json(
                self.archive_dir / f"summary_{summary_id}.json",
                {
                    "summary_id": summary_id,
                    "start_step": start_step,
                    "end_step": end_step,
                    "turns": deepcopy(turns_slice),
                    "archived_text": archived_text,
                    "summary": summary_text,
                },
            )
        self.covered_turns = target_cover
        self.manage_context_count += 1
        self.compression_count += 1
        self.active_retrievals.clear()

        msg = f"Archived steps {start_step}..{end_step} into [summary_id: {summary_id}]."
        append_trajectory_event({
            "event": "memory_event",
            "method": "acm",
            "tool": "manage_context",
            "execution_mode": "synchronous",
            "sequence": sequence,
            "task_id": self.task.task_id,
            "summary_id": summary_id,
            "start_step": start_step,
            "end_step": end_step,
            "covered_turns": self.covered_turns,
            "summary": summary_text,
            "finish_reason": finish_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "latency_ms": lat_ms,
            "model": getattr(self.context_llm, "model", None),
        })
        return msg, {
            "tool": "manage_context",
            "status": "ok",
            "summary_id": summary_id,
            "message": msg,
        }

    def _execute_query_memory(
        self,
        *,
        call: dict[str, Any],
        sequence: int,
    ) -> tuple[str, dict[str, Any]]:
        fn = call.get("function") if isinstance(call, dict) else {}
        raw_args = fn.get("arguments") if isinstance(fn, dict) else None
        args: Any = None
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except (TypeError, ValueError):
                args = None

        valid_ids = ", ".join(str(sid) for sid in self.archive_order) or "none"
        summary_id = args.get("summary_id") if isinstance(args, dict) else None
        query = args.get("query") if isinstance(args, dict) else None
        if type(summary_id) is not int or not isinstance(query, str) or not query.strip():
            self.rejected_count += 1
            msg = (
                "Invalid query_memory arguments; expected integer summary_id and non-empty query. "
                f"Available summary_id(s): {valid_ids}."
            )
            return msg, {"tool": "query_memory", "status": "invalid_args", "message": msg}

        if summary_id not in self.archives:
            self.rejected_count += 1
            msg = f"summary_id={summary_id} does not exist. Available summary_id(s): {valid_ids}."
            return msg, {"tool": "query_memory", "status": "missing_summary", "message": msg}

        clean_query = query.strip()
        archived_input = self.archives[summary_id]["archived_text"]
        if len(archived_input) > self.max_input_chars:
            archived_input, _ = _clip_text(archived_input, self.max_input_chars)

        try:
            result = self.context_llm.query_archive(
                task_goal=self.task.instruction,
                summary_id=summary_id,
                query=clean_query,
                archived_text=archived_input,
            )
        except Exception as exc:
            self.memory_failures.append({
                "sequence": sequence,
                "tool": "query_memory",
                "summary_id": summary_id,
                "error_type": type(exc).__name__,
            })
            self.rejected_count += 1
            msg = f"query_memory failed ({type(exc).__name__}) for summary_id={summary_id}."
            return msg, {"tool": "query_memory", "status": "error", "message": msg}

        p_tok, c_tok, lat_ms = self._record_llm_usage(result)
        finish_reason = result.get("finish_reason")
        raw_text = result.get("text")
        answer = raw_text.strip() if isinstance(raw_text, str) else ""
        if finish_reason != "stop" or not answer:
            self.rejected_count += 1
            msg = f"query_memory rejected (finish_reason={finish_reason!r}) for summary_id={summary_id}."
            return msg, {"tool": "query_memory", "status": "rejected", "message": msg}

        self.query_memory_count += 1
        retrieval = {"summary_id": summary_id, "query": clean_query, "result": answer}
        self.active_retrievals.append(retrieval)
        if len(self.active_retrievals) > 5:
            del self.active_retrievals[:-5]

        msg = self._format_retrieval_line(retrieval)
        append_trajectory_event({
            "event": "memory_event",
            "method": "acm",
            "tool": "query_memory",
            "execution_mode": "synchronous",
            "sequence": sequence,
            "task_id": self.task.task_id,
            "summary_id": summary_id,
            "query": clean_query,
            "result": answer,
            "finish_reason": finish_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "latency_ms": lat_ms,
            "model": getattr(self.context_llm, "model", None),
        })
        return msg, {
            "tool": "query_memory",
            "status": "ok",
            "summary_id": summary_id,
            "message": msg,
        }

    def execute_virtual_tool_calls(
        self,
        virtual_calls: list[dict[str, Any]],
        original_messages: list[dict[str, Any]],
        *,
        sequence: int,
    ) -> list[dict[str, Any]]:
        """Execute virtual ACM tool calls and record per-sequence feedback."""
        spans = completed_tool_turns(original_messages)
        feedback_lines = self._turn_virtual_feedback.setdefault(sequence, [])
        records: list[dict[str, Any]] = []
        for call in virtual_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if name == "manage_context":
                line, record = self._execute_manage_context(spans=spans, sequence=sequence)
            elif name == "query_memory":
                line, record = self._execute_query_memory(call=call, sequence=sequence)
            else:
                self.rejected_count += 1
                line = f"Unsupported virtual memory tool: {name!r}."
                record = {"tool": str(name), "status": "error", "message": line}
            feedback_lines.append(line)
            records.append(record)

        self._projection_states[sequence] = (
            self._summaries_snapshot(),
            self.covered_turns,
            deepcopy(self.active_retrievals),
        )
        return records

    def project_request(
        self,
        request_body: dict[str, Any],
        *,
        sequence: int | None = None,
    ) -> dict[str, Any]:
        """Rewrite Actor messages with archived summaries and active retrieval/feedback."""
        projected = deepcopy(request_body)
        messages = projected.get("messages")
        if not isinstance(messages, list) or not messages:
            return projected

        if sequence is None:
            summaries_snapshot = self._summaries_snapshot()
            covered_turns = self.covered_turns
            retrievals_snapshot = deepcopy(self.active_retrievals)
            turn_feedback: list[str] = []
        else:
            summaries_snapshot, covered_turns, retrievals_snapshot = self._projection_states[sequence]
            turn_feedback = list(self._turn_virtual_feedback.get(sequence, []))

        spans = completed_tool_turns(messages)
        if covered_turns > len(spans):
            raise ValueError("ACM covered_turns exceeds completed tool history")

        if spans and covered_turns > 0 and summaries_snapshot:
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
                "content": (
                    f"<acm_memory_summaries>\n"
                    f"{self._render_summaries(summaries_snapshot)}\n"
                    f"</acm_memory_summaries>"
                ),
            }
            projected_messages = static_prefix + [summary_msg] + tail
        else:
            projected_messages = list(messages)

        turn_set = set(turn_feedback)
        combined_feedback: list[str] = []
        seen: set[str] = set()
        for item in retrievals_snapshot:
            line = self._format_retrieval_line(item)
            if line not in turn_set and line not in seen:
                seen.add(line)
                combined_feedback.append(line)
        for line in turn_feedback:
            if line not in seen:
                seen.add(line)
                combined_feedback.append(line)

        if combined_feedback:
            projected_messages.append({
                "role": "user",
                "content": (
                    "<acm_memory_feedback>\n"
                    + "\n\n".join(combined_feedback)
                    + "\n</acm_memory_feedback>"
                ),
            })

        projected["messages"] = projected_messages
        return projected

    def projection_changed(
        self,
        original: dict[str, Any],
        projected: dict[str, Any],
    ) -> bool:
        """Return True iff `project_request` modified the messages list."""
        return projected.get("messages") != original.get("messages")

    def close(self, identity: TrialIdentity) -> None:
        return None

    def metrics(self) -> dict[str, Any]:
        return {
            "baseline": "acm",
            "execution_mode": "synchronous",
            "projection_policy": "acm_agentic_virtual_tools",
            "soft_hint_turns": self.soft_hint_turns,
            "keep_recent_turns": self.keep_recent_turns,
            "max_virtual_rounds": self.max_virtual_rounds,
            "completed_steps": len(self.transitions),
            "compression_count": self.compression_count,
            "manage_context_count": self.manage_context_count,
            "query_memory_count": self.query_memory_count,
            "archive_count": len(self.archives),
            "covered_turns": self.covered_turns,
            "rejected_count": self.rejected_count,
            "memory_prompt_tokens": self.memory_prompt_tokens,
            "memory_completion_tokens": self.memory_completion_tokens,
            "max_memory_prompt_tokens": self.max_memory_prompt_tokens,
            "memory_latency_ms_total": self.memory_latency_ms_total,
            "memory_failure_count": len(self.memory_failures),
            "memory_failure_types": sorted({
                item["error_type"] for item in self.memory_failures
                if isinstance(item.get("error_type"), str)
            }),
            "memory_model": getattr(self.context_llm, "model", None),
        }
