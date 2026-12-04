"""Fail-closed DeepSeek strict-function bridge for the Office CBC harness."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
import asyncio
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from mem_demo.session_middleware import (
    MemoryUpdate,
    SessionMemoryMiddleware,
    SessionMiddlewareError,
    StrictJsonMemoryCore,
    TrialIdentity,
)
from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore
from mem_demo.benchmarks.workbuddy_office.trajectory_log import append_trajectory_event
from mem_demo.protocol import TaskSpec


ALLOWED_TOOLS = frozenset({"Read", "Write", "Edit", "Bash", "Glob", "Grep"})
OFFICE_MAX_TOKENS = 32768
ALLOWED_SCHEMA_KEYS = frozenset({
    "type", "description", "properties", "required", "additionalProperties",
    "items", "enum", "anyOf", "default", "$schema", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
    "pattern", "minItems", "maxItems",
})


class ToolArgumentsDecodeError(ValueError):
    """Safe metadata for malformed tool arguments; never stores their contents."""

    def __init__(self, *, call_index: int, function_name: str, length: int,
                 error_position: int) -> None:
        super().__init__("tool arguments were not valid JSON")
        self.audit_metadata = {"tool_call_index": call_index,
                               "tool_name": function_name,
                               "argument_length": length,
                               "json_error_position": error_position}


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict) or set(schema) - ALLOWED_SCHEMA_KEYS:
        raise ValueError("unsupported tool schema")
    result = {k: v for k, v in schema.items() if k not in {"$schema", "default"}}
    if result.get("type") == "object" or "properties" in result:
        properties = result.get("properties")
        if not isinstance(properties, dict) or result.get("additionalProperties") is not False:
            raise ValueError("unbounded tool object")
        required = result.get("required", [])
        if not isinstance(required, list) or not set(required) <= set(properties):
            raise ValueError("invalid required fields")
        result["properties"] = {
            name: strict_schema(value) if name in required else {
                "anyOf": [strict_schema(value), {"type": "null"}]
            }
            for name, value in properties.items()
        }
        result["required"] = list(properties)
    if "items" in result:
        result["items"] = strict_schema(result["items"])
    if "anyOf" in result:
        result["anyOf"] = [strict_schema(item) for item in result["anyOf"]]
    return result


def prepare_request(body: dict[str, Any], route: str, *, suite: str = "office") -> dict[str, Any]:
    if suite not in {"office", "code", "web", "sec"}:
        raise ValueError("unsupported WorkBuddy suite")
    if body.get("model") != route or body.get("tool_choice") not in (None, "auto"):
        raise ValueError("unexpected model or tool choice")
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools:
        raise ValueError("CBC tools are required")
    converted = []
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("non-function tool")
        fn = tool.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("invalid function tool")
        if suite == "office" and fn["name"] not in ALLOWED_TOOLS:
            continue
        if fn["name"] in names:
            raise ValueError("duplicate tool")
        names.add(fn["name"])
        converted.append({"type": "function", "function": {
            "name": fn["name"], "description": fn.get("description", ""),
            "parameters": strict_schema(fn.get("parameters")), "strict": True,
        }})
    if suite == "office" and names != ALLOWED_TOOLS:
        raise ValueError("CBC Office tool allowlist mismatch")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages missing")
    messages = json.loads(json.dumps(messages))
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("invalid message")
        if message.get("role") == "assistant" and message.get("reasoning"):
            message["reasoning_content"] = message.pop("reasoning")
    return {
        "model": os.environ.get("WB_OFFICE_DEEPSEEK_MODEL", "deepseek-chat"),
        "messages": messages,
        "tools": converted,
        "tool_choice": "auto",
        "thinking": {"type": "enabled"},
        "max_tokens": OFFICE_MAX_TOKENS,
        "stream": False,
    }


def strip_null_placeholders(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_null_placeholders(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_null_placeholders(v) for v in value]
    return value


def normalized_response(payload: dict[str, Any], *, allowed_tools: frozenset[str] = ALLOWED_TOOLS) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("unexpected response choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("missing assistant response")
    if choices[0].get("finish_reason") == "length":
        raise ValueError("strict completion exhausted output budget")
    if choices[0].get("finish_reason") not in {"stop", "tool_calls"}:
        raise ValueError("strict completion did not finish normally")
    for call_index, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function")
        if not isinstance(fn, dict) or fn.get("name") not in allowed_tools:
            raise ValueError("unexpected response tool")
        raw_arguments = fn.get("arguments")
        if not isinstance(raw_arguments, str):
            raise ValueError("invalid response arguments")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ToolArgumentsDecodeError(
                call_index=call_index, function_name=fn["name"],
                length=len(raw_arguments), error_position=exc.pos,
            ) from None
        if not isinstance(arguments, dict):
            raise ValueError("invalid response arguments")
        fn["arguments"] = json.dumps(strip_null_placeholders(arguments), ensure_ascii=False)
    return payload


app = FastAPI()
_MEMORY_LOCK = threading.Lock()
_MEMORY_MIDDLEWARE: SessionMemoryMiddleware | None = None
_AUDIT_LOCK = threading.Lock()


def _hg_core(identity: TrialIdentity) -> OfficeHGCore:
    """Build the per-Trial H/G adapter only with an enforced strict provider."""
    from mem_demo.clients import JsonHttpClient, OpenAICompatibleMemory, TypeSafeJev

    memory_url = os.environ.get("WB_OFFICE_MEMORY_BASE_URL", "")
    memory_model = os.environ.get("WB_OFFICE_MEMORY_MODEL", "")
    memory_key = os.environ.get("WB_OFFICE_MEMORY_API_KEY", "")
    if not all((memory_url, memory_model, memory_key)):
        raise RuntimeError("H/G strict Memory configuration is incomplete")
    is_loopback = memory_url.startswith(("http://127.0.0.1", "http://localhost"))
    memory_http = JsonHttpClient(memory_url, api_key_env="WB_OFFICE_MEMORY_API_KEY",
                                 api_key=memory_key, timeout_seconds=120, max_retries=1,
                                 allow_insecure_http=is_loopback)
    memory = OpenAICompatibleMemory(memory_http, memory_model,
                                    max_output_tokens=12288,
                                    api_format="strict_json_schema")
    if memory.api_format != "strict_json_schema":
        raise RuntimeError("H/G Memory must use provider-enforced strict schema")
    condition = os.environ.get("WB_OFFICE_CONDITION", "")
    if condition not in {"A", "B", "C"}:
        raise ValueError("H/G condition must be A, B, or C")
    jev = None
    if condition != "C":
        jev_url = os.environ.get("WB_OFFICE_JEV_BASE_URL", "")
        jev_key = os.environ.get("WB_OFFICE_JEV_API_KEY", "")
        jev_path = os.environ.get("WB_OFFICE_JEV_PATH", "")
        if not all((jev_url, jev_key, jev_path)):
            raise RuntimeError("H/G dynamic JEV configuration is incomplete")
        jev_http = JsonHttpClient(jev_url, api_key_env="WB_OFFICE_JEV_API_KEY",
                                  api_key=jev_key, timeout_seconds=120, max_retries=0)
        jev_format = os.environ.get("WB_OFFICE_JEV_API_FORMAT", "typesafe")
        jev_model = os.environ.get("WB_OFFICE_JEV_MODEL", "jev-1.14.0")
        if jev_format != "typesafe":
            raise RuntimeError("Office JEV must use the approved TypeSafe systemone contract")
        from .hg_core import RetryingOfficeJev
        jev = RetryingOfficeJev(
            TypeSafeJev(jev_http, model=jev_model, api_path=jev_path),
            max_attempts=int(os.environ.get("WB_OFFICE_JEV_MAX_ATTEMPTS", "3")),
            initial_backoff_seconds=float(
                os.environ.get("WB_OFFICE_JEV_RETRY_BACKOFF_SECONDS", "0.25")
            ),
        )
    instruction = os.environ.get("WB_OFFICE_TASK_INSTRUCTION", "")
    if not instruction:
        raise RuntimeError("H/G task instruction is missing")
    return OfficeHGCore(task=TaskSpec("workbuddy", "1.0", identity.task_id, instruction),
                        memory_client=memory, jev=jev, condition=condition,
                        fixed_step_k=int(os.environ.get("WB_OFFICE_FIXED_STEP_K", "5")))


def _comem_core(identity: TrialIdentity):
    """Build the per-Trial CoMem-style synchronous baseline adapter."""
    from mem_demo.clients import JsonHttpClient
    from .baselines.comem_core import (
        COMEM_DEFAULT_MAX_OUTPUT_TOKENS,
        OfficeCoMemCore,
        OpenAICompatibleSummarizer,
    )

    memory_url = os.environ.get("WB_OFFICE_MEMORY_BASE_URL", "")
    memory_model = os.environ.get("WB_OFFICE_MEMORY_MODEL", "")
    memory_key = os.environ.get("WB_OFFICE_MEMORY_API_KEY", "")
    if not all((memory_url, memory_model, memory_key)):
        raise RuntimeError("CoMem Memory configuration is incomplete")
    instruction = os.environ.get("WB_OFFICE_TASK_INSTRUCTION", "")
    if not instruction:
        raise RuntimeError("CoMem task instruction is missing")
    is_loopback = memory_url.startswith(("http://127.0.0.1", "http://localhost"))
    # Each trial submits to the shared vLLM scheduler. Allow time for both
    # scheduler queueing and decoding a long summary.
    timeout = float(os.environ.get("WB_OFFICE_COMEM_REQUEST_TIMEOUT_SECONDS", "600"))
    memory_http = JsonHttpClient(memory_url, api_key_env="WB_OFFICE_MEMORY_API_KEY",
                                 api_key=memory_key, timeout_seconds=timeout, max_retries=1,
                                 allow_insecure_http=is_loopback)
    max_tokens = int(os.environ.get("WB_OFFICE_COMEM_MAX_TOKENS", str(COMEM_DEFAULT_MAX_OUTPUT_TOKENS)))
    step_k = int(os.environ.get("WB_OFFICE_COMEM_K", "4"))
    max_input_chars = int(os.environ.get("WB_OFFICE_COMEM_MAX_INPUT_CHARS", "260000"))
    per_result_char_cap = int(os.environ.get("WB_OFFICE_COMEM_PER_RESULT_CHAR_CAP", "32000"))
    summarizer = OpenAICompatibleSummarizer(memory_http, memory_model,
                                            max_output_tokens=max_tokens)
    return OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", identity.task_id, instruction),
        summarizer=summarizer,
        step_k=step_k,
        max_input_chars=max_input_chars,
        per_result_char_cap=per_result_char_cap,
    )


class _EmptyMemoryCore:
    """No-op core for the explicit empty-block comparison mode."""

    def observe(self, identity, request_body, *, request_hash, sequence, previous_context):
        return MemoryUpdate(context="", cursor=previous_context or None)

    def close(self, identity):
        return None


def _memory_middleware(token: str) -> SessionMemoryMiddleware | None:
    """Build one process-local, explicitly token-bound memory session."""
    global _MEMORY_MIDDLEWARE
    mode = os.environ.get("WB_OFFICE_MEMORY_MODE", "passthrough")
    if mode == "passthrough":
        return None
    if mode not in {"empty_block", "context", "hg", "comem"}:
        raise RuntimeError("unsupported Office memory middleware mode")
    with _MEMORY_LOCK:
        if _MEMORY_MIDDLEWARE is not None:
            # A process owns exactly one Trial; do not let a second credential
            # inherit the first Trial's memory state or lifecycle.
            _MEMORY_MIDDLEWARE.registry.resolve(token)
            return _MEMORY_MIDDLEWARE
        identity = TrialIdentity(
            run_id=os.environ.get("WB_OFFICE_RUN_ID", ""),
            task_id=os.environ.get("WB_OFFICE_TASK_ID", ""),
            attempt_id=os.environ.get("WB_OFFICE_ATTEMPT_ID", ""),
            session_id=os.environ.get("WB_OFFICE_SESSION_ID", ""),
        )
        if mode == "empty_block":
            core = _EmptyMemoryCore()
        elif mode == "hg":
            core = _hg_core(identity)
        elif mode == "comem":
            core = _comem_core(identity)
        else:
            core = StrictJsonMemoryCore(
                url=os.environ.get("WB_OFFICE_MEMORY_URL", ""),
                model=os.environ.get("WB_OFFICE_MEMORY_MODEL", ""),
                api_key=os.environ.get("WB_OFFICE_MEMORY_API_KEY", ""),
            )
        _MEMORY_MIDDLEWARE = SessionMemoryMiddleware(
            core, mode="context" if mode in {"hg", "comem"} else mode)
        _MEMORY_MIDDLEWARE.register(token, identity)
        return _MEMORY_MIDDLEWARE


def _audit(record: dict[str, Any]) -> None:
    """Append metadata only; never persist request content or credentials."""
    path = os.environ.get("WB_OFFICE_STRICT_AUDIT")
    if path:
        with _AUDIT_LOCK:
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")


@app.post("/internal/session/close")
async def close_session(request: Request):
    """Close the one route-owned Memory session before the bridge exits."""
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    expected_token = os.environ.get("WB_OFFICE_ROUTE_TOKEN")
    if not expected_token or not secrets.compare_digest(token, expected_token):
        return JSONResponse({"error": "invalid Office route"}, status_code=403)
    try:
        middleware = _memory_middleware(token)
    except (RuntimeError, ValueError, SessionMiddlewareError):
        _audit({"status": "memory_session_close_error"})
        return JSONResponse({"error": "Office memory session close failed"}, status_code=502)
    if middleware is None:
        return {"status": "closed", "memory": "disabled"}
    try:
        audit = middleware.close(token)
    except SessionMiddlewareError:
        _audit({"status": "memory_session_close_error"})
        return JSONResponse({"error": "Office memory session close failed"}, status_code=502)
    _audit({"status": "session_closed", "memory": audit.as_dict()})
    response = {"status": "closed", "memory": audit.as_dict()}
    core = middleware.core
    if isinstance(core, OfficeHGCore):
        response["memory_metrics"] = {
            "completed_steps": len(core.transitions),
            "compression_count": sum(
                commit.get("valid") is True and
                commit.get("outcome") != "keep"
                for commit in core.commits
            ),
            "memory_retry_count": core.memory_retry_count,
            "memory_failure_count": len(core.memory_failures),
            "memory_failure_types": sorted({
                item["error_type"] for item in core.memory_failures
                if isinstance(item.get("error_type"), str)
            }),
            "jev_retry_count": core.jev.retry_count if core.jev is not None else 0,
            "jev_failure_count": len(core.jev_failures),
            "gate_failure_count": len(core.gate_failures),
            "gate_failures": core.gate_failures,
            "gate_projection_omitted_fields": core.gate_projection_omitted_fields,
            "gate_projection_truncated_values": core.gate_projection_truncated_values,
            "gate_projection_truncated_chars": core.gate_projection_truncated_chars,
            "jev_failure_types": sorted(set(core.jev_failures)),
        }
    elif hasattr(core, "metrics") and callable(core.metrics):
        response["memory_metrics"] = core.metrics()
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "mode": "deepseek-beta-strict"}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    route = os.environ.get("WB_OFFICE_ROUTE", "office-strict")
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    expected_token = os.environ.get("WB_OFFICE_ROUTE_TOKEN")
    if not expected_token or not secrets.compare_digest(token, expected_token):
        return JSONResponse({"error": "invalid Office route"}, status_code=403)
    memory_audit: dict[str, Any] | None = None
    try:
        original = await request.json()
        forwarded = original
        middleware = _memory_middleware(token)
        if middleware is not None:
            try:
                memory_result = middleware.process(
                    token, original, request_id=request.headers.get("x-request-id")
                )
            except SessionMiddlewareError as exc:
                _audit({"status": "memory_error", "error_type": type(exc).__name__,
                        "error_detail": str(exc)})
                return JSONResponse({"error": "Office memory middleware rejected request"}, status_code=502)
            memory_audit = memory_result.audit.as_dict()
            core = getattr(middleware, "core", None)
            if core is not None and hasattr(core, "project_request") and callable(core.project_request):
                forwarded = core.project_request(original, sequence=memory_audit["sequence"])
                injected = len(forwarded["messages"]) < len(original["messages"])
                memory_audit["memory"].update(
                    injected=injected,
                    position="after_static_prefix" if injected else "none",
                )
                if not injected:
                    memory_audit["memory"]["context_hash"] = None
            else:
                forwarded = memory_result.body
        upstream = prepare_request(forwarded, route, suite=os.environ.get("WB_BENCH_SUBSET", "office"))
    except SessionMiddlewareError as exc:
        _audit({"status": "memory_error", "error_type": type(exc).__name__,
                "error_detail": str(exc)})
        return JSONResponse({"error": "Office memory middleware rejected request"}, status_code=502)
    except (RuntimeError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return JSONResponse({"error": "strict Office request rejected"}, status_code=400)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return JSONResponse({"error": "DeepSeek credential unavailable"}, status_code=503)
    url = "https://api.deepseek.com/beta/chat/completions"
    audit_request_id = secrets.token_hex(16)
    actor_started = time.monotonic()
    for attempt in range(3):
        phase, response, payload = "transport", None, None
        try:
            async with httpx.AsyncClient(timeout=120, verify=True, trust_env=False) as client:
                response = await client.post(url, json=upstream,
                                             headers={"Authorization": f"Bearer {key}"})
            if response.status_code != 200:
                retryable = response.status_code in {408, 429, 500, 502, 503, 504} and attempt < 2
                _audit({"status": "upstream_retry" if retryable else "upstream_rejected",
                        "audit_request_id": audit_request_id,
                        "http_status": response.status_code,
                        "attempt": attempt + 1, "strict_tools": len(upstream["tools"]),
                        "thinking": True, "max_tokens": upstream["max_tokens"]})
                if not retryable:
                    return JSONResponse({"error": "strict upstream rejected request",
                                         "upstream_status": response.status_code}, status_code=502)
            else:
                phase = "response_json"
                payload = response.json()
                phase = "response_validation"
                result = normalized_response(payload, allowed_tools=frozenset(
                    tool["function"]["name"] for tool in upstream["tools"]))
                break
        except (httpx.HTTPError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            # Metadata only: exception strings and bodies may contain private content.
            record = {"audit_request_id": audit_request_id,
                      "status": ("upstream_retry" if attempt < 2 else
                                  "upstream_or_response_error"), "attempt": attempt + 1,
                      "error_type": type(exc).__name__, "phase": phase,
                      "upstream_status": response.status_code if response is not None else None}
            safe_metadata = getattr(exc, "audit_metadata", None)
            if isinstance(safe_metadata, dict):
                record.update(safe_metadata)
            if phase == "response_validation" and isinstance(payload, dict):
                choices = payload.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    record["finish_reason"] = choices[0].get("finish_reason")
                usage = payload.get("usage")
                if isinstance(usage, dict):
                    record["completion_tokens"] = usage.get("completion_tokens")
            _audit(record)
            if attempt == 2:
                return JSONResponse({"error": "strict upstream failed"}, status_code=502)
        await asyncio.sleep(0.5 * (attempt + 1))
    actor_latency_ms = int((time.monotonic() - actor_started) * 1000)
    audit_record = {
        "status": "ok", "audit_request_id": audit_request_id,
        "attempt": attempt + 1, "strict_tools": len(upstream["tools"]),
        "actor_latency_ms": actor_latency_ms,
        "all_tools_strict": all(t["function"].get("strict") is True for t in upstream["tools"]),
        "thinking": upstream["thinking"]["type"], "max_tokens": upstream["max_tokens"],
        "incoming_roles": [m.get("role") for m in original.get("messages", [])],
        "incoming_assistant_reasoning_keys": [
            sorted(k for k in m if "reason" in k.lower())
            for m in original.get("messages", [])
            if isinstance(m, dict) and m.get("role") == "assistant"
        ],
        "reasoning_content_passed_back": any(
            m.get("role") == "assistant" and bool(m.get("reasoning_content"))
            for m in upstream["messages"]
        ), "returned_tool_names": [
            c["function"]["name"] for c in result["choices"][0]["message"].get("tool_calls", [])
        ], "response_reasoning_content": bool(
            result["choices"][0]["message"].get("reasoning_content")
        ),
    }
    if memory_audit is not None:
        audit_record["memory"] = memory_audit
    usage = result.get("usage")
    if isinstance(usage, dict):
        for key_name in ("prompt_tokens", "completion_tokens",
                         "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
            if isinstance(usage.get(key_name), int):
                audit_record[key_name] = usage[key_name]
    _audit(audit_record)
    assistant_msg = result["choices"][0]["message"]
    append_trajectory_event({
        "event": "actor_step",
        "audit_request_id": audit_request_id,
        "task_id": os.environ.get("WB_OFFICE_TASK_ID", ""),
        "sequence": memory_audit.get("sequence") if isinstance(memory_audit, dict) else None,
        **({"duplicate": memory_audit.get("duplicate")} if isinstance(memory_audit, dict) else {}),
        "original_messages": original.get("messages", []),
        "projected_messages": upstream.get("messages", []),
        "assistant_message": {
            k: assistant_msg.get(k) for k in ("role", "content", "tool_calls")
            if k in assistant_msg
        },
        "usage": usage if isinstance(usage, dict) else {},
        "latency_ms": actor_latency_ms,
    })
    if not original.get("stream"):
        return JSONResponse(result)

    async def events():
        message = result["choices"][0]["message"]
        delta = {k: v for k, v in message.items() if k in
                 {"role", "content", "reasoning_content", "tool_calls"}}
        if "tool_calls" in delta:
            delta["tool_calls"] = [dict(call, index=index)
                                   for index, call in enumerate(delta["tool_calls"])]
        base = {k: result[k] for k in ("id", "object", "created", "model") if k in result}
        base["object"] = "chat.completion.chunk"
        base["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
        yield "data: " + json.dumps(base, ensure_ascii=False) + "\n\n"
        base["choices"] = [{"index": 0, "delta": {},
                            "finish_reason": result["choices"][0].get("finish_reason")}]
        if "usage" in result:
            base["usage"] = result["usage"]
        yield "data: " + json.dumps(base, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
