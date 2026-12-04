from __future__ import annotations

import asyncio
import json

import pytest
import httpx
from httpx import AsyncClient

from mem_demo.benchmarks.workbuddy_office.strict_proxy import (
    ALLOWED_TOOLS,
    OFFICE_MAX_TOKENS,
    ToolArgumentsDecodeError,
    app,
    normalized_response,
    prepare_request,
    strict_schema,
)


def _post(path, **kwargs):
    async def request():
        transport = httpx.ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, **kwargs)

    return asyncio.run(request())


def test_optional_fields_become_required_nullable_and_nested_objects_stay_closed():
    source = {
        "type": "object",
        "properties": {
            "required": {"type": "string"},
            "optional": {"type": "object", "properties": {
                "inner": {"type": "integer"},
            }, "required": [], "additionalProperties": False},
        },
        "required": ["required"],
        "additionalProperties": False,
        "$schema": "http://json-schema.org/draft-07/schema#",
    }
    result = strict_schema(source)
    assert result["required"] == ["required", "optional"]
    assert result["properties"]["optional"]["anyOf"][0]["required"] == ["inner"]
    assert result["properties"]["optional"]["anyOf"][0]["additionalProperties"] is False
    assert result["properties"]["optional"]["anyOf"][1] == {"type": "null"}


def test_request_requires_exact_allowlist_and_enables_strict_for_each_tool():
    tools = [{"type": "function", "function": {
        "name": name, "description": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    result = prepare_request({
        "model": "office-strict", "messages": [{"role": "user", "content": "go"}],
        "tools": tools, "tool_choice": "auto", "stream": True,
    }, "office-strict")
    assert len(result["tools"]) == len(ALLOWED_TOOLS)
    assert all(tool["function"]["strict"] is True for tool in result["tools"])
    assert result["thinking"] == {"type": "enabled"}
    assert result["max_tokens"] == OFFICE_MAX_TOKENS == 32768
    assert result["stream"] is False


def test_unknown_schema_and_wrong_route_fail_closed():
    with pytest.raises(ValueError, match="unsupported tool schema"):
        strict_schema({"type": "object", "properties": {},
                       "required": [], "additionalProperties": False, "$ref": "#/$defs/x"})
    with pytest.raises(ValueError, match="unexpected model or tool choice"):
        prepare_request({"model": "other", "tool_choice": "auto"}, "office-strict")


def test_non_office_uses_declared_tools_and_validates_returned_name():
    body = {"model": "office-strict", "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "SuiteTool",
                       "parameters": {"type": "object", "properties": {},
                                      "required": [], "additionalProperties": False}}}]}
    request = prepare_request(body, "office-strict", suite="web")
    assert request["tools"][0]["function"]["strict"] is True
    with pytest.raises(ValueError, match="allowlist"):
        prepare_request(body, "office-strict", suite="office")
    payload = {"choices": [{"finish_reason": "tool_calls", "message": {
        "tool_calls": [{"function": {"name": "SuiteTool", "arguments": "{}"}}]}}]}
    assert normalized_response(payload, allowed_tools=frozenset({"SuiteTool"})) == payload
    with pytest.raises(ValueError, match="unexpected response tool"):
        normalized_response(payload, allowed_tools=frozenset({"Read"}))


def test_assistant_reasoning_is_relabelled_and_null_placeholders_removed():
    body = {"model": "office-strict", "tool_choice": "auto",
            "tools": [{"type": "function", "function": {
                "name": name, "parameters": {"type": "object", "properties": {},
                "required": [], "additionalProperties": False}}} for name in ALLOWED_TOOLS],
            "messages": [{"role": "assistant", "reasoning": "prior thinking"}]}
    request = prepare_request(body, "office-strict")
    assert request["messages"][0]["reasoning_content"] == "prior thinking"
    assert "reasoning" not in request["messages"][0]

    payload = {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
          "function": {"name": "Bash", "arguments": json.dumps({"command": "pwd", "timeout": None})}}]}}]}
    response = normalized_response(payload)
    assert json.loads(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"command": "pwd"}

    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"private":"do not log'
    with pytest.raises(ToolArgumentsDecodeError) as error:
        normalized_response(payload)
    assert error.value.audit_metadata == {
        "tool_call_index": 0, "tool_name": "Bash", "argument_length": 22,
        "json_error_position": 11,
    }
    assert "private" not in json.dumps(error.value.audit_metadata)


def test_truncated_completion_fails_closed():
    payload = {"choices": [{"finish_reason": "length", "message": {
        "role": "assistant", "tool_calls": [{"function": {"name": "Write", "arguments": "{}"}}],
    }}]}
    with pytest.raises(ValueError, match="exhausted output budget"):
        normalized_response(payload)


@pytest.mark.parametrize("reason", [None, "content_filter", "error"])
def test_abnormal_finish_reason_fails_closed(reason):
    with pytest.raises(ValueError, match="did not finish normally"):
        normalized_response({"choices": [{"finish_reason": reason,
                             "message": {"role": "assistant", "content": "partial"}}]})


def test_bridge_rejects_missing_or_wrong_route_token(monkeypatch):
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "random-run-owned-route-token")
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        response = _post("/v1/chat/completions", json={}, headers=headers)
        assert response.status_code == 403
    response = _post(
        "/v1/chat/completions", json={},
        headers={"Authorization": "Bearer random-run-owned-route-token"},
    )
    assert response.status_code == 400


def test_memory_route_closes_even_without_actor_request(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODE", "empty_block")
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "isolated-route")
    monkeypatch.setenv("WB_OFFICE_RUN_ID", "run-1")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-1")
    monkeypatch.setenv("WB_OFFICE_ATTEMPT_ID", "attempt-1")
    monkeypatch.setenv("WB_OFFICE_SESSION_ID", "session-1")
    headers = {"Authorization": "Bearer isolated-route"}
    response = _post("/internal/session/close", headers=headers)
    assert response.status_code == 200
    assert response.json()["memory"]["memory"]["status"] == "closed"
    assert _post("/v1/chat/completions", json={}, headers=headers).status_code == 502
    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)


def test_memory_route_rejects_second_token_in_same_process(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy
    from mem_demo.session_middleware import UnknownSessionError

    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODE", "empty_block")
    monkeypatch.setenv("WB_OFFICE_RUN_ID", "run-1")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-1")
    monkeypatch.setenv("WB_OFFICE_ATTEMPT_ID", "attempt-1")
    monkeypatch.setenv("WB_OFFICE_SESSION_ID", "session-1")
    middleware = strict_proxy._memory_middleware("first-token")
    assert strict_proxy._memory_middleware("first-token") is middleware
    with pytest.raises(UnknownSessionError):
        strict_proxy._memory_middleware("second-token")
    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)


def test_hg_route_rejects_json_mode_memory_client(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODE", "hg")
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "isolated-route")
    monkeypatch.setenv("WB_OFFICE_RUN_ID", "run-1")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-1")
    monkeypatch.setenv("WB_OFFICE_ATTEMPT_ID", "attempt-1")
    monkeypatch.setenv("WB_OFFICE_SESSION_ID", "session-1")
    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "deepseek-flash")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "test-key")
    response = _post(
        "/v1/chat/completions", json={"model": "office-strict", "messages": [{"role": "user", "content": "go"}]},
        headers={"Authorization": "Bearer isolated-route"})
    assert response.status_code == 400
    assert response.json() == {"error": "strict Office request rejected"}
    assert strict_proxy._MEMORY_MIDDLEWARE is None


def test_bridge_audit_distinguishes_transport_from_response_without_content(tmp_path, monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "test-route-token")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-private-key")
    monkeypatch.setattr(strict_proxy, "prepare_request", lambda *_, **__: {
        "tools": [{"function": {"name": "Read", "strict": True}}],
        "max_tokens": 8192, "messages": [],
    })

    class TransportClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *_args, **_kwargs):
            raise httpx.ReadTimeout("private prompt and test-private-key")

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_: TransportClient())
    headers = {"Authorization": "Bearer test-route-token"}
    assert _post("/v1/chat/completions", json={}, headers=headers).status_code == 502
    record = json.loads(audit_path.read_text().splitlines()[-1])
    assert len(record.pop("audit_request_id")) == 32
    assert record == {"status": "upstream_or_response_error", "attempt": 3, "phase": "transport",
                      "error_type": "ReadTimeout", "upstream_status": None}

    class InvalidResponseClient(TransportClient):
        async def post(self, *_args, **_kwargs):
            return httpx.Response(200, json={"private": "test-private-key"})

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_: InvalidResponseClient())
    assert _post("/v1/chat/completions", json={}, headers=headers).status_code == 502
    record = json.loads(audit_path.read_text().splitlines()[-1])
    assert len(record.pop("audit_request_id")) == 32
    assert record == {"status": "upstream_or_response_error", "attempt": 3, "phase": "response_validation",
                      "error_type": "ValueError", "upstream_status": 200}
    class NonJsonClient(TransportClient):
        async def post(self, *_args, **_kwargs):
            return httpx.Response(200, content=b"not json")

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_: NonJsonClient())
    assert _post("/v1/chat/completions", json={}, headers=headers).status_code == 502
    record = json.loads(audit_path.read_text().splitlines()[-1])
    assert len(record.pop("audit_request_id")) == 32
    assert record == {"status": "upstream_or_response_error", "attempt": 3, "phase": "response_json",
                      "error_type": "JSONDecodeError", "upstream_status": 200}
    assert "test-private-key" not in audit_path.read_text()


@pytest.mark.parametrize("audit, duplicate", [({}, None), ({"duplicate": False}, False),
                                              ({"duplicate": True}, True)])
def test_transient_actor_retry_reuses_one_memory_projection(monkeypatch, tmp_path, audit, duplicate):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "retry-route")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    trajectory = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    calls = []

    class Middleware:
        def process(self, token, body, *, request_id):
            calls.append("memory")
            from types import SimpleNamespace
            return SimpleNamespace(body=body, audit=SimpleNamespace(as_dict=lambda: audit))

    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda token: Middleware())
    monkeypatch.setattr(strict_proxy, "prepare_request", lambda *_, **__: {
        "tools": [{"function": {"name": "Read", "strict": True}}],
        "max_tokens": 8192, "thinking": {"type": "enabled"}, "messages": [],
    })

    class FlakyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *_args, **_kwargs):
            calls.append("actor")
            if calls.count("actor") < 3:
                raise httpx.ReadTimeout("temporary")
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]})

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_: FlakyClient())
    response = _post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "go"}]},
        headers={"Authorization": "Bearer retry-route"})
    assert response.status_code == 200
    assert calls == ["memory", "actor", "actor", "actor"]
    assert json.loads(trajectory.read_text())["duplicate"] is duplicate
