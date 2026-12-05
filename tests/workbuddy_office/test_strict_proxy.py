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
    _reached_three_identical_tool_turns,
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


def _verification_turn(index, result):
    call_id = f"check-{index}"
    return [
        {"role": "assistant", "tool_calls": [{
            "id": call_id, "type": "function", "function": {
                "name": "Bash",
                "arguments": json.dumps({
                    "command": "wc -l output/result.csv", "description": f"Check {index}",
                }, sort_keys=index % 2 == 0),
            },
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def test_finish_guidance_detects_only_a_new_streak_of_identical_results():
    result = {"id": "report-1", "rows": 12}
    messages = sum((_verification_turn(i, result) for i in range(1, 4)), [])
    assert not _reached_three_identical_tool_turns(messages[:-2])
    assert _reached_three_identical_tool_turns(messages)
    assert not _reached_three_identical_tool_turns(messages + _verification_turn(4, result))
    assert not _reached_three_identical_tool_turns(
        messages[:-2] + _verification_turn(3, {"id": "report-2", "rows": 12}),
    )
    later_request = {"role": "user", "content": "Check the second report too."}
    assert not _reached_three_identical_tool_turns(messages[:-2] + [later_request] + messages[-2:])


@pytest.mark.parametrize("enabled", [False, True])
def test_office_finish_guidance_uses_original_turns_after_projection(monkeypatch, enabled):
    from types import SimpleNamespace

    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    messages = [{"role": "system", "content": "Office task"}]
    for index in range(1, 4):
        messages.extend(_verification_turn(index, "unchanged rows: 12"))
    forwarded_messages = [messages[0], *messages[-2:]]
    captured = {}

    def project(_token, original, **_kwargs):
        return SimpleNamespace(
            audit=SimpleNamespace(as_dict=lambda: {"sequence": 3}),
            body={**original, "messages": forwarded_messages},
        )

    class FakeActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, *, json, **_kwargs):
            captured["messages"] = json["messages"]
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "Result saved."},
            }]})

    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "finish-test")
    monkeypatch.setenv("WB_OFFICE_ACTOR_FINISH_GUIDANCE", str(int(enabled)))
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: SimpleNamespace(process=project))
    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: FakeActor())
    monkeypatch.setattr(strict_proxy, "append_trajectory_event", lambda event: captured.update(event=event))
    tools = [{"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {},
                                     "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    response = _post("/v1/chat/completions", headers={"Authorization": "Bearer finish-test"},
                     json={"model": "office-strict", "messages": messages, "tools": tools})

    assert response.status_code == 200
    assert captured["event"]["original_messages"] == messages
    assert messages[0]["content"] == "Office task"
    if enabled:
        assert captured["messages"][0]["content"].endswith(strict_proxy.OFFICE_FINISH_GUIDANCE)
        assert captured["messages"][-1]["content"] == strict_proxy.OFFICE_REPEAT_NUDGE
        assert captured["messages"][1:-1] == forwarded_messages[1:]
        assert captured["event"]["repeated_tool_turn_nudge"] is True
    else:
        assert captured["messages"] == forwarded_messages
        assert "repeated_tool_turn_nudge" not in captured["event"]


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


def test_proxy_writes_tools_schema_once_and_logs_finish_reason_and_hash(tmp_path, monkeypatch):
    import hashlib
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    run_root = tmp_path / "trial-run"
    run_root.mkdir()
    audit_path = run_root / "strict-audit.jsonl"
    trajectory_path = run_root / "trial-trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_RUN_ROOT", str(run_root))
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory_path))
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "schema-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-schema")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)

    responses = [
        {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "Read", "arguments": "{}"},
                    }],
                },
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        {
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "All done."},
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6},
        },
    ]

    actor_posts = 0

    class SequenceActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, _url, *, json, headers):
            nonlocal actor_posts
            actor_posts += 1
            return httpx.Response(200, json=responses.pop(0))

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: SequenceActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "description": f"Tool {name}",
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    headers = {"Authorization": "Bearer schema-route"}
    body = {"model": "office-strict", "tools": tools, "messages": [{"role": "user", "content": "start"}]}

    first = _post("/v1/chat/completions", json=body, headers=headers)
    assert first.status_code == 200
    assert actor_posts == 1

    schema_path = run_root / "tools-schema.json"
    assert schema_path.is_file()
    assert not list(run_root.glob(".tools-schema.*.tmp"))
    schema_bytes_before = schema_path.read_bytes()
    schema_stat_before = schema_path.stat()
    schema_doc = json.loads(schema_bytes_before.decode("utf-8"))
    assert set(schema_doc) == {"tools_schema_hash", "tools"}
    expected_hash = hashlib.sha256(
        json.dumps(schema_doc["tools"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert schema_doc["tools_schema_hash"] == expected_hash
    assert len(schema_doc["tools"]) == len(ALLOWED_TOOLS)
    assert all(tool["function"]["strict"] is True for tool in schema_doc["tools"])

    # Second request with identical schema succeeds without rewriting tools-schema.json.
    def _fail_replace(*_args, **_kwargs):
        raise AssertionError("tools-schema.json must not be overwritten on matching subsequent requests")

    monkeypatch.setattr(strict_proxy.os, "replace", _fail_replace)
    second = _post("/v1/chat/completions", json=body, headers=headers)
    assert second.status_code == 200
    assert actor_posts == 2
    assert schema_path.read_bytes() == schema_bytes_before
    assert schema_path.stat().st_ino == schema_stat_before.st_ino
    assert schema_path.stat().st_mtime_ns == schema_stat_before.st_mtime_ns

    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert [row["finish_reason"] for row in audit_rows] == ["tool_calls", "stop"]

    traj_rows = [json.loads(line) for line in trajectory_path.read_text(encoding="utf-8").splitlines()]
    assert len(traj_rows) == 2
    assert [row["finish_reason"] for row in traj_rows] == ["tool_calls", "stop"]
    assert [row["tools_schema_hash"] for row in traj_rows] == [expected_hash, expected_hash]

    # Third request with drifted tool schema is rejected & audited before forwarding upstream.
    drifted_tools = [
        {
            **tool,
            "function": {
                **tool["function"],
                "description": (
                    "Drifted description" if tool["function"]["name"] == "Read"
                    else tool["function"]["description"]
                ),
            },
        }
        for tool in tools
    ]
    drifted = _post(
        "/v1/chat/completions",
        json={**body, "tools": drifted_tools},
        headers=headers,
    )
    assert drifted.status_code == 400
    assert actor_posts == 2
    assert schema_path.read_bytes() == schema_bytes_before
    drift_audit = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert drift_audit["status"] == "tools_schema_error"
    assert drift_audit["error_type"] == "ToolsSchemaError"
    assert drift_audit["reason"] == "schema_mismatch"
    assert drift_audit["expected_tools_schema_hash"] == expected_hash
    assert drift_audit["actual_tools_schema_hash"] != expected_hash

    # Corrupt existing tools-schema.json (invalid UTF-8, invalid JSON, or tampered hash) is rejected & audited before upstream.
    for corrupt_bytes in (
        b"\xff\xfe\x00invalid-utf8",
        b"{not-valid-json",
        json.dumps({"tools_schema_hash": expected_hash, "tools": []}).encode("utf-8"),
    ):
        schema_path.write_bytes(corrupt_bytes)
        corrupt_resp = _post("/v1/chat/completions", json=body, headers=headers)
        assert corrupt_resp.status_code == 500
        assert actor_posts == 2
        corrupt_audit = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
        assert corrupt_audit["status"] == "tools_schema_error"
        assert corrupt_audit["reason"] == "corrupt_schema_file"
        assert corrupt_audit["expected_tools_schema_hash"] == expected_hash
        assert corrupt_audit["actual_tools_schema_hash"] == expected_hash

    # Replacing tools-schema.json mid-trial with a different valid schema is also rejected via the in-memory pin.
    drifted_prepared = prepare_request({**body, "tools": drifted_tools}, "office-strict")["tools"]
    drifted_hash = strict_proxy._tools_schema_hash(drifted_prepared)
    schema_path.write_text(
        json.dumps({"tools_schema_hash": drifted_hash, "tools": drifted_prepared}),
        encoding="utf-8",
    )
    replaced_resp = _post("/v1/chat/completions", json={**body, "tools": drifted_tools}, headers=headers)
    assert replaced_resp.status_code == 500
    assert actor_posts == 2
    replaced_audit = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert replaced_audit["status"] == "tools_schema_error"
    assert replaced_audit["reason"] == "corrupt_schema_file"
    assert replaced_audit["expected_tools_schema_hash"] == expected_hash
    assert replaced_audit["actual_tools_schema_hash"] == drifted_hash

    # Deleting tools-schema.json mid-trial must fail closed instead of silently writing a new schema.
    schema_path.unlink()
    deleted_resp = _post("/v1/chat/completions", json={**body, "tools": drifted_tools}, headers=headers)
    assert deleted_resp.status_code == 500
    assert actor_posts == 2
    assert not schema_path.exists()
    deleted_audit = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert deleted_audit["status"] == "tools_schema_error"
    assert deleted_audit["reason"] == "corrupt_schema_file"
    assert deleted_audit["expected_tools_schema_hash"] == expected_hash
    assert deleted_audit["actual_tools_schema_hash"] == drifted_hash


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_handles_null_tool_calls_on_clean_stop(tmp_path, monkeypatch, stream):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    audit_path = tmp_path / "strict-audit.jsonl"
    trajectory_path = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.delenv("WB_OFFICE_RUN_ROOT", raising=False)
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory_path))
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "null-tc-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)

    class NullToolCallsActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, _url, *, json, headers):
            return httpx.Response(200, json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 123,
                "model": "deepseek-chat",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Done.", "tool_calls": None},
                }],
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: NullToolCallsActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    resp = _post(
        "/v1/chat/completions",
        json={
            "model": "office-strict",
            "tools": tools,
            "messages": [{"role": "user", "content": "finish"}],
            "stream": stream,
        },
        headers={"Authorization": "Bearer null-tc-route"},
    )
    assert resp.status_code == 200
    audit_row = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert audit_row["status"] == "ok"
    assert audit_row["finish_reason"] == "stop"
    assert audit_row["returned_tool_names"] == []
    traj_row = json.loads(trajectory_path.read_text(encoding="utf-8").splitlines()[-1])
    assert traj_row["finish_reason"] == "stop"
    assert traj_row["assistant_message"]["tool_calls"] is None
    if stream:
        assert "data: [DONE]" in resp.text


def test_proxy_logs_tools_schema_hash_without_run_root(tmp_path, monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    trajectory_path = tmp_path / "trial-trajectory.jsonl"
    monkeypatch.delenv("WB_OFFICE_RUN_ROOT", raising=False)
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory_path))
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "no-root-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)

    class SingleActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, _url, *, json, headers):
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
            }]})

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: SingleActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    resp = _post(
        "/v1/chat/completions",
        json={"model": "office-strict", "tools": tools, "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer no-root-route"},
    )
    assert resp.status_code == 200
    row = json.loads(trajectory_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["finish_reason"] == "stop"
    assert isinstance(row["tools_schema_hash"], str) and len(row["tools_schema_hash"]) == 64


@pytest.mark.parametrize(
    ("env_url", "expected_url"),
    [
        (None, "https://api.deepseek.com/beta/chat/completions"),
        ("", "https://api.deepseek.com/beta/chat/completions"),
        (
            "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions",
            "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions",
        ),
        ("http://127.0.0.1:9999/v1/chat/completions", "http://127.0.0.1:9999/v1/chat/completions"),
        ("http://localhost:9999/v1/chat/completions", "http://localhost:9999/v1/chat/completions"),
    ],
)
def test_upstream_url_accepts_https_and_loopback_and_defaults(monkeypatch, env_url, expected_url):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    if env_url is None:
        monkeypatch.delenv("WB_OFFICE_UPSTREAM_URL", raising=False)
    else:
        monkeypatch.setenv("WB_OFFICE_UPSTREAM_URL", env_url)
    monkeypatch.delenv("WB_OFFICE_RUN_ROOT", raising=False)
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "url-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)
    seen_urls: list[str] = []

    class CaptureUrlActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, *, json, headers):
            seen_urls.append(url)
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
            }]})

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: CaptureUrlActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    resp = _post(
        "/v1/chat/completions",
        json={"model": "office-strict", "tools": tools, "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer url-route"},
    )
    assert resp.status_code == 200
    assert seen_urls == [expected_url]


@pytest.mark.parametrize(
    "bad_url",
    [
        "   ",
        "http://example.com/v1/chat/completions",
        "http://127.0.0.1.evil.com/v1/chat/completions",
        "http://localhost@evil.com/v1/chat/completions",
        "https://user:pass@api.example.com/v1/chat/completions",
        "https://api.example.com:notaport/v1/chat/completions",
        "https://api.example.com:99999/v1/chat/completions",
        "https://api.example.com/v1 chat/completions",
        "https:///no-host",
        "file:///etc/passwd",
    ],
)
def test_upstream_url_rejects_invalid_or_insecure_urls(tmp_path, monkeypatch, bad_url):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    audit_path = tmp_path / "strict-audit.jsonl"
    monkeypatch.delenv("WB_OFFICE_RUN_ROOT", raising=False)
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_UPSTREAM_URL", bad_url)
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "bad-url-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)
    called = False

    class NeverCalledActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, *, json, headers):
            nonlocal called
            called = True
            raise AssertionError("upstream must not be called for invalid URL")

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: NeverCalledActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    resp = _post(
        "/v1/chat/completions",
        json={"model": "office-strict", "tools": tools, "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer bad-url-route"},
    )
    assert resp.status_code == 503
    assert not called
    audit_row = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert audit_row == {"status": "upstream_config_error", "error_type": "ValueError"}


@pytest.mark.parametrize(
    ("usage", "expected_hit", "expected_miss"),
    [
        (
            {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 750}},
            750,
            250,
        ),
        (
            {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 0}},
            0,
            1000,
        ),
        (
            {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 1200}},
            1200,
            0,
        ),
        (
            {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_cache_hit_tokens": 400,
                "prompt_cache_miss_tokens": 600,
                "prompt_tokens_details": {"cached_tokens": 999},
            },
            400,
            600,
        ),
        (
            {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": True}},
            None,
            None,
        ),
        (
            {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": -5}},
            None,
            None,
        ),
    ],
)
def test_cache_usage_normalizes_openai_prompt_tokens_details(
    tmp_path, monkeypatch, usage, expected_hit, expected_miss,
):
    from mem_demo.benchmarks.workbuddy_office import strict_proxy

    audit_path = tmp_path / "strict-audit.jsonl"
    monkeypatch.delenv("WB_OFFICE_RUN_ROOT", raising=False)
    monkeypatch.delenv("WB_OFFICE_UPSTREAM_URL", raising=False)
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(audit_path))
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "cache-usage-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(strict_proxy, "_memory_middleware", lambda _token: None)

    class UsageActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, _url, *, json, headers):
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
                }],
                "usage": usage,
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: UsageActor())
    tools = [{"type": "function", "function": {
        "name": name,
        "parameters": {"type": "object", "properties": {},
                       "required": [], "additionalProperties": False},
    }} for name in sorted(ALLOWED_TOOLS)]
    resp = _post(
        "/v1/chat/completions",
        json={"model": "office-strict", "tools": tools, "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer cache-usage-route"},
    )
    assert resp.status_code == 200
    audit_row = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert audit_row.get("prompt_cache_hit_tokens") == expected_hit
    assert audit_row.get("prompt_cache_miss_tokens") == expected_miss
