"""End-to-end strict_proxy integration tests for obs_masking, acon, and acm baselines."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from httpx import AsyncClient
import pytest

from mem_demo.benchmarks.workbuddy_office import strict_proxy
from mem_demo.benchmarks.workbuddy_office.strict_audit import completed_calls
from scripts.workbuddy_office.run_single_strict import _compute_normal_termination


def _tools_payload() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Tool {name}",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        }
        for name in sorted(strict_proxy.ALLOWED_TOOLS)
    ]


def _turn(idx: int, content: str = "ok") -> list[dict[str, Any]]:
    cid = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "Bash", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": cid, "name": "Bash", "content": content},
    ]


def _post(path: str, *, headers: dict[str, str], json_body: dict[str, Any] | None = None):
    async def _run():
        transport = httpx.ASGITransport(app=strict_proxy.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, headers=headers, json=json_body or {})

    return asyncio.run(_run())


def _reset_proxy_env(monkeypatch, tmp_path: Path, *, mode: str) -> dict[str, str]:
    monkeypatch.setattr(strict_proxy, "_MEMORY_MIDDLEWARE", None)
    monkeypatch.setattr(strict_proxy, "_TOOLS_SCHEMA_PINS", {})
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "proxy-test-token")
    monkeypatch.setenv("WB_OFFICE_ROUTE", "office-strict")
    monkeypatch.setenv("WB_BENCH_SUBSET", "office")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    monkeypatch.setenv("WB_OFFICE_RUN_ROOT", str(tmp_path))
    monkeypatch.setenv("WB_OFFICE_RUN_ID", "run-proxy-1")
    monkeypatch.setenv("WB_OFFICE_TASK_ID", "task-proxy-1")
    monkeypatch.setenv("WB_OFFICE_ATTEMPT_ID", "1")
    monkeypatch.setenv("WB_OFFICE_SESSION_ID", "sess-proxy-1")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODE", mode)
    monkeypatch.setenv("WB_OFFICE_TASK_INSTRUCTION", "Solve the office task accurately.")
    monkeypatch.setenv("WB_OFFICE_STRICT_AUDIT", str(tmp_path / "strict-audit.jsonl"))
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(tmp_path / "trial-trajectory.jsonl"))
    return {"Authorization": "Bearer proxy-test-token"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_obs_masking_proxy_end_to_end(monkeypatch, tmp_path):
    headers = _reset_proxy_env(monkeypatch, tmp_path, mode="obs_masking")
    monkeypatch.setenv("WB_OFFICE_OBS_MASK_WINDOW", "1")
    seen_upstream_messages: list[list[dict[str, Any]]] = []
    call_counter = 0

    class FakeActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, *, json, **_kwargs):
            nonlocal call_counter
            call_counter += 1
            seen_upstream_messages.append(json["messages"])
            if call_counter < 4:
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": f"call_{call_counter}",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": "{}"},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                })
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Done."},
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5},
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: FakeActor())

    tools = _tools_payload()
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
    r1 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r1.status_code == 200

    msgs.extend(_turn(1, "line1\nline2\nline3"))
    r2 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r2.status_code == 200

    msgs.extend(_turn(2, "recent-output"))
    r3 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r3.status_code == 200

    msgs.extend(_turn(3, "latest-output"))
    r4 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r4.status_code == 200

    # Turn 1 was masked once Turn 2 was confirmed on r4 (window=1), while Turn 2 & Turn 3 remained verbatim.
    assert seen_upstream_messages[3][2]["content"] == "Previous 3 lines omitted for brevity."
    assert seen_upstream_messages[3][4]["content"] == "recent-output"
    assert seen_upstream_messages[3][6]["content"] == "latest-output"

    close_resp = _post("/internal/session/close", headers=headers)
    assert close_resp.status_code == 200
    metrics = close_resp.json()["memory_metrics"]
    assert metrics["baseline"] == "obs_masking"
    assert metrics["execution_mode"] == "synchronous"
    assert metrics["compression_count"] == 1
    assert metrics["masked_turns"] == 1

    audit_rows = _read_jsonl(tmp_path / "strict-audit.jsonl")
    ok_rows = [row for row in audit_rows if row.get("status") == "ok"]
    assert ok_rows[3]["memory"]["memory"]["injected"] is True
    completed, retries = completed_calls(audit_rows)
    assert len(completed) == 4 and retries == 0
    normal, details = _compute_normal_termination(
        trajectory_path=tmp_path / "trial-trajectory.jsonl",
        audit_path=tmp_path / "strict-audit.jsonl",
        has_error=False,
        max_turns=10,
    )
    assert normal is True
    assert details["trajectory_audit_reconciled"] is True


def test_acon_proxy_end_to_end(monkeypatch, tmp_path):
    headers = _reset_proxy_env(monkeypatch, tmp_path, mode="acon")
    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "qwen35-4b")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "local")
    monkeypatch.setenv("WB_OFFICE_ACON_OBS_THRESHOLD", "20")
    monkeypatch.setenv("WB_OFFICE_ACON_HIST_THRESHOLD", "999999")
    monkeypatch.setenv("WB_OFFICE_ACON_KEEP_RECENT", "1")

    from mem_demo.clients import JsonHttpClient

    def fake_memory_post(self, _path, body):
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "short-obs"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 8},
        }

    monkeypatch.setattr(JsonHttpClient, "post", fake_memory_post)

    captured_upstream: list[list[dict[str, Any]]] = []

    class FakeActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, *, json, **_kwargs):
            captured_upstream.append(json["messages"])
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Finished."},
                }],
                "usage": {"prompt_tokens": 90, "completion_tokens": 6},
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: FakeActor())

    tools = _tools_payload()
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
    r1 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r1.status_code == 200

    msgs.extend(_turn(1, "X" * 100))
    r2 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r2.status_code == 200

    msgs.extend(_turn(2, "small"))
    r3 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r3.status_code == 200

    assert "short-obs" in captured_upstream[2][2]["content"]
    assert captured_upstream[2][2]["content"].startswith("[ACON compressed observation")

    close_resp = _post("/internal/session/close", headers=headers)
    assert close_resp.status_code == 200
    metrics = close_resp.json()["memory_metrics"]
    assert metrics["baseline"] == "acon"
    assert metrics["obs_compression_count"] == 1
    assert metrics["compression_count"] == 1

    audit_rows = _read_jsonl(tmp_path / "strict-audit.jsonl")
    ok_rows = [row for row in audit_rows if row.get("status") == "ok"]
    # Even though obs compression preserves message count, projection_changed marks injected=True.
    assert ok_rows[2]["memory"]["memory"]["injected"] is True
    normal, details = _compute_normal_termination(
        trajectory_path=tmp_path / "trial-trajectory.jsonl",
        audit_path=tmp_path / "strict-audit.jsonl",
        has_error=False,
        max_turns=10,
    )
    assert normal is True and details["trajectory_audit_reconciled"] is True


def test_acm_proxy_virtual_loop_and_mixed_call(monkeypatch, tmp_path):
    headers = _reset_proxy_env(monkeypatch, tmp_path, mode="acm")
    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "qwen35-4b")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "local")
    monkeypatch.setenv("WB_OFFICE_ACM_SOFT_HINT_TURNS", "1")
    monkeypatch.setenv("WB_OFFICE_ACM_MAX_VIRTUAL_ROUNDS", "4")

    from mem_demo.clients import JsonHttpClient

    def fake_memory_post(self, _path, body):
        prompt = body["messages"][0]["content"]
        if "Archive Summary" in prompt or "Compress turns" in prompt or "summary_id" in prompt and "Retrieve" not in prompt:
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "- Archived step 1 result: value=42"}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 12},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "Exact value=42 from step 1"}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        }

    monkeypatch.setattr(JsonHttpClient, "post", fake_memory_post)

    actor_calls_seen: list[dict[str, Any]] = []
    actor_step = 0

    class FakeActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, *, json, **_kwargs):
            nonlocal actor_step
            actor_step += 1
            actor_calls_seen.append(json)
            if actor_step == 1:
                # Request 1 (turn 0): returns a normal CBC Bash tool call.
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": "{}"},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 10},
                })
            if actor_step == 2:
                # Request 2 (turn 1 pending): returns another CBC Bash tool call.
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_2_pending",
                                "type": "function",
                                "function": {"name": "Bash", "arguments": "{}"},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 10},
                })
            if actor_step == 3:
                # Request 3 (turn 1 confirmed): virtual round 0: pure manage_context
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "vm_1",
                                "type": "function",
                                "function": {"name": "manage_context", "arguments": "{}"},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 8},
                })
            if actor_step == 4:
                # Request 3, virtual round 1: pure query_memory
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "vm_2",
                                "type": "function",
                                "function": {
                                    "name": "query_memory",
                                    "arguments": '{"summary_id": 1, "query": "value"}',
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 9},
                })
            if actor_step == 5:
                # Request 3, virtual round 2: mixed query_memory + CBC Read
                return httpx.Response(200, json={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "vm_3",
                                    "type": "function",
                                    "function": {
                                        "name": "query_memory",
                                        "arguments": '{"summary_id": 1, "query": "confirm"}',
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "Read", "arguments": "{}"},
                                },
                            ],
                        },
                    }],
                    "usage": {"prompt_tokens": 115, "completion_tokens": 14},
                })
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "All verified: 42."},
                }],
                "usage": {"prompt_tokens": 130, "completion_tokens": 6},
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: FakeActor())

    tools = _tools_payload()
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
    r1 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r1.status_code == 200
    assert r1.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Bash"

    msgs.extend(_turn(1, "raw output value=42"))
    r2 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r2.status_code == 200
    assert r2.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Bash"

    msgs.extend([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_2_pending", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_2_pending", "name": "Bash", "content": "turn 2 output"},
    ])
    r3 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r3.status_code == 200
    # CBC only receives the non-virtual Read tool call!
    returned_calls = r3.json()["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in returned_calls] == ["Read"]

    # After manage_context archived turn 1, actor_step 4 saw <acm_memory_summaries> and not raw turn 1.
    assert any("<acm_memory_summaries>" in m.get("content", "") for m in actor_calls_seen[3]["messages"])
    assert not any("raw output value=42" in m.get("content", "") for m in actor_calls_seen[3]["messages"])
    # And actor_step 5 saw <acm_memory_feedback> from query_memory.
    assert any("<acm_memory_feedback>" in m.get("content", "") for m in actor_calls_seen[4]["messages"])

    # Archive persisted on disk
    assert (tmp_path / "acm_archives" / "summary_1.json").is_file()

    # Final turn
    msgs.extend([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_2", "name": "Read", "content": "file ok"},
    ])
    r4 = _post("/v1/chat/completions", headers=headers, json_body={"model": "office-strict", "messages": msgs, "tools": tools})
    assert r4.status_code == 200
    assert r4.json()["choices"][0]["finish_reason"] == "stop"

    close_resp = _post("/internal/session/close", headers=headers)
    assert close_resp.status_code == 200
    metrics = close_resp.json()["memory_metrics"]
    assert metrics["baseline"] == "acm"
    assert metrics["manage_context_count"] == 1
    assert metrics["query_memory_count"] == 2
    assert metrics["archive_count"] == 1
    assert metrics["compression_count"] == 1

    # Audit & trajectory reconcile 1:1 across all 6 upstream actor calls.
    audit_rows = _read_jsonl(tmp_path / "strict-audit.jsonl")
    completed, retries = completed_calls(audit_rows)
    assert len(completed) == 6 and retries == 0
    # Mixed call audit row recorded only CBC tool "Read" in returned_tool_names and raw call in raw_returned_tool_names.
    assert completed[4]["returned_tool_names"] == ["Read"]
    assert completed[4]["raw_returned_tool_names"] == ["query_memory", "Read"]
    assert completed[2]["internal_virtual_round"] is True
    assert completed[3]["internal_virtual_round"] is True
    # 6 upstream calls across 4 CBC-visible turns must still terminate normally when max_turns=4.
    normal, details = _compute_normal_termination(
        trajectory_path=tmp_path / "trial-trajectory.jsonl",
        audit_path=tmp_path / "strict-audit.jsonl",
        has_error=False,
        max_turns=4,
    )
    assert normal is True
    assert details["actor_calls"] == 6
    assert details["hit_max_turns"] is False
    assert details["trajectory_audit_reconciled"] is True


def test_acm_proxy_virtual_round_limit_fails_closed(monkeypatch, tmp_path):
    headers = _reset_proxy_env(monkeypatch, tmp_path, mode="acm")
    monkeypatch.setenv("WB_OFFICE_MEMORY_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("WB_OFFICE_MEMORY_MODEL", "qwen35-4b")
    monkeypatch.setenv("WB_OFFICE_MEMORY_API_KEY", "local")
    monkeypatch.setenv("WB_OFFICE_ACM_MAX_VIRTUAL_ROUNDS", "1")

    seen_tools_hashes: list[str] = []

    class AlwaysVirtualActor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, *, json, **_kwargs):
            seen_tools_hashes.append(strict_proxy._tools_schema_hash(json["tools"]))
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": f"vm_{len(seen_tools_hashes)}",
                            "type": "function",
                            "function": {"name": "manage_context", "arguments": "{}"},
                        }],
                    },
                }],
            })

    monkeypatch.setattr(strict_proxy.httpx, "AsyncClient", lambda **_kwargs: AlwaysVirtualActor())

    tools = _tools_payload()
    resp = _post(
        "/v1/chat/completions",
        headers=headers,
        json_body={"model": "office-strict", "messages": [{"role": "user", "content": "start"}], "tools": tools},
    )
    assert resp.status_code == 502
    assert len(seen_tools_hashes) == 2
    assert len(set(seen_tools_hashes)) == 1
    audit_rows = _read_jsonl(tmp_path / "strict-audit.jsonl")
    assert any(row.get("error_type") == "ACMVirtualRoundLimitExceeded" for row in audit_rows)
