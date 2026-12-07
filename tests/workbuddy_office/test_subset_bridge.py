from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from mem_demo.benchmarks.workbuddy_office import strict_proxy, subset_bridge


def post(body, token):
    async def request():
        transport = httpx.ASGITransport(app=subset_bridge.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/v1/chat/completions", headers={"Authorization": f"Bearer {token}"}, json=body,
            )

    return asyncio.run(request())


def actor_body():
    tools = [{"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {},
                                     "required": [], "additionalProperties": False},
    }} for name in sorted(strict_proxy.ALLOWED_TOOLS)]
    tools.append({"type": "function", "function": {"name": "WebFetch"}})
    return {"model": "actor-random-route", "messages": [{"role": "user", "content": "task"}],
            "tools": tools}


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setenv("WB_OFFICE_ROUTE", "actor-random-route")
    monkeypatch.setenv("WB_OFFICE_ROUTE_TOKEN", "private-actor-token")
    monkeypatch.setenv("WB_SUBSET_LOCAL_PROXY", "1")
    monkeypatch.setenv("WB_BENCH_SUBSET", "web")
    monkeypatch.setenv("WB_SUBSET_JUDGE_ROUTE", "verifier-route")
    monkeypatch.setenv("WB_SUBSET_JUDGE_TOKEN", "private-verifier-token")


def test_actor_filters_tools_and_bridges_local_proxy_token(routes, monkeypatch):
    seen = {}

    async def actor(request):
        seen["token"] = request.headers["authorization"]
        seen["body"] = await request.json()
        return JSONResponse({"ok": True})

    monkeypatch.setattr(strict_proxy, "chat", actor)
    response = post(actor_body(), "trial-123::actor-random-route")
    assert response.status_code == 200
    assert seen["token"] == "Bearer private-actor-token"
    assert {item["function"]["name"] for item in seen["body"]["tools"]} == strict_proxy.ALLOWED_TOOLS
    assert post(actor_body(), "trial-123::wrong-route").status_code == 403
    assert post(actor_body(), "actor-random-route").status_code == 403


def test_actor_rejects_missing_or_duplicate_supported_tools(routes, monkeypatch):
    body = actor_body()
    body["tools"].pop(0)
    assert post(body, "private-actor-token").status_code == 400
    body = actor_body()
    body["tools"].append(body["tools"][0])
    assert post(body, "private-actor-token").status_code == 400


def test_direct_actor_accepts_only_private_token(routes, monkeypatch):
    monkeypatch.setenv("WB_SUBSET_LOCAL_PROXY", "0")

    async def actor(_request):
        return JSONResponse({"ok": True})

    monkeypatch.setattr(strict_proxy, "chat", actor)
    assert post(actor_body(), "private-actor-token").status_code == 200
    assert post(actor_body(), "trial-123::actor-random-route").status_code == 403


def test_slow_proxied_actor_sends_keepalive_before_completion(routes, monkeypatch):
    async def actor(_request):
        await asyncio.sleep(0.02)

        async def output():
            yield b'data: {"choices":[]}\n\ndata: [DONE]\n\n'

        return StreamingResponse(output(), media_type="text/event-stream")

    monkeypatch.setattr(subset_bridge, "_SSE_IDLE_SECONDS", 0.001)
    monkeypatch.setattr(strict_proxy, "chat", actor)
    response = post({**actor_body(), "stream": True}, "trial-123::actor-random-route")
    assert response.status_code == 200
    assert response.text.startswith(": keep-alive\n\n")
    assert response.text.endswith('data: {"choices":[]}\n\ndata: [DONE]\n\n')


def test_verifier_preserves_multimodal_messages_without_calling_actor(routes, monkeypatch):
    monkeypatch.setenv("WB_SUBSET_JUDGE_MODEL", "vision-model")
    monkeypatch.setenv("WB_SUBSET_JUDGE_API_KEY", "upstream-key")
    monkeypatch.setenv("WB_SUBSET_JUDGE_URL", "https://example.test/v1/chat/completions")
    captured = {}

    class Upstream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, *, json, headers):
            captured.update(url=url, body=json, headers=headers)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def actor(_request):
        raise AssertionError("verifier inputs entered Actor route")

    body = {"model": "verifier-route", "max_tokens": 4096, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Inspect screenshot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]}]}
    monkeypatch.setattr(subset_bridge.httpx, "AsyncClient", lambda **_: Upstream())
    monkeypatch.setattr(strict_proxy, "chat", actor)
    assert asyncio.run(subset_bridge._forward_judge(body)).status_code == 200
    assert captured["body"]["model"] == "vision-model"
    assert captured["body"]["messages"] == body["messages"]
    assert captured["body"]["max_tokens"] == 4096
    assert captured["body"]["stream"] is False


def test_verifier_auth_is_separate_from_actor(routes, monkeypatch):
    async def forward(_body):
        return JSONResponse({"ok": True})

    monkeypatch.setattr(subset_bridge, "_forward_judge", forward)
    body = {"model": "verifier-route", "messages": [{"role": "user", "content": "artifact"}]}
    assert post(body, "private-verifier-token").status_code == 200
    assert post(body, "private-actor-token").status_code == 403
    assert post(body, "verifier-route").status_code == 403
    monkeypatch.setenv("WB_SUBSET_JUDGE_TOKEN", "private-actor-token")
    assert post(body, "private-actor-token").status_code == 503
