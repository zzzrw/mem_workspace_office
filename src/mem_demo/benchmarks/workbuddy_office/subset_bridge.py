"""Route cross-domain CBC requests through the existing strict CoMem bridge.

The verifier route is isolated from the Actor and memory session. In local
proxy mode CBC authenticates with ``<trial>::<model_route>``. Use a fresh,
unguessable Actor model route for each run and a distinct verifier token.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mem_demo.benchmarks.workbuddy_office import strict_proxy


app = FastAPI()
logger = logging.getLogger(__name__)
_SSE_IDLE_SECONDS = 5


@app.get("/health")
async def health() -> dict[str, str]:
    return await strict_proxy.health()


@app.post("/internal/session/close")
async def close_session(request: Request):
    return await strict_proxy.close_session(request)


def _bearer(request: Request) -> str:
    value = request.headers.get("authorization", "")
    return value[7:] if value.startswith("Bearer ") else ""


def _actor_token(token: str, route: str, private_token: str) -> bool:
    if not token or not private_token:
        return False
    if secrets.compare_digest(token, private_token):
        return True
    if os.environ.get("WB_SUBSET_LOCAL_PROXY") != "1":
        return False
    trial, separator, suffix = token.rpartition("::")
    return bool(trial and separator and route and secrets.compare_digest(suffix, route))


def _judge_url() -> str:
    url = os.environ.get("WB_SUBSET_JUDGE_URL") or os.environ.get("WB_OFFICE_UPSTREAM_URL", "")
    parsed = urlsplit(url)
    if parsed.username or parsed.password or not parsed.hostname:
        raise ValueError("invalid verifier endpoint")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}
    ):
        raise ValueError("invalid verifier endpoint")
    return url


async def _forward_judge(body: dict) -> Response:
    model = os.environ.get("WB_SUBSET_JUDGE_MODEL", "")
    key = os.environ.get("WB_SUBSET_JUDGE_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    if not model or not key:
        return JSONResponse({"error": "verifier model configuration unavailable"}, status_code=503)
    try:
        url = _judge_url()
        payload = dict(body)
        payload["model"] = model
        payload["stream"] = False
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            response = await client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
    except (httpx.HTTPError, ValueError):
        return JSONResponse({"error": "verifier upstream failed"}, status_code=502)
    return Response(response.content, status_code=response.status_code, media_type="application/json")


async def _stream_through_proxy(request: Request) -> Response:
    """Keep an authenticated CBC stream open during slow Actor or memory inference."""
    pending = asyncio.create_task(strict_proxy.chat(request))
    try:
        await asyncio.wait({pending}, timeout=_SSE_IDLE_SECONDS)
    except BaseException:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        raise
    if pending.done():
        return pending.result()

    async def frames():
        try:
            while not pending.done():
                yield b": keep-alive\n\n"
                await asyncio.wait({pending}, timeout=_SSE_IDLE_SECONDS)
            response = pending.result()
            if isinstance(response, StreamingResponse):
                async for chunk in response.body_iterator:
                    yield chunk
            else:
                # An HTTP status can no longer change once the stream starts.
                # Deliver the strict proxy's structured error as an SSE event.
                yield b"data: " + response.body + b"\n\n"
                yield b"data: [DONE]\n\n"
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    return StreamingResponse(frames(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/v1/chat/completions")
async def route_request(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError):
        return JSONResponse({"error": "invalid request"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "invalid request"}, status_code=400)

    token = _bearer(request)
    actor_route = os.environ.get("WB_OFFICE_ROUTE", "office-strict")
    private_token = os.environ.get("WB_OFFICE_ROUTE_TOKEN", "")
    judge_route = os.environ.get("WB_SUBSET_JUDGE_ROUTE", "")
    judge_token = os.environ.get("WB_SUBSET_JUDGE_TOKEN", "")
    model = body.get("model")
    if judge_route and (judge_route == actor_route or judge_token in {actor_route, private_token, ""}):
        return JSONResponse({"error": "invalid verifier route configuration"}, status_code=503)
    if judge_route and model == judge_route:
        if not judge_token or not secrets.compare_digest(token, judge_token):
            return JSONResponse({"error": "invalid verifier route"}, status_code=403)
        return await _forward_judge(body)
    if model != actor_route or not _actor_token(token, actor_route, private_token):
        return JSONResponse({"error": "invalid Actor route"}, status_code=403)

    # CBC advertises unrelated tools with schemas unsuitable for this Actor.
    # Use the same tool surface as the existing Office CoMem experiments.
    tools = body.get("tools")
    if isinstance(tools, list):
        body["tools"] = [
            tool for tool in tools
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
            and tool["function"].get("name") in strict_proxy.ALLOWED_TOOLS
        ]
    try:
        strict_tools = strict_proxy.prepare_request(
            body, actor_route, suite=os.environ.get("WB_BENCH_SUBSET", "office")
        )["tools"]
        if {tool["function"]["name"] for tool in strict_tools} != strict_proxy.ALLOWED_TOOLS:
            raise ValueError("CBC tool allowlist mismatch")
    except (ValueError, KeyError, TypeError):
        logger.warning("CBC strict request shape rejected; subset=%s", os.environ.get("WB_BENCH_SUBSET", "office"))
        return JSONResponse({"error": "strict request rejected"}, status_code=400)
    headers = [(key, value) for key, value in request.scope["headers"] if key != b"authorization"]
    headers.append((b"authorization", f"Bearer {private_token}".encode()))
    actor_request = Request({**request.scope, "headers": headers}, receive=request.receive)
    actor_request._json = body
    if body.get("stream") is True and os.environ.get("WB_SUBSET_LOCAL_PROXY") == "1":
        return await _stream_through_proxy(actor_request)
    return await strict_proxy.chat(actor_request)
