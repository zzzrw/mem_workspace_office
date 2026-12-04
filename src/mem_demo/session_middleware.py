"""Session-scoped middleware primitives for model API integrations.

The middleware deliberately knows nothing about CBC, Harbor, or a benchmark.
It accepts an explicitly authenticated trial token, serializes requests within
that session, and permits different sessions to proceed concurrently.  A
MemoryCore implementation can be supplied by the caller; this module does not
invent a provider-specific memory API.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError


MEMORY_CONTEXT_START = "<MEMORY_CONTEXT>"
MEMORY_CONTEXT_END = "</MEMORY_CONTEXT>"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$")


class SessionMiddlewareError(RuntimeError):
    """Base class for fail-closed session middleware errors."""


class UnknownSessionError(SessionMiddlewareError):
    """The request did not present a registered trial credential."""


class ClosedSessionError(SessionMiddlewareError):
    """The request arrived after its trial session had been closed."""


class DuplicateSessionError(SessionMiddlewareError):
    """A token or session id was attempted with a conflicting identity."""


class MemoryCoreError(SessionMiddlewareError):
    """The independent Memory Core rejected or failed an update."""


@dataclass(frozen=True)
class TrialIdentity:
    """Stable identity carried by one benchmark attempt."""

    run_id: str
    task_id: str
    attempt_id: str
    session_id: str

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("task_id", self.task_id),
            ("attempt_id", self.attempt_id),
            ("session_id", self.session_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not _SESSION_ID_RE.fullmatch(self.session_id):
            raise ValueError("session_id contains unsupported characters or length")

    def as_dict(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class MemoryUpdate:
    """Provider-neutral result returned by a Memory Core update."""

    context: str
    status: str = "updated"
    cursor: str | None = None
    error: str | None = None
    covered_turns: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.context, str):
            raise ValueError("memory context must be a string")
        if not isinstance(self.status, str) or not self.status:
            raise ValueError("memory update status must be a non-empty string")
        if self.cursor is not None and not isinstance(self.cursor, str):
            raise ValueError("memory update cursor must be a string or null")
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("memory update error must be a string or null")
        if type(self.covered_turns) is not int or self.covered_turns < 0:
            raise ValueError("covered_turns must be a non-negative integer")


class MemoryCore(Protocol):
    """Minimal adapter contract for an independent Memory Core service."""

    def observe(
        self,
        identity: TrialIdentity,
        request_body: dict[str, Any],
        *,
        request_hash: str,
        sequence: int,
        previous_context: str,
    ) -> MemoryUpdate:
        """Consume one new model request and return the current context."""

    def close(self, identity: TrialIdentity) -> None:
        """Close and persist/flush one session, if the provider needs it."""


class StrictJsonTransport(Protocol):
    """Transport seam used to test provider-enforced strict requests."""

    def post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        ...


class UrllibStrictJsonTransport:
    """Small no-redirect JSON transport for the strict Memory Core path."""

    def __init__(self, *, timeout_seconds: float = 60.0) -> None:
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds

    def post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib_request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as response:
                raw = response.read(8 * 1024 * 1024 + 1)
        except (HTTPError, URLError, TimeoutError):
            raise RuntimeError("strict Memory Core transport failed") from None
        if len(raw) > 8 * 1024 * 1024:
            raise RuntimeError("strict Memory Core response is too large")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError("strict Memory Core response was not JSON") from None
        if not isinstance(decoded, dict):
            raise RuntimeError("strict Memory Core response was not an object")
        return decoded


MEMORY_UPDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "context": {"type": "string"},
        "cursor": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["context", "cursor"],
    "additionalProperties": False,
}


class StrictJsonMemoryCore:
    """Provider-facing Memory Core adapter using an enforced JSON Schema.

    Provider support is part of the service contract: this adapter sends the
    schema and ``strict=true`` and rejects any response outside the exact
    response object. It never downgrades to JSON mode.
    """

    def __init__(self, *, url: str, model: str, api_key: str,
                 transport: StrictJsonTransport | None = None,
                 max_output_tokens: int = 2048) -> None:
        for name, value in (("url", url), ("model", model), ("api_key", api_key)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        self.url = url
        self.model = model
        self.api_key = api_key
        self.max_output_tokens = max_output_tokens
        self.transport = transport or UrllibStrictJsonTransport()

    @staticmethod
    def _messages(request_body: dict[str, Any], previous_context: str) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "Update durable memory from the supplied model request. "
                    "Return only the enforced memory schema. Do not include credentials "
                    "or hidden evaluator data."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({
                    "previous_context": previous_context,
                    "request": request_body,
                }, ensure_ascii=False, allow_nan=False),
            },
        ]

    def observe(self, identity: TrialIdentity, request_body: dict[str, Any], *,
                request_hash: str, sequence: int,
                previous_context: str) -> MemoryUpdate:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "stream": False,
            "messages": self._messages(request_body, previous_context),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "memory_context_update",
                    "strict": True,
                    "schema": MEMORY_UPDATE_SCHEMA,
                },
            },
            "metadata": {
                **identity.as_dict(),
                "request_hash": request_hash,
                "sequence": sequence,
            },
        }
        try:
            response = self.transport.post(
                self.url,
                {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                payload,
            )
            choices = response["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("strict Memory Core response must contain one choice")
            message = choices[0]["message"]
            if not isinstance(message, dict) or message.get("refusal"):
                raise ValueError("strict Memory Core response was refused")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("strict Memory Core response content is not text")
            value = json.loads(content)
            if (not isinstance(value, dict) or set(value) != {"context", "cursor"}
                    or not isinstance(value["context"], str)
                    or (value["cursor"] is not None and not isinstance(value["cursor"], str))):
                raise ValueError("strict Memory Core response does not match schema")
            return MemoryUpdate(context=value["context"], cursor=value["cursor"])
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
            raise MemoryCoreError("strict Memory Core response failed schema validation") from None

    def close(self, identity: TrialIdentity) -> None:
        """No implicit flush call; closure is owned by the middleware."""
        return None


@dataclass
class _SessionState:
    identity: TrialIdentity
    token_digest: str
    context: str = ""
    cursor: str | None = None
    sequence: int = 0
    seen_requests: set[str] = field(default_factory=set)
    request_contexts: dict[str, tuple[str, str | None, int]] = field(default_factory=dict)
    request_bodies: dict[str, dict[str, Any]] = field(default_factory=dict)
    closed: bool = False
    close_audit: "MiddlewareAudit | None" = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


@dataclass(frozen=True)
class MiddlewareAudit:
    """Small sidecar record; it intentionally excludes prompt contents."""

    identity: TrialIdentity
    request_hash: str
    sequence: int
    duplicate: bool
    injected: bool
    injection_position: str
    context_hash: str | None
    memory_status: str
    elapsed_ms: float
    cursor: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.identity.as_dict(),
            "request_hash": self.request_hash,
            "sequence": self.sequence,
            "duplicate": self.duplicate,
            "memory": {
                "injected": self.injected,
                "position": self.injection_position,
                "context_hash": self.context_hash,
                "status": self.memory_status,
                "duplicate": self.duplicate,
                "elapsed_ms": round(self.elapsed_ms, 3),
                "cursor": self.cursor,
            },
        }


@dataclass(frozen=True)
class MiddlewareResult:
    body: dict[str, Any]
    audit: MiddlewareAudit


class SessionRegistry:
    """Thread-safe token-to-trial registry.

    Only SHA-256 token digests are retained.  There is no process-global
    current-task slot: every request must resolve through its own credential.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_token: dict[str, _SessionState] = {}
        self._by_session: dict[str, _SessionState] = {}

    @staticmethod
    def digest_token(token: str) -> str:
        if not isinstance(token, str) or not token:
            raise ValueError("route token must be a non-empty string")
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def register(self, token: str, identity: TrialIdentity) -> None:
        digest = self.digest_token(token)
        with self._lock:
            existing_token = self._by_token.get(digest)
            if existing_token is not None:
                if existing_token.identity != identity:
                    raise DuplicateSessionError("route token is already bound to another trial")
                if existing_token.closed:
                    raise ClosedSessionError("route token belongs to a closed session")
                return
            existing_session = self._by_session.get(identity.session_id)
            if existing_session is not None:
                raise DuplicateSessionError("session_id is already bound to a route token")
            state = _SessionState(identity=identity, token_digest=digest)
            self._by_token[digest] = state
            self._by_session[identity.session_id] = state

    def resolve(self, token: str) -> _SessionState:
        digest = self.digest_token(token)
        with self._lock:
            state = self._by_token.get(digest)
            if state is None:
                raise UnknownSessionError("unknown trial route token")
            if state.closed:
                raise ClosedSessionError("trial session is closed")
            return state

    def close(self, token: str) -> _SessionState:
        digest = self.digest_token(token)
        with self._lock:
            state = self._by_token.get(digest)
            if state is None:
                raise UnknownSessionError("unknown trial route token")
        with state.lock:
            if state.closed:
                return state
            state.closed = True
        with self._lock:
            self._by_token.pop(digest, None)
            self._by_session.pop(state.identity.session_id, None)
        return state

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_token)


def canonical_request_hash(body: dict[str, Any], request_id: str | None = None) -> str:
    """Hash the original request, optionally binding it to an explicit id."""

    if not isinstance(body, dict):
        raise ValueError("model request must be a JSON object")
    if request_id is not None and (not isinstance(request_id, str) or not request_id):
        raise ValueError("request_id must be a non-empty string or null")
    payload = {"request_id": request_id, "body": body}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _context_hash(context: str) -> str:
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _memory_message(context: str) -> dict[str, str]:
    return {
        "role": "system",
        "content": (
            f"{MEMORY_CONTEXT_START}\n"
            f"{context}\n"
            f"{MEMORY_CONTEXT_END}"
        ),
    }


def completed_tool_turns(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return half-open spans of complete CBC tool calls and their results.

    A span is eligible for replacement only after a separate H/G commit covers
    it. Never infer coverage from the presence of a memory context alone.
    """
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if isinstance(message, dict) and message.get("role") == "tool":
            break
        if not isinstance(message, dict) or message.get("role") != "assistant" or not isinstance(calls, list) or not calls:
            index += 1
            continue
        ids = [call.get("id") if isinstance(call, dict) else None for call in calls]
        if any(not isinstance(call_id, str) or not call_id for call_id in ids) or len(set(ids)) != len(ids):
            break
        end = index + 1 + len(ids)
        results = messages[index + 1:end]
        if (len(results) == len(ids) and all(isinstance(result, dict) and
                result.get("role") == "tool" for result in results) and
                {result.get("tool_call_id") for result in results} == set(ids)):
            spans.append((index, end))
            index = end
        else:
            break
    return spans


def project_covered_history(
    messages: list[dict[str, Any]], *, covered_turns: int, recent_turns: int,
) -> tuple[list[dict[str, Any]], int]:
    """Remove only committed, complete tool turns outside the recent window.

    ``covered_turns`` is an explicit count from the committed Memory store,
    never an inferred request count or provider cursor. All other messages
    retain their original order and content.
    """
    if type(covered_turns) is not int or covered_turns < 0:
        raise ValueError("covered_turns must be non-negative")
    if type(recent_turns) is not int or recent_turns < 0:
        raise ValueError("recent_turns must be non-negative")
    spans = completed_tool_turns(messages)
    if covered_turns > len(spans):
        raise ValueError("coverage exceeds complete tool history")
    removable = spans[:min(covered_turns, max(0, len(spans) - recent_turns))]
    removed = {index for start, end in removable for index in range(start, end)}
    return [copy.deepcopy(message) for index, message in enumerate(messages)
            if index not in removed], len(removable)


def committed_covered_turns(h_covered: int, g_covered: int, *, g_enabled: bool) -> int:
    """Only stores active in this condition must cover a raw-history prefix."""
    if (type(h_covered) is not int or h_covered < 0 or
            type(g_covered) is not int or g_covered < 0 or
            type(g_enabled) is not bool):
        raise ValueError("invalid H/G coverage state")
    return min(h_covered, g_covered) if g_enabled else h_covered


class SessionMemoryMiddleware:
    """Inject a fixed memory block while preserving the CBC request contract.

    ``mode='passthrough'`` is the Control-safe default.  ``empty_block`` and
    ``context`` are explicit experiment modes; neither changes tools or the
    original messages.  The middleware adds one standalone system message at a
    fixed position and rejects requests that already contain its marker rather
    than silently rewriting or duplicating history.
    """

    MODES = frozenset({"passthrough", "empty_block", "context"})
    POSITION = "system_prefix"

    def __init__(self, core: MemoryCore, *, mode: str = "passthrough",
                 recent_turns: int = 5) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown memory middleware mode: {mode}")
        if type(recent_turns) is not int or recent_turns < 0:
            raise ValueError("recent_turns must be a non-negative integer")
        self.core = core
        self.mode = mode
        self.recent_turns = recent_turns
        self.registry = SessionRegistry()
        self._closed_audits: dict[str, MiddlewareAudit] = {}
        self._close_lock = threading.RLock()

    def register(self, token: str, identity: TrialIdentity) -> None:
        self.registry.register(token, identity)

    def process(
        self,
        token: str,
        body: dict[str, Any],
        *,
        request_id: str | None = None,
    ) -> MiddlewareResult:
        state = self.registry.resolve(token)
        started = time.perf_counter()
        request_hash = canonical_request_hash(body, request_id)
        with state.lock:
            if state.closed:
                raise ClosedSessionError("trial session is closed")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise SessionMiddlewareError("model request must contain messages")
            if any(
                isinstance(message, dict)
                and isinstance(message.get("content"), str)
                and MEMORY_CONTEXT_START in message["content"]
                for message in messages
            ):
                raise SessionMiddlewareError("request already contains a memory context block")
            duplicate = request_hash in state.seen_requests
            if duplicate and self.mode == "context":
                cached = state.request_contexts[request_hash]
                return MiddlewareResult(
                    body=copy.deepcopy(state.request_bodies[request_hash]),
                    audit=MiddlewareAudit(
                        identity=state.identity, request_hash=request_hash,
                        sequence=cached[2], duplicate=True, injected=True,
                        injection_position=self.POSITION,
                        context_hash=_context_hash(cached[0]),
                        memory_status="deduplicated",
                        elapsed_ms=(time.perf_counter() - started) * 1000,
                        cursor=cached[1],
                    ),
                )
            needs_core = self.mode == "context" and not duplicate
            if needs_core:
                next_sequence = state.sequence + 1
                try:
                    update = self.core.observe(
                        state.identity,
                        copy.deepcopy(body),
                        request_hash=request_hash,
                        sequence=next_sequence,
                        previous_context=state.context,
                    )
                except Exception as exc:  # provider errors fail closed
                    error_type = type(exc).__name__
                    detail = str(exc)
                    if len(detail) > 160:
                        detail = detail[:160]
                    raise MemoryCoreError(
                        f"Memory Core update failed: {error_type}: {detail}"
                    ) from None
                if not isinstance(update, MemoryUpdate):
                    raise MemoryCoreError("Memory Core returned an invalid update")
                if update.error:
                    raise MemoryCoreError("Memory Core returned an error update")
                try:
                    projected, _ = project_covered_history(
                        messages, covered_turns=update.covered_turns,
                        recent_turns=self.recent_turns,
                    )
                except ValueError:
                    raise MemoryCoreError("Memory Core coverage exceeds validated history") from None
                state.context = update.context
                state.cursor = update.cursor
                state.sequence = next_sequence
                state.seen_requests.add(request_hash)
                state.request_contexts[request_hash] = (state.context, state.cursor, state.sequence)

            output = copy.deepcopy(body)
            messages = projected if needs_core else output["messages"]

            injected = self.mode != "passthrough"
            if injected:
                context = (state.request_contexts[request_hash][0] if duplicate
                           and self.mode == "context" else
                           state.context if self.mode == "context" else "")
                messages.insert(0, _memory_message(context))
            output["messages"] = messages
            if needs_core:
                state.request_bodies[request_hash] = copy.deepcopy(output)
            audit = MiddlewareAudit(
                identity=state.identity,
                request_hash=request_hash,
                sequence=(state.request_contexts[request_hash][2] if duplicate
                          and self.mode == "context" else state.sequence),
                duplicate=duplicate,
                injected=injected,
                injection_position=self.POSITION if injected else "none",
                context_hash=_context_hash(context) if injected else None,
                memory_status=("bypassed" if self.mode == "passthrough" else
                               "deduplicated" if duplicate else "updated"),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                cursor=(state.request_contexts[request_hash][1] if duplicate
                        and self.mode == "context" else state.cursor),
            )
            return MiddlewareResult(body=output, audit=audit)

    def close(self, token: str) -> MiddlewareAudit:
        with self._close_lock:
            digest = self.registry.digest_token(token)
            previous = self._closed_audits.get(digest)
            if previous is not None:
                return MiddlewareAudit(
                    identity=previous.identity, request_hash=previous.request_hash,
                    sequence=previous.sequence, duplicate=True,
                    injected=previous.injected, injection_position=previous.injection_position,
                    context_hash=previous.context_hash, memory_status="closed",
                    elapsed_ms=0.0, cursor=previous.cursor,
                )
            state = self.registry.resolve(token)
            with state.lock:
                started = time.perf_counter()
                try:
                    self.core.close(state.identity)
                except Exception as exc:
                    raise MemoryCoreError(
                        f"Memory Core close failed: {type(exc).__name__}"
                    ) from None
                self.registry.close(token)
                audit = MiddlewareAudit(
                    identity=state.identity,
                    request_hash="",
                    sequence=state.sequence,
                    duplicate=False,
                    injected=False,
                    injection_position="none",
                    context_hash=_context_hash(state.context) if state.context else None,
                    memory_status="closed",
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    cursor=state.cursor,
                )
                self._closed_audits[digest] = audit
                return audit
