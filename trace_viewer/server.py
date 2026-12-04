"""Loopback HTTP server for the trace viewer.

The server exposes only projections produced by :class:`trace_viewer.loader.RunLoader`
and three fixed static assets.  It deliberately has no write endpoint and no
general-purpose file-serving route.
"""
from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .loader import RunLoader


STATIC_ROOT = Path(__file__).with_name("static")
_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
_SECURITY_HEADERS = {
    "Cache-Control": "no-store, max-age=0",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _safe_key(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and "/" not in value and "\\" not in value and "\x00" not in value


def make_handler(loader: RunLoader) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to one immutable run index."""

    class TraceViewerHandler(BaseHTTPRequestHandler):
        server_version = "TraceViewer/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover - stderr only
            sys.stderr.write("[trace-viewer] " + fmt % args + "\n")

        def _send(self, status: int, body: bytes, content_type: str, *, head: bool = False) -> None:
            self.send_response(status)
            for key, value in _SECURITY_HEADERS.items():
                self.send_header(key, value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _json(self, status: int, value: Any, *, head: bool = False) -> None:
            self._send(status, _json_bytes(value), "application/json; charset=utf-8", head=head)

        def _not_found(self, detail: str = "not found", *, head: bool = False) -> None:
            self._json(HTTPStatus.NOT_FOUND, {"error": detail}, head=head)

        def _serve_static(self, path: str, *, head: bool = False) -> None:
            entry = _STATIC_FILES.get(path)
            if entry is None:
                self._not_found(head=head)
                return
            name, content_type = entry
            try:
                body = (STATIC_ROOT / name).read_bytes()
            except OSError:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "static asset unavailable"}, head=head)
                return
            self._send(HTTPStatus.OK, body, content_type, head=head)

        def _handle_api(self, path: str, query: dict[str, list[str]], *, head: bool = False) -> None:
            try:
                if path == "/api/run":
                    self._json(HTTPStatus.OK, loader.run_index(), head=head)
                    return
                if not path.startswith("/api/task/"):
                    self._not_found(head=head)
                    return

                raw_parts = path[len("/api/task/"):].split("/")
                parts = [unquote(part) for part in raw_parts]
                if not parts or not all(_safe_key(part) for part in parts):
                    self._not_found("invalid task route", head=head)
                    return
                task_key = parts[0]
                if len(parts) == 1:
                    self._json(HTTPStatus.OK, loader.task_detail(task_key), head=head)
                    return
                if len(parts) == 3 and parts[1] == "data":
                    table_key = parts[2]
                    values = query or {}
                    try:
                        offset = int((values.get("offset") or ["0"])[0])
                        limit = int((values.get("limit") or ["50"])[0])
                    except ValueError:
                        self._json(HTTPStatus.BAD_REQUEST, {"error": "offset and limit must be integers"}, head=head)
                        return
                    search = (values.get("q") or [""])[0]
                    self._json(
                        HTTPStatus.OK,
                        loader.data_page(task_key, table_key, offset=offset, limit=limit, query=search),
                        head=head,
                    )
                    return
                if len(parts) == 3 and parts[1] == "api":
                    self._json(HTTPStatus.OK, loader.api_call(task_key, parts[2]), head=head)
                    return
                self._not_found(head=head)
            except KeyError as exc:
                self._not_found(str(exc.args[0]) if exc.args else "not found", head=head)
            except (OSError, ValueError) as exc:
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": type(exc).__name__}, head=head)
            except Exception as exc:  # pragma: no cover - defensive boundary
                self.log_message("unhandled request error: %s", type(exc).__name__)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"}, head=head)

        def _dispatch(self, *, head: bool = False) -> None:
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/"):
                self._handle_api(path, parse_qs(parsed.query, keep_blank_values=True), head=head)
            elif path.startswith("/api"):
                self._not_found(head=head)
            else:
                self._serve_static(path, head=head)

        def do_GET(self) -> None:  # noqa: N802 - stdlib API
            self._dispatch()

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib API
            self._dispatch(head=True)

        def do_POST(self) -> None:  # noqa: N802 - stdlib API
            self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read-only viewer"}, head=False)

        do_PUT = do_POST
        do_PATCH = do_POST
        do_DELETE = do_POST

    return TraceViewerHandler


def create_server(run_dir: str | Path, host: str = "127.0.0.1", port: int = 8767) -> ThreadingHTTPServer:
    loader = RunLoader(run_dir)
    return ThreadingHTTPServer((host, port), make_handler(loader))
