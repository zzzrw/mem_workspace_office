"""Test-only scripted policy and local HTTP services."""
from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mem_demo.protocol import Action, ObservationFrame, TaskSpec


class PublicEmailActor:
    """Scripted policy for one pinned synthetic task, using public results only."""
    def __init__(self):
        self.calls = 0

    def decide(self, task, observation, memory, recent):
        if task.instruction.lower() != "delete my last email from nadia":
            raise ValueError("offline fixture only supports the pinned Nadia email task")
        self.calls += 1
        if self.calls == 1:
            return Action(kind="tool_call", name="email.search_emails", arguments={"query": "nadia"})
        if self.calls == 2:
            rows = json.loads(observation.messages[0]["content"])
            found = [row for row in rows if "nadia" in row["sender/recipient"].lower()]
            last = max(found, key=lambda row: row["sent_datetime"])
            return Action(kind="tool_call", name="email.delete_email", arguments={"email_id": last["email_id"]})
        return Action(kind="finish", answer="Deleted the latest email from Nadia.")


@contextmanager
def workbench_mock_services(*, compression_probabilities=(0.9,)):
    """Three protocol-compatible loopback endpoints; no external connections.

    Model outputs and probabilities are scripted. Ephemeral credentials are used
    only by the fixture and previous environment values are restored on exit.
    """
    from mem_demo.memory import MemoryUpdate
    roles = ("actor", "memory", "jev")
    variables = {role: f"MEM_DEMO_OFFLINE_{role.upper()}_KEY" for role in roles}
    prior = {name: os.environ.get(name) for name in variables.values()}
    credentials = {role: f"offline-{role}-{uuid.uuid4().hex}" for role in roles}
    for role, name in variables.items():
        os.environ[name] = credentials[role]
    policy = PublicEmailActor()
    calls = {role: 0 for role in roles}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("invalid body size")
                payload = json.loads(self.rfile.read(length))
                role = payload["model"].removeprefix("offline-")
                if role not in roles:
                    raise ValueError("unknown fixture role")
                expected_path = "/v1/systemone" if role == "jev" else "/v1/chat/completions"
                if self.path != expected_path:
                    raise ValueError("unexpected endpoint")
                if self.headers.get("Authorization") != f"Bearer {credentials[role]}":
                    self._send(401, {"error": "offline fixture auth failed"})
                    return
                requests.append({"role": role, "path": self.path, "payload": payload})
                calls[role] += 1
                if role == "jev":
                    trigger = "should_compress" in payload["questions"]
                    index = sum("should_compress" in r["payload"].get("questions", {}) for r in requests) - 1
                    probability = compression_probabilities[min(index, len(compression_probabilities) - 1)] if trigger else 0.9
                    response = {"model": "offline-jev", "mock": True, "answers": {
                        key: {"type": "noul", "noul": probability} for key in payload["questions"]
                    }}
                else:
                    body = json.loads(payload["messages"][1]["content"])
                    if role == "actor":
                        action = policy.decide(TaskSpec(**body["task"]), ObservationFrame(**body["observation"]),
                                               body["memory"], body["recent"])
                        content = action.as_dict()
                    else:
                        update = MemoryUpdate("Visible tool state retained.", "Track the requested email deletion.",
                                              [body["events"][-1]["event_id"]])
                        content = {"h": update.h, "g": update.g, "evidence_ids": update.evidence_ids}
                    response = {"choices": [{"message": {"content": json.dumps(content)}}], "mock": True}
                self._send(200, response)
            except Exception:
                self._send(400, {"error": "invalid offline fixture request"})

        def _send(self, status, payload):
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            try:
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    server = None
    thread = None
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield {"base_url": f"http://127.0.0.1:{server.server_port}", "api_key_env": variables,
               "calls": calls, "requests": requests}
    finally:
        if server is not None:
            if thread is not None:
                server.shutdown()
                thread.join(timeout=2)
            server.server_close()
        for name, old in prior.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
