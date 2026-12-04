import json
import os
import threading
import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mem_demo.clients import JsonHttpClient, OpenAICompatibleActor
from mem_demo.protocol import ObservationFrame, TaskSpec, ToolSpec


@pytest.mark.parametrize("response", [{}, {"choices": []}, {"choices": None},
                                    {"choices": [{"message": None}]},
                                    {"choices": [{"message": {"content": []}}]}])
def test_malformed_chat_envelope_is_rejected(response):
    from mem_demo.clients import _chat_content
    with pytest.raises(ValueError):
        _chat_content(response)


class _Handler(BaseHTTPRequestHandler):
    paths: list[str] = []
    auth: list[str] = []

    def do_POST(self):  # noqa: N802 - stdlib hook
        self.paths.append(self.path)
        self.auth.append(self.headers.get("Authorization", ""))
        payload = {"choices": [{"message": {"content": json.dumps({"kind": "tool_call", "name": "fake.observe", "arguments": {}})}}]}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return None


def test_openai_compatible_actor_is_independent_http_call(monkeypatch) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("TEST_ACTOR_KEY", "secret")
        client = JsonHttpClient(f"http://127.0.0.1:{server.server_port}", api_key_env="TEST_ACTOR_KEY")
        actor = OpenAICompatibleActor(client, "fake-model")
        action = actor.decide(
            TaskSpec("fake", "1", "t", "do it"),
            ObservationFrame([], [ToolSpec("fake.observe")]),
            {"h": "", "g": ""},
            [],
        )
        assert action.name == "fake.observe"
        assert _Handler.paths == ["/v1/chat/completions"]
        assert _Handler.auth == ["Bearer secret"]
    finally:
        server.shutdown()
        server.server_close()
        _Handler.paths.clear()
        _Handler.auth.clear()
