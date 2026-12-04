import json

import pytest

from mem_demo.clients import (CloudflareClef, JsonHttpClient, OpenAICompatibleActor,
                              OpenAICompatibleMemory, TypeSafeJev, _responses_content)
from mem_demo.diagnostics import ResponseFailure
from mem_demo.protocol import ObservationFrame, TaskSpec, ToolSpec
from test_api_workflow import service


def response_message(content):
    return {"status": "completed", "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": json.dumps(content)}]}],
        "usage": {"input_tokens": 17, "output_tokens": 9}}


def test_deepseek_strict_payload_and_action(monkeypatch):
    observation = ObservationFrame([], [ToolSpec("email.delete_email", parameters={
        "type": "object", "properties": {"email_id": {"type": "string"}},
        "required": ["email_id"], "additionalProperties": False,
    })])
    seen = {}
    def respond(path, data):
        seen.update(data)
        assert path == "/chat/completions"
        assert data["max_tokens"] == 8192
        assert data["tool_choice"] == "auto"
        assert data["thinking"] == {"type": "enabled"}
        assert [message["role"] for message in data["messages"]] == ["system", "user"]
        assert "native function call" in data["messages"][0]["content"]
        assert "Respond with one JSON object" not in data["messages"][0]["content"]
        assert "response_format" not in data
        function = data["tools"][0]["function"]
        assert function["strict"] is True
        assert function["parameters"]["required"] == ["email_id"]
        return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
            "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": function["name"], "arguments": '{"email_id":"x"}'}}]}}]}
    with service(respond) as (url, records):
        http = JsonHttpClient("https://api.deepseek.com/beta", api_key_env="UNUSED", api_key="dummy", max_retries=0)
        # Swap the transport only; the constructor still validates the official endpoint.
        monkeypatch.setattr(http, "post", lambda path, data: respond("/" + path, data)[1])
        actor = OpenAICompatibleActor(http, "deepseek-chat", max_output_tokens=8192,
                                      api_format="deepseek_strict_tools")
        before = actor.request_body_chars(TaskSpec("fake", "1", "t", "do it"), observation, {}, [])
        assert actor.decide(TaskSpec("fake", "1", "t", "do it"), observation, {}, []).arguments == {"email_id": "x"}
        assert before == len(json.dumps(seen, ensure_ascii=False))
        assert before > len(json.dumps({"messages": seen["messages"]}, ensure_ascii=False))


@pytest.mark.parametrize("choice", [
    {"finish_reason": "length", "message": {"tool_calls": []}},
    {"finish_reason": "stop", "message": {"content": "finished"}},
    {"finish_reason": "tool_calls", "message": {"refusal": "no", "tool_calls": []}},
    {"finish_reason": "tool_calls", "message": {"tool_calls": []}},
    {"finish_reason": "tool_calls", "message": {"tool_calls": [{"type": "function", "function": {
        "name": "mem_finish", "arguments": '{"answer":"x"}'}},
        {"type": "function", "function": {"name": "mem_finish", "arguments": '{"answer":"y"}'}}]}},
])
def test_deepseek_strict_rejects_invalid_choices(choice, monkeypatch):
    http = JsonHttpClient("https://api.deepseek.com/beta", api_key_env="UNUSED", api_key="dummy")
    monkeypatch.setattr(http, "post", lambda *_: {"choices": [choice]})
    actor = OpenAICompatibleActor(http, "deepseek-chat", api_format="deepseek_strict_tools")
    with pytest.raises(ResponseFailure) as failure:
        actor.decide(TaskSpec("fake", "1", "t", "task"), ObservationFrame([], []), {}, [])
    assert failure.value.diagnostic["stage"] == "native_tool_call"
    if choice["finish_reason"] == "length":
        assert failure.value.diagnostic["finish_reason"] == "length"


@pytest.mark.parametrize("api_path", [None, "responses"])
def test_responses_actor_and_memory_use_native_format(monkeypatch, api_path):
    monkeypatch.setenv("PROVIDER_TEST_KEY", "dummy-local-only")
    def respond(path, data):
        assert path == "/" + (api_path or "v1/responses")
        assert data["text"] == {"format": {"type": "json_object"}}
        assert data["store"] is False and data["stream"] is False
        assert "messages" not in data and "max_tokens" not in data
        if data["model"] == "actor":
            assert data["max_output_tokens"] == 512
            return 200, response_message({"kind": "finish", "answer": "done"})
        assert data["max_output_tokens"] == 2048
        return 200, response_message({"h": "h", "g": "g", "evidence_ids": ["evt_1"]})
    with service(respond) as (url, records):
        http = JsonHttpClient(url, api_key_env="PROVIDER_TEST_KEY", max_retries=0)
        task = TaskSpec("fake", "1", "t", "do it")
        actor = OpenAICompatibleActor(http, "actor", api_format="responses", api_path=api_path)
        memory = OpenAICompatibleMemory(http, "memory", api_format="responses", api_path=api_path)
        assert actor.decide(task, ObservationFrame([], []), {}, []).answer == "done"
        assert memory.compress(task, {}, [{"event_id": "evt_1"}]).evidence_ids == ["evt_1"]
        assert http.usage.input_tokens == 34 and http.usage.output_tokens == 18
        assert len(records) == 2


@pytest.mark.parametrize("response", [
    {}, {"status": "incomplete", "output": []},
    {"status": "completed", "output": [], "error": {"message": "secret"}},
    {"status": "completed", "output": [{"type": "function_call"}]},
    {"status": "completed", "output": [{"type": "message", "role": "assistant", "status": "completed",
       "content": [{"type": "refusal", "refusal": "no"}]}]},
    {"status": "completed", "output": []},
])
def test_responses_rejects_incomplete_refusal_and_tool_calls(response):
    with pytest.raises(ValueError):
        _responses_content(response)


def test_clef_reuses_questions_and_counts_nested_usage(monkeypatch):
    monkeypatch.setenv("PROVIDER_TEST_KEY", "dummy-local-only")
    route = "client/v4/accounts/test/ai/run/@cf/cloudflare/clef"
    def respond(path, data):
        assert path == "/" + route
        assert data["model"] == "clef" and isinstance(data["state"], dict)
        return 200, {"success": True, "errors": [], "messages": [], "result": {
            "model": "clef", "answers": {k: {"type": "noul", "noul": .8} for k in data["questions"]},
            "usage": {"input_tokens": 23, "output_tokens": 0}}}
    with service(respond) as (url, records):
        http = JsonHttpClient(url, api_key_env="PROVIDER_TEST_KEY", max_retries=0)
        judge = CloudflareClef(http, api_path=route)
        task = TaskSpec("fake", "1", "t", "task")
        result = judge.judge_compression(task, ObservationFrame([], []), {}, [])
        assert result["probability"] == .8 and result["model"] == "clef"
        assert set(records[0][2]["questions"]) == {"should_compress"}
        assert judge.score_goal_body_chars(task, "g", []) == len(
            json.dumps(judge.score_goal_payload(task, "g", []), ensure_ascii=False)
        )
        assert judge.score_goal(task, "g", [])["answers"]["no_contradiction"]["noul"] == .8
        assert http.usage.input_tokens == 46 and http.usage.output_tokens == 0
        assert http.usage.calls == 2


def test_json_http_client_sends_explicit_user_agent(monkeypatch):
    monkeypatch.setenv("PROVIDER_TEST_KEY", "secret-provider")
    seen = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _limit=-1):
            return b'{"ok": true}'

    def fake_open(_opener, request, timeout):
        seen.update(dict(request.header_items()))
        return Response()

    monkeypatch.setattr("urllib.request.OpenerDirector.open", fake_open)
    JsonHttpClient("https://api.example.test", api_key_env="PROVIDER_TEST_KEY", max_retries=0).post(
        "v1/systemone", {"model": "jev-1.14.0"})
    assert seen["User-agent"] == "mem-demo/1.0"


def test_h_and_g_refresh_gates_send_separate_questions_and_pending_state(monkeypatch):
    monkeypatch.setenv("PROVIDER_TEST_KEY", "dummy-local-only")
    seen = []

    def respond(path, data):
        seen.append(data)
        return 200, {"model": "jev-test", "answers": {
            key: {"type": "noul", "noul": .7} for key in data["questions"]}}

    with service(respond) as (url, _):
        http = JsonHttpClient(url, api_key_env="PROVIDER_TEST_KEY", max_retries=0)
        judge = TypeSafeJev(http, "jev-test")
        task = TaskSpec("fake", "1", "t", "task")
        observation = ObservationFrame([{"role": "environment", "content": "latest"}])
        h_pending = [{"event_ids": ["evt_1", "evt_2"]}]
        g_pending = [{"event_ids": ["evt_3", "evt_4"]}]
        diagnostics = {"covered_through_event_id": "evt_4"}
        h = judge.judge_refresh_h(task, observation, {"h": "state", "g": "goal"}, h_pending, diagnostics)
        g = judge.judge_refresh_g(task, observation, {"h": "state", "g": "goal"}, g_pending, diagnostics)

    assert h["probability"] == g["probability"] == .7
    assert h["prompt_version"] == "jev-refresh-h-v1"
    assert g["prompt_version"] == "jev-refresh-g-v1"
    assert set(seen[0]["questions"]) == {"should_refresh_h"}
    assert set(seen[1]["questions"]) == {"should_refresh_g"}
    assert seen[0]["state"]["store"] == "h" and seen[0]["state"]["pending"] == h_pending
    assert seen[1]["state"]["store"] == "g" and seen[1]["state"]["pending"] == g_pending
    assert seen[0]["state"]["context_stats"]["covered_through_event_id"] == "evt_4"


@pytest.mark.parametrize("payload", [
    {"success": False, "errors": [{"message": "private"}], "result": {}},
    {"success": True, "result": None},
    {"success": True, "result": {"answers": {}}},
    *[{"success": True, "result": {"answers": {"should_compress": {"type": "noul", "noul": p}}}}
      for p in [True, -1, 1.1, "0.9", None]],
    {"success": True, "result": {"answers": {"should_compress": {"type": "choice", "noul": .9}}}},
])
def test_clef_rejects_service_error_and_invalid_probabilities(monkeypatch, payload):
    monkeypatch.setenv("PROVIDER_TEST_KEY", "dummy-local-only")
    with service(lambda *_: (200, payload)) as (url, _):
        judge = CloudflareClef(JsonHttpClient(url, api_key_env="PROVIDER_TEST_KEY"), api_path="clef")
        with pytest.raises(ValueError) as exc:
            judge.judge_compression(TaskSpec("fake", "1", "t", "task"), ObservationFrame([], []), {}, [])
        assert "private" not in str(exc.value)
