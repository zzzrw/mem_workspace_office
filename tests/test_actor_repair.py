import json

import pytest

from mem_demo.actor_repair import (
    ACTOR_FORMAT_REPAIR_CONTRACT,
    FORMAT_REPAIR_VERSION,
    FormatRepairingActor,
)
from mem_demo.api_records import ApiCallRecorder, record_stage
from mem_demo.clients import JsonHttpClient, OpenAICompatibleActor
from mem_demo.diagnostics import ResponseFailure
from mem_demo.protocol import ObservationFrame, TaskSpec, ToolSpec
from mem_demo.production.storage import ProductionRecorder, StorageLayout, load
from test_api_workflow import service


TASK = TaskSpec("fake", "1", "task-1", "Do the task")
OBSERVATION = ObservationFrame(
    [{"role": "environment", "content": "ready"}],
    [ToolSpec("fake.observe", parameters={
        "type": "object", "properties": {"query": {"type": "string"}},
        "required": ["query"], "additionalProperties": False,
    })],
)
MEMORY = {"h": "state", "g": "goal"}
RECENT = [{"action": {"kind": "finish", "answer": "old"}, "result": []}]


def _chat(content):
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }


def _responses(content):
    return {
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": content}],
        }],
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


def _user_payload(data):
    key = "input" if "input" in data else "messages"
    messages = data[key]
    user = next(message for message in messages if message["role"] == "user")
    return user["content"]


def test_single_format_repair_reuses_exact_inputs_and_records_both_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")
    seen = []
    replies = iter([
        _responses("not-json"),
        _responses(json.dumps({"kind": "tool_call", "name": "fake.observe",
                               "arguments": {"query": "ready"}})),
    ])

    def respond(path, data):
        seen.append((path, data))
        return 200, next(replies)

    with service(respond) as (url, _):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        recorder = ApiCallRecorder(tmp_path / "calls", ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(http, "actor", api_format="responses"))
        action = actor.decide(TASK, OBSERVATION, MEMORY, RECENT)
        record_stage(http, commit={"action": action.as_dict(), "step": 0})

    assert action.name == "fake.observe"
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0] == "/v1/responses"
    assert _user_payload(seen[0][1]) == _user_payload(seen[1][1])
    first_system = seen[0][1]["input"][0]["content"]
    second_system = seen[1][1]["input"][0]["content"]
    assert ACTOR_FORMAT_REPAIR_CONTRACT not in first_system
    assert second_system.endswith(ACTOR_FORMAT_REPAIR_CONTRACT)
    assert "you were wrong" not in second_system.lower()
    assert actor.last_repair.triggered and actor.last_repair.repaired

    rows = [json.loads(path.read_text()) for path in sorted((tmp_path / "calls").glob("*.json"))]
    assert len(rows) == 2
    assert rows[0]["actor_repair"] == {
        "version": FORMAT_REPAIR_VERSION,
        "role": "initial",
        "outcome": "format_failed",
        "failure_stage": "json_parse",
        "failure_code": "invalid_output_json",
        "eligible": True,
    }
    assert rows[1]["actor_repair"]["role"] == "repair"
    assert rows[1]["actor_repair"]["outcome"] == "repaired"
    assert rows[1]["commit"]["action"]["name"] == "fake.observe"


def test_format_repair_does_not_retry_transport_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")

    with service(lambda *_: (401, b"private provider body")) as (url, records):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        recorder = ApiCallRecorder(tmp_path / "calls", ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(http, "actor", api_format="responses"))
        with pytest.raises(ResponseFailure) as exc:
            actor.decide(TASK, OBSERVATION, MEMORY, RECENT)

    assert exc.value.diagnostic["stage"] == "transport"
    assert len(records) == 1
    assert not actor.last_repair.triggered
    assert len(list((tmp_path / "calls").glob("*.json"))) == 1


def test_dsml_parse_failure_uses_the_same_single_repair_path(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")
    seen = []
    replies = iter([
        _responses("｜｜DSML｜｜ incomplete invoke"),
        _responses(json.dumps({"kind": "finish", "answer": "done"})),
    ])

    def respond(path, data):
        seen.append((path, data))
        return 200, next(replies)

    with service(respond) as (url, _):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        recorder = ApiCallRecorder(tmp_path / "calls", ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(
            http, "actor", api_format="responses", response_parser="json_or_dsml",
        ))
        action = actor.decide(TASK, OBSERVATION, MEMORY, RECENT)

    assert action.kind == "finish"
    assert len(seen) == 2
    rows = [json.loads(path.read_text()) for path in sorted((tmp_path / "calls").glob("*.json"))]
    assert rows[0]["actor_repair"]["failure_stage"] == "dsml_parse"
    assert rows[1]["actor_repair"]["trigger_stage"] == "dsml_parse"
    assert rows[1]["actor_repair"]["outcome"] == "repaired"


def test_production_recorder_keeps_initial_and_repair_calls_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")
    replies = iter([
        _responses("not-json"),
        _responses(json.dumps({"kind": "finish", "answer": "done"})),
    ])
    with service(lambda *_: (200, next(replies))) as (url, _):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        layout = StorageLayout(tmp_path / "run", layout_mode="isolated")
        recorder = ProductionRecorder(layout, "task-000", 1, ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(http, "actor", api_format="responses"))
        action = actor.decide(TASK, OBSERVATION, MEMORY, RECENT)
        record_stage(http, commit={"action": action.as_dict(), "step": 0})

    step = layout.step_dir("task-000", 1, 0)
    first = load(step / "00001-actor.json")
    second = load(step / "00002-actor.json")
    assert first["actor_repair"]["role"] == "initial"
    assert second["actor_repair"]["role"] == "repair"
    assert second["actor_repair"]["outcome"] == "repaired"
    assert second["commit"]["action"]["kind"] == "finish"


def test_second_format_failure_stops_after_one_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")

    with service(lambda *_: (200, _responses("not-json"))) as (url, records):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        recorder = ApiCallRecorder(tmp_path / "calls", ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(http, "actor", api_format="responses"))
        with pytest.raises(ResponseFailure) as exc:
            actor.decide(TASK, OBSERVATION, MEMORY, RECENT)

    assert exc.value.diagnostic["stage"] == "json_parse"
    assert len(records) == 2
    rows = [json.loads(path.read_text()) for path in sorted((tmp_path / "calls").glob("*.json"))]
    assert [row["actor_repair"]["role"] for row in rows] == ["initial", "repair"]
    assert rows[1]["actor_repair"]["outcome"] == "failed"
    assert actor.last_repair.triggered and not actor.last_repair.repaired


@pytest.mark.parametrize("api_format,path", [
    ("responses", "/v1/responses"),
    ("chat_completions", "/v1/chat/completions"),
])
def test_repair_keeps_provider_json_mode(tmp_path, monkeypatch, api_format, path):
    monkeypatch.setenv("REPAIR_TEST_KEY", "local-secret")
    invalid_action = json.dumps({
        "kind": "tool_call", "name": "fake.observe", "arguments": [], "extra": 1,
    })
    finish_action = json.dumps({"kind": "finish", "answer": "done"})
    replies = iter([
        _responses(invalid_action) if api_format == "responses" else _chat(invalid_action),
        _responses(finish_action) if api_format == "responses" else _chat(finish_action),
    ])
    seen = []

    def respond(request_path, data):
        seen.append((request_path, data))
        return 200, next(replies)

    with service(respond) as (url, _):
        http = JsonHttpClient(url, api_key_env="REPAIR_TEST_KEY", max_retries=0)
        recorder = ApiCallRecorder(tmp_path / "calls", ("local-secret",))
        http.recorder = recorder
        http.record_role = "actor"
        http.record_context = {"task_id": TASK.task_id, "case": "task-000", "step": 0,
                               "purpose": "actor_input"}
        actor = FormatRepairingActor(OpenAICompatibleActor(http, "actor", api_format=api_format))
        action = actor.decide(TASK, OBSERVATION, MEMORY, RECENT)

    assert action.kind == "finish"
    assert [item[0] for item in seen] == [path, path]
    assert all(item[1]["text"]["format"]["type"] == "json_object"
               for item in seen if api_format == "responses")
    assert all(item[1]["response_format"]["type"] == "json_object"
               for item in seen if api_format == "chat_completions")


def _strict_reply(calls=None, reason="tool_calls", content=None):
    return {"choices": [{"finish_reason": reason, "message": {
        "tool_calls": calls or [], "content": content, "reasoning_content": "thinking",
    }}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}


@pytest.mark.parametrize("first", [
    _strict_reply([{"id": "one", "type": "function", "function": {"name": "mem_finish", "arguments": '{"answer":"a"}'}},
                   {"id": "two", "type": "function", "function": {"name": "mem_finish", "arguments": '{"answer":"b"}'}}]),
    _strict_reply(reason="stop", content="plain response"),
])
def test_strict_native_repair_rejects_first_response_and_uses_one_call(first, tmp_path, monkeypatch):
    from mem_demo.actor_repair import STRICT_NATIVE_REPAIR_CONTRACT
    seen = []
    replies = iter([first, _strict_reply([{"id": "only", "type": "function",
        "function": {"name": "mem_finish", "arguments": '{"answer":"done"}'}}])])
    http = JsonHttpClient("https://api.deepseek.com/beta", api_key_env="UNUSED", api_key="dummy", max_retries=0)
    http.recorder = ApiCallRecorder(tmp_path / "calls", ())
    http.record_role = "actor"
    def post(path, data):
        http.last_call_record = http.recorder.begin(role="actor", context=http.record_context, path=path, payload=data, attempt=1)
        seen.append(data)
        response = next(replies)
        from mem_demo.api_records import record_response
        record_response(http, 200, json.dumps(response).encode())
        return response
    monkeypatch.setattr(http, "post", post)
    actor = FormatRepairingActor(OpenAICompatibleActor(http, "deepseek-chat", api_format="deepseek_strict_tools"))
    result = actor.decide(TASK, OBSERVATION, MEMORY, RECENT)
    assert result.answer == "done"
    assert len(seen) == 2
    assert seen[0]["messages"][1] == seen[1]["messages"][1]
    assert seen[1]["messages"][0]["content"].endswith(STRICT_NATIVE_REPAIR_CONTRACT)
    assert all(x["thinking"] == {"type": "enabled"} and x["tool_choice"] == "auto" for x in seen)
    rows = [json.loads(p.read_text()) for p in sorted((tmp_path / "calls").glob("*.json"))]
    assert rows[0]["actor_repair"]["outcome"] == "format_failed"
    assert rows[1]["actor_repair"]["outcome"] == "repaired"


def test_strict_length_and_budget_do_not_trigger_repair(monkeypatch):
    from mem_demo.clients import CallBudget, CallBudgetExhausted
    http = JsonHttpClient("https://api.deepseek.com/beta", api_key_env="UNUSED", api_key="dummy", max_retries=0, budget=CallBudget(1))
    monkeypatch.setattr(http, "post", lambda *_: _strict_reply(reason="length"))
    actor = FormatRepairingActor(OpenAICompatibleActor(http, "deepseek-chat", api_format="deepseek_strict_tools"))
    with pytest.raises(ResponseFailure) as error:
        actor.decide(TASK, OBSERVATION, {}, [])
    assert error.value.diagnostic["code"] == "incomplete_native_tool_call"
    assert not actor.last_repair.triggered
    monkeypatch.setattr(http, "post", lambda *_: (_ for _ in ()).throw(CallBudgetExhausted()))
    with pytest.raises(CallBudgetExhausted):
        actor.decide(TASK, OBSERVATION, {}, [])
    assert not actor.last_repair.triggered
