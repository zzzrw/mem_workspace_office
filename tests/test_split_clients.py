import json

import pytest

from mem_demo.clients import FakeMemory, JsonHttpClient, OpenAICompatibleMemory, _g_target_chars
from mem_demo.diagnostics import ResponseFailure
from mem_demo.ldsmc_prompt import COMPRESS_G_SYSTEM, COMPRESS_H_SYSTEM
from mem_demo.protocol import TaskSpec
from mem_demo.runner import RunConfig
from test_api_workflow import service


TASK = TaskSpec("fake", "1", "task-1", "Finish the task")
EVENTS = [{"event_id": "evt_00001", "type": "STEP_RESULT", "messages": []}]
PENDING = [{"action": {"kind": "finish", "answer": "x"}, "result": []}]
G_LEDGER = {"predicates": [{
    "id": "task_goal", "statement": "task remains incomplete",
    "status": "unverified", "detail": None,
    "evidence_ids": ["evt_00001"],
}]}


def test_split_clients_send_distinct_role_inputs_and_parse_calls():
    seen = []
    def respond(path, payload):
        body = json.loads(payload["messages"][1]["content"])
        seen.append((payload["messages"][0]["content"], body))
        if body["H"] == "":
            content = {"actions": [{"op": "WRITE_H", "value": "verified state",
                                    "evidence_ids": ["evt_00001"], "confidence": .7}]}
        else:
            content = {"actions": [{"op": "WRITE_G", "value": G_LEDGER,
                                    "evidence_ids": ["evt_00001"], "confidence": .6}]}
        return 200, {"choices": [{"message": {"content": json.dumps(content)}}]}
    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"), "memory")
        h = client.compress_h(TASK, {"h": "", "g": "old goal"}, EVENTS, PENDING, {"trigger": "jev_yes"})
        g = client.compress_g(
            TASK, {"h": h.action.value, "g": "old rendered goal", "g_ledger": G_LEDGER},
            EVENTS, PENDING, {"trigger": "jev_yes"},
        )
    assert h.action.op == "WRITE_H" and g.action.op == "WRITE_G"
    assert seen[0][0] == COMPRESS_H_SYSTEM and seen[1][0] == COMPRESS_G_SYSTEM
    assert "current H already represents every public event since H's coverage point" in seen[0][0]
    assert "current G already represents every public event since G's coverage point" in seen[1][0]
    assert seen[0][1] == {"task": {"benchmark_id": "fake", "benchmark_version": "1",
                                   "task_id": "task-1", "instruction": "Finish the task", "public_context": {}},
                          "H": "", "G": "old goal", "events": EVENTS, "pending": PENDING,
                          "diagnostics": {"trigger": "jev_yes"}}
    assert seen[1][1]["H"] == "verified state" and seen[1][1]["G"] == "old rendered goal"
    assert seen[1][1]["previous_g_ledger"] == G_LEDGER
    assert seen[1][1]["previous_g_rendered"] == "old rendered goal"
    assert seen[1][1]["bootstrap_from_text"] is False


def test_split_client_rejects_wrong_role_op_as_protocol_failure():
    def respond(*_):
        return 200, {"choices": [{"message": {"content": json.dumps(
            {"actions": [{"op": "WRITE_G", "value": G_LEDGER, "evidence_ids": ["evt_00001"], "confidence": .5}]})}}]}
    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"), "memory")
        with pytest.raises(ResponseFailure) as exc:
            client.compress_h(TASK, {"h": "", "g": ""}, EVENTS, PENDING, {})
    assert exc.value.diagnostic["stage"] == "memory_validation"


def test_g_payload_budget_is_derived_from_configured_max_chars():
    seen = {}

    def respond(path, payload):
        body = json.loads(payload["messages"][1]["content"])
        seen.update(body)
        return 200, {"choices": [{"message": {"content": json.dumps(
            {"actions": [{"op": "WRITE_G", "value": G_LEDGER, "evidence_ids": ["evt_00001"],
                          "confidence": .5}]}
        )}}]}

    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(
            JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"),
            "memory",
            g_max_chars=1234,
        )
        client.compress_g(TASK, {"h": "h", "g": "g", "g_ledger": G_LEDGER}, EVENTS, PENDING, {})

    assert seen["budget"] == {"max_chars": 1234, "target_chars": _g_target_chars(1234)}
    assert seen["budget"]["target_chars"] == 800


def test_g_action_missing_confidence_is_protocol_failure():
    def respond(*_):
        data = {"op": "WRITE_G", "value": G_LEDGER, "evidence_ids": ["evt_00001"], "confidence": .5}
        del data["confidence"]
        return 200, {"choices": [{"message": {"content": json.dumps({"actions": [data]})}}]}

    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(
            JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"), "memory"
        )
        with pytest.raises(ResponseFailure) as exc:
            client.compress_g(TASK, {"h": "h", "g": "g", "g_ledger": G_LEDGER}, EVENTS, PENDING, {})
    assert exc.value.diagnostic["stage"] == "memory_validation"
    assert exc.value.diagnostic["code"] == "invalid_memory_action_schema"
    assert exc.value.diagnostic["normalization_notes"] == ["confidence_missing"]


def test_g_action_missing_evidence_is_mechanically_recovered():
    def respond(*_):
        data = {"op": "WRITE_G", "value": G_LEDGER, "confidence": .5}
        return 200, {"choices": [{"message": {"content": json.dumps({"actions": [data]})}}]}

    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(
            JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"), "memory"
        )
        call = client.compress_g(TASK, {"h": "h", "g": "g", "g_ledger": G_LEDGER}, EVENTS, PENDING, {})

    assert call.action.evidence_ids == ("evt_00001",)
    assert call.normalized is True
    assert call.normalization_notes == ("derive_evidence_union_from_predicates",)


def test_strict_memory_sends_role_specific_enforced_json_schema(monkeypatch):
    seen = []
    payload = {"action": {"op": "WRITE_H", "value": "verified state",
                           "evidence_ids": ["evt_00001"], "confidence": .7}}

    def respond(path, body):
        assert path == "/v1/chat/completions"
        assert body["response_format"]["type"] == "json_schema"
        schema = body["response_format"]["json_schema"]
        assert schema["strict"] is True
        assert schema["schema"]["required"] == ["action"]
        action = schema["schema"]["properties"]["action"]["anyOf"][0]
        assert action["properties"]["op"]["enum"] == ["WRITE_H"]
        assert action["required"] == ["op", "value", "evidence_ids", "confidence"]
        seen.append(body)
        return 200, {"choices": [{"finish_reason": "stop",
                                   "message": {"content": json.dumps(payload)}}]}

    with service(respond) as (url, _):
        http = JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy")
        monkeypatch.setattr(http, "post", lambda path, body: respond("/" + path, body)[1])
        client = OpenAICompatibleMemory(http, "deepseek-flash",
                                        api_format="strict_json_schema")
        result = client.compress_h(TASK, {"h": "", "g": ""}, EVENTS, PENDING, {})
        assert result.action.value == "verified state"
        assert http.usage.calls == 0
        assert client.request_body_chars(task=TASK, memory={}, events=EVENTS,
                                         pending=PENDING, diagnostics={},
                                         role="compress_g") > 0
    assert len(seen) == 1


@pytest.mark.parametrize("content", [
    "not-json", '{"actions":[{"op":"WRITE_G","value":"bad","evidence_ids":["evt_00001"],"confidence":0.5}]}',
    '{"actions":[{"op":"WRITE_H","value":"","evidence_ids":["evt_00001"],"confidence":0.5}]}',
    '{"actions":[{"op":"WRITE_H","value":"ok","evidence_ids":["evt_00001"],"confidence":2}]}',
])
def test_strict_memory_client_rejects_invalid_schema_responses(monkeypatch, content):
    http = JsonHttpClient("https://memory.example.test", api_key_env="UNUSED", api_key="dummy")
    normalized = content
    if content.startswith('{"actions":'):
        data = json.loads(content)
        item = data["actions"][0] if data["actions"] else None
        normalized = json.dumps({"action": item})
    monkeypatch.setattr(http, "post", lambda *_: {"choices": [{"finish_reason": "stop",
                                                               "message": {"content": normalized}}]})
    client = OpenAICompatibleMemory(http, "deepseek-flash",
                                    api_format="strict_json_schema")
    with pytest.raises(ResponseFailure):
        client.compress_h(TASK, {"h": "", "g": ""}, EVENTS, PENDING, {})


def test_strict_memory_keep_is_explicit_empty_actions(monkeypatch):
    http = JsonHttpClient("https://memory.example.test", api_key_env="UNUSED", api_key="dummy")
    monkeypatch.setattr(http, "post", lambda *_: {"choices": [{"finish_reason": "stop", "message": {
        "content": '{"action": null}'}}]})
    client = OpenAICompatibleMemory(http, "deepseek-flash",
                                    api_format="strict_json_schema")
    assert client.compress_h(TASK, {"h": "existing", "g": ""}, EVENTS, PENDING, {}).keep


def test_g_action_echoed_top_level_type_is_normalized_without_weakening_validation():
    def respond(*_):
        return 200, {"choices": [{"message": {"content": json.dumps({
            "type": "json_object",
            "actions": [{
                "op": "WRITE_G", "value": G_LEDGER,
                "evidence_ids": ["evt_00001"], "confidence": .5,
            }],
        })}}]}

    with service(respond) as (url, _):
        client = OpenAICompatibleMemory(
            JsonHttpClient(url, api_key_env="UNUSED", api_key="dummy"), "memory"
        )
        call = client.compress_g(
            TASK, {"h": "h", "g": "g", "g_ledger": G_LEDGER}, EVENTS, PENDING, {}
        )

    assert call.action.op == "WRITE_G"
    assert call.normalized is True
    assert call.normalization_notes == ("drop_type",)


def test_fake_memory_satisfies_split_protocol():
    memory = FakeMemory()
    h = memory.compress_h(TASK, {"h": "", "g": ""}, EVENTS, PENDING, {})
    g = memory.compress_g(TASK, {"h": "h", "g": ""}, EVENTS, PENDING, {})
    assert h.action.op == "WRITE_H" and g.action.op == "WRITE_G"
    assert isinstance(g.action.value, dict) and g.action.value["predicates"]


@pytest.mark.parametrize("mode", ["joint", "split_hg"])
def test_memory_call_mode_is_valid(mode):
    assert RunConfig(memory_call_mode=mode).memory_call_mode == mode


def test_memory_call_mode_rejects_unknown_value():
    with pytest.raises(ValueError, match="memory_call_mode"):
        RunConfig(memory_call_mode="both")
