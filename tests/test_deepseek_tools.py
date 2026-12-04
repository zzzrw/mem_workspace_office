import pytest

from mem_demo.deepseek_tools import (
    StrictToolError,
    action_from_native_call,
    build_strict_tools,
)
from mem_demo.protocol import ObservationFrame, ToolSpec


def observation(command=False):
    return ObservationFrame([], [ToolSpec(
        "email.delete_email",
        "Delete an email",
        {"type": "object", "properties": {
            "email_id": {"type": "string"},
            "label": {"type": "string"},
            "meta": {"type": "object", "properties": {
                "source": {"type": "string"},
            }, "required": ["source"], "additionalProperties": False},
        }, "required": ["email_id"], "additionalProperties": False},
    )], command_options=["noop", "commit"] if command else None,
        command_description="Issue a command" if command else None)


def call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": arguments}}


def test_strict_tools_make_all_properties_required_and_recursive():
    tool_set = build_strict_tools(observation(command=True))
    function = tool_set.tools[0]["function"]
    schema = function["parameters"]
    assert function["strict"] is True
    assert schema["required"] == ["email_id", "label", "meta"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["label"]["anyOf"][-1] == {"type": "null"}
    assert schema["properties"]["meta"]["anyOf"][0]["additionalProperties"] is False
    assert {x["function"]["name"] for x in tool_set.tools} >= {"mem_finish", "mem_command"}


def test_optional_null_is_omitted_when_round_tripping_action():
    tool_set = build_strict_tools(observation())
    provider_name = tool_set.name_for("email.delete_email")
    action = action_from_native_call(tool_set, call(provider_name,
        '{"email_id":"e-1","label":null,"meta":{"source":"inbox"}}'), observation())
    assert action.as_dict() == {
        "kind": "tool_call", "name": "email.delete_email",
        "arguments": {"email_id": "e-1", "meta": {"source": "inbox"}}, "call_id": "call_1"}


def test_finish_and_command_are_provider_neutral_actions():
    tool_set = build_strict_tools(observation(command=True))
    assert action_from_native_call(tool_set, call("mem_finish", '{"answer":"done"}'), observation()).answer == "done"
    command = action_from_native_call(tool_set, call("mem_command", '{"text":"commit"}'), observation(command=True))
    assert command.kind == "command" and command.text == "commit"


@pytest.mark.parametrize("native", [
    call("unknown", "{}"), call("mem_finish", ""), call("mem_finish", "{}"),
    call("mem_finish", "{\"answer\":1}"), call("mem_command", "{\"text\":\"bad\"}"),
])
def test_invalid_native_calls_are_rejected(native):
    with pytest.raises(StrictToolError):
        action_from_native_call(build_strict_tools(observation(command=True)), native, observation(command=True))


def test_unsupported_schema_is_explicitly_rejected():
    bad = ObservationFrame([], [ToolSpec("bad.tool", parameters={
        "type": "object", "properties": {"x": {"type": "string", "minLength": 1}},
        "required": ["x"], "additionalProperties": False})])
    with pytest.raises(StrictToolError, match="minLength"):
        build_strict_tools(bad)


def test_no_silent_narrowing_of_open_object_schema():
    frame = ObservationFrame([], [ToolSpec("open", parameters={
        "type": "object", "additionalProperties": True})])
    with pytest.raises(StrictToolError, match="additionalProperties"):
        build_strict_tools(frame)


def test_original_required_arguments_cannot_be_null_or_missing():
    frame = observation()
    tool_set = build_strict_tools(frame)
    for arguments in ('{"email_id":null,"label":null,"meta":null}',
                      '{"label":null,"meta":null}',
                      '{"email_id":"x","label":null,"meta":{"source":null}}'):
        with pytest.raises(StrictToolError):
            action_from_native_call(tool_set, call(tool_set.name_for("email.delete_email"), arguments), frame)


def test_tool_names_are_collision_proof():
    frame = ObservationFrame([], [ToolSpec("mem.finish"), ToolSpec("mem_finish")])
    tool_set = build_strict_tools(frame)
    assert len(set(tool_set.reverse_names)) == 3
    assert tool_set.name_for("mem.finish") != tool_set.name_for("mem_finish")
