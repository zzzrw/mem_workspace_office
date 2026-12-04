import pytest

from mem_demo.dsml import DsmlParseError, parse_dsml_action


TOKEN = "｜｜DSML｜｜"


def test_complete_dsml_call_becomes_common_action():
    text = (
        f"<{TOKEN}function_calls>\n"
        f"<{TOKEN}invoke name=\"project_management.search_tasks\">\n"
        f"<{TOKEN}parameter name=\"board\" string=\"string\">Back end"
        f"</{TOKEN}parameter>\n</{TOKEN}invoke>\n</{TOKEN}function_calls>"
    )
    assert parse_dsml_action(text).as_dict() == {
        "kind": "tool_call", "name": "project_management.search_tasks",
        "arguments": {"board": "Back end"}, "call_id": None,
    }


def test_observed_parameter_suffix_requires_explicit_opt_in_and_tool_name():
    text = f'{{"board": "Back end"}}</{TOKEN}parameter>\n</{TOKEN}invoke>'
    with pytest.raises(DsmlParseError):
        parse_dsml_action(text)
    with pytest.raises(DsmlParseError):
        parse_dsml_action(text, allow_fragment=True)
    action = parse_dsml_action(text, tool_name="project_management.search_tasks", allow_fragment=True)
    assert action.arguments == {"board": "Back end"}


@pytest.mark.parametrize("text", [
    '{"kind":"tool_call","name":"x","arguments":{}}',
    f"<{TOKEN}invoke name=\"x\"><{TOKEN}parameter name=\"a\">1",
    f"<{TOKEN}function_calls><{TOKEN}invoke><{TOKEN}parameter>not-json</{TOKEN}parameter></{TOKEN}invoke></{TOKEN}function_calls>",
])
def test_non_dsml_or_ambiguous_dsml_is_rejected(text):
    with pytest.raises(DsmlParseError):
        parse_dsml_action(text)


def call(body="", name="x"):
    return f'<{TOKEN}invoke name="{name}">{body}</{TOKEN}invoke>'


def test_string_flags_nested_json_and_empty_arguments():
    text = call(f'<{TOKEN}parameter name="id" string="true">123</{TOKEN}parameter>'
                f'<{TOKEN}parameter name="value" string="false">{{"nested":{{"a":true}}}}</{TOKEN}parameter>')
    assert parse_dsml_action(text).arguments == {"id": "123", "value": {"nested": {"a": True}}}
    assert parse_dsml_action(call()).arguments == {}
    suffix = f'{{"nested":{{"a":true}}}}</{TOKEN}parameter></{TOKEN}invoke>'
    assert parse_dsml_action(suffix, tool_name="x", allow_fragment=True).arguments == {"nested": {"a": True}}


def test_explicit_string_keeps_significant_whitespace():
    assert parse_dsml_action(call(f'<{TOKEN}parameter name="value" string="true"> 123 </{TOKEN}parameter>')).arguments == {"value": " 123 "}


@pytest.mark.parametrize("text", [
    call() + call(), "explanation" + call(), call() + "extra",
    call("ignored text"),
    call(f'<{TOKEN}parameter name="a" name="b">1</{TOKEN}parameter>'),
    call(f'<{TOKEN}parameter name="a" string="false">NaN</{TOKEN}parameter>'),
    call(f'<{TOKEN}parameter>{{"a":1,"a":2}}</{TOKEN}parameter>'),
    f'<{TOKEN}invoke></{TOKEN}invoke>',
])
def test_complete_parser_does_not_salvage_ambiguous_content(text):
    with pytest.raises(DsmlParseError):
        parse_dsml_action(text, tool_name="x")
