"""Optional, standalone conversion for DeepSeek-style DSML tool-call text.

The Actor may opt in to this converter; JSON-only providers do not use it.
"""
from __future__ import annotations

import json
import re

from .protocol import Action


class DsmlParseError(ValueError):
    """The input is not one complete, unambiguous DSML tool call."""


_TOKEN = r"｜+DSML｜+"
_INVOKE = re.compile(
    rf"<(?P<token>{_TOKEN})\s*invoke(?:\s+name\s*=\s*(?P<quote>['\"])(?P<name>.*?)"
    rf"(?P=quote))?\s*>"
)
_PARAMETER = re.compile(
    rf"<(?P<token>{_TOKEN})\s*parameter(?P<attrs>[^>]*)>(?P<value>.*?)"
    rf"</(?P=token)\s*parameter\s*>",
    re.DOTALL,
)
_ATTRIBUTE = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(['\"])(?P<value>.*?)\2")
_END_INVOKE = re.compile(rf"</(?P<token>{_TOKEN})\s*invoke\s*>")


def _json(text: str):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise DsmlParseError("duplicate JSON parameter key")
            result[key] = value
        return result
    def invalid_constant(_):
        raise DsmlParseError("non-finite JSON parameter")
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def _value(text: str, string: str | None = None):
    stripped = text.strip()
    if string in {"true", "string"}:
        return text
    try:
        return _json(stripped)
    except json.JSONDecodeError:
        if string == "false":
            raise DsmlParseError("non-string parameter must be valid JSON") from None
        return stripped


def _arguments(parameters: list[tuple[str | None, str, str | None]]) -> dict:
    if not parameters:
        return {}
    if len(parameters) == 1 and parameters[0][0] is None:
        payload = _value(parameters[0][1])
        if not isinstance(payload, dict):
            raise DsmlParseError("unnamed DSML parameter must contain a JSON object")
        return payload
    if any(name is None or not name for name, _, _ in parameters):
        raise DsmlParseError("DSML parameters must be consistently named")
    names = [name for name, _, _ in parameters]
    if len(set(names)) != len(names):
        raise DsmlParseError("DSML parameter names must be unique")
    return {name: _value(value, string) for name, value, string in parameters}


def _parse_complete(text: str, *, fallback_tool_name: str | None) -> Action:
    text = text.strip()
    wrapper = re.fullmatch(rf"<(?P<token>{_TOKEN})\s*(?P<tag>function_calls|calls)\s*>(?P<body>.*)</(?P=token)\s*(?P=tag)\s*>", text, re.DOTALL)
    if wrapper:
        text = wrapper.group("body").strip()
    invokes = list(_INVOKE.finditer(text))
    if len(invokes) != 1:
        raise DsmlParseError("expected exactly one complete DSML invoke")
    invoke = invokes[0]
    end = _END_INVOKE.search(text, invoke.end())
    if end is None or invoke.start() != 0 or text[end.end():].strip():
        raise DsmlParseError("DSML invoke is incomplete")
    parameters = []
    cursor = invoke.end()
    for match in _PARAMETER.finditer(text, invoke.end(), end.start()):
        if text[cursor:match.start()].strip() or match.group("token") != invoke.group("token"):
            raise DsmlParseError("unexpected DSML parameter content")
        attrs, attr_cursor = {}, 0
        for attr in _ATTRIBUTE.finditer(match.group("attrs")):
            key = attr.group("name")
            if match.group("attrs")[attr_cursor:attr.start()].strip() or key in attrs or key not in {"name", "string"}:
                raise DsmlParseError("invalid DSML parameter attributes")
            attrs[key] = attr.group("value")
            attr_cursor = attr.end()
        if match.group("attrs")[attr_cursor:].strip() or attrs.get("string") not in {None, "true", "false", "string"}:
            raise DsmlParseError("invalid DSML string attribute")
        parameters.append((attrs.get("name"), match.group("value"), attrs.get("string")))
        cursor = match.end()
    if text[cursor:end.start()].strip() or end.group("token") != invoke.group("token"):
        raise DsmlParseError("unexpected DSML invoke content")
    name = invoke.group("name")
    if not name:
        raise DsmlParseError("DSML invoke has no tool name")
    if fallback_tool_name is not None and fallback_tool_name != name:
        raise DsmlParseError("explicit tool name disagrees with DSML invoke")
    return Action(kind="tool_call", name=name, arguments=_arguments(parameters))


def _parse_fragment(text: str, *, tool_name: str | None) -> Action:
    if not tool_name:
        raise DsmlParseError("a DSML fragment requires an explicit tool name")
    match = re.fullmatch(rf'\s*(?P<payload>\{{.*\}})\s*</(?P<token>{_TOKEN})\s*parameter\s*>\s*</(?P=token)\s*invoke\s*>\s*(?:</(?P=token)\s*(?:calls|function_calls)\s*>\s*)?', text, re.DOTALL)
    if match is None:
        raise DsmlParseError("DSML fragment is not one parameter suffix")
    try:
        payload = _json(match.group("payload"))
    except json.JSONDecodeError as exc:
        raise DsmlParseError("DSML fragment parameter is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise DsmlParseError("DSML fragment contains trailing parameter text")
    return Action(kind="tool_call", name=tool_name, arguments=payload)


def parse_dsml_action(text: str, *, tool_name: str | None = None,
                      allow_fragment: bool = False) -> Action:
    """Convert one explicit DSML tool call into the common :class:`Action`.

    Complete ``function_calls/invoke/parameter`` text is accepted by default.
    Provider outputs that contain only a parameter suffix require both
    ``allow_fragment=True`` and an explicit ``tool_name``; this function never
    guesses a tool from arguments. Ordinary JSON and incomplete text raise
    :class:`DsmlParseError`.
    """
    if not isinstance(text, str) or not text.strip():
        raise DsmlParseError("DSML input must be non-empty text")
    if _INVOKE.search(text):
        return _parse_complete(text, fallback_tool_name=tool_name)
    if allow_fragment:
        return _parse_fragment(text, tool_name=tool_name)
    raise DsmlParseError("input does not contain a complete DSML invoke")
