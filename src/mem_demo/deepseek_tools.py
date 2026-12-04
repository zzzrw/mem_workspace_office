"""DeepSeek strict native-tool conversion for the provider-neutral protocol."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .protocol import Action, ObservationFrame, ToolSpec


class StrictToolError(ValueError):
    """Raised when an action space or native tool call cannot be trusted."""


_SCHEMA_KEYS = {
    "type", "properties", "required", "additionalProperties", "description",
    "enum", "items", "anyOf",
}


@dataclass(frozen=True)
class StrictToolSet:
    tools: list[dict[str, Any]]
    names: dict[str, str]
    reverse_names: dict[str, str]

    def name_for(self, original: str) -> str:
        try:
            return self.names[original]
        except KeyError as exc:
            raise StrictToolError(f"unknown action-space tool: {original}") from exc

    def original_for(self, provider_name: str) -> str:
        try:
            return self.reverse_names[provider_name]
        except KeyError as exc:
            raise StrictToolError(f"unknown native tool: {provider_name}") from exc


def _provider_name(prefix: str, index: int, original: str) -> str:
    """Use an index so dots and internal-name collisions cannot alias tools."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", original).strip("_") or "tool"
    name = f"{prefix}_{index}_{slug}"
    return name[:64]


def _schema_error(path: str, message: str) -> StrictToolError:
    return StrictToolError(f"unsupported strict schema at {path}: {message}")


def _strict_schema(schema: Any, path: str, *, root: bool = False) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise _schema_error(path, "schema must be an object")
    unknown = set(schema) - _SCHEMA_KEYS
    if unknown:
        raise _schema_error(path, f"unsupported keywords {sorted(unknown)}")
    result: dict[str, Any] = {}
    if "description" in schema:
        if not isinstance(schema["description"], str):
            raise _schema_error(path, "description must be a string")
        result["description"] = schema["description"]
    if "type" not in schema:
        if "anyOf" not in schema:
            raise _schema_error(path, "type is required")
    else:
        if not isinstance(schema["type"], str) or schema["type"] not in {
            "object", "array", "string", "number", "integer", "boolean", "null"
        }:
            raise _schema_error(path, "unsupported or invalid type")
        result["type"] = schema["type"]
    for key in ("enum",):
        if key in schema:
            value = schema[key]
            if key in {"enum"} and not isinstance(value, list):
                raise _schema_error(path, "enum must be an array")
            result[key] = value
    if "anyOf" in schema:
        choices = schema["anyOf"]
        if not isinstance(choices, list) or not choices:
            raise _schema_error(path, "anyOf must be a non-empty array")
        result["anyOf"] = [_strict_schema(item, f"{path}.anyOf[{i}]") for i, item in enumerate(choices)]
    if schema.get("type") == "array":
        if "items" not in schema:
            raise _schema_error(path, "array items are required")
        result["items"] = _strict_schema(schema["items"], f"{path}.items")
    if schema.get("type") == "object" or "properties" in schema:
        if schema.get("type") != "object":
            raise _schema_error(path, "properties require type object")
        if schema.get("additionalProperties", False) is not False:
            raise _schema_error(path, "additionalProperties must be false")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise _schema_error(path, "properties must be an object")
        required = schema.get("required", [])
        if not isinstance(required, list) or any(type(name) is not str for name in required):
            raise _schema_error(path, "required must be an array of strings")
        if len(set(required)) != len(required) or any(name not in properties for name in required):
            raise _schema_error(path, "required must refer to properties exactly")
        required_set = set(required)
        converted = {}
        for name, value in properties.items():
            if not isinstance(name, str):
                raise _schema_error(path, "property names must be strings")
            converted[name] = _strict_schema(value, f"{path}.properties.{name}")
            if name not in required_set:
                # DeepSeek's documented strict types omit null; verify nullable
                # support against the service before relying on optional fields.
                converted[name] = {"anyOf": [converted[name], {"type": "null"}]}
        result["type"] = "object"
        result["properties"] = converted
        result["required"] = list(properties)
        result["additionalProperties"] = False
    elif "additionalProperties" in schema:
        raise _schema_error(path, "additionalProperties is only valid on objects")
    if schema.get("type") != "array" and "items" in schema:
        raise _schema_error(path, "items require type array")
    if schema.get("type") != "object" and any(k in schema for k in ("required", "properties")):
        raise _schema_error(path, "required/properties require type object")
    if root and result.get("type") != "object":
        raise _schema_error(path, "tool parameters must be an object")
    return result


def _is_nullable(schema: Any) -> bool:
    return isinstance(schema, dict) and "anyOf" in schema and any(
        isinstance(choice, dict) and choice.get("type") == "null"
        for choice in schema["anyOf"]
    )


def _normalize_optional(value: Any, schema: dict[str, Any]) -> Any:
    if _is_nullable(schema):
        if value is None:
            return None
        choices = [choice for choice in schema["anyOf"] if choice.get("type") != "null"]
        return _normalize_optional(value, choices[0]) if len(choices) == 1 else value
    if schema.get("type") == "object" and isinstance(value, dict):
        return {
            key: _normalize_optional(item, schema["properties"][key])
            for key, item in value.items()
            if not (_is_nullable(schema["properties"][key]) and item is None)
        }
    if schema.get("type") == "array" and isinstance(value, list):
        return [_normalize_optional(item, schema["items"]) for item in value]
    return value


def _tool_parameters(tool: ToolSpec) -> dict[str, Any]:
    parameters = tool.parameters or {"type": "object", "properties": {}, "required": []}
    return _strict_schema(parameters, f"tool {tool.name}.parameters", root=True)


def build_strict_tools(observation: ObservationFrame) -> StrictToolSet:
    """Build native tools and a collision-proof mapping for one observation."""
    names: dict[str, str] = {}
    reverse: dict[str, str] = {}
    tools: list[dict[str, Any]] = []
    for index, tool in enumerate(observation.action_space):
        if not isinstance(tool, ToolSpec) or not isinstance(tool.name, str) or not tool.name:
            raise StrictToolError("action space contains an invalid tool")
        if tool.name in names:
            raise StrictToolError(f"duplicate action-space tool: {tool.name}")
        provider_name = _provider_name("mem_tool", index, tool.name)
        if provider_name in reverse:
            raise StrictToolError(f"provider tool name collision: {provider_name}")
        names[tool.name] = provider_name
        reverse[provider_name] = tool.name
        function: dict[str, Any] = {
            "name": provider_name,
            "description": tool.description or tool.name,
            "parameters": _tool_parameters(tool),
            "strict": True,
        }
        tools.append({"type": "function", "function": function})

    internal = [
        ("mem_finish", "Finish the task when no more tool action is required.",
         {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}),
    ]
    if observation.command_options is not None or observation.command_description is not None:
        command = {"type": "string"}
        if observation.command_options is not None:
            if not isinstance(observation.command_options, list) or any(type(x) is not str for x in observation.command_options):
                raise StrictToolError("command_options must be a list of strings")
            command["enum"] = observation.command_options
        internal.append(("mem_command", observation.command_description or "Issue a command.",
                         {"type": "object", "properties": {"text": command},
                          "required": ["text"], "additionalProperties": False}))
    for provider_name, description, parameters in internal:
        if provider_name in reverse:
            raise StrictToolError(f"internal tool name collision: {provider_name}")
        reverse[provider_name] = provider_name
        tools.append({"type": "function", "function": {
            "name": provider_name, "description": description,
            "parameters": parameters, "strict": True,
        }})
    return StrictToolSet(tools, names, reverse)


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    if "anyOf" in schema:
        if not any(_valid_value(value, choice) for choice in schema["anyOf"]):
            raise StrictToolError(f"invalid value at {path}")
        return
    expected = schema.get("type")
    if expected == "null" and value is not None:
        raise StrictToolError(f"{path} must be null")
    if expected == "string" and type(value) is not str:
        raise StrictToolError(f"{path} must be a string")
    if expected == "boolean" and type(value) is not bool:
        raise StrictToolError(f"{path} must be a boolean")
    if expected == "integer" and (type(value) is not int):
        raise StrictToolError(f"{path} must be an integer")
    if expected == "number" and (type(value) not in (int, float) or isinstance(value, bool)):
        raise StrictToolError(f"{path} must be a number")
    if expected == "array":
        if not isinstance(value, list):
            raise StrictToolError(f"{path} must be an array")
        for i, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{i}]")
    if expected == "object":
        if not isinstance(value, dict):
            raise StrictToolError(f"{path} must be an object")
        required = set(schema.get("required", []))
        if set(value) - set(schema.get("properties", {})):
            raise StrictToolError(f"unknown argument at {path}")
        for name in required:
            if name not in value:
                raise StrictToolError(f"missing argument {path}.{name}")
        for name, item in value.items():
            _validate_value(item, schema["properties"][name], f"{path}.{name}")
    if "enum" in schema and value not in schema["enum"]:
        raise StrictToolError(f"{path} is not in enum")


def _valid_value(value: Any, schema: dict[str, Any]) -> bool:
    try:
        _validate_value(value, schema, "value")
    except StrictToolError:
        return False
    return True


def action_from_tool_call(tool_set: StrictToolSet, tool_call: dict[str, Any]) -> Action:
    if not isinstance(tool_call, dict):
        raise StrictToolError("tool call must be an object")
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise StrictToolError("tool call lacks function")
    provider_name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(provider_name, str) or provider_name not in tool_set.reverse_names:
        raise StrictToolError("native tool name is not in the current action space")
    if not isinstance(arguments, str) or not arguments.strip():
        raise StrictToolError("native tool arguments must be non-empty JSON")
    try:
        data = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise StrictToolError(f"invalid native tool arguments JSON: {exc.msg}") from None
    original = tool_set.reverse_names[provider_name]
    if provider_name == "mem_finish":
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
        _validate_value(data, schema, "finish")
        return Action.from_dict({"kind": "finish", "answer": data["answer"]})
    if provider_name == "mem_command":
        raise StrictToolError("command schema must be decoded with observation command options")
    if original not in tool_set.names:
        raise StrictToolError("native tool mapping is invalid")
    spec = next(item["function"] for item in tool_set.tools if item["function"]["name"] == provider_name)
    _validate_value(data, spec["parameters"], f"tool {original}")
    # Strict schemas encode optional properties as null; the legacy Action omits them.
    normalized = _normalize_optional(data, spec["parameters"])
    call_id = tool_call.get("id")
    if call_id is not None and type(call_id) is not str:
        raise StrictToolError("native tool call id must be a string")
    return Action.from_dict({"kind": "tool_call", "name": original,
                             "arguments": normalized, "call_id": call_id})


def action_from_native_call(tool_set: StrictToolSet, tool_call: dict[str, Any], observation: ObservationFrame) -> Action:
    if not isinstance(tool_call, dict) or not isinstance(tool_call.get("function"), dict):
        raise StrictToolError("tool call lacks function")
    if tool_call["function"].get("name") != "mem_command":
        return action_from_tool_call(tool_set, tool_call)
    if "mem_command" not in tool_set.reverse_names:
        raise StrictToolError("command is not available in this observation")
    function = tool_call.get("function", {})
    try:
        data = json.loads(function.get("arguments", ""))
    except (TypeError, json.JSONDecodeError):
        raise StrictToolError("invalid command arguments JSON") from None
    if not isinstance(data, dict) or set(data) != {"text"} or type(data["text"]) is not str:
        raise StrictToolError("command requires exactly one string text argument")
    if observation.command_options is not None and data["text"] not in observation.command_options:
        raise StrictToolError("command is not in command_options")
    return Action(kind="command", text=data["text"])
