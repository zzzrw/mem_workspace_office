"""Small, dataset-independent contracts used by the runner and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class TaskSpec:
    benchmark_id: str
    benchmark_version: str
    task_id: str
    instruction: str
    public_context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    """Provider-neutral description of an available action."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Action:
    kind: Literal["command", "tool_call", "finish"]
    text: str | None = None
    name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None
    answer: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"command", "tool_call", "finish"}:
            raise ValueError("unknown action kind")
        if not isinstance(self.arguments, dict):
            raise ValueError("tool arguments must be an object")
        for value in (self.text, self.name, self.call_id, self.answer):
            if value is not None and type(value) is not str:
                raise ValueError("action text fields must be strings")
        if self.kind == "command" and not self.text:
            raise ValueError("command action requires non-empty text")
        if self.kind == "tool_call" and not self.name:
            raise ValueError("tool_call action requires a tool name")
        if self.kind == "finish" and self.answer is None:
            raise ValueError("finish action requires an answer, possibly an empty string")
        if self.kind != "tool_call" and self.arguments:
            raise ValueError("only tool_call actions may have arguments")
        if self.kind == "tool_call" and (self.text is not None or self.answer is not None):
            raise ValueError("tool_call cannot mix command or finish fields")
        if self.kind == "command" and (self.name is not None or self.answer is not None or self.call_id is not None):
            raise ValueError("command cannot mix tool_call or finish fields")
        if self.kind == "finish" and any(x is not None for x in (self.name, self.text, self.call_id)):
            raise ValueError("finish cannot mix other action fields")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Action":
        if not isinstance(data, dict):
            raise ValueError("action must be an object")
        if data.get("kind") not in {"command", "tool_call", "finish"}:
            raise ValueError("unknown action kind")
        if set(data) - {"kind", "text", "name", "arguments", "call_id", "answer"}:
            raise ValueError("unknown action fields; expected exactly one action")
        kind = data.get("kind")
        allowed_fields = {"command": {"kind", "text"}, "tool_call": {"kind", "name", "arguments", "call_id"}, "finish": {"kind", "answer"}}
        if set(data) - allowed_fields[kind]:
            raise ValueError("mixed action types")
        if kind == "command":
            return cls(kind=kind, text=data.get("text"))
        if kind == "tool_call":
            args = data.get("arguments", {})
            if not isinstance(args, dict):
                raise ValueError("tool_call arguments must be an object")
            return cls(
                kind=kind,
                name=data.get("name"),
                arguments=args,
                call_id=data.get("call_id"),
            )
        if kind == "finish":
            return cls(kind=kind, answer=data.get("answer"))
        raise ValueError(f"unknown action kind: {kind!r}")

    def as_dict(self) -> dict[str, Any]:
        if self.kind == "command":
            return {"kind": self.kind, "text": self.text}
        if self.kind == "tool_call":
            return {
                "kind": self.kind,
                "name": self.name,
                "arguments": self.arguments,
                "call_id": self.call_id,
            }
        return {"kind": self.kind, "answer": self.answer}


@dataclass(frozen=True)
class ObservationFrame:
    messages: list[dict[str, Any]]
    action_space: list[ToolSpec] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    command_options: list[str] | None = None
    command_description: str | None = None
    visual_evidence: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class StepResult:
    observation: ObservationFrame
    terminated: bool = False
    truncated: bool = False
    stop_reason: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class EvaluationResult:
    success: bool
    metrics: dict[str, float | int | str | bool] = field(default_factory=dict)
    evaluator_version: str = "unknown"
    error: str | None = None


class EnvironmentAdapter(Protocol):
    benchmark_id: str
    benchmark_version: str

    def list_tasks(self) -> list[dict[str, str]]: ...

    def reset(self, task_id: str, seed: int = 0) -> tuple[TaskSpec, ObservationFrame]: ...

    def step(self, action: Action) -> StepResult: ...

    def evaluate(self, error: str = "") -> EvaluationResult: ...

    def close(self) -> None: ...
