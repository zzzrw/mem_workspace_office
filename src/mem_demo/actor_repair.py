"""Single-call repair for Actor output-format failures.

The repair path is deliberately separate from provider parsing and scheduling.
It resends the exact same task, observation, memory and recent inputs once, and
only appends a positive output-format contract to the system message.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .api_records import record_stage
from .clients import OpenAICompatibleActor
from .diagnostics import ResponseFailure
from .protocol import Action, ObservationFrame, TaskSpec

FORMAT_REPAIR_VERSION = "actor-single-format-repair-v1"
REPAIRABLE_FORMAT_STAGES = frozenset({
    "json_parse",
    "dsml_parse",
    "response_content",
    "action_validation",
})

STRICT_NATIVE_REPAIR_CONTRACT = """Additional native tool-call contract for this response:
Select exactly ONE function call from the provided tools. Do not call multiple
functions in one response. Use mem_finish if the task is complete. Do not answer
in plain text or JSON content; use a native function call."""
STRICT_NATIVE_REPAIR_CODES = frozenset({"multiple_native_tool_calls", "non_tool_response"})

ACTOR_FORMAT_REPAIR_CONTRACT = """Additional output contract for this response:
Return exactly one JSON object and no surrounding prose.
For a tool action, choose the tool only through the `kind`, `name`, and `arguments`
fields: set `kind` to `tool_call`, copy one exact `name` value from
`observation.action_space`, and provide `arguments` as an object that conforms to
that tool's parameter schema.
For a finish action, use `{"kind":"finish","answer":"..."}`."""


@dataclass(frozen=True)
class RepairOutcome:
    triggered: bool
    repaired: bool
    failure_stage: str | None = None
    failure_code: str | None = None


class FormatRepairingActor:
    """Actor wrapper that performs at most one same-input format repair."""

    role = "actor"

    def __init__(self, actor: OpenAICompatibleActor) -> None:
        self.actor = actor
        self.http = actor.http
        self.prompt_version = f"{actor.prompt_version}+{FORMAT_REPAIR_VERSION}"
        self.last_repair = RepairOutcome(False, False)

    @property
    def response_parser(self) -> str:
        return self.actor.response_parser

    def request_body_chars(self, task: TaskSpec, observation: ObservationFrame,
                           memory: dict[str, str], recent: list[dict[str, Any]]) -> int:
        return self.actor.request_body_chars(task, observation, memory, recent)

    @staticmethod
    def _repairable(error: ResponseFailure) -> bool:
        diagnostic = error.diagnostic
        return (
            diagnostic.get("role") == "actor"
            and (diagnostic.get("stage") in REPAIRABLE_FORMAT_STAGES
                 or (diagnostic.get("stage") == "native_tool_call"
                     and diagnostic.get("code") in STRICT_NATIVE_REPAIR_CODES))
        )

    def decide(self, task: TaskSpec, observation: ObservationFrame,
               memory: dict[str, str], recent: list[dict[str, Any]]) -> Action:
        self.last_repair = RepairOutcome(False, False)
        try:
            return self.actor.decide(task, observation, memory, recent)
        except ResponseFailure as first:
            if not self._repairable(first):
                raise
            diagnostic = first.diagnostic
            record_stage(self.http, actor_repair={
                "version": FORMAT_REPAIR_VERSION,
                "role": "initial",
                "outcome": "format_failed",
                "failure_stage": diagnostic.get("stage"),
                "failure_code": diagnostic.get("code"),
                "eligible": True,
            })
            context = getattr(self.http, "record_context", None)
            if isinstance(context, dict):
                context.update({
                    "actor_call_kind": "format_repair",
                    "repair_version": FORMAT_REPAIR_VERSION,
                })
            try:
                action = self.actor.decide(
                    task,
                    observation,
                    memory,
                    recent,
                    format_contract=(STRICT_NATIVE_REPAIR_CONTRACT if diagnostic.get("stage") == "native_tool_call"
                                     else ACTOR_FORMAT_REPAIR_CONTRACT),
                )
            except ResponseFailure as second:
                record_stage(self.http, actor_repair={
                    "version": FORMAT_REPAIR_VERSION,
                    "role": "repair",
                    "outcome": "failed",
                    "failure_stage": second.diagnostic.get("stage"),
                    "failure_code": second.diagnostic.get("code"),
                    "trigger_stage": diagnostic.get("stage"),
                    "trigger_code": diagnostic.get("code"),
                })
                self.last_repair = RepairOutcome(
                    True, False, str(diagnostic.get("stage") or ""), str(diagnostic.get("code") or ""),
                )
                raise
            finally:
                if isinstance(context, dict):
                    context.pop("actor_call_kind", None)
                    context.pop("repair_version", None)
            record_stage(self.http, actor_repair={
                "version": FORMAT_REPAIR_VERSION,
                "role": "repair",
                "outcome": "repaired",
                "trigger_stage": diagnostic.get("stage"),
                "trigger_code": diagnostic.get("code"),
            })
            self.last_repair = RepairOutcome(
                True, True, str(diagnostic.get("stage") or ""), str(diagnostic.get("code") or ""),
            )
            return action
