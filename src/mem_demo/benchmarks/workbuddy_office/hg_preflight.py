"""Fail before allocating a WorkBuddy Trial when strict H/G is unavailable."""

from __future__ import annotations

import os

from mem_demo.clients import JsonHttpClient, OpenAICompatibleMemory, TypeSafeJev


def validate_hg_preflight(condition: str | None, *, env: dict[str, str] | None = None) -> None:
    if condition is None:
        return
    if condition not in {"A", "B", "C"}:
        raise ValueError("unknown H/G condition")
    env = os.environ if env is None else env
    required = ("WB_OFFICE_MEMORY_BASE_URL", "WB_OFFICE_MEMORY_MODEL",
                "WB_OFFICE_MEMORY_API_KEY")
    if condition != "C":
        required += ("WB_OFFICE_JEV_BASE_URL", "WB_OFFICE_JEV_API_KEY",
                     "WB_OFFICE_JEV_PATH")
    missing = [name for name in required if not env.get(name)]
    if missing:
        raise RuntimeError("H/G configuration is incomplete: " + ", ".join(missing))
    http = JsonHttpClient(env["WB_OFFICE_MEMORY_BASE_URL"],
                          api_key_env="WB_OFFICE_MEMORY_API_KEY",
                          api_key=env["WB_OFFICE_MEMORY_API_KEY"])
    memory = OpenAICompatibleMemory(http, env["WB_OFFICE_MEMORY_MODEL"],
                                    api_format="strict_json_schema")
    if memory.api_format != "strict_json_schema":
        raise RuntimeError("Memory provider must enforce strict JSON Schema")
    if condition != "C":
        if env.get("WB_OFFICE_JEV_API_FORMAT", "typesafe") != "typesafe":
            raise RuntimeError("Office JEV must use the approved TypeSafe systemone contract")
        TypeSafeJev(JsonHttpClient(
            env["WB_OFFICE_JEV_BASE_URL"],
            api_key_env="WB_OFFICE_JEV_API_KEY",
            api_key=env["WB_OFFICE_JEV_API_KEY"],
            timeout_seconds=120,
            max_retries=1,
        ), env.get("WB_OFFICE_JEV_MODEL", "jev-1.14.0"),
                    api_path=env["WB_OFFICE_JEV_PATH"])
