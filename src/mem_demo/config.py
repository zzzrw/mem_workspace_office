"""Strict JSON config; field names match docs/parameters.md."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

from .clients import validate_base_url, validate_api_path
from .runner import RunConfig
from .visual import VisualInputPolicy


@dataclass(frozen=True)
class ApiConfig:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: float = 60
    max_retries: int = 1
    max_output_tokens: int = 512
    api_format: str = "auto"
    api_path: str | None = None
    allow_insecure_http: bool = False
    response_parser: str = "json"

    def __post_init__(self):
        if self.response_parser not in {"json", "json_or_dsml"}:
            raise ValueError("response_parser must be json or json_or_dsml")
        validate_base_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        if self.api_format not in {"auto", "chat_completions", "responses", "typesafe", "cloudflare_clef", "deepseek_strict_tools", "strict_json_schema"}:
            raise ValueError("unknown api_format")
        if self.api_path is not None:
            validate_api_path(self.api_path)
        if self.api_format == "cloudflare_clef" and (not self.api_path or self.model != "clef"):
            raise ValueError("cloudflare_clef requires explicit api_path and model clef")
        if self.api_format == "deepseek_strict_tools":
            if self.base_url.rstrip("/") != "https://api.deepseek.com/beta" or self.api_path not in (None, "chat/completions"):
                raise ValueError("deepseek_strict_tools requires https://api.deepseek.com/beta and chat/completions")
            if self.response_parser != "json":
                raise ValueError("deepseek_strict_tools does not support DSML parsing")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be explicit and nonempty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must be an environment variable name")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise ValueError("max_retries must be 0..3")
        if type(self.max_output_tokens) is not int or self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive integer")
        if type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")


@dataclass(frozen=True)
class DemoConfig:
    schema_version: int = 1
    benchmark: str = "workbench"
    benchmark_root: str = ""
    tasks_path: str = "data/processed/tasks_and_outcomes/email_tasks_and_outcomes.csv"
    task_ids: list[str] = field(default_factory=list)
    tool_selection: str = "all"
    seed: int = 0
    max_api_calls: int = 60
    output_root: str = "runs"
    clients: str = "api"
    record_api_calls: bool = False
    max_attempts: int = 3
    prompt_versions: dict[str, str] = field(default_factory=dict)
    code_commit: str | None = None
    run: RunConfig = field(default_factory=RunConfig)
    actor: ApiConfig | None = None
    memory: ApiConfig | None = None
    jev: ApiConfig | None = None
    actor_visual_input: VisualInputPolicy = field(default_factory=VisualInputPolicy)
    memory_visual_input: VisualInputPolicy = field(default_factory=VisualInputPolicy)

    def __post_init__(self):
        if type(self.record_api_calls) is not bool:
            raise ValueError("record_api_calls must be boolean")
        for role in ("actor", "memory", "jev"):
            api = getattr(self, role)
            if api is not None and role != "actor" and api.response_parser != "json":
                raise ValueError("DSML response_parser is only supported for actor")
            allowed = ({"auto", "typesafe", "cloudflare_clef"} if role == "jev" else
                       {"auto", "chat_completions", "responses", "deepseek_strict_tools"} if role == "actor" else
                       {"auto", "chat_completions", "responses", "strict_json_schema"})
            if api is not None and api.api_format not in allowed:
                raise ValueError(f"api_format is incompatible with role {role}")
        if self.schema_version != 1 or type(self.schema_version) is not int:
            raise ValueError("schema_version must be 1")
        if type(self.max_attempts) is not int or self.max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer")
        if (not isinstance(self.prompt_versions, dict)
                or any(type(key) is not str or type(value) is not str
                       for key, value in self.prompt_versions.items())):
            raise ValueError("prompt_versions must map strings to strings")
        if self.code_commit is not None and (type(self.code_commit) is not str or not self.code_commit):
            raise ValueError("code_commit must be a nonempty string or null")
        if self.benchmark not in {"workbench", "fake", "enterpriseops_gym", "the_agent_company"} or self.clients not in {"api", "fake"}:
            raise ValueError("unknown benchmark or clients mode")
        if self.benchmark in {"workbench", "enterpriseops_gym", "the_agent_company"} and not Path(self.benchmark_root).is_absolute():
            raise ValueError("benchmark_root must be absolute for the selected benchmark")
        if self.tool_selection not in {"all", "domains"}:
            raise ValueError("tool_selection must be all or domains")
        if type(self.seed) is not int or type(self.max_api_calls) is not int or self.max_api_calls <= 0:
            raise ValueError("invalid seed/max_api_calls")
        if not isinstance(self.task_ids, list) or any(type(t) is not str or not t for t in self.task_ids):
            raise ValueError("task_ids must be a list of nonempty strings")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("duplicate task IDs")


def _strict(cls, raw):
    if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(cls)}:
        raise ValueError(f"unknown fields or invalid object for {cls.__name__}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ValueError(f"invalid {cls.__name__} fields") from exc


def required_api_roles(config: DemoConfig) -> list[str]:
    """Only roles actually used by this method need service configuration."""
    roles = ["actor"]
    if config.run.method == "hg":
        roles.append("memory")
        if config.run.jev_g_score_enabled or config.run.compression_policy == "jev":
            roles.append("jev")
    return roles


def load_config(path: str | Path) -> DemoConfig:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    raw = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if not isinstance(raw, dict):
        raise ValueError("config must be an object")
    raw["run"] = _strict(RunConfig, raw.get("run", {}))
    for role in ("actor_visual_input", "memory_visual_input"):
        raw[role] = _strict(VisualInputPolicy, raw.get(role, {}))
    for role in ("actor", "memory", "jev"):
        if raw.get(role) is not None:
            raw[role] = _strict(ApiConfig, raw[role])
    return _strict(DemoConfig, raw)
