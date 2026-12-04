"""Resolve Trial-only credentials without persisting their values."""

from __future__ import annotations

from pathlib import Path

from mem_demo.credentials import load_credentials


KEY_SOURCES = {
    "WB_OFFICE_MEMORY_API_KEY": "DEEPSEEK_API_KEY",
    "WB_OFFICE_JEV_API_KEY": "RIGHTCODES_API_KEY",
}


def trial_environment(repo: Path, environment: dict[str, str],
                      providers: dict[str, str] | None = None) -> dict[str, str]:
    result = environment.copy()
    if providers is not None:
        for target, source in {
            "WB_OFFICE_MEMORY_BASE_URL": "memory_base_url",
            "WB_OFFICE_MEMORY_MODEL": "memory_model",
            "WB_OFFICE_JEV_BASE_URL": "jev_base_url",
            "WB_OFFICE_JEV_MODEL": "jev_model",
            "WB_OFFICE_JEV_API_FORMAT": "jev_api_format",
            "WB_OFFICE_JEV_PATH": "jev_path",
        }.items():
            if target in result and result[target] != providers[source]:
                raise ValueError(f"{target} differs from frozen WorkBuddy provider config")
            result[target] = providers[source]
    credentials = load_credentials(repo / "configs/credentials.local.json")
    for target, source in KEY_SOURCES.items():
        if not result.get(target):
            value = result.get(source) or credentials.get(target) or credentials.get(source)
            if value:
                result[target] = value
    return result
