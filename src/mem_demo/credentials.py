"""Read a data-only credential file without changing the process environment."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def load_credentials(config_path: str | Path) -> dict[str, str]:
    """Optional fixed sibling file; never include its contents in error messages."""
    path = Path(config_path).resolve().parent / "credentials.local.json"
    if not path.exists():
        return {}

    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("duplicate credential name")
            result[name] = value
        return result

    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        if not isinstance(raw, dict) or any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
            or not isinstance(value, str) or "\r" in value or "\n" in value
            for name, value in raw.items()
        ):
            raise ValueError("invalid credential mapping")
    except (OSError, UnicodeError, ValueError):
        raise ValueError("credentials.local.json must be a JSON object mapping credential names to single-line strings; contents suppressed") from None
    return {name: value for name, value in raw.items() if value.strip()}


def resolve_credential(name: str, credentials: dict[str, str] | None = None) -> str | None:
    """A nonempty existing environment value takes precedence over file values."""
    return os.environ.get(name) or (credentials or {}).get(name)
