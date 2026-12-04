"""Resolve and validate the project-local WorkBuddy Office environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PYTHON = REPO_ROOT / ".venv-office" / "bin" / "python"
REQUIRED_MODULES = ("httpx", "yaml", "fastapi", "uvicorn")


def office_python() -> Path:
    """Return the configured Office controller interpreter."""
    value = os.environ.get("WB_OFFICE_PYTHON")
    # Preserve the virtualenv symlink so its site-packages remain active.
    return Path(value).expanduser() if value else DEFAULT_PYTHON


def missing_modules() -> list[str]:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    return missing


def require_office_environment() -> Path:
    path = office_python()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(
            f"Office environment is unavailable at {path}; run "
            "scripts/workbuddy_office/bootstrap_env.py or set WB_OFFICE_PYTHON "
            "for an explicitly managed compatibility environment"
        )
    if not Path(sys.executable).samefile(path):
        raise RuntimeError(f"Office runner must execute with {path}, not {sys.executable}")
    missing = missing_modules()
    if missing:
        raise RuntimeError(f"Office environment is missing Python modules: {', '.join(missing)}")
    return path
