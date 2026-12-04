"""Configuration inspection without constructing clients or making API requests."""
from __future__ import annotations

import sys
from importlib.util import find_spec
from urllib.parse import urlsplit

from .config import DemoConfig, required_api_roles
from .credentials import resolve_credential


def check_config(config: DemoConfig, environment_factory, credentials=None) -> dict:
    errors, pending, warnings = [], [], []
    tasks = []
    if config.benchmark == "workbench":
        if sys.version_info < (3, 12):
            errors.append("workbench_requires_python_3_12")
        for module in ("pandas", "numpy"):
            if find_spec(module) is None:
                errors.append(f"missing_dependency:{module}")
        if config.clients == "fake":
            errors.append("fake_clients_are_only_for_fake_environment")
    try:
        env = environment_factory(config)
        try:
            tasks = env.list_tasks()
        finally:
            env.close()
    except Exception as exc:
        # Exception messages can contain provider strings or arbitrary paths.
        errors.append(f"environment_unavailable:{type(exc).__name__}")
    known = {t["task_id"] for t in tasks}
    if set(config.task_ids) - known:
        errors.append("unknown_task_ids")
    if not config.task_ids:
        pending.append("select_explicit_task_ids")

    roles = {}
    if config.clients == "api":
        for role in required_api_roles(config):
            api = getattr(config, role)
            configured = api is not None
            credential_present = configured and bool(resolve_credential(api.api_key_env, credentials))
            placeholder = configured and (
                urlsplit(api.base_url).hostname.endswith(".invalid") or api.model.startswith("SET_")
            )
            roles[role] = {"configured": configured, "credential_present": credential_present,
                           "placeholder": bool(placeholder)}
            if configured:
                roles[role]["api_format"] = api.api_format
                roles[role]["api_path"] = api.api_path
                if urlsplit(api.base_url).scheme == "http" and api.allow_insecure_http:
                    warnings.append(f"cleartext_http_credentials_and_payload:{role}")
            if not configured:
                pending.append(f"configure_service:{role}")
            elif placeholder:
                pending.append(f"replace_placeholder:{role}")
            if not credential_present:
                pending.append(f"set_credential:{role}")
    return {"framework_ready": not errors, "run_ready": not errors and not pending,
            "api_requests_made": 0, "benchmark": config.benchmark, "method": config.run.method,
            "clients": config.clients, "available_task_count": len(tasks),
            "selected_task_count": len(config.task_ids), "roles": roles,
            "errors": errors, "pending": pending, "warnings": warnings}
