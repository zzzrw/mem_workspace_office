"""Read-only loader for mem-demo trace runs.

This module intentionally lives outside ``src/mem_demo``.  The viewer is an
operator tool, not part of the run protocol or the dataset-independent core.
"""
from __future__ import annotations

import ast
import csv
import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import quote


DOMAIN_TABLES = {
    "analytics": "analytics_data.csv",
    "calendar": "calendar_events.csv",
    "email": "emails.csv",
    "project_management": "project_tasks.csv",
    "crm": "customer_relationship_manager_data.csv",
    "customer_relationship_manager": "customer_relationship_manager_data.csv",
}
TABLE_LABELS = {
    "analytics_data.csv": "Analytics visits",
    "calendar_events.csv": "Calendar events",
    "emails.csv": "Emails",
    "project_tasks.csv": "Project tasks",
    "customer_relationship_manager_data.csv": "CRM customers",
}
_SECRET_KEYS = {
    "authorization", "api_key", "apikey", "token", "secret", "password",
    "access_token", "refresh_token",
}
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+")
_SK = re.compile(r"\bsk-[A-Za-z0-9._-]+\b")


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError):
        return default


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not path.is_file():
        return rows, [{"path": str(path.name), "error": "missing"}]
    try:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append({"path": path.name, "line": line_no, "error": f"invalid JSON: {exc.msg}"})
                    continue
                if not isinstance(value, dict):
                    errors.append({"path": path.name, "line": line_no, "error": "JSON line is not an object"})
                    continue
                value["_source_line"] = line_no
                rows.append(value)
    except OSError as exc:
        errors.append({"path": path.name, "line": None, "error": type(exc).__name__})
    return rows, errors


def _parse_domains(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple, set)):
                return [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            pass
        return [value] if value else []
    return []


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_KEYS:
                result[key] = "[REDACTED]"
            else:
                result[key] = _sanitize(item)
        return result
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _SK.sub("[REDACTED]", _BEARER.sub("[REDACTED]", value))
    return value


def _short(text: Any, limit: int = 240) -> str:
    if text is None:
        return ""
    value = str(text).replace("\n", " ").strip()
    return value if len(value) <= limit else value[:limit - 1] + "…"


def _event_step(row: dict[str, Any]) -> int | None:
    if row.get("type") == "event":
        event = row.get("event") or {}
        payload = event.get("payload") or {}
        if event.get("type") in {"ACTION", "STEP_RESULT"} and isinstance(payload.get("step"), int):
            return payload["step"]
        return None
    step = row.get("step")
    return step if isinstance(step, int) else None


def _event_payload(row: dict[str, Any]) -> dict[str, Any]:
    return ((row.get("event") or {}).get("payload") or {}) if row.get("type") == "event" else {}


def _json_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _request_input(data: dict[str, Any]) -> dict[str, Any]:
    """Read the structured user input from an actual Actor/Memory request."""
    body = ((data.get("request") or {}).get("body") or {})
    messages = body.get("input", body.get("messages"))
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                parsed = _json_value(message.get("content"))
                if isinstance(parsed, dict):
                    return parsed
    state = _json_value(body.get("state"))
    return state if isinstance(state, dict) else {}


def _parsed_value(data: dict[str, Any]) -> Any:
    parsed = data.get("parsed_result") or data.get("parsed") or {}
    if isinstance(parsed, dict) and "value" in parsed:
        return parsed.get("value")
    response = data.get("response") or {}
    body_json = response.get("body_json")
    if isinstance(body_json, dict) and "value" in body_json:
        return body_json.get("value")
    return body_json


def _response_body(data: dict[str, Any]) -> dict[str, Any]:
    response = data.get("response") or {}
    if isinstance(response.get("body_json"), dict):
        return response["body_json"]
    raw = response.get("raw", response.get("body_text"))
    parsed = _json_value(raw)
    return parsed if isinstance(parsed, dict) else {}


def _memory_ledger_fields(value: Any, commit: dict[str, Any]) -> dict[str, Any]:
    candidate = value if isinstance(value, dict) else {}
    actions = candidate.get("actions")
    action = actions[0] if isinstance(actions, list) and actions and isinstance(actions[0], dict) else {}
    ledger = action.get("value") if action.get("op") == "WRITE_G" and isinstance(action.get("value"), dict) else commit.get("ledger")
    rendered_g = commit.get("rendered_value") or commit.get("rendered_g")
    raw_output = candidate.get("raw_output")
    return {
        "g_ledger": ledger if isinstance(ledger, dict) else None,
        "rendered_g": rendered_g if isinstance(rendered_g, str) else None,
        "teacher_g_ledger_raw": raw_output if isinstance(raw_output, str) else None,
        "unresolved_count": commit.get("unresolved_count"),
        "done_count": commit.get("done_count"),
        "rendered_chars": commit.get("rendered_chars"),
        "unresolved_chars": commit.get("unresolved_chars"),
        "ledger_chars": commit.get("ledger_chars"),
        "done_compacted": commit.get("done_compacted"),
        "done_compaction": commit.get("done_compaction"),
    }


def _gate_decision(data: dict[str, Any], *, attempt: int | None) -> dict[str, Any]:
    purpose = str(data.get("purpose") or "")
    role = "compress_h" if purpose.endswith("-h") else "compress_g"
    store = "h" if role == "compress_h" else "g"
    stored = data.get("decision")
    if isinstance(stored, dict):
        decision = deepcopy(stored)
        decision.update({
            "role": decision.get("role") or role,
            "store": decision.get("store") or store,
            "policy": decision.get("policy") or "jev",
            "attempt": attempt,
            "_source_call": data.get("call_key"),
        })
        return decision
    parsed = data.get("parsed") or data.get("parsed_result") or {}
    value = _parsed_value(data)
    response = value if isinstance(value, dict) else _response_body(data)
    answer_key = "should_refresh_h" if store == "h" else "should_refresh_g"
    answer = (response.get("answers") or {}).get(answer_key) if isinstance(response, dict) else None
    probability = answer.get("noul") if isinstance(answer, dict) else None
    if type(probability) not in (int, float) or not math.isfinite(probability):
        probability = None
    threshold = .5
    decision = {
        "step": data.get("step"),
        "role": role,
        "store": store,
        "policy": "jev",
        "pending_steps": None,
        "compress": bool(probability is not None and probability >= threshold),
        "threshold": threshold,
        "probability": probability,
        "reason": ("jev_yes" if probability is not None and probability >= threshold
                   else "jev_wait" if probability is not None else "jev_error"),
        "attempt": attempt,
        "_source_call": data.get("call_key"),
    }
    state = _request_input(data)
    diagnostics = state.get("diagnostics") or state.get("context_stats") or {}
    for key in ("pending_steps", "pending_chars", "covered_through_event_id"):
        if diagnostics.get(key) is not None:
            decision[key] = diagnostics[key]
    status = parsed.get("status") if isinstance(parsed, dict) else None
    if status not in {None, "ok"}:
        decision["error"] = parsed.get("code") or parsed.get("stage") or status
    return decision


class RunLoader:
    """Discover one run and build read-only, browser-friendly projections."""

    def __init__(self, run_dir: str | Path):
        self.root = Path(run_dir).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"run directory does not exist: {self.root}")
        self.manifest = _read_json(self.root / "manifest.json", {}) or {}
        self.config = self.manifest.get("config") or _read_json(self.root / "config.json", {}) or {}
        self.summary = (
            _read_json(self.root / "reports" / "summary.json", None)
            or _read_json(self.root / "summary.json", {})
            or {}
        )
        layout_marker = _read_json(self.root / "layout.json", {}) or {}
        if layout_marker.get("layout") == "isolated":
            self.layout = "isolated"
        elif (self.root / "tasks.json").is_file() and (self.root / "tasks").is_dir():
            self.layout = "unified"
        else:
            self.layout = "batch"
        self._manifest_tasks = {
            str(item.get("task_id")): item
            for item in (self.manifest.get("tasks") or [])
            if isinstance(item, dict) and item.get("task_id")
        }
        self._summary_cases = {
            str(item.get("task_id")): item
            for item in (self.summary.get("cases") or [])
            if isinstance(item, dict) and item.get("task_id")
        }
        self._task_dirs = self._discover_task_dirs()
        self._task_cache: dict[str, dict[str, Any]] = {}
        self._identity_cache: dict[str, dict[str, Any]] = {}
        self._data_cache: dict[str, dict[str, Any]] = {}
        self._benchmark_root = self._find_benchmark_root()

    def _discover_task_dirs(self) -> dict[str, Path]:
        if self.layout in {"unified", "isolated"}:
            tasks = self.root / "tasks" if self.layout == "unified" else self.root / "public"
            found = {
                path.name: path
                for path in sorted(tasks.iterdir())
                if path.is_dir() and path.name.startswith("task-")
            }
            if not found:
                raise ValueError("no task directories found under tasks/task-*")
            return found
        found: dict[str, Path] = {}
        public = self.root / "public"
        restricted = self.root / "restricted"
        names = set()
        if public.is_dir():
            names.update(p.name for p in public.iterdir() if p.is_dir() and p.name.startswith("task-"))
        if restricted.is_dir():
            names.update(p.name for p in restricted.iterdir() if p.is_dir() and p.name.startswith("task-"))
        for name in sorted(names):
            found[name] = restricted / name if (restricted / name).is_dir() else public / name
        if not found:
            raise ValueError("no task directories found under public/task-* or restricted/task-*")
        return found

    def _find_benchmark_root(self) -> Path | None:
        configured = self.config.get("benchmark_root")
        if configured:
            path = Path(configured).expanduser()
            if path.is_dir():
                return path.resolve()
            # The configured root is often the absolute server path.  When the
            # same workspace is inspected through a mount, walk up to the
            # workspace that contains the pinned upstream checkout.
            for parent in (self.root, *self.root.parents):
                fallback = parent / "upstream" / "WorkBench"
                if fallback.is_dir():
                    return fallback.resolve()
        return None

    def _paths(self, key: str) -> dict[str, Path | None]:
        if self.layout == "unified":
            task_dir = self.root / "tasks" / key
            evaluation = self.root / "evaluation" / f"{key}.json"
            return {
                "public": task_dir if task_dir.is_dir() else None,
                "restricted": task_dir if task_dir.is_dir() else None,
                "trace": None,
                "events": None,
                "task": task_dir / "task.json" if (task_dir / "task.json").is_file() else None,
                "nodes": None,
                "provenance": None,
                "attempt": None,
                "api": task_dir if task_dir.is_dir() else None,
                "private": evaluation if evaluation.is_file() else None,
            }
        if self.layout == "isolated":
            public = self.root / "public" / key
            restricted = self.root / "restricted" / key
            private_evaluation = self.root / "private-evaluation" / key / "result.json"
            return {
                "public": public if public.is_dir() else None,
                "restricted": restricted if restricted.is_dir() else None,
                "trace": None,
                "events": None,
                "task": public / "task.json" if (public / "task.json").is_file() else None,
                "nodes": None,
                "provenance": None,
                "attempt": None,
                "api": restricted if restricted.is_dir() else None,
                "private": private_evaluation if private_evaluation.is_file() else None,
            }
        public = self.root / "public" / key
        restricted = self.root / "restricted" / key
        private_evaluation = self.root / "private-evaluation" / key / "result.json"
        return {
            "public": public if public.is_dir() else None,
            "restricted": restricted if restricted.is_dir() else None,
            "trace": restricted / "trace.jsonl" if (restricted / "trace.jsonl").is_file() else None,
            "events": public / "events.jsonl" if (public / "events.jsonl").is_file() else None,
            "task": public / "task.json" if (public / "task.json").is_file() else None,
            "nodes": public / "nodes.json" if (public / "nodes.json").is_file() else None,
            "provenance": public / "provenance.json" if (public / "provenance.json").is_file() else None,
            "attempt": restricted / "attempt.json" if (restricted / "attempt.json").is_file() else None,
            "api": restricted / "api" if (restricted / "api").is_dir() else None,
            "private": private_evaluation if private_evaluation.is_file() else None,
        }

    def _api_entries(self, key: str) -> dict[str, Path]:
        if self.layout in {"unified", "isolated"}:
            task_dir = (
                self.root / "tasks" / key
                if self.layout == "unified"
                else self.root / "restricted" / key
            )
            entries: dict[str, Path] = {}
            for path in sorted(task_dir.glob("attempt-*/step-*/*.json")):
                if not path.is_file():
                    continue
                attempt_dir = path.parents[1]
                step_dir = path.parent
                entries[f"{attempt_dir.name}--{step_dir.name}--{path.name}"] = path
            return entries
        api_dir = self._paths(key)["api"]
        if not isinstance(api_dir, Path) or not api_dir.is_dir():
            return {}
        return {
            path.name: path
            for path in sorted(api_dir.glob("*.json"))
            if path.is_file()
        }

    def _unified_trace_rows(self, key: str) -> list[tuple[int, dict[str, Any]]]:
        if self.layout not in {"unified", "isolated"}:
            return []
        rows: list[tuple[int, dict[str, Any]]] = []
        task_dir = (
            self.root / "tasks" / key
            if self.layout == "unified"
            else self.root / "public" / key
        )
        for path in sorted(task_dir.glob("attempt-*/trace.jsonl")):
            attempt_text = path.parent.name.removeprefix("attempt-")
            if not attempt_text.isdigit():
                continue
            attempt = int(attempt_text)
            for row in _read_jsonl(path)[0]:
                rows.append((attempt, row))
        return rows

    def _api_files(self, key: str) -> list[Path]:
        return list(self._api_entries(key).values())

    def _call_meta(self, path: Path, call_key: str | None = None) -> dict[str, Any]:
        data = _read_json(path, {}) or {}
        if self.layout in {"unified", "isolated"}:
            return self._unified_call_meta(path, data, call_key or path.name)
        parsed = data.get("parsed_result") or {}
        extracted = data.get("extracted_text")
        return {
            "call_key": path.name,
            "role": data.get("role"),
            "purpose": data.get("purpose"),
            "memory_call_role": data.get("memory_call_role"),
            "jev_operation": data.get("jev_operation"),
            "jev_store_role": data.get("jev_store_role"),
            "stage": data.get("stage"),
            "step": data.get("step"),
            "attempt": data.get("attempt"),
            "status": parsed.get("status") if isinstance(parsed, dict) else None,
            "parse_stage": parsed.get("stage") if isinstance(parsed, dict) else None,
            "code": parsed.get("code") if isinstance(parsed, dict) else None,
            "extracted_preview": _short(extracted, 500),
            "started_at": data.get("started_at"),
            "latency_seconds": data.get("latency_seconds"),
        }

    def _unified_call_meta(self, path: Path, data: dict[str, Any], call_key: str) -> dict[str, Any]:
        parsed = data.get("parsed") or {}
        value = _parsed_value(data)
        response = data.get("response") or {}
        attempt_dir = path.parents[1]
        attempt = int(attempt_dir.name.removeprefix("attempt-")) if attempt_dir.name.startswith("attempt-") else None
        return {
            "call_key": call_key,
            "file_name": path.name,
            "role": data.get("role"),
            "purpose": data.get("purpose"),
            "memory_call_role": (
                "compress_h" if data.get("purpose") == "memory-h"
                else "compress_g" if data.get("purpose") == "memory-g"
                else None
            ),
            "jev_operation": (
                "trigger" if str(data.get("purpose") or "").startswith("gate-")
                else "score_goal" if data.get("purpose") == "score-g"
                else None
            ),
            "jev_store_role": (
                "compress_h" if data.get("purpose") == "gate-h"
                else "compress_g" if data.get("purpose") in {"gate-g", "score-g"}
                else None
            ),
            "stage": "online_collection",
            "step": data.get("step"),
            "attempt": attempt,
            "repair": ".repair-" in path.name,
            "state": data.get("state"),
            "status": parsed.get("status") if isinstance(parsed, dict) else data.get("state"),
            "parse_stage": parsed.get("stage") if isinstance(parsed, dict) else None,
            "code": parsed.get("code") if isinstance(parsed, dict) else None,
            "extracted_preview": _short(value, 500),
            "started_at": data.get("started_at"),
            "latency_seconds": data.get("latency_seconds"),
            "tokens": data.get("tokens"),
            "commit": data.get("commit"),
            "projection": data.get("projection"),
            "body_chars_before": data.get("body_chars_before"),
            "body_chars_after": data.get("body_chars_after"),
            "decision": data.get("decision"),
            "response_status": response.get("http_status"),
        }

    def _task_identity(self, key: str) -> dict[str, Any]:
        cached = self._identity_cache.get(key)
        if cached is not None:
            return cached
        if self.layout in {"unified", "isolated"}:
            result = self._unified_task_identity(key)
            self._identity_cache[key] = result
            return result
        paths = self._paths(key)
        task = _read_json(paths["task"], {}) if paths["task"] else {}
        trace_path = paths["trace"]
        trace_rows, trace_errors = _read_jsonl(trace_path) if trace_path else ([], [])
        actor_inputs = [row for row in trace_rows if row.get("type") == "actor_input"]
        if not task and actor_inputs:
            task = actor_inputs[0].get("task") or {}
        task_id = task.get("task_id")
        if not task_id and actor_inputs:
            task_id = (actor_inputs[0].get("task") or {}).get("task_id")
        summary_case = self._summary_cases.get(str(task_id), {})
        private = _read_json(paths["private"], {}) if paths["private"] else {}
        evaluation = private.get("evaluation") if isinstance(private, dict) else None
        errors = [row for row in trace_rows if row.get("type") in {"runtime_error", "memory_error"}]
        finish_actions = []
        for row in trace_rows:
            if row.get("type") != "event":
                continue
            event = row.get("event") or {}
            payload = event.get("payload") or {}
            action = payload.get("action") or {}
            if event.get("type") == "ACTION" and action.get("kind") == "finish":
                finish_actions.append(action)
        if errors:
            diagnostic = (errors[-1].get("diagnostic") or {})
            status = "error"
            status_detail = diagnostic.get("code") or errors[-1].get("error") or "runtime_error"
        elif finish_actions:
            status = "completed"
            status_detail = "actor_finish"
        elif summary_case.get("error") or summary_case.get("evaluation_error"):
            status = "error"
            status_detail = summary_case.get("error") or summary_case.get("evaluation_error")
        elif summary_case.get("success") is True:
            status = "completed"
            status_detail = summary_case.get("stop_reason") or "success"
        else:
            status = "incomplete"
            status_detail = summary_case.get("stop_reason") or "no finish or runtime error"
        steps = sorted({step for row in trace_rows if (step := _event_step(row)) is not None})
        manifest_task = self._manifest_tasks.get(str(task_id), {})
        domains = _parse_domains(manifest_task.get("domains"))
        if not domains and self._benchmark_root:
            domains = self._task_domains_from_csv(task_id)
        nodes = _read_json(paths["nodes"], []) if paths["nodes"] else []
        if not isinstance(nodes, list):
            nodes = []
        has_memory_activity = any(
            row.get("type") in {"memory_input", "memory_candidate", "memory_error"}
            for row in trace_rows
        )
        has_jev_activity = any(
            row.get("type") in {
                "compression_check_input", "compression_decision", "jev_input", "jev_result",
            }
            for row in trace_rows
        )
        calls = self._calls_for(key)
        has_memory_activity = has_memory_activity or any(call.get("role") == "memory" for call in calls)
        has_jev_activity = has_jev_activity or any(call.get("role") == "jev" for call in calls)
        result = {
            "key": key,
            "task_id": task_id,
            "instruction": task.get("instruction") or summary_case.get("instruction") or "",
            "public_context": task.get("public_context") or {},
            "domains": domains,
            "scenario": manifest_task.get("scenario"),
            "source_domain": manifest_task.get("source_domain"),
            "intent_operations": manifest_task.get("intent_operations") or [],
            "status": status,
            "status_detail": status_detail,
            "step_count": len(steps),
            "last_step": steps[-1] if steps else None,
            "node_count": len(nodes),
            "call_count": len(calls),
            "has_memory_activity": has_memory_activity,
            "has_jev_activity": has_jev_activity,
            "evaluation": evaluation,
            "summary_case": summary_case,
            "trace_errors": trace_errors,
        }
        self._identity_cache[key] = result
        return result

    def _unified_task_identity(self, key: str) -> dict[str, Any]:
        paths = self._paths(key)
        task = _read_json(paths["task"], {}) if paths["task"] else {}
        evaluation = _read_json(paths["private"], None) if paths["private"] else None
        calls = self._calls_for(key)
        attempts = sorted({call["attempt"] for call in calls if isinstance(call.get("attempt"), int)})
        latest_attempt = attempts[-1] if attempts else None
        latest_steps = sorted({
            call["step"] for call in calls
            if call.get("attempt") == latest_attempt and isinstance(call.get("step"), int)
        })
        all_steps = sorted({
            (call.get("attempt"), call.get("step"))
            for call in calls
            if isinstance(call.get("attempt"), int) and isinstance(call.get("step"), int)
        })
        trace_rows = self._unified_trace_rows(key)
        has_trace_jev = any(row.get("type") in {
            "compression_check_input", "compression_decision", "jev_input", "jev_result",
        } for _attempt, row in trace_rows)
        if isinstance(evaluation, dict) and evaluation.get("status") in {"completed", "failed"}:
            status = "completed" if evaluation["status"] == "completed" else "error"
            status_detail = evaluation.get("failure_class") or evaluation.get("stop_reason") or evaluation["status"]
        else:
            status = "incomplete"
            status_detail = "not_settled"
        return {
            "key": key,
            "task_id": task.get("task_id"),
            "instruction": task.get("instruction") or "",
            "public_context": task.get("public_context") or {},
            "domains": _parse_domains(task.get("domains")),
            "scenario": task.get("scenario"),
            "source_domain": task.get("source_domain"),
            "intent_operations": task.get("intent_operations") or [],
            "status": status,
            "status_detail": status_detail,
            "step_count": len(latest_steps),
            "last_step": latest_steps[-1] if latest_steps else None,
            "node_count": 0,
            "call_count": len(calls),
            "attempt_count": len(attempts),
            "attempts": attempts,
            "has_memory_activity": any(call.get("role") == "memory" for call in calls),
            "has_jev_activity": any(call.get("role") == "jev" for call in calls) or has_trace_jev,
            "evaluation": evaluation,
            "summary_case": {},
            "trace_errors": [],
            "step_records": len(all_steps),
        }

    def _task_domains_from_csv(self, task_id: str | None) -> list[str]:
        if not task_id or ":" not in task_id:
            return []
        try:
            _stem, index_text, _digest = task_id.rsplit(":", 2)
        except ValueError:
            return []
        if not index_text.isdigit():
            return []
        path = self.root / "manifest.json"
        candidates: list[Path] = []
        tasks_path = self.config.get("tasks_path")
        if tasks_path and self._benchmark_root:
            path = Path(tasks_path)
            candidates.append(path if path.is_absolute() else self._benchmark_root / path)
        if self._benchmark_root:
            candidates.extend(sorted((self._benchmark_root / "data/processed/tasks_and_outcomes").glob("*.csv")))
        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen or not candidate.is_file():
                continue
            seen.add(candidate)
            try:
                with candidate.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                index = int(index_text)
                if 0 <= index < len(rows):
                    return _parse_domains(rows[index].get("domains"))
            except (OSError, ValueError, csv.Error):
                continue
        return []

    def _calls_for(self, key: str) -> list[dict[str, Any]]:
        return [self._call_meta(path, call_key) for call_key, path in self._api_entries(key).items()]

    def _load_trace(self, key: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if self.layout in {"unified", "isolated"}:
            return [], []
        path = self._paths(key)["trace"]
        return _read_jsonl(path) if isinstance(path, Path) else ([], [{"path": "trace", "error": "missing"}])

    def _public_events(self, key: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if self.layout in {"unified", "isolated"}:
            return [], []
        path = self._paths(key)["events"]
        return _read_jsonl(path) if isinstance(path, Path) else ([], [])

    def run_index(self) -> dict[str, Any]:
        tasks = [self._task_identity(key) for key in self._task_dirs]
        status_counts = Counter(task["status"] for task in tasks)
        config = self.config or {}
        actor = config.get("actor") or {}
        run_cfg = config.get("run") or {}
        tables = self._initial_table_index()
        return {
            "run_id": self.root.name,
            "layout": self.layout,
            "task_count": len(tasks),
            "status_counts": dict(status_counts),
            "tasks": tasks,
            "config": {
                "benchmark": config.get("benchmark"),
                "method": run_cfg.get("method"),
                "max_steps": run_cfg.get("max_steps"),
                "compression_policy": run_cfg.get("compression_policy"),
                "recent_transitions": run_cfg.get("recent_transitions"),
                "tool_selection": config.get("tool_selection"),
                "actor_model": actor.get("model"),
                "actor_api_format": actor.get("api_format"),
                "actor_max_output_tokens": actor.get("max_output_tokens"),
                "actor_response_parser": actor.get("response_parser"),
                "memory_configured": bool(config.get("memory")),
                "jev_configured": bool(config.get("jev")),
            },
            "activity": {
                "memory_task_count": sum(bool(task.get("has_memory_activity")) for task in tasks),
                "jev_task_count": sum(bool(task.get("has_jev_activity")) for task in tasks),
            },
            "benchmark_root_available": self._benchmark_root is not None,
            "initial_tables": tables,
            "reports": self._report_files(),
            "source": self._source_summary(),
        }

    def _source_summary(self) -> dict[str, Any]:
        if self.layout == "unified":
            return {
                "config_present": (self.root / "config.json").is_file(),
                "tasks_index_present": (self.root / "tasks.json").is_file(),
                "evaluation_present": (self.root / "evaluation").is_dir(),
                "logs_present": (self.root / "logs").is_dir(),
                "api_recording": True,
            }
        if self.layout == "isolated":
            return {
                "config_present": (self.root / "config.json").is_file(),
                "tasks_index_present": (self.root / "tasks.json").is_file(),
                "layout_manifest_present": (self.root / "layout.json").is_file(),
                "selection_manifest_present": (self.root / "selection.json").is_file(),
                "public_present": (self.root / "public").is_dir(),
                "restricted_present": (self.root / "restricted").is_dir(),
                "private_evaluation_present": (self.root / "private-evaluation").is_dir(),
                "logs_present": (self.root / "restricted" / "logs").is_dir(),
                "api_recording": True,
            }
        return {
            "manifest_present": (self.root / "manifest.json").is_file(),
            "summary_present": (self.root / "summary.json").is_file() or (self.root / "reports/summary.json").is_file(),
            "public_present": (self.root / "public").is_dir(),
            "restricted_present": (self.root / "restricted").is_dir(),
            "api_recording": bool(self.config.get("record_api_calls")),
        }

    def _report_files(self) -> list[dict[str, Any]]:
        report_dir = self.root / "reports"
        if self.layout == "isolated":
            report_dir = self.root / "private-evaluation" / "reports"
        files = []
        if report_dir.is_dir():
            for path in sorted(report_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in {".md", ".json"}:
                    files.append({"name": path.name, "kind": path.suffix.lstrip(".").upper(), "size": path.stat().st_size})
        return files

    def _initial_table_index(self) -> list[dict[str, Any]]:
        root = self._benchmark_root
        if root is None:
            return []
        result = []
        for file_name, label in TABLE_LABELS.items():
            path = root / "data/processed" / file_name
            if not path.is_file():
                continue
            table = self._load_data_table(file_name)
            result.append({
                "table_key": file_name,
                "label": label,
                "row_count": table["row_count"],
                "columns": table["columns"],
            })
        return result

    def _load_data_table(self, file_name: str) -> dict[str, Any]:
        if file_name in self._data_cache:
            return self._data_cache[file_name]
        if file_name not in set(TABLE_LABELS):
            raise KeyError("unknown data table")
        if self._benchmark_root is None:
            raise KeyError("benchmark data unavailable")
        path = self._benchmark_root / "data/processed" / file_name
        if not path.is_file():
            raise KeyError("data table missing")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = [dict(row) for row in reader]
            columns = list(reader.fieldnames or [])
        value = {"columns": columns, "rows": rows, "row_count": len(rows)}
        self._data_cache[file_name] = value
        return value

    def initial_tables_for_task(self, key: str) -> list[dict[str, Any]]:
        identity = self._task_identity(key)
        domains = identity.get("domains") or []
        preferred = []
        for domain in domains:
            table = DOMAIN_TABLES.get(str(domain))
            if table and table not in preferred:
                preferred.append(table)
        all_tables = self._initial_table_index()
        by_key = {item["table_key"]: item for item in all_tables}
        selected = [by_key[name] for name in preferred if name in by_key]
        return selected or all_tables

    def data_page(self, key: str, table_key: str, *, offset: int = 0,
                  limit: int = 50, query: str = "") -> dict[str, Any]:
        allowed = {item["table_key"] for item in self.initial_tables_for_task(key)}
        if table_key not in allowed:
            raise KeyError("data table is not available for this task")
        table = self._load_data_table(table_key)
        rows = table["rows"]
        if query:
            needle = query.casefold()
            rows = [row for row in rows if any(needle in str(value).casefold() for value in row.values())]
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), 200))
        page = rows[offset:offset + limit]
        return {
            "table_key": table_key,
            "label": TABLE_LABELS[table_key],
            "columns": table["columns"],
            "rows": page,
            "total": len(rows),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < len(rows),
            "source": f"upstream/WorkBench/data/processed/{table_key}",
            "warning": "This is the WorkBench initial CSV snapshot. The trace records actions/observations, not a full database diff after every step.",
        }

    def task_detail(self, key: str) -> dict[str, Any]:
        if key not in self._task_dirs:
            raise KeyError("unknown task")
        if self.layout in {"unified", "isolated"}:
            return self._unified_task_detail(key)
        identity = self._task_identity(key)
        trace, trace_errors = self._load_trace(key)
        public_events, public_errors = self._public_events(key)
        calls = self._calls_for(key)
        story = self._build_story(trace, calls)
        nodes = _read_json(self._paths(key)["nodes"], []) if self._paths(key)["nodes"] else []
        private = _read_json(self._paths(key)["private"], {}) if self._paths(key)["private"] else {}
        return {
            **identity,
            "initial": self._initial_state(trace, public_events, identity),
            "steps": story["steps"],
            "final": story["final"],
            "timeline": story["timeline"],
            "calls": calls,
            "initial_tables": self.initial_tables_for_task(key),
            "nodes": nodes if isinstance(nodes, list) else [],
            "private_evaluation": private,
            "errors": trace_errors + public_errors,
            "public_event_count": len(public_events),
            "restricted_event_count": len(trace),
            "help": {
                "actor": "Actor receives the task, current observation, memory state and recent transitions. It returns exactly one action or finish when the protocol is valid.",
                "memory": "Split Memory runs COMPRESS_H then COMPRESS_G at each boundary. Each call sees the public prefix and old stores; each call commits independently to H or G.",
                "jev": "Jev has two different jobs: judge_compression at the gate and score_goal after a committed G. Their inputs and outputs are shown separately.",
                "initial_data": "Initial CSV data is shown as a snapshot. Per-step state changes can only be inferred from ACTION and STEP_RESULT events.",
            },
        }

    def _unified_task_detail(self, key: str) -> dict[str, Any]:
        identity = self._task_identity(key)
        story = self._build_unified_story(key)
        first_actor = next((step["actor_input"] for step in story["steps"] if step.get("actor_input")), {})
        task = first_actor.get("task") or {
            "task_id": identity.get("task_id"),
            "instruction": identity.get("instruction"),
            "public_context": identity.get("public_context"),
        }
        observation = first_actor.get("observation") or {}
        action_space = observation.get("action_space") or []
        evaluation = identity.get("evaluation")
        return {
            **identity,
            "initial": {
                "task": task,
                "observation_messages": observation.get("messages") or [],
                "action_space_count": len(action_space),
                "action_names": [
                    item.get("name") for item in action_space
                    if isinstance(item, dict) and item.get("name")
                ],
                "memory": first_actor.get("memory"),
                "recent": first_actor.get("recent"),
            },
            "steps": story["steps"],
            "final": story["final"],
            "timeline": story["timeline"],
            "calls": self._calls_for(key),
            "initial_tables": self.initial_tables_for_task(key),
            "nodes": [],
            "private_evaluation": evaluation or {},
            "errors": [],
            "public_event_count": story["public_event_count"],
            "restricted_event_count": len(story["timeline"]),
            "help": {
                "actor": "Actor 的完整实际请求来自该步的 Actor JSON；响应、token 与提交后的 action 也保存在同一文件。",
                "memory": "每个 Memory 文件是 COMPRESS_H 或 COMPRESS_G 的一次真实调用；repair-N 文件只做离线修复，不改变在线执行顺序。",
                "jev": "gate-h/gate-g 是压缩时机判断；score-g 是 G 提交后的目标评分。三者分别展示。",
                "initial_data": "初始 CSV 是固定快照；每步真实环境反馈从当前边界输入中的 pending result 恢复。",
            },
        }

    def _call_records(self, key: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        records = []
        for call_key, path in self._api_entries(key).items():
            data = _read_json(path, {}) or {}
            data["call_key"] = call_key
            records.append((self._call_meta(path, call_key), data))
        return records

    def _build_unified_story(self, key: str) -> dict[str, Any]:
        records = self._call_records(key)
        groups: dict[tuple[int, int], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for meta, data in records:
            attempt = meta.get("attempt")
            step = meta.get("step")
            if isinstance(attempt, int) and isinstance(step, int):
                groups[(attempt, step)].append((meta, data))

        trace_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for attempt, row in self._unified_trace_rows(key):
            step = row.get("step")
            if isinstance(step, int):
                trace_groups[(attempt, step)].append(row)

        rendered: list[dict[str, Any]] = []
        public_ids: set[str] = set()
        for attempt, step in sorted(groups):
            group = groups[(attempt, step)]
            calls = [meta for meta, _data in group]
            base = [(meta, data) for meta, data in group if not meta.get("repair")]

            actor_base = next(((meta, data) for meta, data in base if meta.get("role") == "actor"), None)
            actor_input = _request_input(actor_base[1]) if actor_base else {}
            if actor_base:
                actor_meta, actor_data = actor_base
                for field in ("projection", "body_chars_before", "body_chars_after"):
                    value = actor_data.get(field)
                    if value is not None:
                        actor_input[field if field != "projection" else "recent_projection"] = deepcopy(value)
            for row in actor_input.get("recent") or []:
                for event_id in row.get("event_ids", []) if isinstance(row, dict) else []:
                    public_ids.add(str(event_id))

            action = None
            runtime_errors: list[dict[str, Any]] = []
            if actor_base:
                actor_meta, actor_data = actor_base
                commit = actor_data.get("commit") or {}
                action = commit.get("action") if isinstance(commit, dict) else None
                if not action:
                    value = _parsed_value(actor_data)
                    action = value if isinstance(value, dict) and value.get("kind") else None
                parsed = actor_data.get("parsed") or {}
                status = parsed.get("status") if isinstance(parsed, dict) else None
                if status not in {None, "ok"} and not action:
                    response = actor_data.get("response") or {}
                    runtime_errors.append({
                        "type": "runtime_error",
                        "step": step,
                        "attempt": attempt,
                        "error": parsed.get("code") or actor_meta.get("state"),
                        "diagnostic": {
                            "stage": parsed.get("stage") or "actor",
                            "code": parsed.get("code") or status,
                            "assistant_text": response.get("raw"),
                        },
                        "_source_call": actor_meta["call_key"],
                    })

            memory_inputs = []
            memory_candidates = []
            memory_calls = []
            compression_inputs = []
            compression_decisions = []
            jev_inputs = []
            jev_results = []
            jev_calls = []
            memory_errors = []
            pending_transitions: list[dict[str, Any]] = []

            for meta, data in base:
                role = meta.get("role")
                purpose = meta.get("purpose")
                if role == "memory":
                    model_input = _request_input(data)
                    pending = model_input.get("pending") or []
                    if pending:
                        pending_transitions = pending
                    memory_role = meta.get("memory_call_role")
                    memory_inputs.append({
                        "type": "memory_input",
                        "step": step,
                        "attempt": attempt,
                        "role": memory_role,
                        "store": "h" if memory_role == "compress_h" else "g",
                        "input": model_input,
                        "previous_g_ledger": model_input.get("previous_g_ledger"),
                        "previous_g_rendered": model_input.get("previous_g_rendered"),
                        "bootstrap_from_text": model_input.get("bootstrap_from_text"),
                        "pending": pending,
                        "diagnostics": model_input.get("diagnostics") or {},
                        "projection": data.get("projection"),
                        "body_chars_before": data.get("body_chars_before"),
                        "body_chars_after": data.get("body_chars_after"),
                        "_source_call": meta["call_key"],
                    })
                    parsed = data.get("parsed") or {}
                    value = _parsed_value(data) or {}
                    commit = data.get("commit") if isinstance(data.get("commit"), dict) else {}
                    valid = commit.get("valid")
                    if valid is None:
                        valid = parsed.get("status") == "ok" if isinstance(parsed, dict) else None
                    ledger_fields = _memory_ledger_fields(value, commit)
                    raw_output = ledger_fields["teacher_g_ledger_raw"] or (data.get("response") or {}).get("raw")
                    memory_candidates.append({
                        "type": "memory_candidate",
                        "step": step,
                        "attempt": attempt,
                        "role": memory_role,
                        "candidate": value,
                        "commit": commit,
                        "valid": valid,
                        "outcome": commit.get("outcome"),
                        "keep_kind": commit.get("keep_kind"),
                        "reason": commit.get("reason"),
                        "raw_output": raw_output,
                        "validation": {"valid": valid, "reason": commit.get("reason")},
                        **ledger_fields,
                        "_source_call": meta["call_key"],
                    })
                elif role == "jev" and purpose in {"gate-h", "gate-g"}:
                    state = _request_input(data)
                    gate_role = "compress_h" if purpose == "gate-h" else "compress_g"
                    gate_pending = state.get("pending") or []
                    if gate_pending:
                        pending_transitions = gate_pending
                    compression_inputs.append({
                        "type": "compression_check_input",
                        "step": step,
                        "attempt": attempt,
                        "role": gate_role,
                        "store": "h" if gate_role == "compress_h" else "g",
                        "memory": state.get("memory"),
                        "recent": gate_pending,
                        "task": state.get("task"),
                        "observation": state.get("observation"),
                        "diagnostics": state.get("diagnostics") or state.get("context_stats") or {},
                        "projection": data.get("projection"),
                        "body_chars_before": data.get("body_chars_before"),
                        "body_chars_after": data.get("body_chars_after"),
                        "_source_call": meta["call_key"],
                    })
                    compression_decisions.append(_gate_decision(data, attempt=attempt))
                elif role == "jev" and purpose == "score-g":
                    state = _request_input(data)
                    jev_inputs.append({
                        "type": "jev_input",
                        "step": step,
                        "attempt": attempt,
                        "role": "compress_g",
                        "candidate_g": state.get("candidate_g") or state.get("G"),
                        "events": state.get("events") or [],
                        "input": state,
                        "_source_call": meta["call_key"],
                    })
                    jev_results.append({
                        "type": "jev_result",
                        "step": step,
                        "attempt": attempt,
                        "role": "compress_g",
                        "result": _parsed_value(data) or _response_body(data),
                        "_source_call": meta["call_key"],
                    })

                if role == "memory":
                    memory_calls.append(meta)
                elif role == "jev":
                    jev_calls.append(meta)

            for trace_row in trace_groups.get((attempt, step), []):
                if trace_row.get("type") != "compression_decision":
                    continue
                decision = deepcopy(trace_row)
                decision.pop("type", None)
                decision.pop("sequence", None)
                decision.update({
                    "step": step,
                    "attempt": attempt,
                    "_source_trace": "trace.jsonl",
                })
                decision.setdefault("policy", "jev")
                role = decision.get("role")
                index = next(
                    (index for index, row in enumerate(compression_decisions)
                     if row.get("role") == role),
                    None,
                )
                if index is None:
                    compression_decisions.append(decision)
                else:
                    compression_decisions[index] = decision

            result = self._unified_step_result(pending_transitions, action)
            action_event = None
            result_event = None
            if action:
                action_event = {
                    "type": "event",
                    "event": {"type": "ACTION", "payload": {"step": step, "action": action}},
                }
            if result:
                result_event = {
                    "type": "event",
                    "event": {"type": "STEP_RESULT", "payload": {"step": step, **result}},
                }

            h_call = next((meta for meta in memory_calls if meta.get("memory_call_role") == "compress_h"), None)
            g_call = next((meta for meta in memory_calls if meta.get("memory_call_role") == "compress_g"), None)
            h_decision = next((row for row in compression_decisions if row.get("role") == "compress_h"), None)
            g_decision = next((row for row in compression_decisions if row.get("role") == "compress_g"), None)
            boundaries = [{
                "type": "memory_boundary",
                "step": step,
                "attempt": attempt,
                "gate_mode": "independent_h_g",
                "h_trigger": h_decision.get("reason") if h_decision else ("episode_ended" if action and action.get("kind") == "finish" else "no_pending"),
                "g_trigger": g_decision.get("reason") if g_decision else ("episode_ended" if action and action.get("kind") == "finish" else "no_pending"),
                "h_outcome": ((h_call or {}).get("commit") or {}).get("outcome") or ("not_called" if not h_call else "invalid"),
                "g_outcome": ((g_call or {}).get("commit") or {}).get("outcome") or ("not_called" if not g_call else "invalid"),
                "h_coverage_advanced": bool(((h_call or {}).get("commit") or {}).get("coverage_advanced")),
                "g_coverage_advanced": bool(((g_call or {}).get("commit") or {}).get("coverage_advanced")),
                "h_keep_kind": ((h_call or {}).get("commit") or {}).get("keep_kind"),
                "g_keep_kind": ((g_call or {}).get("commit") or {}).get("keep_kind"),
                "h_fallback_reason": (h_decision or {}).get("fallback_reason"),
                "g_fallback_reason": (g_decision or {}).get("fallback_reason"),
                "h_forced_after_errors": (h_decision or {}).get("forced_after_errors"),
                "g_forced_after_errors": (g_decision or {}).get("forced_after_errors"),
                "h_projection": (h_decision or {}).get("projection"),
                "g_projection": (g_decision or {}).get("projection"),
                "h_body_chars_before": (h_decision or {}).get("body_chars_before"),
                "h_body_chars_after": (h_decision or {}).get("body_chars_after"),
                "g_body_chars_before": (g_decision or {}).get("body_chars_before"),
                "g_body_chars_after": (g_decision or {}).get("body_chars_after"),
                "h_pending_steps": (h_decision or {}).get("pending_steps"),
                "g_pending_steps": (g_decision or {}).get("pending_steps"),
                "h_covered_event_id": (h_decision or {}).get("covered_through_event_id"),
                "g_covered_event_id": (g_decision or {}).get("covered_through_event_id"),
            }]

            label = "未执行动作"
            if action:
                label = action.get("name") if action.get("kind") == "tool_call" else action.get("kind") or "action"
            elif runtime_errors:
                label = runtime_errors[-1]["diagnostic"].get("code") or "error"

            rendered.append({
                "step": step,
                "attempt": attempt,
                "label": label,
                "actor_input": actor_input,
                "actor_calls": [meta for meta in calls if meta.get("role") == "actor"],
                "action": action,
                "action_event": action_event,
                "result": result,
                "result_event": result_event,
                "compression_inputs": compression_inputs,
                "compression_decisions": compression_decisions,
                "memory_inputs": memory_inputs,
                "memory_candidates": memory_candidates,
                "memory_boundaries": boundaries,
                "memory_consumptions": [],
                "memory_calls": memory_calls,
                "memory_errors": memory_errors,
                "jev_inputs": jev_inputs,
                "jev_results": jev_results,
                "jev_calls": jev_calls,
                "runtime_errors": runtime_errors,
                "timeline": [
                    {
                        "call_key": meta.get("call_key"),
                        "role": meta.get("role"),
                        "purpose": meta.get("purpose"),
                        "state": meta.get("state"),
                        "tokens": meta.get("tokens"),
                        "commit": meta.get("commit"),
                        "repair": meta.get("repair"),
                    }
                    for meta in calls
                ] + [
                    {
                        "call_key": None,
                        "role": "jev",
                        "purpose": f"gate-{row.get('store', '?')}",
                        "state": "trace",
                        "tokens": None,
                        "commit": None,
                        "repair": False,
                        "decision": row,
                    }
                    for row in compression_decisions
                    if row.get("_source_trace")
                ],
                "has_memory_activity": bool(memory_calls),
                "has_jev_activity": bool(jev_calls or compression_decisions),
            })

        # A consumed commit belongs to the next Actor turn. Surface that handoff
        # on the later step so the viewer can verify what the Actor actually saw.
        by_attempt: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for step in rendered:
            by_attempt[step["attempt"]].append(step)
        for steps in by_attempt.values():
            steps.sort(key=lambda item: item["step"])
            for index, step in enumerate(steps):
                if index == 0:
                    continue
                previous = steps[index - 1]
                actor_memory = (step.get("actor_input") or {}).get("memory")
                for call in previous.get("memory_calls") or []:
                    commit = call.get("commit") or {}
                    if commit.get("consumed"):
                        step["memory_consumptions"].append({
                            "type": "memory_consumption",
                            "step": step["step"],
                            "attempt": step["attempt"],
                            "role": call.get("memory_call_role"),
                            "consumed": True,
                            "sample_id": call.get("call_key"),
                            "actor_memory": actor_memory,
                            "pending_steps": None,
                            "covered_through_event_id": commit.get("covered_through_event_id"),
                        })

        finish_steps = [step for step in rendered if (step.get("action") or {}).get("kind") == "finish"]
        last_error = next((step["runtime_errors"][-1] for step in reversed(rendered) if step["runtime_errors"]), None)
        return {
            "steps": rendered,
            "final": {
                "finish_action": finish_steps[-1]["action"] if finish_steps else None,
                "runtime_error": last_error,
                "stop": "finish" if finish_steps else ("error" if last_error else "unknown"),
            },
            "timeline": [
                item
                for step in rendered
                for item in step.get("timeline", [])
            ],
            "public_event_count": len(public_ids),
        }

    @staticmethod
    def _unified_step_result(pending: list[dict[str, Any]], action: dict[str, Any] | None) -> dict[str, Any] | None:
        if not pending:
            return None
        transition = pending[-1] if isinstance(pending[-1], dict) else {}
        messages = transition.get("result") or []
        return {
            "messages": messages,
            "error": transition.get("error"),
            "terminated": bool(action and action.get("kind") == "finish"),
            "truncated": False,
        }

    def _initial_state(self, trace: list[dict[str, Any]], public_events: list[dict[str, Any]],
                       identity: dict[str, Any]) -> dict[str, Any]:
        actor_inputs = [row for row in trace if row.get("type") == "actor_input"]
        first_input = actor_inputs[0] if actor_inputs else {}
        initial_event = None
        for row in trace:
            if row.get("type") == "event" and (row.get("event") or {}).get("type") == "INITIAL_OBSERVATION":
                initial_event = row
                break
        if initial_event is None:
            for row in public_events:
                if row.get("type") == "INITIAL_OBSERVATION":
                    initial_event = row
                    break
        observation = first_input.get("observation") or {}
        action_space = observation.get("action_space") or []
        messages = observation.get("messages") or []
        if initial_event:
            event = initial_event.get("event") or {}
            payload = event.get("payload") or {}
            if payload.get("messages"):
                messages = payload["messages"]
        return {
            "task": first_input.get("task") or {
                "task_id": identity.get("task_id"),
                "instruction": identity.get("instruction"),
                "public_context": identity.get("public_context"),
            },
            "observation_messages": messages,
            "action_space_count": len(action_space),
            "action_names": [item.get("name") for item in action_space if isinstance(item, dict) and item.get("name")],
            "memory": first_input.get("memory") if "memory" in first_input else None,
            "recent": first_input.get("recent") if "recent" in first_input else None,
        }

    def _build_story(self, trace: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
        steps: dict[int, dict[str, Any]] = defaultdict(lambda: {
            "actor_inputs": [],
            "actor_calls": [],
            "action_events": [],
            "result_events": [],
            "compression_inputs": [],
            "compression_decisions": [],
            "memory_inputs": [],
            "memory_candidates": [],
            "memory_boundaries": [],
            "memory_consumptions": [],
            "memory_errors": [],
            "jev_inputs": [],
            "jev_results": [],
            "runtime_errors": [],
            "timeline": [],
        })
        initial = []
        final_actions = []
        for row in trace:
            typ = row.get("type")
            step = _event_step(row)
            if typ == "event":
                event = row.get("event") or {}
                if event.get("type") == "INITIAL_OBSERVATION":
                    initial.append(row)
                    continue
            if step is None:
                continue
            bucket = steps[step]
            bucket["timeline"].append(row)
            if typ == "actor_input":
                bucket["actor_inputs"].append(row)
            elif typ == "runtime_error":
                bucket["runtime_errors"].append(row)
            elif typ == "memory_error":
                bucket["memory_errors"].append(row)
            elif typ == "compression_check_input":
                bucket["compression_inputs"].append(row)
            elif typ == "compression_decision":
                bucket["compression_decisions"].append(row)
            elif typ == "memory_input":
                bucket["memory_inputs"].append(row)
            elif typ == "memory_candidate":
                bucket["memory_candidates"].append(row)
            elif typ == "memory_boundary":
                bucket["memory_boundaries"].append(row)
            elif typ == "memory_consumption":
                bucket["memory_consumptions"].append(row)
            elif typ == "jev_input":
                bucket["jev_inputs"].append(row)
            elif typ == "jev_result":
                bucket["jev_results"].append(row)
            elif typ == "event":
                event = row.get("event") or {}
                if event.get("type") == "ACTION":
                    bucket["action_events"].append(row)
                    action = _event_payload(row).get("action") or {}
                    if action.get("kind") == "finish":
                        final_actions.append(row)
                elif event.get("type") == "STEP_RESULT":
                    bucket["result_events"].append(row)
        for call in calls:
            step = call.get("step")
            if not isinstance(step, int):
                continue
            bucket = steps[step]
            role = str(call.get("role") or "")
            purpose = str(call.get("purpose") or "")
            if role == "actor":
                bucket["actor_calls"].append(call)
            elif role == "memory":
                bucket.setdefault("memory_calls", []).append(call)
            elif role == "jev":
                bucket.setdefault("jev_calls", []).append(call)
            elif purpose:
                bucket.setdefault("other_calls", []).append(call)
        rendered_steps = []
        for step in sorted(steps):
            bucket = steps[step]
            actor_input = bucket["actor_inputs"][-1] if bucket["actor_inputs"] else {}
            action_event = bucket["action_events"][0] if bucket["action_events"] else None
            result_event = bucket["result_events"][0] if bucket["result_events"] else None
            action = _event_payload(action_event).get("action") if action_event else None
            result_payload = _event_payload(result_event) if result_event else None
            label = "未执行动作"
            if action:
                if action.get("kind") == "tool_call":
                    label = action.get("name") or "tool_call"
                elif action.get("kind") == "finish":
                    label = "finish"
                elif action.get("kind"):
                    label = action.get("kind")
            elif bucket["runtime_errors"]:
                diagnostic = bucket["runtime_errors"][-1].get("diagnostic") or {}
                label = diagnostic.get("code") or bucket["runtime_errors"][-1].get("error") or "error"
            rendered_steps.append({
                "step": step,
                "label": label,
                "actor_input": actor_input,
                "actor_calls": bucket["actor_calls"],
                "action": action,
                "action_event": action_event,
                "result": result_payload,
                "result_event": result_event,
                "compression_inputs": bucket["compression_inputs"],
                "compression_decisions": bucket["compression_decisions"],
                "memory_inputs": bucket["memory_inputs"],
                "memory_candidates": bucket["memory_candidates"],
                "memory_boundaries": bucket["memory_boundaries"],
                "memory_consumptions": bucket["memory_consumptions"],
                "memory_calls": bucket.get("memory_calls", []),
                "memory_errors": bucket["memory_errors"],
                "jev_inputs": bucket["jev_inputs"],
                "jev_results": bucket["jev_results"],
                "jev_calls": bucket.get("jev_calls", []),
                "runtime_errors": bucket["runtime_errors"],
                "timeline": bucket["timeline"],
                "has_memory_activity": bool(
                    bucket["memory_inputs"] or bucket["memory_candidates"]
                    or bucket["memory_boundaries"] or bucket["memory_consumptions"]
                    or bucket.get("memory_calls") or bucket["memory_errors"]
                ),
                "has_jev_activity": bool(bucket["compression_inputs"] or bucket["compression_decisions"] or bucket["jev_inputs"] or bucket["jev_results"] or bucket.get("jev_calls")),
            })
        last_error = next((row for row in reversed(trace) if row.get("type") in {"runtime_error", "memory_error"}), None)
        last_action = final_actions[-1] if final_actions else None
        return {
            "steps": rendered_steps,
            "final": {
                "finish_action": _event_payload(last_action).get("action") if last_action else None,
                "runtime_error": last_error,
                "stop": "finish" if last_action else ("error" if last_error else "unknown"),
            },
            "timeline": trace,
        }

    def api_call(self, key: str, call_key: str) -> dict[str, Any]:
        if key not in self._task_dirs:
            raise KeyError("unknown task")
        files = self._api_entries(key)
        if call_key not in files:
            raise KeyError("unknown API call")
        data = _read_json(files[call_key], {}) or {}
        if self.layout in {"unified", "isolated"}:
            meta = self._call_meta(files[call_key], call_key)
            return _sanitize({
                "call_key": call_key,
                "task_key": key,
                "file_name": meta.get("file_name"),
                "role": data.get("role"),
                "purpose": data.get("purpose"),
                "memory_call_role": meta.get("memory_call_role"),
                "jev_operation": meta.get("jev_operation"),
                "jev_store_role": meta.get("jev_store_role"),
                "step": data.get("step"),
                "attempt": meta.get("attempt"),
                "repair": meta.get("repair"),
                "state": data.get("state"),
                "started_at": data.get("started_at"),
                "finished_at": data.get("finished_at"),
                "latency_seconds": data.get("latency_seconds"),
                "request": data.get("request"),
                "response": data.get("response"),
                "tokens": data.get("tokens"),
                "parsed": data.get("parsed"),
                "parsed_result": data.get("parsed"),
                "commit": data.get("commit"),
                "projection": data.get("projection"),
                "body_chars_before": data.get("body_chars_before"),
                "body_chars_after": data.get("body_chars_after"),
                "decision": data.get("decision"),
            })
        return _sanitize({
            "call_key": call_key,
            "task_key": key,
            "role": data.get("role"),
            "purpose": data.get("purpose"),
            "memory_call_role": data.get("memory_call_role"),
            "jev_operation": data.get("jev_operation"),
            "stage": data.get("stage"),
            "step": data.get("step"),
            "attempt": data.get("attempt"),
            "started_at": data.get("started_at"),
            "latency_seconds": data.get("latency_seconds"),
            "request": data.get("request"),
            "response": data.get("response"),
            "extracted_text": data.get("extracted_text"),
            "filtered_text": data.get("filtered_text"),
            "json_parse": data.get("json_parse"),
            "response_parse": data.get("response_parse"),
            "parsed_result": data.get("parsed_result"),
            "extracted_json": data.get("extracted_json"),
        })
