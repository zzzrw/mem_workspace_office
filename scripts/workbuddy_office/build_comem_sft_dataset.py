"""Build CoMem Office Stage 2 SFT datasets from admitted Stage 1 golden trajectories.

Enforces strict train-only task allowlisting (v6 §2.1), deterministic rolling
``OfficeCoMemCore.observe()`` boundary extraction byte-aligned with online
``office-task-state-v2`` inference, hard-rule filtering, resumable teacher
caching, optional ``--mode probe`` frozen-Actor consistency & stop checks,
whole-task train/val splitting, and SHA-256 provenance manifests.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache, partial
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import secrets
import statistics
import threading
import time
from types import ModuleType
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_PROMPTS,
    OfficeCoMemCore,
    _sanitize_summary_tail,
)
from mem_demo.benchmarks.workbuddy_office.hg_core import OfficeHGCore
from mem_demo.credentials import load_credentials, resolve_credential
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import TrialIdentity, completed_tool_turns
from scripts.workbuddy_office.comem_office_action import score_office_action


REPO = Path(__file__).resolve().parents[2]
_OFFICIAL_SCORER_PATH = REPO / (
    "upstream/CoMem/training/agent_system/multi_turn_rollout/swe_function_match_v2.py"
)
DEFAULT_KEY_FILE = REPO / "configs/credentials.local.json"
DEFAULT_MODEL_DIR = "/data3/zrw/models/Qwen3.5-4B"
DEFAULT_MAAS_URL = (
    "https://llm-8i21v60ctya6ew8d.cn-beijing.maas.aliyuncs.com"
    "/compatible-mode/v1/chat/completions"
)
DEFAULT_TEACHER_MODEL = "deepseek-v4.1-flash"
DEFAULT_API_KEY_ENV = "MAAS_API_KEY"
PROMPT_VERSION = "office-task-state-v2"

# Frozen v6 §2.1 splits — strictly train-only allowlist.
TRAIN_FEASIBILITY_TASKS: tuple[str, ...] = (
    "crypto-backtest-chain-L4-002",
    "subscription-credit-reconcile-L4-024",
    "trade-pnl-positions-L4-007",
    "channel-period-compare-L4-017",
    "news-event-multifile-extract-L4-013",
    "inspection-notice-provenance-L4-032",
    "board-material-update-timeline-excel",
    "effective-sop-reconstruction-L5-034",
    "calendar-dida-sync-state",
    "daily-creation-checkpoint-recovery",
)
TRAIN_RESERVE_TASKS: tuple[str, ...] = (
    "rank-ic-topn-L4-001",
    "safety-inspection-extract-L4-019",
    "html-report-quadrant-ppt",
    "invoice-email-archive-manifest",
)
ALLOWED_TRAIN_TASKS: frozenset[str] = frozenset(TRAIN_FEASIBILITY_TASKS + TRAIN_RESERVE_TASKS)
FORBIDDEN_DEV_TASKS: frozenset[str] = frozenset({
    "analyst-forecast-extract-L3-018",
    "contract-extract-L3-014",
    "stock-fund-return-compare-L3-010",
    "fund-product-table-normalize-L3-017",
})
FORBIDDEN_VAL_TASKS: frozenset[str] = frozenset({
    "portfolio-valuation-limits-L4-009",
    "warranty-recovery-allocation-L5-033",
    "handbook-notice-insert-L3L4-030",
    "delivery-package-readonly-diff",
})
TASK_CATEGORY: dict[str, str] = {
    "crypto-backtest-chain-L4-002": "data-file-ops",
    "subscription-credit-reconcile-L4-024": "data-file-ops",
    "trade-pnl-positions-L4-007": "data-file-ops",
    "channel-period-compare-L4-017": "data-file-ops",
    "news-event-multifile-extract-L4-013": "doc-ops",
    "inspection-notice-provenance-L4-032": "doc-ops",
    "board-material-update-timeline-excel": "doc-ops",
    "effective-sop-reconstruction-L5-034": "doc-ops",
    "calendar-dida-sync-state": "automation-workdir",
    "daily-creation-checkpoint-recovery": "automation-workdir",
    "rank-ic-topn-L4-001": "data-file-ops",
    "safety-inspection-extract-L4-019": "doc-ops",
    "html-report-quadrant-ppt": "doc-ops",
    "invoice-email-archive-manifest": "automation-workdir",
}

V2_SECTIONS: tuple[str, ...] = (
    "Progress",
    "Artifacts",
    "Verified checks",
    "Open discrepancies",
    "Active constraints",
)
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_RESERVED_CHAT_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_TUPLE_ROW_RE = re.compile(r"^\s*[\(\[\{].*[,:].*[\)\]\}]\s*,?\s*$")
_CSV_ROW_RE = re.compile(r"^\s*[^,\n]+(?:,[^,\n]+){2,}\s*$")
_IMPERATIVE_ACTION_BULLET_RE = re.compile(
    r"^(?:please\s+)?(?:run|re-?run|verify|re-?verify|check|re-?check|create|write|"
    r"update|fix|inspect|generate|execute|finalize|submit|open|compare|delete|remove)\b",
    re.IGNORECASE,
)
_FUTURE_SUGGESTION_RE = re.compile(
    r"(?:"
    r"\bnext\s+steps?\b|"
    r"\brecommend(?:ed|ing|s|ation|ations)?\b|"
    r"\bsuggest(?:ed|ing|s|ion|ions)?\b|"
    r"\baction\s+items?\b|"
    r"\btodo\s*:|"
    r"\b(?:you|agent|we)\s+(?:should|need\s+to|ought\s+to|can\s+now|may\s+want\s+to)\b|"
    r"\bshould\s+(?:now|next|proceed|consider|run|verify|check|create|write|update|inspect|fix)\b|"
    r"\bproceed\s+to\s+(?:run|verify|check|create|write|update|inspect|fix|complete|finalize)\b|"
    r"\bconsider\s+(?:running|verifying|checking|creating|writing|updating|inspecting|fixing)\b"
    r")",
    re.IGNORECASE,
)
_NEGATED_RECOMMENDATION_RE = re.compile(
    r"\b(?:no|not|without|avoid|forbid(?:den|s)?|never|prohibit(?:ed|s)?|exclude(?:s|d)?)\b"
    r"[^.\n]{0,40}\b(?:recommend(?:ed|ing|s|ation|ations)?|suggest(?:ed|ing|s|ion|ions)?)\b",
    re.IGNORECASE,
)


def assert_allowed_train_task(task_id: str) -> None:
    """Fail closed if task_id is outside the frozen 14-task training allowlist."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("Task ID must be a non-empty string")
    if task_id in FORBIDDEN_DEV_TASKS:
        raise ValueError(f"Task '{task_id}' belongs to dev-regression and is forbidden in SFT")
    if task_id in FORBIDDEN_VAL_TASKS:
        raise ValueError(f"Task '{task_id}' belongs to val-closed-loop and is forbidden in SFT")
    if task_id not in ALLOWED_TRAIN_TASKS:
        raise ValueError(
            f"Task '{task_id}' is not in the frozen 14-task training allowlist "
            "(likely test-sealed or unknown)"
        )


def validate_endpoint_url(url: str) -> str:
    """Validate HTTPS or loopback HTTP chat-completions URL without echoing credentials."""
    if not isinstance(url, str):
        raise ValueError("Endpoint URL must be a string")
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError("Invalid endpoint URL")
    parsed = urlparse(cleaned)
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid endpoint URL port") from None
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Endpoint URL must not embed credentials")
    if parsed.scheme == "https" and parsed.hostname:
        return cleaned
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return cleaned
    raise ValueError("Endpoint URL must use https:// or loopback http://127.0.0.1|localhost")


def validate_env_name(name: str) -> str:
    if not isinstance(name, str) or not _ENV_NAME_RE.fullmatch(name):
        raise ValueError("Invalid API key environment variable name")
    return name


def iter_jsonl_lines(text: str) -> list[str]:
    """Split JSONL strictly on LF (never U+2028/U+2029 inside JSON strings)."""
    return [line.rstrip("\r") for line in text.split("\n") if line.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(path, content)


def make_token_counter(model_dir: str | Path | None = None) -> tuple[Callable[[str], int], str]:
    """Build an exact Qwen3.5 tokenizer token counter when tokenizer.json is available."""
    if model_dir is not None:
        tok_json = Path(model_dir) / "tokenizer.json"
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_file(str(tok_json))
                return (lambda text: len(tokenizer.encode(text).ids)), f"tokenizers:{tok_json}"
            except ImportError:
                pass
            try:
                from transformers import AutoTokenizer

                hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
                return (
                    lambda text: len(hf_tok.encode(text, add_special_tokens=False)),
                    f"transformers:{model_dir}",
                )
            except ImportError:
                pass
    raise RuntimeError(
        f"Unable to load exact tokenizer from {model_dir!r}; "
        "ensure tokenizer.json exists and `tokenizers` or `transformers` is installed."
    )


def _match_section_heading(line: str) -> str | None:
    """Match one of the five canonical office-task-state-v2 section headings."""
    stripped = line.strip()
    if not stripped:
        return None
    # Remove markdown heading prefixes (#), surrounding bold/italic markers (*, _), trailing colon.
    normalized = re.sub(r"^#{1,6}\s*", "", stripped)
    normalized = normalized.strip("*_ \t")
    if normalized.endswith(":"):
        normalized = normalized[:-1].strip("*_ \t")
    lower = normalized.lower()
    for section in V2_SECTIONS:
        if lower == section.lower():
            return section
    return None


def _has_raw_data_dump(text: str) -> bool:
    """Detect raw markdown tables, tuple/CSV row dumps (including bullet-wrapped), or long code blocks."""
    lines = text.splitlines()
    pipe_streak = 0
    tuple_streak = 0
    csv_streak = 0
    in_fence = False
    fence_lines = 0
    for line in lines:
        stripped = line.strip()
        unbulleted = _BULLET_PREFIX_RE.sub("", line).strip()
        if stripped.startswith("```"):
            if in_fence:
                if fence_lines >= 6:
                    return True
                in_fence = False
                fence_lines = 0
            else:
                in_fence = True
                fence_lines = 0
            continue
        if in_fence:
            fence_lines += 1
            if fence_lines >= 6:
                return True
            continue
        if _TABLE_SEP_RE.match(line):
            return True
        if stripped.count("|") >= 2:
            pipe_streak += 1
            if pipe_streak >= 4:
                return True
        else:
            pipe_streak = 0
        if _TUPLE_ROW_RE.match(unbulleted):
            tuple_streak += 1
            if tuple_streak >= 4:
                return True
        else:
            tuple_streak = 0
        if _CSV_ROW_RE.match(unbulleted):
            csv_streak += 1
            if csv_streak >= 5:
                return True
        else:
            csv_streak = 0
    return False


def validate_summary_hard_rules(
    summary: str,
    *,
    finish_reason: str | None,
    token_counter: Callable[[str], int],
    max_summary_tokens: int = 1500,
    max_bullets: int = 25,
    raw_summary: str | None = None,
) -> tuple[bool, list[str], int]:
    """Validate one candidate summary against v6 §4.4 / Stage 2 hard rules.

    Validates ``raw_summary`` (before tail sanitization) for ``<think>``/``</think>``
    and reserved chat tokens so leakage is never silently masked.
    Returns ``(passed, failure_reasons, summary_token_count)``.
    """
    reasons: list[str] = []
    if finish_reason != "stop":
        reasons.append(f"finish_reason_not_stop:{finish_reason}")
    raw_check = raw_summary if isinstance(raw_summary, str) else (summary if isinstance(summary, str) else "")
    if _THINK_TAG_RE.search(raw_check) or (isinstance(summary, str) and _THINK_TAG_RE.search(summary)):
        reasons.append("contains_think_tag")
    if _RESERVED_CHAT_TOKEN_RE.search(raw_check) or (
        isinstance(summary, str) and _RESERVED_CHAT_TOKEN_RE.search(summary)
    ):
        reasons.append("contains_reserved_chat_token")
    if not isinstance(summary, str) or not summary.strip():
        reasons.append("empty_summary")
        return False, reasons, 0
    summary_tokens = int(token_counter(summary))
    if summary_tokens > max_summary_tokens:
        reasons.append(f"summary_too_long:{summary_tokens}>{max_summary_tokens}")

    found_sections: list[str] = []
    section_bullets: dict[str, int] = {sec: 0 for sec in V2_SECTIONS}
    current_section: str | None = None
    bullet_count = 0
    has_pre_section_content = False
    has_imperative_bullet = False
    has_future_suggestion = False

    for line in summary.splitlines():
        heading = _match_section_heading(line)
        if heading is not None:
            found_sections.append(heading)
            current_section = heading
            continue
        if not line.strip():
            continue
        if current_section is None:
            has_pre_section_content = True
            continue
        if _BULLET_LINE_RE.match(line):
            bullet_count += 1
            section_bullets[current_section] += 1
            bullet_body = _BULLET_PREFIX_RE.sub("", line).strip().lstrip("*_`\"' ")
            if current_section != "Active constraints" and _IMPERATIVE_ACTION_BULLET_RE.match(bullet_body):
                has_imperative_bullet = True
        line_for_future = _NEGATED_RECOMMENDATION_RE.sub("", line)
        if _FUTURE_SUGGESTION_RE.search(line_for_future):
            has_future_suggestion = True

    if has_pre_section_content:
        reasons.append("content_before_first_section")
    if found_sections != list(V2_SECTIONS):
        missing = [sec for sec in V2_SECTIONS if sec not in found_sections]
        duplicates = [sec for sec, cnt in Counter(found_sections).items() if cnt > 1]
        if missing:
            reasons.append("missing_sections:" + ",".join(missing))
        elif duplicates:
            reasons.append("duplicate_sections:" + ",".join(duplicates))
        else:
            reasons.append("wrong_section_order:" + ",".join(found_sections))
    else:
        empty_secs = [sec for sec in V2_SECTIONS if section_bullets[sec] < 1]
        if empty_secs:
            reasons.append("empty_sections:" + ",".join(empty_secs))

    if bullet_count > max_bullets:
        reasons.append(f"too_many_bullets:{bullet_count}>{max_bullets}")
    if _has_raw_data_dump(summary):
        reasons.append("raw_table_or_tuple_dump")
    if has_future_suggestion or has_imperative_bullet:
        reasons.append("contains_future_suggestion")

    return len(reasons) == 0, reasons, summary_tokens


def extract_task_reward(report: dict[str, Any]) -> float | None:
    scores = report.get("scores")
    if isinstance(scores, list) and scores and isinstance(scores[0], dict):
        reward = scores[0].get("reward")
        if isinstance(reward, (int, float)) and not isinstance(reward, bool) and math.isfinite(reward):
            return float(reward)
    return None


def is_admitted_stage1_trial(
    task_id: str,
    report: dict[str, Any],
    *,
    require_actor_model: str | None = None,
) -> tuple[bool, list[str]]:
    """Check v6 §4.3 admission criteria for a Stage 1 Full Context trajectory."""
    reasons: list[str] = []
    if report.get("normal_termination") is not True:
        reasons.append("not_normal_termination")
    if (report.get("strict_audit") or {}).get("all_strict") is not True:
        reasons.append("strict_audit_failed")
    if (report.get("docker") or {}).get("cleanup_passed") is not True:
        reasons.append("cleanup_failed")
    if require_actor_model is not None and require_actor_model.strip():
        required = require_actor_model.strip()
        actual = report.get("actor_model")
        if actual != required:
            reasons.append(f"actor_model_mismatch:{actual or 'missing'}!={required}")
    reward = extract_task_reward(report)
    min_reward = 0.70 if task_id == "crypto-backtest-chain-L4-002" else 0.80
    if reward is None:
        reasons.append("missing_reward")
    elif reward < min_reward:
        reasons.append(f"reward_below_threshold:{reward:.4f}<{min_reward:.2f}")
    return len(reasons) == 0, reasons


def discover_trial_dirs(run_dirs: list[Path]) -> list[Path]:
    """Find trial subdirectories containing ``trial-trajectory.jsonl``."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in run_dirs:
        root = root.resolve()
        if (root / "trial-trajectory.jsonl").is_file():
            if root not in seen:
                seen.add(root)
                found.append(root)
            continue
        if not root.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {root}")
        for traj_file in sorted(root.rglob("trial-trajectory.jsonl")):
            trial_dir = traj_file.parent.resolve()
            if trial_dir not in seen:
                seen.add(trial_dir)
                found.append(trial_dir)
    return found


def _canonical_tools_hash(tools: list[dict[str, Any]]) -> str:
    canonical = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_trial_bundle(
    trial_dir: Path,
    *,
    require_admitted: bool = True,
    require_actor_model: str | None = None,
) -> dict[str, Any]:
    """Load and validate a single Stage 1 golden trial directory (strictly train-only)."""
    traj_path = trial_dir / "trial-trajectory.jsonl"
    if not traj_path.is_file():
        raise FileNotFoundError(f"Missing trial-trajectory.jsonl in {trial_dir}")
    report_path = trial_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    tools_schema_path = trial_dir / "tools-schema.json"
    tools_schema = (
        json.loads(tools_schema_path.read_text(encoding="utf-8"))
        if tools_schema_path.is_file() else None
    )

    # Read trajectory bytes once so parsed contents and SHA-256 are strictly identical (no TOCTOU).
    traj_bytes = traj_path.read_bytes()
    traj_sha256 = hashlib.sha256(traj_bytes).hexdigest()
    try:
        traj_text = traj_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corrupt non-UTF-8 trial-trajectory.jsonl in {trial_dir}") from exc

    actor_steps: list[dict[str, Any]] = []
    for line_no, line in enumerate(iter_jsonl_lines(traj_text), start=1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSON at {traj_path}:{line_no}") from exc
        if event.get("event") == "actor_step":
            actor_steps.append(event)
    if not actor_steps:
        raise ValueError(f"No actor_step events found in {traj_path}")

    task_id = report.get("task_id") or actor_steps[0].get("task_id") or ""
    assert_allowed_train_task(task_id)
    for step_idx, step in enumerate(actor_steps, start=1):
        step_tid = step.get("task_id")
        if not isinstance(step_tid, str) or not step_tid.strip():
            raise ValueError(f"Missing task_id on actor_step #{step_idx} in {traj_path}")
        assert_allowed_train_task(step_tid)
        if step_tid != task_id:
            raise ValueError(f"Mixed task_ids in {traj_path}: {task_id} vs {step_tid}")

    if tools_schema is not None:
        if (
            not isinstance(tools_schema, dict)
            or not isinstance(tools_schema.get("tools"), list)
            or not isinstance(tools_schema.get("tools_schema_hash"), str)
            or _canonical_tools_hash(tools_schema["tools"]) != tools_schema["tools_schema_hash"]
        ):
            raise ValueError(f"Corrupt tools-schema.json in {trial_dir}")
        expected_schema_hash = tools_schema["tools_schema_hash"]
        for step_idx, step in enumerate(actor_steps, start=1):
            step_hash = step.get("tools_schema_hash")
            if step_hash != expected_schema_hash:
                raise ValueError(
                    f"tools_schema_hash mismatch at actor_step #{step_idx} in {traj_path}"
                )

    required_actor = require_actor_model.strip() if isinstance(require_actor_model, str) and require_actor_model.strip() else None
    actual_actor = report.get("actor_model") if isinstance(report, dict) else None
    actor_model_matched = (required_actor is None) or (actual_actor == required_actor)

    if report:
        admitted, admission_reasons = is_admitted_stage1_trial(
            task_id, report, require_actor_model=required_actor,
        )
    else:
        admitted = False
        admission_reasons = ["missing_report"]
        if required_actor is not None:
            admission_reasons.append(f"actor_model_mismatch:missing!={required_actor}")

    if (require_admitted and not admitted) or not actor_model_matched:
        return {
            "trial_dir": trial_dir,
            "task_id": task_id,
            "category": TASK_CATEGORY[task_id],
            "actor_model": actual_actor,
            "actor_model_matched": actor_model_matched,
            "admitted": admitted,
            "admission_reasons": admission_reasons,
            "report": report,
            "actor_steps": actor_steps,
            "tools_schema": tools_schema,
            "trajectory_sha256": traj_sha256,
            "tools_schema_sha256": sha256_file(tools_schema_path) if tools_schema_path.is_file() else None,
            "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
        }

    # Extract initial user instruction for TaskSpec metadata.
    instruction = ""
    for msg in actor_steps[0].get("original_messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
            instruction = msg["content"]
            break

    return {
        "trial_dir": trial_dir,
        "task_id": task_id,
        "category": TASK_CATEGORY[task_id],
        "instruction": instruction or task_id,
        "actor_model": actual_actor,
        "actor_model_matched": actor_model_matched,
        "admitted": admitted,
        "admission_reasons": admission_reasons,
        "report": report,
        "actor_steps": actor_steps,
        "tools_schema": tools_schema,
        "trajectory_sha256": traj_sha256,
        "tools_schema_sha256": sha256_file(tools_schema_path) if tools_schema_path.is_file() else None,
        "report_sha256": sha256_file(report_path) if report_path.is_file() else None,
    }


class CandidateCache:
    """Thread-safe append-only resumable JSONL cache that repairs a truncated trailing line on resume."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self.truncated_lines_skipped: int = 0
        if path is not None and path.is_file():
            raw_lines = iter_jsonl_lines(path.read_text(encoding="utf-8"))
            clean_rows: list[dict[str, Any]] = []
            for idx, line in enumerate(raw_lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if idx == len(raw_lines) - 1:
                        self.truncated_lines_skipped += 1
                        break
                    raise
                key = row.get("cache_key")
                if isinstance(key, str):
                    self._entries[key] = row
                    clean_rows.append(row)
            if self.truncated_lines_skipped > 0:
                atomic_write_jsonl(path, clean_rows)

    @staticmethod
    def make_key(
        trial_sha_prefix: str,
        boundary_seq: int,
        teacher_fingerprint: str,
        effective_prompt_hash: str,
        *,
        candidate_idx: int = 0,
    ) -> str:
        base = f"{trial_sha_prefix}::{boundary_seq}::{teacher_fingerprint}::{effective_prompt_hash}"
        if candidate_idx > 0:
            return f"{base}::cand{candidate_idx}"
        return base

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entries.get(key)
            return dict(entry) if entry is not None else None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        record = {"cache_key": key, **payload}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self._entries[key] = record
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(line)
                    stream.flush()


class OpenAICompatibleChatClient:
    """Minimal httpx OpenAI-compatible chat completions client for teacher & probe Actor."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 180.0,
        max_retries: int = 2,
    ) -> None:
        self.url = validate_endpoint_url(url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("API key must be a non-empty string")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        payload = {"model": self.model, "stream": False, **body}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.monotonic()
            try:
                with httpx.Client(timeout=self.timeout_seconds, verify=True, trust_env=False) as client:
                    response = client.post(self.url, json=payload, headers=headers)
                latency_ms = int((time.monotonic() - started) * 1000)
                if response.status_code == 200:
                    data = response.json()
                    data["_latency_ms"] = latency_ms
                    return data
                if response.status_code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Upstream chat completion failed with HTTP {response.status_code}")
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Upstream chat completion transport error: {type(exc).__name__}") from None
        raise RuntimeError(f"Upstream chat completion failed: {type(last_exc).__name__}")


_HEREDOC_RE = re.compile(
    r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?[^\n]*\n(.*?)(?:\n[ \t]*\1(?=[ \t]*(?:\n|$))|$)",
    re.DOTALL,
)
_BASH_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s'\"=:(]))"
    r"(?:(?:/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)"
    r"|(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|sh|csv|tsv|xlsx|xls|json|jsonl|md|txt|pdf|docx|pptx|html|yaml|yml|xml|log)))"
    r"(?=$|[\s'\"=:),;])"
)
# Inside heredoc code bodies, only capture quoted/explicit data or script file paths
# (never Python attribute accesses like s.shapes, p.slide_height, or XPath .//p:cNvPr).
_HEREDOC_DATA_PATH_RE = re.compile(
    r"(?<=[\"'(\s])"
    r"(?:(?:/[A-Za-z0-9._-]+/[A-Za-z0-9._/-]+)"
    r"|(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:csv|tsv|xlsx|xls|json|jsonl|md|txt|pdf|docx|pptx|html|yaml|yml|xml|log)))"
    r"(?=[\"')\s,;:])"
)


def _bash_signature(command: str) -> dict[str, Any]:
    # Strip inline heredoc bodies from shell token/intent parsing, while still extracting
    # real deliverable/input file paths referenced inside heredocs so swapped files fail comparison.
    heredoc_bodies = [m.group(2) for m in _HEREDOC_RE.finditer(command)]
    stripped_heredoc = _HEREDOC_RE.sub("", command)
    cmd = " ".join(stripped_heredoc.strip().split())
    lower = cmd.lower()
    if any(tok in lower for tok in ("pytest", "unittest", "assert", "verify", "validate")):
        intent = "verify"
    elif re.search(r"\bpython3?\b", lower):
        intent = "python"
    elif re.search(r"\b(?:ls|find|cat|head|tail|wc|grep|rg|stat|file|pwd)\b", lower):
        intent = "inspect"
    elif re.search(r"\b(?:cp|mv|rm|mkdir|touch|tee|sed|awk)\b|>", lower):
        intent = "file_op"
    else:
        intent = "shell"
    shell_paths = _BASH_PATH_RE.findall(cmd)
    heredoc_paths = [p for body in heredoc_bodies for p in _HEREDOC_DATA_PATH_RE.findall(body)]
    # Deduplicate repeated occurrences of the same path while preserving first-seen order.
    ordered_paths = list(dict.fromkeys(shell_paths + heredoc_paths))
    norm_tokens = re.findall(r"[A-Za-z0-9_./:=+-]+", cmd)
    return {"intent": intent, "paths": ordered_paths, "tokens": norm_tokens}


def _extract_action_signature(assistant_message: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
    """Extract tool multiplicity, tool-to-path pairing, Bash command intent/targets, and stop/tool mode."""
    tool_calls = assistant_message.get("tool_calls") or []
    tool_names: list[str] = []
    tool_targets: list[tuple[str, tuple[str, ...]]] = []
    bash_sigs: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        tool_names.append(name)
        raw_args = fn.get("arguments")
        args: dict[str, Any] = {}
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                pass
        elif isinstance(raw_args, dict):
            args = raw_args
        if name == "Bash":
            bsig = _bash_signature(str(args.get("command") or ""))
            bash_sigs.append(bsig)
            tool_targets.append((name, tuple(bsig["paths"])))
        else:
            call_paths = sorted({
                args[k].strip()
                for k in ("file_path", "path", "pattern", "target_path")
                if isinstance(args.get(k), str) and args[k].strip()
            })
            tool_targets.append((name, tuple(call_paths)))
    mode = "tool_calls" if tool_names else ("stop" if finish_reason == "stop" else str(finish_reason))
    return {
        "mode": mode,
        "finish_reason": finish_reason,
        "tool_counts": dict(sorted(Counter(tool_names).items())),
        "tool_targets": sorted((name, list(paths)) for name, paths in tool_targets),
        "bash_sigs": bash_sigs,
    }


def _bash_sigs_compatible(ref_sigs: list[dict[str, Any]], pred_sigs: list[dict[str, Any]]) -> bool:
    if len(ref_sigs) != len(pred_sigs):
        return False
    if not ref_sigs:
        return True
    ref_sorted = sorted(ref_sigs, key=lambda s: (s["intent"], s["paths"], s["tokens"]))
    pred_sorted = sorted(pred_sigs, key=lambda s: (s["intent"], s["paths"], s["tokens"]))
    for ref_s, pred_s in zip(ref_sorted, pred_sorted):
        if ref_s["intent"] != pred_s["intent"]:
            return False
        if ref_s["paths"] or pred_s["paths"]:
            if ref_s["paths"] != pred_s["paths"]:
                return False
        elif ref_s["tokens"] != pred_s["tokens"]:
            return False
    return True


def compare_actor_actions(
    ref_message: dict[str, Any],
    ref_finish_reason: str | None,
    pred_message: dict[str, Any],
    pred_finish_reason: str | None,
) -> dict[str, Any]:
    """Compare predicted Actor action a_hat(seq) against reference a_ref(seq)."""
    ref_sig = _extract_action_signature(ref_message, ref_finish_reason)
    pred_sig = _extract_action_signature(pred_message, pred_finish_reason)
    mode_match = ref_sig["mode"] == pred_sig["mode"]
    tools_match = ref_sig["tool_counts"] == pred_sig["tool_counts"]
    # Compare non-Bash tool-to-path pairing.
    ref_non_bash = [(n, set(p)) for n, p in ref_sig["tool_targets"] if n != "Bash"]
    pred_non_bash = [(n, set(p)) for n, p in pred_sig["tool_targets"] if n != "Bash"]
    path_match = len(ref_non_bash) == len(pred_non_bash)
    if path_match:
        for (rn, rp), (pn, pp) in zip(ref_non_bash, pred_non_bash):
            if rn != pn or (rp and not (rp & pp)):
                path_match = False
                break
    bash_match = _bash_sigs_compatible(ref_sig["bash_sigs"], pred_sig["bash_sigs"])
    action_match = mode_match and tools_match and path_match and bash_match
    return {
        "action_match": action_match,
        "mode_match": mode_match,
        "tools_match": tools_match,
        "path_match": path_match,
        "bash_match": bash_match,
        "ref": ref_sig,
        "pred": pred_sig,
    }


@cache
def _load_official_scorer() -> ModuleType:
    """Load upstream CoMem SWE action scorer without importing veRL."""
    spec = spec_from_file_location("comem_swe_function_match_v2", _OFFICIAL_SCORER_PATH)
    if spec is None or spec.loader is None or not _OFFICIAL_SCORER_PATH.is_file():
        raise FileNotFoundError(f"CoMem official scorer missing: {_OFFICIAL_SCORER_PATH}")
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def evaluate_probe_trigger(
    ref_message: dict[str, Any],
    ref_finish_reason: str | None,
    pred_message: dict[str, Any],
    pred_finish_reason: str | None,
    *,
    scorer: ModuleType | None = None,
) -> dict[str, Any]:
    """Evaluate predicted Actor trigger action with binary match and adapted Office score."""
    trigger_cmp = compare_actor_actions(
        ref_message,
        ref_finish_reason,
        pred_message,
        pred_finish_reason,
    )
    adapted_score, adapted_details = score_office_action(
        scorer or _load_official_scorer(),
        ref_message,
        ref_finish_reason,
        pred_message,
        pred_finish_reason,
    )
    trigger_cmp["adapted_score"] = round(float(adapted_score), 4)
    trigger_cmp["adapted_details"] = adapted_details
    return trigger_cmp


def probe_trigger_passes(
    trigger_check: dict[str, Any],
    *,
    min_probe_adapted_score: float | None = None,
) -> bool:
    """Gate trigger check by strict binary match (default) or adapted_score >= threshold."""
    if min_probe_adapted_score is None:
        return bool(trigger_check.get("action_match"))
    if (
        isinstance(min_probe_adapted_score, bool)
        or not isinstance(min_probe_adapted_score, (int, float))
        or not math.isfinite(min_probe_adapted_score)
        or not (0.0 <= float(min_probe_adapted_score) <= 10.0)
    ):
        raise ValueError(f"min_probe_adapted_score must be in [0, 10], got {min_probe_adapted_score!r}")
    return (
        bool(trigger_check.get("action_match"))
        or float(trigger_check.get("adapted_score", 0.0)) >= float(min_probe_adapted_score)
    )


_TRAJ_ENV_LOCK = threading.Lock()
_TRAJ_ENV_DEPTH = 0
_TRAJ_ENV_SAVED: str | None = None


@contextmanager
def _suppress_trajectory_log_env():
    """Thread-safe guard ensuring offline observe() replay never writes WB_OFFICE_TRAJECTORY_LOG."""
    global _TRAJ_ENV_DEPTH, _TRAJ_ENV_SAVED
    with _TRAJ_ENV_LOCK:
        if _TRAJ_ENV_DEPTH == 0:
            _TRAJ_ENV_SAVED = os.environ.pop("WB_OFFICE_TRAJECTORY_LOG", None)
        _TRAJ_ENV_DEPTH += 1
    try:
        yield
    finally:
        with _TRAJ_ENV_LOCK:
            _TRAJ_ENV_DEPTH -= 1
            if _TRAJ_ENV_DEPTH == 0:
                if _TRAJ_ENV_SAVED is not None:
                    os.environ["WB_OFFICE_TRAJECTORY_LOG"] = _TRAJ_ENV_SAVED
                _TRAJ_ENV_SAVED = None


def _build_effective_teacher_prompt(
    student_prompt: str,
    attempt: int,
    prev_reasons: list[str] | None,
    *,
    max_bullets: int = 25,
    max_summary_tokens: int = 1500,
) -> str:
    if attempt > 0 and prev_reasons:
        return (
            student_prompt
            + "\n\nCorrection notice: Your previous draft failed strict format validation ("
            + "; ".join(prev_reasons)
            + "). Rewrite the handoff strictly following all five sections in exact order "
            "(Progress, Artifacts, Verified checks, Open discrepancies, Active constraints), "
            f"staying concise (at most {max_summary_tokens} tokens and at most {max_bullets} bullets total, "
            "with at least one short bullet per section). "
            "Preserve exact file paths, concrete config/rule values, and verified checks (counts, totals, pass/fail status); "
            "write `- None.` under Open discrepancies when no unresolved errors exist; "
            "include zero markdown tables or row dumps, zero future recommendations, and zero <think>, "
            "</think>, or reserved chat tokens."
        )
    if max_summary_tokens < 1500:
        return (
            student_prompt
            + f"\n\nConciseness note: Keep the handoff concise (at most {max_summary_tokens} tokens "
            f"and at most {max_bullets} bullets total). Preserve exact file paths, concrete config/rule values, "
            "and verified checks (counts, totals, pass/fail status); write `- None.` under Open discrepancies "
            "when no unresolved errors exist."
        )
    return student_prompt


def _teacher_fn_accepts_candidate_idx(teacher_fn: Callable[..., Any]) -> bool:
    """Detect whether teacher_fn accepts keyword argument ``candidate_idx`` without importing stdlib inspect."""
    fn: Any = teacher_fn
    while isinstance(fn, partial):
        fn = fn.func
    code = getattr(fn, "__code__", None)
    if code is None and callable(fn):
        code = getattr(fn.__call__, "__code__", None)
    if code is None:
        return False
    # CO_VARKEYWORDS == 0x08
    if code.co_flags & 0x08:
        return True
    arg_count = code.co_argcount + code.co_kwonlyargcount
    return "candidate_idx" in code.co_varnames[:arg_count]


def _plan_trajectory_boundaries(
    actor_steps: list[dict[str, Any]],
    *,
    step_k: int,
) -> dict[str, Any]:
    """Deterministically plan all compression boundaries without calling any LLM."""
    pending_hashes: list[str] = []
    transitions_count = 0
    boundaries: list[tuple[int, int]] = []
    seq_final_target_cover: dict[int, int] = {}

    for idx, step_event in enumerate(actor_steps, start=1):
        if step_event.get("duplicate") is True:
            continue
        seq = step_event.get("sequence")
        seq_num = seq if isinstance(seq, int) else idx
        messages = step_event.get("original_messages") or []
        spans = completed_tool_turns(messages)
        hashes = [
            hashlib.sha256(
                json.dumps(
                    OfficeHGCore._stable_history(messages[start:end]),
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            for start, end in spans
        ]
        candidate = hashes[transitions_count:]
        confirmed = 0
        for old, new in zip(pending_hashes, candidate):
            if old != new:
                break
            confirmed += 1
        for _ in range(confirmed):
            transitions_count += 1
            target_cover = transitions_count - step_k
            if target_cover > 0 and target_cover % step_k == 0:
                boundaries.append((seq_num, target_cover))
                seq_final_target_cover[seq_num] = target_cover
        pending_hashes = candidate[confirmed:]

    return {
        "boundaries": boundaries,
        "seq_final_target_cover": seq_final_target_cover,
        "last_boundary": boundaries[-1] if boundaries else None,
        "total_boundaries": len(boundaries),
    }


def _candidate_rank_key(cand: dict[str, Any], *, use_probe: bool) -> tuple[Any, ...]:
    """Rank passing candidates: probe pass, stop pass, higher adapted_score, shorter tokens, lower idx."""
    if not use_probe or not isinstance(cand.get("probe"), dict):
        return (-int(cand["summary_tokens"]), -int(cand["candidate_idx"]))
    probe = cand["probe"]
    trig = probe.get("trigger_check") or {}
    stop = probe.get("stop_check")
    stop_ok = True if stop is None else bool(stop.get("passed"))
    trig_ok = bool(probe.get("trigger_passed", False))
    probe_ok = trig_ok and stop_ok
    adapted = float(trig.get("adapted_score", 0.0))
    binary = bool(trig.get("action_match", False))
    return (
        1 if probe_ok else 0,
        1 if stop_ok else 0,
        adapted,
        1 if binary else 0,
        -int(cand["summary_tokens"]),
        -int(cand["candidate_idx"]),
    )


def _compute_worker_split(
    workers: int,
    *,
    num_bundles: int,
    teacher_candidates: int,
    parallel_trajectories: bool,
) -> tuple[int, int]:
    """Split a total worker budget into (traj_workers, cand_workers) without oversubscription."""
    if workers <= 1:
        return 1, 1
    if not parallel_trajectories or num_bundles <= 1:
        return 1, min(max(1, teacher_candidates), workers)
    if teacher_candidates <= 1:
        return min(num_bundles, workers), 1
    best_pair = (1, 1)
    best_score = (-1, -1, -1)
    max_cand = min(teacher_candidates, workers)
    for cand_w in range(1, max_cand + 1):
        traj_w = min(num_bundles, workers // cand_w)
        if traj_w < 1:
            continue
        util = traj_w * cand_w
        # Prefer maximum concurrency, then balanced multi-candidate parallelism, then higher trajectory concurrency.
        score = (util, 1 if cand_w >= min(teacher_candidates, 2) else 0, traj_w)
        if score > best_score:
            best_score = score
            best_pair = (traj_w, cand_w)
    return best_pair


class _RollingTeacherSummarizer:
    """Adapter plugged into real OfficeCoMemCore so serialization/fallback match inference byte-for-byte."""

    def __init__(
        self,
        *,
        task_id: str,
        trial_sha_prefix: str,
        teacher_fingerprint: str,
        teacher_fn: Callable[..., dict[str, Any]],
        token_counter: Callable[[str], int],
        cache: CandidateCache,
        prompt_version: str = PROMPT_VERSION,
        model: str = DEFAULT_TEACHER_MODEL,
        max_summary_tokens: int = 1500,
        max_bullets: int = 25,
        max_retries_on_filter: int = 1,
        teacher_candidates: int = 1,
        cand_workers: int = 1,
        mode: str = "distill",
        actor_probe_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[dict[str, Any], str | None]] | None = None,
        tools_list: list[dict[str, Any]] | None = None,
        min_probe_adapted_score: float | None = None,
        scorer: ModuleType | None = None,
        seq_final_target_cover: dict[int, int] | None = None,
        stop_eligible_boundary: tuple[int, int] | None = None,
        t_end_messages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.task_id = task_id
        self.trial_sha_prefix = trial_sha_prefix
        self.teacher_fingerprint = teacher_fingerprint
        self.teacher_fn = teacher_fn
        self._accepts_candidate_idx = _teacher_fn_accepts_candidate_idx(teacher_fn)
        self.token_counter = token_counter
        self.cache = cache
        self.prompt_version = prompt_version
        self.model = model
        self.disable_thinking = True
        self.repetition_detection = False
        self.max_summary_tokens = max_summary_tokens
        self.max_bullets = max_bullets
        self.max_retries_on_filter = max_retries_on_filter
        self.teacher_candidates = max(1, int(teacher_candidates))
        self.cand_workers = max(1, int(cand_workers))
        self.mode = mode
        self.actor_probe_fn = actor_probe_fn
        self.tools_list = tools_list or []
        self.min_probe_adapted_score = min_probe_adapted_score
        self.scorer = scorer
        self.seq_final_target_cover = seq_final_target_cover or {}
        self.stop_eligible_boundary = stop_eligible_boundary
        self.t_end_messages = t_end_messages
        self.current_seq: int = 0
        self.current_step_event: dict[str, Any] | None = None
        self.seq_candidates: list[dict[str, Any]] = []
        self._core: OfficeCoMemCore | None = None

    def attach_core(self, core: OfficeCoMemCore) -> None:
        self._core = core

    def _call_teacher(
        self,
        student_prompt: str,
        prompt_hash: str,
        attempt: int,
        last_reasons: list[str] | None,
        candidate_idx: int,
    ) -> dict[str, Any]:
        if self._accepts_candidate_idx:
            return self.teacher_fn(
                student_prompt,
                self.current_seq,
                prompt_hash,
                attempt,
                last_reasons,
                candidate_idx=candidate_idx,
            )
        return self.teacher_fn(
            student_prompt,
            self.current_seq,
            prompt_hash,
            attempt,
            last_reasons,
        )

    def _generate_single_candidate(
        self,
        candidate_idx: int,
        student_prompt: str,
        prompt_hash: str,
        prev_summary: str,
    ) -> dict[str, Any]:
        attempts_log: list[dict[str, Any]] = []
        last_reasons: list[str] | None = None
        chosen_summary = ""
        chosen_tokens = 0
        chosen_finish_reason: str | None = None
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency_ms = 0
        passed = False

        for attempt in range(self.max_retries_on_filter + 1):
            effective_prompt = _build_effective_teacher_prompt(
                student_prompt,
                attempt,
                last_reasons,
                max_bullets=self.max_bullets,
                max_summary_tokens=self.max_summary_tokens,
            )
            effective_hash = sha256_text(effective_prompt)
            cache_key = CandidateCache.make_key(
                self.trial_sha_prefix,
                self.current_seq,
                self.teacher_fingerprint,
                effective_hash,
                candidate_idx=candidate_idx,
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                raw_resp = cached
                from_cache = True
            else:
                raw_resp = self._call_teacher(
                    student_prompt,
                    prompt_hash,
                    attempt,
                    last_reasons,
                    candidate_idx,
                )
                self.cache.put(cache_key, {"teacher_model": self.model, **raw_resp})
                from_cache = False

            raw_summary = raw_resp.get("summary") if isinstance(raw_resp.get("summary"), str) else ""
            sanitized = _sanitize_summary_tail(raw_summary)
            finish_reason = raw_resp.get("finish_reason")
            ok, reasons, summary_tokens = validate_summary_hard_rules(
                sanitized,
                raw_summary=raw_summary,
                finish_reason=finish_reason,
                token_counter=self.token_counter,
                max_summary_tokens=self.max_summary_tokens,
                max_bullets=self.max_bullets,
            )
            p_tok = int(raw_resp.get("prompt_tokens", 0) or 0)
            c_tok = int(raw_resp.get("completion_tokens", 0) or 0)
            lat_ms = int(raw_resp.get("latency_ms", 0) or 0)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            total_latency_ms += lat_ms
            attempts_log.append({
                "attempt": attempt,
                "from_cache": from_cache,
                "finish_reason": finish_reason,
                "summary_tokens": summary_tokens,
                "passed": ok,
                "reasons": reasons,
            })
            chosen_summary = sanitized
            chosen_tokens = summary_tokens
            chosen_finish_reason = finish_reason
            last_reasons = reasons
            if ok:
                passed = True
                break

        unchanged = passed and chosen_summary == prev_summary
        committed = passed and not unchanged
        filter_reasons = (
            ["unchanged_summary"] if unchanged
            else ([] if passed else (last_reasons or ["filter_failed"]))
        )
        return {
            "candidate_idx": candidate_idx,
            "summary": chosen_summary,
            "summary_tokens": chosen_tokens,
            "raw_finish_reason": chosen_finish_reason,
            "filter_passed": passed,
            "committed": committed,
            "filter_reasons": filter_reasons,
            "attempts": attempts_log,
            "prompt_tokens_api": total_prompt_tokens,
            "completion_tokens_api": total_completion_tokens,
            "latency_ms_api": total_latency_ms,
            "probe": None,
        }

    def _probe_candidate_summary(
        self,
        summary_text: str,
        *,
        target_cover: int,
        run_stop_check: bool,
    ) -> dict[str, Any]:
        assert self._core is not None and self.actor_probe_fn is not None and self.current_step_event is not None
        projector = OfficeCoMemCore(
            task=self._core.task,
            summarizer=None,
            step_k=self._core.step_k,
            max_input_chars=self._core.max_input_chars,
            per_result_char_cap=self._core.per_result_char_cap,
            include_covered_steps=self._core.include_covered_steps,
        )
        projector.summary = summary_text
        projector.covered_turns = target_cover
        projected = projector.project_request({"messages": self.current_step_event.get("original_messages") or []})["messages"]
        pred_msg, pred_fr = self.actor_probe_fn(projected, self.tools_list)
        trigger_cmp = evaluate_probe_trigger(
            self.current_step_event.get("assistant_message") or {},
            self.current_step_event.get("finish_reason"),
            pred_msg,
            pred_fr,
            scorer=self.scorer,
        )
        trigger_ok = probe_trigger_passes(
            trigger_cmp,
            min_probe_adapted_score=self.min_probe_adapted_score,
        )
        probe_info: dict[str, Any] = {
            "trigger_check": trigger_cmp,
            "adapted_score": trigger_cmp["adapted_score"],
            "trigger_passed": trigger_ok,
        }
        if run_stop_check and self.t_end_messages is not None:
            projected_end = projector.project_request({"messages": self.t_end_messages})["messages"]
            pred_end_msg, pred_end_fr = self.actor_probe_fn(projected_end, self.tools_list)
            stop_passed = pred_end_fr == "stop" and not bool(pred_end_msg.get("tool_calls"))
            probe_info["stop_check"] = {
                "eligible": True,
                "passed": stop_passed,
                "pred_finish_reason": pred_end_fr,
                "pred_has_tool_calls": bool(pred_end_msg.get("tool_calls")),
            }
        return probe_info

    def summarize(self, conversation: str) -> dict[str, Any]:
        student_prompt = COMEM_PROMPTS[self.prompt_version].format(conversation=conversation)
        prompt_hash = sha256_text(student_prompt)
        student_prompt_tokens = int(self.token_counter(student_prompt))
        prev_summary = self._core.summary if self._core is not None else ""
        target_cover = (
            len(self._core.transitions) - self._core.step_k
            if self._core is not None else 0
        )

        if self.teacher_candidates == 1 or self.cand_workers <= 1:
            candidates = [
                self._generate_single_candidate(idx, student_prompt, prompt_hash, prev_summary)
                for idx in range(self.teacher_candidates)
            ]
        else:
            with ThreadPoolExecutor(max_workers=min(self.cand_workers, self.teacher_candidates)) as pool:
                futures = [
                    pool.submit(
                        self._generate_single_candidate, idx, student_prompt, prompt_hash, prev_summary,
                    )
                    for idx in range(self.teacher_candidates)
                ]
                candidates = [fut.result() for fut in futures]

        total_prompt_tokens = sum(c["prompt_tokens_api"] for c in candidates)
        total_completion_tokens = sum(c["completion_tokens_api"] for c in candidates)
        total_latency_ms = sum(c["latency_ms_api"] for c in candidates)

        passing = [c for c in candidates if c["committed"]]
        should_probe_candidates = (
            self.teacher_candidates > 1
            and self.mode == "probe"
            and self.actor_probe_fn is not None
            and self.current_step_event is not None
            and bool(passing)
            and (
                not self.seq_final_target_cover
                or self.seq_final_target_cover.get(self.current_seq) == target_cover
            )
        )
        if should_probe_candidates:
            run_stop_check = (
                self.stop_eligible_boundary is not None
                and (self.current_seq, target_cover) == self.stop_eligible_boundary
                and self.t_end_messages is not None
            )
            unique_summaries: list[str] = list(dict.fromkeys(c["summary"] for c in passing))
            if self.cand_workers <= 1 or len(unique_summaries) <= 1:
                probe_by_summary = {
                    s: self._probe_candidate_summary(
                        s, target_cover=target_cover, run_stop_check=run_stop_check,
                    )
                    for s in unique_summaries
                }
            else:
                with ThreadPoolExecutor(max_workers=min(self.cand_workers, len(unique_summaries))) as pool:
                    fut_map = {
                        s: pool.submit(
                            self._probe_candidate_summary,
                            s,
                            target_cover=target_cover,
                            run_stop_check=run_stop_check,
                        )
                        for s in unique_summaries
                    }
                    probe_by_summary = {s: fut.result() for s, fut in fut_map.items()}
            for cand in passing:
                cand["probe"] = json.loads(json.dumps(probe_by_summary[cand["summary"]]))

        if passing:
            winner = max(passing, key=lambda c: _candidate_rank_key(c, use_probe=should_probe_candidates))
        else:
            unchanged_cands = [c for c in candidates if c["filter_passed"]]
            winner = unchanged_cands[0] if unchanged_cands else candidates[0]

        entry: dict[str, Any] = {
            "boundary_seq": self.current_seq,
            "target_covered_turns": target_cover,
            "prompt_hash": prompt_hash,
            "student_prompt": student_prompt,
            "prompt_tokens": student_prompt_tokens,
            "summary": winner["summary"],
            "summary_tokens": winner["summary_tokens"],
            "raw_finish_reason": winner["raw_finish_reason"],
            "filter_passed": winner["filter_passed"],
            "committed": winner["committed"],
            "filter_reasons": winner["filter_reasons"],
            "attempts": winner["attempts"],
            "selected_candidate_idx": winner["candidate_idx"],
            "precomputed_probe": winner["probe"],
        }
        if self.teacher_candidates > 1:
            entry["candidates_evaluated"] = len(candidates)
            entry["candidates_passed_hard_rules"] = len(passing)
            entry["candidate_audit"] = [
                {
                    "candidate_idx": c["candidate_idx"],
                    "filter_passed": c["filter_passed"],
                    "committed": c["committed"],
                    "summary_tokens": c["summary_tokens"],
                    "filter_reasons": c["filter_reasons"],
                    "adapted_score": (
                        c["probe"]["adapted_score"] if isinstance(c.get("probe"), dict) else None
                    ),
                    "action_match": (
                        c["probe"]["trigger_check"]["action_match"]
                        if isinstance(c.get("probe"), dict) else None
                    ),
                    "trigger_passed": (
                        c["probe"]["trigger_passed"] if isinstance(c.get("probe"), dict) else None
                    ),
                    "stop_passed": (
                        c["probe"]["stop_check"]["passed"]
                        if isinstance(c.get("probe"), dict) and "stop_check" in c["probe"] else None
                    ),
                }
                for c in candidates
            ]
        self.seq_candidates.append(entry)
        # When hard rules fail, return finish_reason="abort" so OfficeCoMemCore.observe()
        # rejects the update and retains prev_summary & covered_turns (v6 §4.4.1).
        return {
            "summary": winner["summary"],
            "finish_reason": "stop" if winner["filter_passed"] else "abort",
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "latency_ms": total_latency_ms,
        }


def make_teacher_callable(
    client: OpenAICompatibleChatClient,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    teacher_thinking: bool = False,
    max_bullets: int = 25,
    max_summary_tokens: int = 1500,
) -> Callable[..., dict[str, Any]]:
    """Build teacher API callable supporting corrective retries and multi-candidate sampling."""

    def _call(
        student_prompt: str,
        _boundary_seq: int,
        _prompt_hash: str,
        attempt: int,
        prev_reasons: list[str] | None,
        *,
        candidate_idx: int = 0,
    ) -> dict[str, Any]:
        prompt = _build_effective_teacher_prompt(
            student_prompt,
            attempt,
            prev_reasons,
            max_bullets=max_bullets,
            max_summary_tokens=max_summary_tokens,
        )
        if candidate_idx > 0:
            eff_temp = 0.3 if temperature <= 0.0 else min(0.7, round(temperature + 0.1 * candidate_idx, 4))
        else:
            eff_temp = temperature
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": eff_temp,
        }
        if teacher_thinking:
            body["thinking"] = {"type": "enabled"}
        resp = client.complete(body)
        choices = resp.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        return {
            "summary": message.get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "latency_ms": int(resp.get("_latency_ms", 0) or 0),
        }

    return _call


def _normalize_actor_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = json.loads(json.dumps(messages))
    for msg in normalized:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("reasoning"):
            msg["reasoning_content"] = msg.pop("reasoning")
    return normalized


def run_probe_actor_call(
    actor_client: OpenAICompatibleChatClient,
    *,
    projected_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int = 32768,
    temperature: float | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Invoke frozen Actor with strict tools + thinking enabled for probe consistency checks."""
    body: dict[str, Any] = {
        "messages": _normalize_actor_messages(projected_messages),
        "tools": tools,
        "tool_choice": "auto",
        "thinking": {"type": "enabled"},
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = float(temperature)
    resp = actor_client.complete(body)
    choices = resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    return message, choice.get("finish_reason")


def _teacher_fingerprint(
    teacher_model: str,
    *,
    teacher_max_tokens: int = 2048,
    teacher_temperature: float = 0.2,
    teacher_thinking: bool = False,
) -> str:
    payload = json.dumps(
        {
            "teacher_model": teacher_model,
            "max_tokens": teacher_max_tokens,
            "temperature": teacher_temperature,
            "teacher_thinking": bool(teacher_thinking),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def extract_boundaries_for_trial(
    bundle: dict[str, Any],
    *,
    teacher_fn: Callable[..., dict[str, Any]],
    token_counter: Callable[[str], int],
    cache: CandidateCache,
    step_k: int = 6,
    max_input_chars: int = 260_000,
    per_result_char_cap: int = 12000,
    max_summary_tokens: int = 1500,
    max_bullets: int = 25,
    max_retries_on_filter: int = 1,
    teacher_candidates: int = 1,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_fingerprint: str | None = None,
    mode: str = "distill",
    filter_by_probe: bool = False,
    min_probe_adapted_score: float | None = None,
    actor_probe_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[dict[str, Any], str | None]] | None = None,
    max_boundaries: int | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run deterministic rolling OfficeCoMemCore.observe() over one trial trajectory.

    Returns ``(accepted_samples, all_boundary_records)``.
    """
    if type(teacher_candidates) is not int or teacher_candidates < 1:
        raise ValueError(f"teacher_candidates must be a positive integer, got {teacher_candidates!r}")
    if type(workers) is not int or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    if min_probe_adapted_score is not None:
        # Validate threshold fail-fast even when no boundaries trigger.
        probe_trigger_passes({"action_match": False, "adapted_score": 0.0}, min_probe_adapted_score=min_probe_adapted_score)

    task_id = bundle["task_id"]
    assert_allowed_train_task(task_id)
    actor_steps = bundle["actor_steps"]
    tools_list = (bundle.get("tools_schema") or {}).get("tools") or []
    if mode == "probe" and actor_probe_fn is not None and not tools_list:
        raise ValueError(f"Non-empty tools-schema.json is required for --mode probe ({task_id})")

    trial_sha_prefix = bundle["trajectory_sha256"][:16]
    t_fp = teacher_fingerprint or _teacher_fingerprint(teacher_model)
    scorer = _load_official_scorer() if (mode == "probe" and actor_probe_fn is not None) else None

    boundary_plan = _plan_trajectory_boundaries(actor_steps, step_k=step_k)
    t_end = actor_steps[-1] if actor_steps else None
    t_end_stop_eligible = (
        t_end is not None
        and t_end.get("finish_reason") == "stop"
        and not bool((t_end.get("assistant_message") or {}).get("tool_calls"))
    )
    will_not_stop_early = max_boundaries is None or boundary_plan["total_boundaries"] <= max_boundaries
    stop_eligible_boundary = (
        boundary_plan["last_boundary"]
        if (t_end_stop_eligible and will_not_stop_early)
        else None
    )

    summarizer = _RollingTeacherSummarizer(
        task_id=task_id,
        trial_sha_prefix=trial_sha_prefix,
        teacher_fingerprint=t_fp,
        teacher_fn=teacher_fn,
        token_counter=token_counter,
        cache=cache,
        prompt_version=PROMPT_VERSION,
        model=teacher_model,
        max_summary_tokens=max_summary_tokens,
        max_bullets=max_bullets,
        max_retries_on_filter=max_retries_on_filter,
        teacher_candidates=teacher_candidates,
        cand_workers=workers,
        mode=mode,
        actor_probe_fn=actor_probe_fn,
        tools_list=tools_list,
        min_probe_adapted_score=min_probe_adapted_score,
        scorer=scorer,
        seq_final_target_cover=boundary_plan["seq_final_target_cover"],
        stop_eligible_boundary=stop_eligible_boundary,
        t_end_messages=(t_end.get("original_messages") or []) if t_end is not None else None,
    )
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", task_id, bundle.get("instruction") or task_id),
        summarizer=summarizer,
        step_k=step_k,
        max_input_chars=max_input_chars,
        per_result_char_cap=per_result_char_cap,
        include_covered_steps=True,
    )
    summarizer.attach_core(core)
    identity = TrialIdentity(
        run_id=str(bundle["trial_dir"].name),
        task_id=task_id,
        attempt_id="1",
        session_id=str(bundle["trial_dir"].name),
    )

    accepted_samples: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    stopped_early = False
    active_committed_id: str | None = None

    with _suppress_trajectory_log_env():
        for idx, step_event in enumerate(actor_steps, start=1):
            if step_event.get("duplicate") is True:
                continue
            if max_boundaries is not None and len(all_records) >= max_boundaries:
                stopped_early = True
                break
            seq = step_event.get("sequence")
            seq_num = seq if isinstance(seq, int) else idx
            messages = step_event.get("original_messages") or []
            body = {"messages": messages}
            req_hash = sha256_text(json.dumps(messages, sort_keys=True, ensure_ascii=False))
            prev_covered = core.covered_turns
            prev_context = core._render_context()
            summarizer.current_seq = seq_num
            summarizer.current_step_event = step_event
            summarizer.seq_candidates = []

            update = core.observe(
                identity,
                body,
                request_hash=req_hash,
                sequence=seq_num,
                previous_context=prev_context,
            )
            if not summarizer.seq_candidates:
                continue

            # v6 §4.4.1 single-request multi-boundary rule: match the EXACT last
            # committed boundary whose target_covered_turns == update.covered_turns.
            committed_new = update.covered_turns > prev_covered and bool(core.summary)
            final_committed_idx: int | None = None
            if committed_new:
                for cand_idx, cand in enumerate(summarizer.seq_candidates):
                    if (
                        cand["committed"]
                        and cand["target_covered_turns"] == update.covered_turns
                        and cand["summary"] == core.summary
                    ):
                        final_committed_idx = cand_idx
                if final_committed_idx is None:
                    raise RuntimeError(
                        f"Failed to attribute committed boundary for {task_id} seq={seq_num} "
                        f"covered_turns={update.covered_turns}"
                    )

            for cand_idx, cand in enumerate(summarizer.seq_candidates):
                is_final_visible = committed_new and cand_idx == final_committed_idx
                cov_val = cand["target_covered_turns"] if is_final_visible else prev_covered
                sample_id = f"{task_id}::{trial_sha_prefix[:8]}::seq{seq_num}::cov{cand['target_covered_turns']}"
                record: dict[str, Any] = {
                    "id": sample_id,
                    "task_id": task_id,
                    "category": bundle["category"],
                    "source_trial_dir": str(bundle["trial_dir"]),
                    "source_trajectory_sha256": bundle["trajectory_sha256"],
                    "boundary_seq": seq_num,
                    "covered_turns_before": prev_covered,
                    "target_covered_turns": cand["target_covered_turns"],
                    "covered_turns": cov_val,
                    "prompt_hash": cand["prompt_hash"],
                    "prompt_tokens": cand["prompt_tokens"],
                    "summary_tokens": cand["summary_tokens"],
                    "filter_passed": cand["filter_passed"],
                    "committed": cand["committed"],
                    "filter_reasons": cand["filter_reasons"],
                    "final_visible_for_seq": is_final_visible,
                    "attempts": cand["attempts"],
                    "selected_candidate_idx": cand["selected_candidate_idx"],
                }
                if "candidates_evaluated" in cand:
                    record["candidates_evaluated"] = cand["candidates_evaluated"]
                    record["candidates_passed_hard_rules"] = cand["candidates_passed_hard_rules"]
                    record["candidate_audit"] = cand["candidate_audit"]

                if is_final_visible:
                    active_committed_id = sample_id

                probe_info: dict[str, Any] | None = None
                probe_trigger_ok = True
                if mode == "probe" and is_final_visible and actor_probe_fn is not None:
                    precomputed = cand.get("precomputed_probe")
                    if isinstance(precomputed, dict) and "trigger_check" in precomputed:
                        probe_info = precomputed
                        probe_trigger_ok = bool(probe_info.get("trigger_passed"))
                    else:
                        projected = core.project_request(body, sequence=seq_num)["messages"]
                        pred_msg, pred_fr = actor_probe_fn(projected, tools_list)
                        trigger_cmp = evaluate_probe_trigger(
                            step_event.get("assistant_message") or {},
                            step_event.get("finish_reason"),
                            pred_msg,
                            pred_fr,
                            scorer=scorer,
                        )
                        probe_trigger_ok = probe_trigger_passes(
                            trigger_cmp,
                            min_probe_adapted_score=min_probe_adapted_score,
                        )
                        probe_info = {
                            "trigger_check": trigger_cmp,
                            "adapted_score": trigger_cmp["adapted_score"],
                            "trigger_passed": probe_trigger_ok,
                        }
                    record["probe"] = probe_info

                all_records.append(record)
                if is_final_visible and (not filter_by_probe or probe_trigger_ok):
                    sample = {
                        "id": sample_id,
                        "task_id": task_id,
                        "category": bundle["category"],
                        "boundary_seq": seq_num,
                        "covered_turns": update.covered_turns,
                        "prompt_hash": cand["prompt_hash"],
                        "prompt_tokens": cand["prompt_tokens"],
                        "summary_tokens": cand["summary_tokens"],
                        "source_trajectory_sha256": bundle["trajectory_sha256"],
                        "messages": [
                            {"role": "user", "content": cand["student_prompt"]},
                            {"role": "assistant", "content": cand["summary"]},
                        ],
                    }
                    if probe_info is not None:
                        sample["probe"] = probe_info
                    accepted_samples.append(sample)

        # In probe mode, enforce post_compression_stop_check on the final visible boundary
        # that remains active at t_end (ONLY when accepted_samples[-1] is that active boundary).
        if (
            mode == "probe"
            and not stopped_early
            and actor_probe_fn is not None
            and active_committed_id is not None
            and accepted_samples
            and accepted_samples[-1]["id"] == active_committed_id
            and actor_steps
        ):
            t_end = actor_steps[-1]
            t_end_msg = t_end.get("assistant_message") or {}
            t_end_fr = t_end.get("finish_reason")
            t_end_has_tools = bool(t_end_msg.get("tool_calls"))
            if t_end_fr == "stop" and not t_end_has_tools and core.covered_turns > 0:
                last_sample = accepted_samples[-1]
                existing_stop = (last_sample.get("probe") or {}).get("stop_check")
                if isinstance(existing_stop, dict):
                    stop_check = existing_stop
                    stop_passed = bool(stop_check.get("passed"))
                else:
                    projected_end = core.project_request({"messages": t_end.get("original_messages") or []})["messages"]
                    pred_end_msg, pred_end_fr = actor_probe_fn(projected_end, tools_list)
                    stop_passed = pred_end_fr == "stop" and not bool(pred_end_msg.get("tool_calls"))
                    stop_check = {
                        "eligible": True,
                        "passed": stop_passed,
                        "pred_finish_reason": pred_end_fr,
                        "pred_has_tool_calls": bool(pred_end_msg.get("tool_calls")),
                    }
                    last_sample.setdefault("probe", {})["stop_check"] = stop_check
                    for rec in reversed(all_records):
                        if rec["id"] == last_sample["id"]:
                            rec.setdefault("probe", {})["stop_check"] = stop_check
                            break
                if filter_by_probe and not stop_passed:
                    accepted_samples.pop()

    return accepted_samples, all_records


def split_train_val_tasks(
    samples: list[dict[str, Any]],
    *,
    val_task_count: int = 2,
    explicit_val_tasks: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Perform a deterministic whole-task train/val split with zero task overlap."""
    tasks_present = sorted({sample["task_id"] for sample in samples})
    if explicit_val_tasks is not None:
        for tid in explicit_val_tasks:
            assert_allowed_train_task(tid)
        val_set = set(explicit_val_tasks)
    else:
        if val_task_count <= 0 or len(tasks_present) <= 1:
            val_set = set()
        else:
            effective_val = min(val_task_count, len(tasks_present) - 1)
            # Pick deterministically with category diversity first.
            by_cat: dict[str, list[str]] = {}
            for tid in tasks_present:
                by_cat.setdefault(TASK_CATEGORY[tid], []).append(tid)
            chosen: list[str] = []
            # Round-robin across sorted categories picking tasks with deterministic order.
            cat_order = sorted(by_cat.keys())
            while len(chosen) < effective_val:
                progressed = False
                for cat in cat_order:
                    if by_cat[cat] and len(chosen) < effective_val:
                        chosen.append(by_cat[cat].pop(0))
                        progressed = True
                if not progressed:
                    break
            val_set = set(chosen)

    train_samples = [s for s in samples if s["task_id"] not in val_set]
    val_samples = [s for s in samples if s["task_id"] in val_set]
    train_tasks = sorted({s["task_id"] for s in train_samples})
    val_tasks = sorted({s["task_id"] for s in val_samples})
    assert not (set(train_tasks) & set(val_tasks)), "Train/val task overlap detected"
    return train_samples, val_samples, train_tasks, val_tasks


def _token_length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": None, "median": None, "p90": None, "max": None}
    ordered = sorted(lengths)
    p90_idx = min(len(ordered) - 1, max(0, math.ceil(0.9 * len(ordered)) - 1))
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": round(statistics.median(ordered), 2),
        "p90": ordered[p90_idx],
        "max": ordered[-1],
    }


def build_dataset_qc(
    *,
    mode: str,
    step_k: int,
    max_input_chars: int = 260_000,
    per_result_char_cap: int,
    max_summary_tokens: int,
    max_bullets: int,
    tokenizer_source: str,
    teacher_model: str,
    filter_by_probe: bool = False,
    min_probe_adapted_score: float | None = None,
    require_actor_model: str | None = None,
    teacher_candidates: int = 1,
    max_retries_on_filter: int = 1,
    workers: int = 1,
    require_admitted: bool = True,
    bundles: list[dict[str, Any]],
    all_records: list[dict[str, Any]],
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    train_tasks: list[str],
    val_tasks: list[str],
) -> dict[str, Any]:
    reason_counts: Counter[str] = Counter()
    for rec in all_records:
        for reason in rec.get("filter_reasons") or []:
            reason_counts[reason.split(":", 1)[0]] += 1

    train_task_counts = Counter(s["task_id"] for s in train_samples)
    train_cat_counts = Counter(s["category"] for s in train_samples)
    val_task_counts = Counter(s["task_id"] for s in val_samples)
    max_task_share = (
        round(max(train_task_counts.values()) / len(train_samples), 4)
        if train_samples else 0.0
    )
    all_accepted = train_samples + val_samples

    def _is_active_bundle(b: dict[str, Any]) -> bool:
        return (bool(b["admitted"]) or not require_admitted) and bool(b.get("actor_model_matched", True))

    distill_policy = (
        "lean_n1_plus_1_retry"
        if teacher_candidates == 1 and max_retries_on_filter == 1
        else f"multi_n{teacher_candidates}_plus_{max_retries_on_filter}_retry"
    )

    qc: dict[str, Any] = {
        "mode": mode,
        "distill_policy": distill_policy,
        "probe_filtering_enabled": bool(filter_by_probe),
        "protocol": {
            "step_k": step_k,
            "max_input_chars": max_input_chars,
            "per_result_char_cap": per_result_char_cap,
            "prompt_version": PROMPT_VERSION,
            "include_covered_steps": True,
            "disable_thinking": True,
            "max_summary_tokens": max_summary_tokens,
            "max_bullets": max_bullets,
            "teacher_candidates": teacher_candidates,
            "max_retries_on_filter": max_retries_on_filter,
            "require_actor_model": require_actor_model,
            "min_probe_adapted_score": min_probe_adapted_score,
            "workers": workers,
        },
        "teacher_model": teacher_model,
        "tokenizer_source": tokenizer_source,
        "source_trials": {
            "discovered": len(bundles),
            "admitted": sum(1 for b in bundles if b["admitted"]),
            "active": sum(1 for b in bundles if _is_active_bundle(b)),
            "require_actor_model": require_actor_model,
            "skipped": [
                {
                    "task_id": b["task_id"],
                    "trial_dir": str(b["trial_dir"]),
                    "actor_model": b.get("actor_model"),
                    "reasons": b["admission_reasons"],
                }
                for b in bundles if not _is_active_bundle(b)
            ],
        },
        "boundaries": {
            "total_evaluated": len(all_records),
            "filter_passed": sum(1 for r in all_records if r["filter_passed"]),
            "filter_failed": sum(1 for r in all_records if not r["filter_passed"]),
            "failure_reason_counts": dict(sorted(reason_counts.items())),
        },
        "splits": {
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "train_tasks": train_tasks,
            "val_tasks": val_tasks,
            "train_task_counts": dict(sorted(train_task_counts.items())),
            "val_task_counts": dict(sorted(val_task_counts.items())),
            "train_category_counts": dict(sorted(train_cat_counts.items())),
            "train_max_task_share": max_task_share,
        },
        "prompt_token_stats": {
            "all_accepted": _token_length_stats([s["prompt_tokens"] for s in all_accepted]),
            "train": _token_length_stats([s["prompt_tokens"] for s in train_samples]),
            "val": _token_length_stats([s["prompt_tokens"] for s in val_samples]),
            "over_32k_count": sum(1 for s in all_accepted if s["prompt_tokens"] + s["summary_tokens"] > 32768),
            "over_64k_count": sum(1 for s in all_accepted if s["prompt_tokens"] + s["summary_tokens"] > 65536),
        },
        "summary_token_stats": {
            "all_accepted": _token_length_stats([s["summary_tokens"] for s in all_accepted]),
            "train": _token_length_stats([s["summary_tokens"] for s in train_samples]),
            "val": _token_length_stats([s["summary_tokens"] for s in val_samples]),
        },
    }

    if mode == "probe":
        probed_records = [
            r for r in all_records
            if isinstance(r.get("probe"), dict) and "trigger_check" in r["probe"]
        ]
        trigger_checks = [r["probe"]["trigger_check"] for r in probed_records]
        adapted_scores = [
            float(c["adapted_score"])
            for c in trigger_checks
            if isinstance(c.get("adapted_score"), (int, float))
        ]
        trigger_passed_count = sum(
            1 for r in probed_records
            if probe_trigger_passes(
                r["probe"]["trigger_check"],
                min_probe_adapted_score=min_probe_adapted_score,
            )
        )
        stop_checks = [
            r["probe"]["stop_check"]
            for r in all_records
            if isinstance(r.get("probe"), dict) and "stop_check" in r["probe"]
        ]
        final_visible_count = sum(1 for r in all_records if r.get("final_visible_for_seq"))
        qc["probe_metrics"] = {
            "min_probe_adapted_score": min_probe_adapted_score,
            "trigger_checked": len(trigger_checks),
            "trigger_action_matched": sum(1 for c in trigger_checks if c["action_match"]),
            "trigger_mode_matched": sum(1 for c in trigger_checks if c["mode_match"]),
            "trigger_action_match_rate": (
                round(sum(1 for c in trigger_checks if c["action_match"]) / len(trigger_checks), 4)
                if trigger_checks else None
            ),
            "trigger_passed": trigger_passed_count,
            "trigger_pass_rate": (
                round(trigger_passed_count / len(trigger_checks), 4)
                if trigger_checks else None
            ),
            "adapted_score_mean": (
                round(sum(adapted_scores) / len(adapted_scores), 4)
                if adapted_scores else None
            ),
            "adapted_score_median": (
                round(float(statistics.median(adapted_scores)), 4)
                if adapted_scores else None
            ),
            "stop_check_eligible": len(stop_checks),
            "stop_check_passed": sum(1 for c in stop_checks if c["passed"]),
            "stop_check_pass_rate": (
                round(sum(1 for c in stop_checks if c["passed"]) / len(stop_checks), 4)
                if stop_checks else None
            ),
            "probe_filtered_out": max(0, final_visible_count - len(all_accepted)) if filter_by_probe else 0,
        }
    return qc


def write_provenance(
    output_dir: Path,
    *,
    bundles: list[dict[str, Any]],
    output_files: dict[str, Path],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Write provenance.json binding source trajectory SHA-256s to output artifact SHA-256s."""
    provenance = {
        "schema_version": "comem-sft-provenance-v1",
        "generated_at_unix": int(time.time()),
        "config": config,
        "sources": [
            {
                "task_id": b["task_id"],
                "category": b["category"],
                "trial_dir": str(b["trial_dir"]),
                "admitted": b["admitted"],
                "trajectory_path": str(b["trial_dir"] / "trial-trajectory.jsonl"),
                "trajectory_sha256": b["trajectory_sha256"],
                "tools_schema_sha256": b["tools_schema_sha256"],
                "report_sha256": b["report_sha256"],
            }
            for b in bundles
        ],
        "outputs": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for name, path in sorted(output_files.items())
        },
    }
    atomic_write_json(output_dir / "provenance.json", provenance)
    return provenance


def verify_provenance(provenance_path: Path, *, check_sources: bool = True) -> None:
    """Recompute SHA-256 of listed source trajectories & outputs and enforce train-only allowlist."""
    doc = json.loads(provenance_path.read_text(encoding="utf-8"))
    sources = doc.get("sources")
    outputs = doc.get("outputs")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Provenance manifest has no sources")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("Provenance manifest has no outputs")
    for src in sources:
        assert_allowed_train_task(src["task_id"])
        if check_sources:
            traj_path = Path(src["trajectory_path"])
            if not traj_path.is_file():
                raise FileNotFoundError(f"Provenance source trajectory missing: {traj_path}")
            actual_src = sha256_file(traj_path)
            if actual_src != src["trajectory_sha256"]:
                raise ValueError(
                    f"Provenance SHA-256 mismatch for source {src['task_id']}: "
                    f"expected {src['trajectory_sha256']}, got {actual_src}"
                )
    for name, meta in outputs.items():
        path = Path(meta["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Provenance output missing ({name}): {path}")
        actual = sha256_file(path)
        if actual != meta["sha256"]:
            raise ValueError(
                f"Provenance SHA-256 mismatch for {name}: expected {meta['sha256']}, got {actual}"
            )


def build_sft_dataset(
    *,
    run_dirs: list[Path],
    output_dir: Path,
    teacher_fn: Callable[..., dict[str, Any]],
    token_counter: Callable[[str], int],
    tokenizer_source: str,
    mode: str = "distill",
    step_k: int = 6,
    max_input_chars: int = 260_000,
    per_result_char_cap: int = 12000,
    max_summary_tokens: int = 1500,
    max_bullets: int = 25,
    max_retries_on_filter: int = 1,
    teacher_candidates: int = 1,
    val_task_count: int = 2,
    explicit_val_tasks: list[str] | None = None,
    require_admitted: bool = True,
    require_actor_model: str | None = None,
    probe_limit: int | None = 20,
    filter_by_probe: bool = False,
    min_probe_adapted_score: float | None = None,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_fingerprint: str | None = None,
    actor_probe_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[dict[str, Any], str | None]] | None = None,
    cache_path: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """End-to-end dataset builder (callable from both CLI and unit tests)."""
    if mode not in {"probe", "distill"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if type(teacher_candidates) is not int or teacher_candidates < 1:
        raise ValueError(f"teacher_candidates must be a positive integer, got {teacher_candidates!r}")
    if type(workers) is not int or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    if min_probe_adapted_score is not None:
        probe_trigger_passes({"action_match": False, "adapted_score": 0.0}, min_probe_adapted_score=min_probe_adapted_score)

    req_actor = require_actor_model.strip() if isinstance(require_actor_model, str) and require_actor_model.strip() else None
    trial_dirs = discover_trial_dirs(run_dirs)
    if not trial_dirs:
        raise ValueError("No trial-trajectory.jsonl files found under run_dirs")

    bundles = [
        load_trial_bundle(td, require_admitted=require_admitted, require_actor_model=req_actor)
        for td in trial_dirs
    ]
    active_bundles = [
        b for b in bundles
        if (b["admitted"] or not require_admitted) and b.get("actor_model_matched", True)
    ]
    if not active_bundles:
        if req_actor:
            raise ValueError(f"No admitted Stage 1 training trials available matching actor_model={req_actor!r}")
        raise ValueError("No admitted Stage 1 training trials available")

    output_dir.mkdir(parents=True, exist_ok=True)
    cache = CandidateCache(cache_path or (output_dir / "teacher_cache.jsonl"))

    # Pre-warm official scorer on the main thread before any worker threads launch.
    if mode == "probe" and actor_probe_fn is not None:
        _load_official_scorer()

    effective_probe_limit = (
        probe_limit if (mode == "probe" and probe_limit is not None and probe_limit > 0) else None
    )
    total_expected_boundaries = sum(
        _plan_trajectory_boundaries(b["actor_steps"], step_k=step_k)["total_boundaries"]
        for b in active_bundles
    )
    can_parallelize_trajectories = (
        workers > 1
        and len(active_bundles) > 1
        and (effective_probe_limit is None or total_expected_boundaries <= effective_probe_limit)
    )
    traj_workers, cand_workers = _compute_worker_split(
        workers,
        num_bundles=len(active_bundles),
        teacher_candidates=teacher_candidates,
        parallel_trajectories=can_parallelize_trajectories,
    )

    all_accepted: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    if can_parallelize_trajectories and traj_workers > 1:
        def _run_bundle(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            return extract_boundaries_for_trial(
                bundle,
                teacher_fn=teacher_fn,
                token_counter=token_counter,
                cache=cache,
                step_k=step_k,
                max_input_chars=max_input_chars,
                per_result_char_cap=per_result_char_cap,
                max_summary_tokens=max_summary_tokens,
                max_bullets=max_bullets,
                max_retries_on_filter=max_retries_on_filter,
                teacher_candidates=teacher_candidates,
                teacher_model=teacher_model,
                teacher_fingerprint=teacher_fingerprint,
                mode=mode,
                filter_by_probe=filter_by_probe,
                min_probe_adapted_score=min_probe_adapted_score,
                actor_probe_fn=actor_probe_fn,
                max_boundaries=None,
                workers=cand_workers,
            )

        with ThreadPoolExecutor(max_workers=traj_workers) as pool:
            futures = [pool.submit(_run_bundle, bundle) for bundle in active_bundles]
            results_in_order = [fut.result() for fut in futures]
        for accepted, records in results_in_order:
            all_accepted.extend(accepted)
            all_records.extend(records)
    else:
        remaining_probe = effective_probe_limit
        for bundle in active_bundles:
            if remaining_probe is not None and remaining_probe <= 0:
                break
            accepted, records = extract_boundaries_for_trial(
                bundle,
                teacher_fn=teacher_fn,
                token_counter=token_counter,
                cache=cache,
                step_k=step_k,
                max_input_chars=max_input_chars,
                per_result_char_cap=per_result_char_cap,
                max_summary_tokens=max_summary_tokens,
                max_bullets=max_bullets,
                max_retries_on_filter=max_retries_on_filter,
                teacher_candidates=teacher_candidates,
                teacher_model=teacher_model,
                teacher_fingerprint=teacher_fingerprint,
                mode=mode,
                filter_by_probe=filter_by_probe,
                min_probe_adapted_score=min_probe_adapted_score,
                actor_probe_fn=actor_probe_fn,
                max_boundaries=remaining_probe,
                workers=cand_workers,
            )
            all_accepted.extend(accepted)
            all_records.extend(records)
            if remaining_probe is not None:
                remaining_probe -= len(records)

    train_samples, val_samples, train_tasks, val_tasks = split_train_val_tasks(
        all_accepted,
        val_task_count=val_task_count,
        explicit_val_tasks=explicit_val_tasks,
    )

    train_path = output_dir / "sft_train.jsonl"
    val_path = output_dir / "sft_val.jsonl"
    qc_path = output_dir / "dataset_qc.json"
    boundaries_path = output_dir / "boundary_audit.jsonl"

    atomic_write_jsonl(train_path, train_samples)
    atomic_write_jsonl(val_path, val_samples)
    atomic_write_jsonl(boundaries_path, all_records)

    qc = build_dataset_qc(
        mode=mode,
        step_k=step_k,
        max_input_chars=max_input_chars,
        per_result_char_cap=per_result_char_cap,
        max_summary_tokens=max_summary_tokens,
        max_bullets=max_bullets,
        tokenizer_source=tokenizer_source,
        teacher_model=teacher_model,
        filter_by_probe=filter_by_probe,
        min_probe_adapted_score=min_probe_adapted_score,
        require_actor_model=req_actor,
        teacher_candidates=teacher_candidates,
        max_retries_on_filter=max_retries_on_filter,
        workers=workers,
        require_admitted=require_admitted,
        bundles=bundles,
        all_records=all_records,
        train_samples=train_samples,
        val_samples=val_samples,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
    )
    atomic_write_json(qc_path, qc)

    provenance = write_provenance(
        output_dir,
        bundles=bundles,
        output_files={
            "sft_train.jsonl": train_path,
            "sft_val.jsonl": val_path,
            "dataset_qc.json": qc_path,
            "boundary_audit.jsonl": boundaries_path,
        },
        config={
            "mode": mode,
            "step_k": step_k,
            "per_result_char_cap": per_result_char_cap,
            "prompt_version": PROMPT_VERSION,
            "max_summary_tokens": max_summary_tokens,
            "max_bullets": max_bullets,
            "teacher_candidates": teacher_candidates,
            "require_actor_model": req_actor,
            "filter_by_probe": filter_by_probe,
            "min_probe_adapted_score": min_probe_adapted_score,
            "val_task_count": val_task_count,
            "teacher_model": teacher_model,
        },
    )
    return {"qc": qc, "provenance": provenance, "train_path": train_path, "val_path": val_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True,
                        help="One or more Stage 1 golden run directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "distill"), default="distill")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR),
                        help="Qwen3.5-4B directory containing tokenizer.json")
    parser.add_argument("--teacher-url", default=DEFAULT_MAAS_URL)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--actor-url", default=None,
                        help="Frozen Actor URL for --mode probe (defaults to --teacher-url)")
    parser.add_argument("--actor-model", default=None,
                        help="Frozen Actor model for --mode probe (defaults to --teacher-model)")
    parser.add_argument("--actor-temperature", type=float, default=None,
                        help="Optional sampling temperature for frozen Actor probe calls")
    parser.add_argument("--require-actor-model", default=None,
                        help="Reject Stage 1 trials whose report.json actor_model does not match")
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--step-k", type=int, default=6)
    parser.add_argument("--max-input-chars", type=int, default=260000)
    parser.add_argument("--per-result-char-cap", type=int, default=12000)
    parser.add_argument("--max-summary-tokens", type=int, default=1500)
    parser.add_argument("--max-bullets", type=int, default=25)
    parser.add_argument("--max-retries-on-filter", type=int, default=1)
    parser.add_argument("--teacher-candidates", type=int, default=1,
                        help="Number of candidate summaries to generate per boundary (default: 1)")
    parser.add_argument("--cache-file", type=Path, default=None,
                        help="Optional resumable teacher_cache.jsonl path to reuse across runs")
    parser.add_argument("--teacher-max-tokens", type=int, default=2048)
    parser.add_argument("--teacher-temperature", type=float, default=0.2)
    parser.add_argument("--teacher-thinking", action="store_true")
    parser.add_argument("--val-task-count", type=int, default=2)
    parser.add_argument("--val-tasks", nargs="*", default=None)
    parser.add_argument("--probe-limit", type=int, default=20,
                        help="Max boundaries to probe in --mode probe (<=0 for unlimited)")
    parser.add_argument("--filter-by-probe", action="store_true",
                        help="In --mode probe, drop samples that fail trigger or stop checks")
    parser.add_argument("--min-probe-adapted-score", type=float, default=None,
                        help="In --mode probe, accept trigger if action_match or adapted_score >= threshold (0..10); stop_check remains mandatory")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent API worker threads across trajectories and candidates (default: 1)")
    parser.add_argument("--allow-unadmitted", action="store_true")
    args = parser.parse_args(argv)

    api_key_env = validate_env_name(args.api_key_env)
    teacher_url = validate_endpoint_url(args.teacher_url)
    actor_url = validate_endpoint_url(args.actor_url or teacher_url)
    api_key = resolve_credential(api_key_env, load_credentials(args.key_file))
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError(f"Credential unavailable for {api_key_env}")

    token_counter, tokenizer_source = make_token_counter(args.model_dir)
    teacher_client = OpenAICompatibleChatClient(
        url=teacher_url,
        api_key=api_key,
        model=args.teacher_model,
    )
    teacher_fn = make_teacher_callable(
        teacher_client,
        max_tokens=args.teacher_max_tokens,
        temperature=args.teacher_temperature,
        teacher_thinking=args.teacher_thinking,
        max_bullets=args.max_bullets,
        max_summary_tokens=args.max_summary_tokens,
    )
    t_fp = _teacher_fingerprint(
        args.teacher_model,
        teacher_max_tokens=args.teacher_max_tokens,
        teacher_temperature=args.teacher_temperature,
        teacher_thinking=args.teacher_thinking,
    )

    actor_probe_fn = None
    if args.mode == "probe":
        actor_client = OpenAICompatibleChatClient(
            url=actor_url,
            api_key=api_key,
            model=args.actor_model or args.teacher_model,
        )
        actor_probe_fn = lambda messages, tools: run_probe_actor_call(
            actor_client,
            projected_messages=messages,
            tools=tools,
            temperature=args.actor_temperature,
        )

    result = build_sft_dataset(
        run_dirs=args.run_dirs,
        output_dir=args.output_dir,
        teacher_fn=teacher_fn,
        token_counter=token_counter,
        tokenizer_source=tokenizer_source,
        mode=args.mode,
        step_k=args.step_k,
        max_input_chars=args.max_input_chars,
        per_result_char_cap=args.per_result_char_cap,
        max_summary_tokens=args.max_summary_tokens,
        max_bullets=args.max_bullets,
        max_retries_on_filter=args.max_retries_on_filter,
        teacher_candidates=args.teacher_candidates,
        val_task_count=args.val_task_count,
        explicit_val_tasks=args.val_tasks,
        require_admitted=not args.allow_unadmitted,
        require_actor_model=args.require_actor_model,
        probe_limit=args.probe_limit,
        filter_by_probe=args.filter_by_probe,
        min_probe_adapted_score=args.min_probe_adapted_score,
        teacher_model=args.teacher_model,
        teacher_fingerprint=t_fp,
        actor_probe_fn=actor_probe_fn,
        cache_path=args.cache_file,
        workers=args.workers,
    )
    print(json.dumps({
        "status": "ok",
        "mode": args.mode,
        "output_dir": str(args.output_dir),
        "train_count": result["qc"]["splits"]["train_count"],
        "val_count": result["qc"]["splits"]["val_count"],
        "boundaries_evaluated": result["qc"]["boundaries"]["total_evaluated"],
        "boundaries_passed": result["qc"]["boundaries"]["filter_passed"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
