"""Normalize WorkBuddy Office score artifacts into the project protocol."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OfficeScore:
    source: str
    score: float | None
    tests_passed: int | None
    tests_total: int | None
    status: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number))


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_office_score(path: str | Path) -> OfficeScore:
    """Read score.json, falling back to reward.json, without executing scorer code."""

    requested = Path(path)
    candidates = [requested] if requested.is_file() else [requested / "score.json", requested / "reward.json"]
    if requested.is_dir():
        candidates = [requested / "score.json", requested / "reward.json"]
    payload: dict[str, Any] | None = None
    source: Path | None = None
    for candidate in candidates:
        if candidate.is_file():
            value = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"score artifact must contain an object: {candidate}")
            payload, source = value, candidate
            break
    if payload is None or source is None:
        raise FileNotFoundError(f"no score.json or reward.json under {requested}")
    score = next((_number(payload.get(key)) for key in ("reward", "overall", "score", "test_pass_rate") if _number(payload.get(key)) is not None), None)
    passed = _integer(payload.get("tests_passed"))
    total = _integer(payload.get("tests_total"))
    tests = payload.get("tests")
    if (passed is None or total is None) and isinstance(tests, list):
        entries = [item for item in tests if isinstance(item, dict)]
        passed = sum(bool(item.get("passed")) for item in entries)
        total = len(entries)
    if score is None and total:
        score = passed / total if passed is not None else None
    if payload.get("test_status") == "pass" or score == 1.0:
        status = "full_pass"
    elif score is None:
        status = "build_error"
    elif score > 0:
        status = "partial_pass"
    else:
        status = "no_pass"
    return OfficeScore(str(source), score, passed, total, status, payload)
