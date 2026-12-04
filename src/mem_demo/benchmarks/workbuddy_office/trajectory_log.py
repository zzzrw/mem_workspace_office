"""Generic, thread-safe append-only trajectory logger for WorkBuddy Office trials.

Shared across all memory modes (full-context, H/G, CoMem, future baselines).
Separate from ``strict-audit.jsonl`` so audit logs remain metadata-only while
``trial-trajectory.jsonl`` preserves full messages and actions for analysis and
training-set export.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_TRAJECTORY_LOCK = threading.Lock()


def append_trajectory_event(record: dict[str, Any], *, path: str | Path | None = None) -> None:
    """Append one JSONL event to the active trial trajectory file, if configured."""
    target = path if path is not None else os.environ.get("WB_OFFICE_TRAJECTORY_LOG")
    if not target:
        return
    entry = {"timestamp": time.time(), **record}
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with _TRAJECTORY_LOCK:
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
