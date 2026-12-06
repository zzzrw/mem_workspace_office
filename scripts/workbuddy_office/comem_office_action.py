"""Represent Office actions for CoMem's upstream action-similarity scorer."""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any

from mem_demo.benchmarks.workbuddy_office.strict_proxy import ALLOWED_TOOLS, strip_null_placeholders


_PARAMETER_NAMES = {
    "Bash": {"command": "cmd"},
    "Read": {"file_path": "path"},
    "Write": {"file_path": "path", "content": "file_text"},
    "Edit": {"file_path": "path", "old_string": "old_str", "new_string": "new_str"},
}
_READ_ONLY_TOOLS = {"Read", "Glob", "Grep"}


def _office_calls(
    message: dict[str, Any], finish_reason: str | None,
) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    raw_calls = message.get("tool_calls")
    if finish_reason == "stop" and (raw_calls is None or raw_calls == []):
        return "stop", []
    if finish_reason != "tool_calls" or not isinstance(raw_calls, list) or not raw_calls:
        return "invalid", []

    calls = []
    for item in raw_calls:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            return "invalid", []
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or name not in ALLOWED_TOOLS:
            return "invalid", []
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return "invalid", []
        if not isinstance(arguments, dict) or not all(isinstance(key, str) for key in arguments):
            return "invalid", []
        arguments = strip_null_placeholders(arguments)
        if name == "Bash":
            arguments.pop("description", None)
        names = _PARAMETER_NAMES.get(name, {})
        parameters = {names.get(key, key): value for key, value in arguments.items()}
        if len(parameters) != len(arguments):
            return "invalid", []
        calls.append((name, parameters))
    return "tool_calls", calls


def _parallel_pairs(scores: list[list[float]]) -> list[tuple[int, int]]:
    """Find a maximum-weight assignment via the Hungarian shortest augmenting path algorithm."""
    rows, columns = len(scores), len(scores[0])
    size = max(rows, columns)
    # Zero-weight padding makes omitted and extra calls contribute zero.
    costs = [[-scores[i][j] if i < rows and j < columns else 0.0
              for j in range(size)] for i in range(size)]
    row_potential, col_potential = [0.0] * (size + 1), [0.0] * (size + 1)
    row_for_column, previous_column = [0] * (size + 1), [0] * (size + 1)
    for row in range(1, size + 1):
        row_for_column[0] = row
        column = 0
        distances = [float("inf")] * (size + 1)
        visited = [False] * (size + 1)
        while True:
            visited[column] = True
            current_row = row_for_column[column]
            delta, next_column = float("inf"), 0
            for j in range(1, size + 1):
                if visited[j]:
                    continue
                distance = costs[current_row - 1][j - 1] - row_potential[current_row] - col_potential[j]
                if distance < distances[j]:
                    distances[j], previous_column[j] = distance, column
                if distances[j] < delta:
                    delta, next_column = distances[j], j
            for j in range(size + 1):
                if visited[j]:
                    row_potential[row_for_column[j]] += delta
                    col_potential[j] -= delta
                else:
                    distances[j] -= delta
            column = next_column
            if row_for_column[column] == 0:
                break
        while column:
            previous = previous_column[column]
            row_for_column[column] = row_for_column[previous]
            column = previous

    return sorted((i - 1, j - 1) for j, i in enumerate(row_for_column[1:], start=1)
                  if 0 < i <= rows and j <= columns and scores[i - 1][j - 1] > 0)


def _ordered_pairs(scores: list[list[float]]) -> list[tuple[int, int]]:
    """Align calls in order while allowing omitted or extra calls."""
    rows, columns = len(scores), len(scores[0])
    best = [[0.0] * (columns + 1) for _ in range(rows + 1)]
    for i in reversed(range(rows)):
        for j in reversed(range(columns)):
            best[i][j] = max(scores[i][j] + best[i + 1][j + 1], best[i + 1][j], best[i][j + 1])

    i = j = 0
    pairs = []
    while i < rows and j < columns:
        if scores[i][j] > 0 and best[i][j] == scores[i][j] + best[i + 1][j + 1]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def score_office_action(
    scorer: ModuleType,
    reference: dict[str, Any],
    reference_finish_reason: str | None,
    candidate: dict[str, Any],
    candidate_finish_reason: str | None,
) -> tuple[float, dict[str, Any]]:
    """Score adapted tool arguments per call and normalize by the larger batch size."""
    ref_mode, ref_calls = _office_calls(reference, reference_finish_reason)
    pred_mode, pred_calls = _office_calls(candidate, candidate_finish_reason)
    details: dict[str, Any] = {
        "reference_mode": ref_mode,
        "candidate_mode": pred_mode,
        "reference_calls": len(ref_calls),
        "candidate_calls": len(pred_calls),
    }
    if ref_mode == pred_mode == "stop":
        submit = scorer.Action("submit", {})
        reward, pair_details = scorer.action_consistency_reward_detailed(submit, submit)
        return reward, {**details, "alignment": "stop", "stop_details": pair_details}
    if ref_mode != "tool_calls" or pred_mode != "tool_calls":
        return 0.0, {**details, "alignment": "none"}

    reference_actions = [scorer.Action(name, args) for name, args in ref_calls]
    candidate_actions = [scorer.Action(name, args) for name, args in pred_calls]
    comparisons = [[scorer.action_consistency_reward_detailed(pred, ref) for pred in candidate_actions]
                   for ref in reference_actions]
    scores = [[score for score, _ in row] for row in comparisons]
    # File writes, edits and shell commands can have order-dependent effects.
    read_only = all(name in _READ_ONLY_TOOLS for name, _ in ref_calls + pred_calls)
    pairs = _parallel_pairs(scores) if read_only else _ordered_pairs(scores)
    paired_calls = [
        {"reference_index": i, "candidate_index": j, "reward": scores[i][j], "details": comparisons[i][j][1]}
        for i, j in pairs
    ]
    reward = sum(scores[i][j] for i, j in pairs) / max(len(ref_calls), len(pred_calls))
    return reward, {**details, "alignment": "parallel" if read_only else "ordered", "pairs": paired_calls}
