"""Validate the ordered strict bridge audit for a single Trial."""

from __future__ import annotations


def completed_calls(rows: list[dict]) -> tuple[list[dict], int]:
    completed = []
    retries = 0
    pending: dict[str, int] = {}
    closed: set[str] = set()
    for row in rows:
        if row.get("status") in {"memory_error", "memory_session_close_error", "session_closed"}:
            continue
        request_id = row.get("audit_request_id")
        if not isinstance(request_id, str) or not request_id or request_id in closed:
            raise ValueError("invalid strict audit request identity")
        count = pending.get(request_id, 0)
        if row.get("status") == "upstream_retry":
            attempt = row.get("attempt")
            if type(attempt) is not int or attempt != count + 1 or attempt > 2:
                raise ValueError("invalid strict retry sequence")
            pending[request_id] = count + 1
            retries += 1
        else:
            if (row.get("status") != "ok" or
                    type(row.get("attempt")) is not int or
                    row["attempt"] != count + 1):
                raise ValueError("strict call did not complete after retry")
            completed.append(row)
            pending.pop(request_id, None)
            closed.add(request_id)
    if pending:
        raise ValueError("strict retry has no completed call")
    return completed, retries


def verified_actor_calls(rows: list[dict]) -> tuple[int, int]:
    completed, retries = completed_calls(rows)
    if not completed or not all(
        row.get("all_tools_strict") is True and row.get("thinking") == "enabled"
        for row in completed
    ):
        raise ValueError("not all model calls used verified strict tools and thinking")
    return len(completed), retries
