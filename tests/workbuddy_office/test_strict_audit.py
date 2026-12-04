import pytest

from mem_demo.benchmarks.workbuddy_office.strict_audit import completed_calls, verified_actor_calls


def test_successful_retry_chain():
    rows = [{"audit_request_id": "a", "status": "upstream_retry", "attempt": 1},
            {"audit_request_id": "a", "status": "upstream_retry", "attempt": 2},
            {"audit_request_id": "a", "status": "ok", "attempt": 3},
            {"audit_request_id": "b", "status": "ok", "attempt": 1}]
    assert completed_calls(rows) == (rows[2:], 2)


@pytest.mark.parametrize("rows", [
    [{"status": "upstream_retry", "attempt": 1}],
    [{"status": "upstream_retry", "attempt": 2}, {"status": "ok", "attempt": 3}],
    [{"status": "upstream_retry", "attempt": 1}, {"status": "ok", "attempt": 1}],
    [{"status": "ok"}],
    [{"status": "upstream_retry", "attempt": 1},
     {"status": "upstream_retry", "attempt": 1},
     {"status": "ok", "attempt": 2}, {"status": "ok", "attempt": 2}],
    [{"status": "upstream_or_response_error", "attempt": 3}],
])
def test_incomplete_or_invalid_chain_fails_closed(rows):
    with pytest.raises(ValueError):
        completed_calls([{"audit_request_id": "a", **row} for row in rows])


def test_interleaved_requests_are_independently_validated():
    rows = [{"audit_request_id": "a", "status": "upstream_retry", "attempt": 1},
            {"audit_request_id": "b", "status": "upstream_retry", "attempt": 1},
            {"audit_request_id": "b", "status": "ok", "attempt": 2},
            {"audit_request_id": "a", "status": "ok", "attempt": 2}]
    assert completed_calls(rows) == (rows[2:], 2)


def test_actor_audit_rejects_zero_calls_even_for_direct_code_route():
    with pytest.raises(ValueError, match="not all model calls"):
        verified_actor_calls([])


def test_actor_audit_requires_strict_tools_and_thinking():
    valid = {"audit_request_id": "a", "status": "ok", "attempt": 1,
             "all_tools_strict": True, "thinking": "enabled"}
    assert verified_actor_calls([valid]) == (1, 0)
    with pytest.raises(ValueError, match="not all model calls"):
        verified_actor_calls([{**valid, "all_tools_strict": False}])


def test_lifecycle_diagnostics_do_not_break_actor_chain():
    valid = {"audit_request_id": "a", "status": "ok", "attempt": 1,
             "all_tools_strict": True, "thinking": "enabled"}
    rows = [valid, {"status": "memory_error", "error_type": "MemoryCoreError"},
            {"status": "session_closed"}]
    assert verified_actor_calls(rows) == (1, 0)
