import json

from scripts.replay_g_prompt import _output_metrics, _provider_failure_kind, _replacement_request


def _ledger():
    return {"predicates": [{
        "id": "delete_email",
        "statement": "the target email is deleted",
        "status": "unverified",
        "detail": "deletion has not been observed",
        "evidence_ids": ["evt_00003"],
    }]}


def test_replay_marks_legacy_prose_as_bootstrap_context():
    row = {"request": {"body": {"input": [
        {"role": "system", "content": "old system"},
        {"role": "user", "content": "{}"},
    ]}}}
    model_input = {"task": {"task_id": "task"}, "G": "legacy prose", "previous_g_rendered": ""}

    request, replaced = _replacement_request(row, model_input, 900)

    assert replaced["bootstrap_from_text"] is True
    assert replaced["previous_g_ledger"] is None
    assert replaced["previous_g_rendered"] == "legacy prose"
    assert replaced["budget"] == {"max_chars": 900, "target_chars": 760}
    assert json.loads(request["body"]["input"][1]["content"])["bootstrap_from_text"] is True


def test_replay_metrics_use_rendered_ledger_not_legacy_prose_metrics():
    ledger = _ledger()
    raw = json.dumps({"actions": [{
        "op": "WRITE_G", "value": ledger,
        "evidence_ids": ["evt_00003"], "confidence": 0.8,
    }]})
    rendered = "UNRESOLVED\n- Unverified — the target email is deleted. deletion has not been observed. (evt_00003)\n\nDONE\n- None."
    checks = {
        "rendered_g": rendered, "rendered_chars": len(rendered),
        "unresolved_chars": len(rendered.split("\n\nDONE", 1)[0]),
        "unresolved_count": 1, "done_count": 0,
        "ledger_chars": len(json.dumps(ledger, ensure_ascii=False, separators=(",", ":"))),
    }

    metrics = _output_metrics(raw, checks)

    assert metrics["value_kind"] == "ledger"
    assert metrics["ledger"] == ledger
    assert metrics["rendered_g"] == rendered
    assert metrics["rendered_chars"] == len(rendered)
    assert metrics["unresolved_count"] == 1 and metrics["done_count"] == 0
    assert metrics["evidence_union_ok"] is True


def test_replay_uses_isolated_memory_model_and_output_limit():
    row = {"request": {"path": "v1/responses", "body": {
        "model": "source-model", "max_output_tokens": 4096, "temperature": 0,
        "input": [
            {"role": "system", "content": "old system"},
            {"role": "user", "content": "{}"},
        ],
    }}}
    request, _ = _replacement_request(
        row, {"task": {"task_id": "task"}}, 900,
        model="replay-model", max_output_tokens=12288,
        api_format="responses", api_path="v1/responses",
    )



    assert request["body"]["model"] == "replay-model"
    assert request["body"]["max_output_tokens"] == 12288


def test_provider_incomplete_reason_is_preserved():
    response = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    assert _provider_failure_kind(response) == "incomplete:max_output_tokens"
