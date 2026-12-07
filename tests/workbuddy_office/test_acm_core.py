"""Unit tests for the WorkBuddy Office ACM (Agentic Context Management) baseline."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.acm_core import (
    ACM_TOOLS,
    ACM_TOOL_NAMES,
    ACMContextLLM,
    OfficeACMCore,
)
from mem_demo.benchmarks.workbuddy_office.strict_proxy import (
    _tools_schema_hash,
    prepare_request,
    strict_schema,
)
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import TrialIdentity


def _identity(task_id: str = "task-acm-1") -> TrialIdentity:
    return TrialIdentity(run_id="run-1", task_id=task_id, attempt_id="1", session_id="sess-acm-1")


def _task(task_id: str = "task-acm-1") -> TaskSpec:
    return TaskSpec("workbuddy", "1.0", task_id, "Inspect ledger and produce verified summary")


def _cbc_tool_turn(idx: int, result_text: str = "ok") -> list[dict[str, Any]]:
    call_id = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "Bash", "arguments": json.dumps({"command": f"echo {idx}"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "Bash", "content": result_text},
    ]


def _virtual_call(call_id: str, name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


def _cbc_base_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {
                    "type": "object",
                    "properties": {"arg": {"type": "string"}},
                    "required": ["arg"],
                    "additionalProperties": False,
                },
            },
        }
        for name in ("Read", "Write", "Edit", "Bash", "Glob", "Grep")
    ]


class _FakeContextLLM:
    def __init__(self, *, model: str = "fake-acm-model") -> None:
        self.model = model
        self.summarize_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self.summarize_override: dict[str, Any] | Exception | None = None
        self.query_override: dict[str, Any] | Exception | None = None

    def summarize_archive(
        self,
        *,
        task_goal: str,
        summary_id: int,
        start_step: int,
        end_step: int,
        conversation: str,
    ) -> dict[str, Any]:
        self.summarize_calls.append({
            "task_goal": task_goal,
            "summary_id": summary_id,
            "start_step": start_step,
            "end_step": end_step,
            "conversation": conversation,
        })
        if isinstance(self.summarize_override, Exception):
            raise self.summarize_override
        base = {
            "text": f"- Progress: Completed steps {start_step}..{end_step}\n- Artifacts: none",
            "latency_ms": 25,
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "finish_reason": "stop",
        }
        if self.summarize_override is not None:
            base.update(self.summarize_override)
        return base

    def query_archive(
        self,
        *,
        task_goal: str,
        summary_id: int,
        query: str,
        archived_text: str,
    ) -> dict[str, Any]:
        self.query_calls.append({
            "task_goal": task_goal,
            "summary_id": summary_id,
            "query": query,
            "archived_text": archived_text,
        })
        if isinstance(self.query_override, Exception):
            raise self.query_override
        base = {
            "text": f"Verbatim match from archive {summary_id} for {query!r}: len={len(archived_text)}",
            "latency_ms": 15,
            "prompt_tokens": 90,
            "completion_tokens": 20,
            "finish_reason": "stop",
        }
        if self.query_override is not None:
            base.update(self.query_override)
        return base


class _FakeHttp:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.requests.append((path, payload))
        return self.response


def _advance_confirmed(
    core: OfficeACMCore,
    ident: TrialIdentity,
    total_turns: int,
    *,
    prefix: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Send CBC requests 1..total_turns+1 so turns 1..total_turns are CBC-confirmed."""
    msgs = deepcopy(prefix) if prefix is not None else [
        {"role": "system", "content": "You are an Office assistant."},
        {"role": "user", "content": "Solve the task."},
    ]
    seq = 0
    for idx in range(1, total_turns + 2):
        msgs = msgs + _cbc_tool_turn(idx, f"result-{idx}")
        seq += 1
        core.observe(
            ident,
            {"messages": msgs},
            request_hash=f"req-{seq}",
            sequence=seq,
            previous_context="",
        )
    return msgs, seq


def test_acm_tools_strict_schema_and_deterministic_augmentation():
    assert ACM_TOOL_NAMES == frozenset({"manage_context", "query_memory"})
    assert [tool["function"]["name"] for tool in ACM_TOOLS] == ["manage_context", "query_memory"]
    for tool in ACM_TOOLS:
        fn = tool["function"]
        assert fn["strict"] is True
        params = fn["parameters"]
        assert params["additionalProperties"] is False
        assert set(params["required"]) == set(params["properties"])
        assert strict_schema(params) == params

    req = {
        "model": "office-strict",
        "tool_choice": "auto",
        "tools": _cbc_base_tools(),
        "messages": [
            {"role": "system", "content": "Base system prompt."},
            {"role": "user", "content": "Do work."},
        ],
    }
    upstream_normal = prepare_request(req, "office-strict")
    upstream_forced = prepare_request(req, "office-strict")

    core = OfficeACMCore(task=_task(), context_llm=_FakeContextLLM(), soft_hint_turns=0)
    core.augment_upstream_request(upstream_normal, force_no_virtual=False)
    core.augment_upstream_request(upstream_forced, force_no_virtual=True)

    assert upstream_normal["tools"] == upstream_forced["tools"]
    assert _tools_schema_hash(upstream_normal["tools"]) == _tools_schema_hash(upstream_forced["tools"])
    assert [t["function"]["name"] for t in upstream_normal["tools"][-2:]] == [
        "manage_context",
        "query_memory",
    ]
    assert "manage_context" in upstream_normal["messages"][0]["content"]
    assert "query_memory" in upstream_normal["messages"][0]["content"]
    assert "MUST either call a workspace tool" in upstream_forced["messages"][-1]["content"]

    # Calling augment_upstream_request when messages[0] is user inserts system guidance at index 0.
    no_sys_upstream = {"tools": [], "messages": [{"role": "user", "content": "Hi"}]}
    core.augment_upstream_request(no_sys_upstream)
    assert no_sys_upstream["messages"][0]["role"] == "system"
    assert "manage_context" in no_sys_upstream["messages"][0]["content"]


def test_acm_context_llm_summarize_and_query():
    http = _FakeHttp({
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": "</think>\n- Progress: done\n```"},
        }],
        "usage": {"prompt_tokens": 55, "completion_tokens": 12},
    })
    llm = ACMContextLLM(
        http,
        "deepseek-chat",
        max_output_tokens=1024,
        repetition_detection=True,
        disable_thinking=True,
        temperature=0.0,
    )
    sum_res = llm.summarize_archive(
        task_goal="Build report",
        summary_id=1,
        start_step=1,
        end_step=3,
        conversation="[Step 1]\nACTION: ls",
    )
    assert sum_res["text"] == "- Progress: done"
    assert sum_res["prompt_tokens"] == 55
    assert sum_res["completion_tokens"] == 12
    assert sum_res["finish_reason"] == "stop"
    assert isinstance(sum_res["latency_ms"], int)

    path, sent = http.requests[0]
    assert path == "v1/chat/completions"
    assert sent["model"] == "deepseek-chat"
    assert sent["max_tokens"] == 1024
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "repetition_detection" in sent
    assert "[summary_id: 1]" in sent["messages"][0]["content"]

    q_res = llm.query_archive(
        task_goal="Build report",
        summary_id=1,
        query="What was the total?",
        archived_text="Total=42",
    )
    assert q_res["text"] == "- Progress: done"
    assert "What was the total?" in http.requests[1][1]["messages"][0]["content"]
    assert "Total=42" in http.requests[1][1]["messages"][0]["content"]


def test_acm_manage_context_archives_persists_and_projects(tmp_path):
    llm = _FakeContextLLM()
    archive_dir = tmp_path / "archives"
    core = OfficeACMCore(task=_task(), context_llm=llm, archive_dir=archive_dir)
    ident = _identity()

    msgs, seq = _advance_confirmed(core, ident, 3)
    assert len(core.transitions) == 3
    assert core.covered_turns == 0  # observe never forces compression

    baseline_proj = core.project_request({"messages": msgs}, sequence=seq)
    assert not core.projection_changed({"messages": msgs}, baseline_proj)

    vc = [_virtual_call("vc_1", "manage_context", {})]
    records = core.execute_virtual_tool_calls(vc, msgs, sequence=seq)
    assert records == [{
        "tool": "manage_context",
        "status": "ok",
        "summary_id": 1,
        "message": "Archived steps 1..3 into [summary_id: 1].",
    }]
    assert core.covered_turns == 3
    assert core.manage_context_count == 1
    assert core.compression_count == 1
    assert core.archive_order == [1]

    archive_file = archive_dir / "summary_1.json"
    assert archive_file.exists()
    persisted = json.loads(archive_file.read_text(encoding="utf-8"))
    assert persisted["summary_id"] == 1
    assert persisted["start_step"] == 1
    assert persisted["end_step"] == 3
    assert len(persisted["turns"]) == 3
    assert "result-2" in persisted["archived_text"]

    projected = core.project_request({"messages": msgs}, sequence=seq)
    assert core.projection_changed({"messages": msgs}, projected)
    proj_msgs = projected["messages"]
    # Static prefix (system + initial user) preserved untouched.
    assert proj_msgs[:2] == msgs[:2]
    assert proj_msgs[2]["role"] == "user"
    assert proj_msgs[2]["content"].startswith("<acm_memory_summaries>\n[summary_id: 1] (steps 1..3)\n")
    assert proj_msgs[2]["content"].endswith("</acm_memory_summaries>")
    # Turn 4 (unconfirmed/uncovered) remains after the summary; turns 1..3 were pruned.
    assert proj_msgs[3:-1] == msgs[8:]
    assert proj_msgs[-1]["role"] == "user"
    assert "<acm_memory_feedback>\nArchived steps 1..3 into [summary_id: 1].\n</acm_memory_feedback>" == proj_msgs[-1]["content"]


def test_acm_empty_manage_context_is_noop():
    llm = _FakeContextLLM()
    core = OfficeACMCore(task=_task(), context_llm=llm)
    ident = _identity()

    turn0 = {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]}
    core.observe(ident, turn0, request_hash="h0", sequence=1, previous_context="")
    records = core.execute_virtual_tool_calls(
        [_virtual_call("vc_0", "manage_context", {})],
        turn0["messages"],
        sequence=1,
    )
    assert records == [{
        "tool": "manage_context",
        "status": "noop",
        "message": "No new completed tool turns to archive since the last manage_context call.",
    }]
    assert llm.summarize_calls == []
    assert core.archives == {}
    assert core.covered_turns == 0

    projected = core.project_request(turn0, sequence=1)
    assert core.projection_changed(turn0, projected)
    assert projected["messages"][-1]["content"] == (
        "<acm_memory_feedback>\n"
        "No new completed tool turns to archive since the last manage_context call.\n"
        "</acm_memory_feedback>"
    )


def test_acm_query_memory_retrieves_caps_and_handles_invalid_ids():
    llm = _FakeContextLLM()
    core = OfficeACMCore(task=_task(), context_llm=llm)
    ident = _identity()

    msgs, seq = _advance_confirmed(core, ident, 2)
    # Invalid / missing summary_id before any archive exists.
    bad_records = core.execute_virtual_tool_calls(
        [
            _virtual_call("q_bad_json", "query_memory", "{bad json"),
            _virtual_call("q_bool_id", "query_memory", {"summary_id": True, "query": "x"}),
            _virtual_call("q_missing", "query_memory", {"summary_id": 99, "query": "x"}),
        ],
        msgs,
        sequence=seq,
    )
    assert [r["status"] for r in bad_records] == ["invalid_args", "invalid_args", "missing_summary"]
    assert core.rejected_count == 3
    assert llm.query_calls == []

    # Archive turns 1..2 into summary_id=1.
    core.execute_virtual_tool_calls(
        [_virtual_call("mc_1", "manage_context", {})],
        msgs,
        sequence=seq,
    )
    # Run 6 queries in the same sequence -> active_retrievals capped to last 5.
    for idx in range(1, 7):
        res = core.execute_virtual_tool_calls(
            [_virtual_call(f"q_{idx}", "query_memory", {"summary_id": 1, "query": f"detail-{idx}"})],
            msgs,
            sequence=seq,
        )
        assert res[0]["status"] == "ok"

    assert core.query_memory_count == 6
    assert len(core.active_retrievals) == 5
    assert [item["query"] for item in core.active_retrievals] == [
        "detail-2", "detail-3", "detail-4", "detail-5", "detail-6",
    ]

    # Projected feedback on the same sequence must not duplicate query lines.
    projected = core.project_request({"messages": msgs}, sequence=seq)
    feedback_text = projected["messages"][-1]["content"]
    assert feedback_text.count("query='detail-6'") == 1
    assert "Archived steps 1..2 into [summary_id: 1]." in feedback_text

    # On a subsequent sequence without new virtual calls, active_retrievals persist in feedback.
    msgs_next = msgs + _cbc_tool_turn(4, "result-4")
    seq_next = seq + 1
    core.observe(ident, {"messages": msgs_next}, request_hash="req-next", sequence=seq_next, previous_context="")
    projected_next = core.project_request({"messages": msgs_next}, sequence=seq_next)
    next_fb = projected_next["messages"][-1]["content"]
    assert "detail-6" in next_fb
    assert "detail-1" not in next_fb

    # Next manage_context clears prior active_retrievals.
    core.execute_virtual_tool_calls(
        [_virtual_call("mc_2", "manage_context", {})],
        msgs_next,
        sequence=seq_next,
    )
    assert core.active_retrievals == []


def test_acm_extract_virtual_tool_calls_partitions_mixed_and_pure():
    core = OfficeACMCore(task=_task(), context_llm=_FakeContextLLM())
    mc = _virtual_call("c1", "manage_context", {})
    qm = _virtual_call("c2", "query_memory", {"summary_id": 1, "query": "rows"})
    bash = {
        "id": "c3",
        "type": "function",
        "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
    }

    assert core.extract_virtual_tool_calls({"tool_calls": [mc]}) == ([mc], [])
    assert core.extract_virtual_tool_calls({"tool_calls": [bash]}) == ([], [bash])
    assert core.extract_virtual_tool_calls({"tool_calls": [mc, bash, qm]}) == ([mc, qm], [bash])
    assert core.extract_virtual_tool_calls({"content": "done"}) == ([], [])


@pytest.mark.parametrize(
    "override",
    [
        {"finish_reason": "length", "text": "partial"},
        {"finish_reason": "repetition", "text": "repeat"},
        {"finish_reason": None, "text": "missing"},
        {"finish_reason": "stop", "text": "   "},
        RuntimeError("context llm timeout"),
    ],
)
def test_acm_manage_context_rejection_and_exception_rollback(override):
    llm = _FakeContextLLM()
    core = OfficeACMCore(task=_task(), context_llm=llm)
    ident = _identity()
    msgs, seq = _advance_confirmed(core, ident, 2)

    llm.summarize_override = override
    records = core.execute_virtual_tool_calls(
        [_virtual_call("mc_fail", "manage_context", {})],
        msgs,
        sequence=seq,
    )
    expected_status = "error" if isinstance(override, Exception) else "rejected"
    assert records[0]["status"] == expected_status
    assert core.covered_turns == 0
    assert core.archives == {}
    assert core.archive_order == []
    assert core.compression_count == 0
    assert core.rejected_count == 1
    if isinstance(override, Exception):
        assert len(core.memory_failures) == 1
        assert core.memory_failures[0]["error_type"] == "RuntimeError"

    # All raw turns are preserved in projection, plus failure feedback.
    projected = core.project_request({"messages": msgs}, sequence=seq)
    assert projected["messages"][:-1] == msgs
    assert "<acm_memory_feedback>" in projected["messages"][-1]["content"]


def test_acm_query_memory_exception_and_rejection():
    llm = _FakeContextLLM()
    core = OfficeACMCore(task=_task(), context_llm=llm)
    ident = _identity()
    msgs, seq = _advance_confirmed(core, ident, 2)
    core.execute_virtual_tool_calls([_virtual_call("mc", "manage_context", {})], msgs, sequence=seq)

    llm.query_override = {"finish_reason": "length", "text": "cut"}
    rec_rej = core.execute_virtual_tool_calls(
        [_virtual_call("q1", "query_memory", {"summary_id": 1, "query": "path"})],
        msgs,
        sequence=seq,
    )
    assert rec_rej[0]["status"] == "rejected"
    assert core.query_memory_count == 0
    assert core.rejected_count == 1

    llm.query_override = RuntimeError("query boom")
    rec_err = core.execute_virtual_tool_calls(
        [_virtual_call("q2", "query_memory", {"summary_id": 1, "query": "path"})],
        msgs,
        sequence=seq,
    )
    assert rec_err[0]["status"] == "error"
    assert core.rejected_count == 2
    assert core.memory_failures[-1]["error_type"] == "RuntimeError"


def test_acm_soft_hint_turns_trigger_and_suppression():
    llm = _FakeContextLLM()
    core = OfficeACMCore(task=_task(), context_llm=llm, soft_hint_turns=2)
    ident = _identity()

    # 1 confirmed turn -> below soft_hint_turns=2 -> no hint.
    msgs1, _ = _advance_confirmed(core, ident, 1)
    up1 = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs1)}
    core.augment_upstream_request(up1, force_no_virtual=False)
    assert not any("completed tool turns have accumulated" in m["content"] for m in up1["messages"])

    # 2 confirmed turns -> triggers soft hint when force_no_virtual=False.
    core2 = OfficeACMCore(task=_task(), context_llm=llm, soft_hint_turns=2)
    msgs2, seq2 = _advance_confirmed(core2, ident, 2)
    up2 = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs2)}
    core2.augment_upstream_request(up2, force_no_virtual=False)
    assert "2 archivable completed tool turns have accumulated" in up2["messages"][-1]["content"]

    # force_no_virtual=True suppresses soft hint and appends forced instruction.
    up2_forced = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs2)}
    core2.augment_upstream_request(up2_forced, force_no_virtual=True)
    assert not any("completed tool turns have accumulated" in m["content"] for m in up2_forced["messages"])
    assert "MUST either call a workspace tool" in up2_forced["messages"][-1]["content"]

    # After archiving, unarchived == 0 -> soft hint disappears.
    core2.execute_virtual_tool_calls([_virtual_call("mc", "manage_context", {})], msgs2, sequence=seq2)
    up2_after = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs2)}
    core2.augment_upstream_request(up2_after, force_no_virtual=False)
    assert not any("completed tool turns have accumulated" in m["content"] for m in up2_after["messages"])


def test_acm_metrics_and_trajectory_events(tmp_path, monkeypatch):
    trajectory = tmp_path / "trajectory.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(trajectory))
    llm = _FakeContextLLM(model="acm-helper-7b")
    core = OfficeACMCore(task=_task(), context_llm=llm, soft_hint_turns=6, max_virtual_rounds=4)
    ident = _identity()

    msgs, seq = _advance_confirmed(core, ident, 2)
    core.execute_virtual_tool_calls(
        [
            _virtual_call("mc_1", "manage_context", {}),
            _virtual_call("q_1", "query_memory", {"summary_id": 1, "query": "output"}),
            _virtual_call("q_bad", "query_memory", {"summary_id": 99, "query": "missing"}),
        ],
        msgs,
        sequence=seq,
    )

    m = core.metrics()
    assert m == {
        "baseline": "acm",
        "execution_mode": "synchronous",
        "projection_policy": "acm_agentic_virtual_tools",
        "soft_hint_turns": 6,
        "keep_recent_turns": 0,
        "max_virtual_rounds": 4,
        "completed_steps": 2,
        "compression_count": 1,
        "manage_context_count": 1,
        "query_memory_count": 1,
        "archive_count": 1,
        "covered_turns": 2,
        "rejected_count": 1,
        "memory_prompt_tokens": 210,
        "memory_completion_tokens": 50,
        "max_memory_prompt_tokens": 120,
        "memory_latency_ms_total": 40,
        "memory_failure_count": 0,
        "memory_failure_types": [],
        "memory_model": "acm-helper-7b",
    }

    events = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 2
    assert events[0]["event"] == "memory_event"
    assert events[0]["method"] == "acm"
    assert events[0]["tool"] == "manage_context"
    assert events[0]["summary_id"] == 1
    assert events[0]["covered_turns"] == 2
    assert events[1]["event"] == "memory_event"
    assert events[1]["method"] == "acm"
    assert events[1]["tool"] == "query_memory"
    assert events[1]["summary_id"] == 1
    assert events[1]["query"] == "output"


def test_acm_validation_and_cbc_history_guards():
    llm = _FakeContextLLM()
    with pytest.raises(ValueError, match="soft_hint_turns"):
        OfficeACMCore(task=_task(), context_llm=llm, soft_hint_turns=-1)
    with pytest.raises(ValueError, match="keep_recent_turns"):
        OfficeACMCore(task=_task(), context_llm=llm, keep_recent_turns=-1)
    with pytest.raises(ValueError, match="keep_recent_turns"):
        OfficeACMCore(task=_task(), context_llm=llm, keep_recent_turns=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_virtual_rounds"):
        OfficeACMCore(task=_task(), context_llm=llm, max_virtual_rounds=0)
    with pytest.raises(ValueError, match="max_input_chars"):
        OfficeACMCore(task=_task(), context_llm=llm, max_input_chars=500)

    core = OfficeACMCore(task=_task("task-A"), context_llm=llm)
    with pytest.raises(ValueError, match="identity mismatch"):
        core.observe(_identity("task-B"), {"messages": []}, request_hash="h", sequence=1, previous_context="")

    ident = _identity("task-A")
    msgs, seq = _advance_confirmed(core, ident, 2)
    with pytest.raises(ValueError, match="moved backwards"):
        core.observe(ident, {"messages": msgs[:2]}, request_hash="hb", sequence=seq + 1, previous_context="")

    tampered = deepcopy(msgs)
    tampered[3]["content"] = "tampered-output"
    with pytest.raises(ValueError, match="changed at turn 1"):
        core.observe(ident, {"messages": tampered}, request_hash="ht", sequence=seq + 1, previous_context="")


def test_acm_keep_recent_turns_archival_and_checkpoint_threshold(tmp_path):
    llm = _FakeContextLLM()
    core = OfficeACMCore(
        task=_task(),
        context_llm=llm,
        archive_dir=tmp_path / "archives",
        soft_hint_turns=2,
        keep_recent_turns=2,
    )
    ident = _identity()

    # 3 confirmed turns with keep_recent_turns=2 => only 1 archivable turn (< soft_hint_turns=2)
    msgs3, seq3 = _advance_confirmed(core, ident, 3)
    up3 = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs3)}
    core.augment_upstream_request(up3, force_no_virtual=False)
    assert not any("completed tool turns have accumulated" in m["content"] for m in up3["messages"])

    # Advance 1 more turn (idx=5) so turn 4 is confirmed => 2 archivable turns (>= soft_hint_turns=2)
    msgs4 = msgs3 + _cbc_tool_turn(5, "result-5")
    seq4 = seq3 + 1
    core.observe(ident, {"messages": msgs4}, request_hash=f"req-{seq4}", sequence=seq4, previous_context="")
    up4 = {"tools": _cbc_base_tools(), "messages": deepcopy(msgs4)}
    core.augment_upstream_request(up4, force_no_virtual=False)
    assert "2 archivable completed tool turns have accumulated" in up4["messages"][-1]["content"]

    records = core.execute_virtual_tool_calls([_virtual_call("mc1", "manage_context", {})], msgs4, sequence=seq4)
    assert records[0]["status"] == "ok"
    assert core.covered_turns == 2
    assert core.archives[1]["start_step"] == 1
    assert core.archives[1]["end_step"] == 2
    assert core.metrics()["keep_recent_turns"] == 2

    projected = core.project_request({"messages": msgs4}, sequence=seq4)
    assert any("<acm_memory_summaries>" in m.get("content", "") for m in projected["messages"])
    # Steps 3, 4 (recent=2) plus pending turn 5 remain verbatim in projected messages.
    joined = "\n".join(str(m.get("content", "")) for m in projected["messages"])
    assert "result-3" in joined and "result-4" in joined and "result-5" in joined
    assert "result-1" not in joined and "result-2" not in joined

    # Repeating manage_context immediately is a safe noop because archivable == 0.
    noop_records = core.execute_virtual_tool_calls([_virtual_call("mc2", "manage_context", {})], msgs4, sequence=seq4)
    assert noop_records[0]["status"] == "noop"
    assert core.covered_turns == 2
