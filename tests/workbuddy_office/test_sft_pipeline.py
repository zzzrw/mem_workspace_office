"""Unit tests for Stage 2 SFT dataset builder and Stage 3 Qwen3.5-4B LoRA trainer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    COMEM_PROMPTS,
    OFFICE_TASK_STATE_V2_PROMPT,
)
from scripts.workbuddy_office.build_comem_sft_dataset import (
    ALLOWED_TRAIN_TASKS,
    FORBIDDEN_DEV_TASKS,
    FORBIDDEN_VAL_TASKS,
    TRAIN_FEASIBILITY_TASKS,
    TRAIN_RESERVE_TASKS,
    CandidateCache,
    _build_effective_teacher_prompt,
    _canonical_tools_hash,
    _teacher_fingerprint,
    assert_allowed_train_task,
    build_sft_dataset,
    compare_actor_actions,
    evaluate_probe_trigger,
    extract_boundaries_for_trial,
    is_admitted_stage1_trial,
    load_trial_bundle,
    make_teacher_callable,
    probe_trigger_passes,
    sha256_file,
    split_train_val_tasks,
    validate_endpoint_url,
    validate_env_name,
    validate_summary_hard_rules,
    verify_provenance,
)
from scripts.workbuddy_office.train_comem_sft import (
    LANGUAGE_MODEL_LORA_REGEX,
    _set_use_cache,
    assert_disjoint_splits,
    assert_loss_mask_invariants,
    assert_merged_output_safe,
    build_supervised_example,
    compute_supervised_loss,
    load_sft_jsonl,
    load_sft_jsonl_with_sha256,
    prepare_tokenized_dataset,
    resolve_provenance_path,
    select_lora_target_modules,
    shifted_supervised_window,
    verify_training_provenance,
)


VALID_V2_SUMMARY = (
    "Progress\n"
    "- Parsed 3 source ledgers and reconciled 120 entries.\n"
    "- Generated output/reconciled.xlsx with summary and detail sheets.\n\n"
    "Artifacts\n"
    "- output/reconciled.xlsx (created, validated).\n\n"
    "Verified checks\n"
    "- Verified 2 sheets and 120 data rows in output/reconciled.xlsx (sum=48210.50).\n\n"
    "Open discrepancies\n"
    "- None.\n\n"
    "Active constraints\n"
    "- Must preserve exact sheet names and two-decimal currency formatting."
)


def _tool_turn(idx: int, result_text: str = "ok") -> list[dict[str, Any]]:
    call_id = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "arguments": json.dumps({"command": f"echo step-{idx}"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "Bash", "content": result_text},
    ]


def _write_synthetic_trial(
    root: Path,
    task_id: str,
    *,
    num_tool_turns: int = 14,
    reward: float = 0.92,
    normal_termination: bool = True,
    actor_model: str | None = "deepseek-v4.1-flash",
) -> Path:
    trial_dir = root / task_id
    trial_dir.mkdir(parents=True, exist_ok=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                "strict": True,
            },
        }
    ]
    schema_hash = _canonical_tools_hash(tools)
    (trial_dir / "tools-schema.json").write_text(
        json.dumps({"tools_schema_hash": schema_hash, "tools": tools}),
        encoding="utf-8",
    )
    report: dict[str, Any] = {
        "task_id": task_id,
        "normal_termination": normal_termination,
        "scores": [{"reward": reward}],
        "strict_audit": {"all_strict": True},
        "docker": {"cleanup_passed": True},
    }
    if actor_model is not None:
        report["actor_model"] = actor_model
    (trial_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Office strict system"},
        {"role": "user", "content": f"Complete {task_id}"},
    ]
    events: list[dict[str, Any]] = []
    for step in range(1, num_tool_turns + 1):
        messages = messages + _tool_turn(step, f"result-{step:03d}")
        is_last = step == num_tool_turns
        assistant_msg = (
            {"role": "assistant", "content": "All deliverables verified and complete."}
            if is_last else {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": f"next_{step}",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": json.dumps({"command": f"echo next-{step}"})},
                }],
            }
        )
        events.append({
            "event": "actor_step",
            "task_id": task_id,
            "sequence": step,
            "tools_schema_hash": schema_hash,
            "finish_reason": "stop" if is_last else "tool_calls",
            "original_messages": messages,
            "projected_messages": messages,
            "assistant_message": assistant_msg,
        })
    (trial_dir / "trial-trajectory.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events),
        encoding="utf-8",
    )
    return trial_dir


class _FakeQwen35Tokenizer:
    """Deterministic fake tokenizer mirroring Qwen3.5 chat_template.jinja (enable_thinking=False)."""

    EOS_TOKEN = "<|im_end|>"
    EOS_ID = 248046

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|im_start|>": 248045,
            self.EOS_TOKEN: self.EOS_ID,
            "<think>": 248060,
            "</think>": 248061,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 100

    @property
    def eos_token_id(self) -> int:
        return self.EOS_ID

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = self._next_id
            self._inv[self._next_id] = piece
            self._next_id += 1
        return self._vocab[piece]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"].strip()
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                if idx > last_user:
                    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking is False:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        import re

        pieces = re.findall(r"<\|im_start\|>|<\|im_end\|>|</?think>|\S+|\s+", text)
        return [self._tok_id(p) for p in pieces]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        special = {248045, 248046, 248060, 248061}
        return "".join(
            self._inv[i] for i in ids
            if not (skip_special_tokens and i in special)
        )


def test_split_allowlist_accepts_only_frozen_14_train_tasks():
    assert len(TRAIN_FEASIBILITY_TASKS) == 10
    assert len(TRAIN_RESERVE_TASKS) == 4
    assert len(ALLOWED_TRAIN_TASKS) == 14
    for tid in ALLOWED_TRAIN_TASKS:
        assert_allowed_train_task(tid)

    for dev_tid in FORBIDDEN_DEV_TASKS:
        with pytest.raises(ValueError, match="dev-regression"):
            assert_allowed_train_task(dev_tid)

    for val_tid in FORBIDDEN_VAL_TASKS:
        with pytest.raises(ValueError, match="val-closed-loop"):
            assert_allowed_train_task(val_tid)

    for sealed_tid in ("sealed-task-L5-999", "", "   "):
        with pytest.raises(ValueError):
            assert_allowed_train_task(sealed_tid)


def test_load_trial_bundle_and_sft_jsonl_fail_closed_on_forbidden_tasks(tmp_path):
    dev_dir = _write_synthetic_trial(tmp_path, "contract-extract-L3-014", num_tool_turns=3)
    with pytest.raises(ValueError, match="dev-regression"):
        load_trial_bundle(dev_dir)

    val_dir = _write_synthetic_trial(tmp_path, "portfolio-valuation-limits-L4-009", num_tool_turns=3)
    with pytest.raises(ValueError, match="val-closed-loop"):
        load_trial_bundle(val_dir)

    bad_jsonl = tmp_path / "bad_sft.jsonl"
    bad_jsonl.write_text(
        json.dumps({
            "id": "x",
            "task_id": "delivery-package-readonly-diff",
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": VALID_V2_SUMMARY}],
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="val-closed-loop"):
        load_sft_jsonl(bad_jsonl)


def test_stage1_admission_rules_and_crypto_exception():
    good_report = {
        "normal_termination": True,
        "scores": [{"reward": 0.75}],
        "strict_audit": {"all_strict": True},
        "docker": {"cleanup_passed": True},
    }
    ok_crypto, reasons_crypto = is_admitted_stage1_trial("crypto-backtest-chain-L4-002", good_report)
    assert ok_crypto and reasons_crypto == []

    ok_other, reasons_other = is_admitted_stage1_trial("trade-pnl-positions-L4-007", good_report)
    assert not ok_other and any("reward_below_threshold" in r for r in reasons_other)


def test_endpoint_url_and_env_validation():
    assert validate_endpoint_url("https://example.com/v1/chat/completions").startswith("https://")
    assert validate_endpoint_url("http://127.0.0.1:8125/v1/chat/completions").startswith("http://127.0.0.1")
    for bad in (
        "http://example.com/v1",
        "http://127.0.0.1.evil.com/v1",
        "https://user:secret@example.com/v1",
        "https://example.com:notaport/v1",
    ):
        with pytest.raises(ValueError) as exc_info:
            validate_endpoint_url(bad)
        assert "secret" not in str(exc_info.value)

    assert validate_env_name("MAAS_API_KEY") == "MAAS_API_KEY"
    with pytest.raises(ValueError):
        validate_env_name("BAD-ENV=1")


def test_hard_rule_filter_accepts_valid_v2_and_rejects_violations():
    word_counter = lambda s: len(s.split())
    ok, reasons, tok = validate_summary_hard_rules(
        VALID_V2_SUMMARY, finish_reason="stop", token_counter=word_counter, max_summary_tokens=1500,
    )
    assert ok and reasons == [] and tok > 0

    # Non-stop finish reason
    ok, reasons, _ = validate_summary_hard_rules(
        VALID_V2_SUMMARY, finish_reason="length", token_counter=word_counter,
    )
    assert not ok and any(r.startswith("finish_reason_not_stop") for r in reasons)

    # Think tag leakage
    ok, reasons, _ = validate_summary_hard_rules(
        VALID_V2_SUMMARY + "\n</think>", finish_reason="stop", token_counter=word_counter,
    )
    assert not ok and "contains_think_tag" in reasons

    # Token cap exceeded
    ok, reasons, _ = validate_summary_hard_rules(
        VALID_V2_SUMMARY, finish_reason="stop", token_counter=word_counter, max_summary_tokens=5,
    )
    assert not ok and any(r.startswith("summary_too_long") for r in reasons)

    # Missing section
    missing_sec = VALID_V2_SUMMARY.replace("Verified checks\n- Verified 2 sheets and 120 data rows in output/reconciled.xlsx (sum=48210.50).\n\n", "")
    ok, reasons, _ = validate_summary_hard_rules(missing_sec, finish_reason="stop", token_counter=word_counter)
    assert not ok and any("missing_sections:Verified checks" in r for r in reasons)

    # Wrong section order
    swapped = (
        "Artifacts\n- a.xlsx\n\nProgress\n- done\n\nVerified checks\n- ok\n\n"
        "Open discrepancies\n- None.\n\nActive constraints\n- None."
    )
    ok, reasons, _ = validate_summary_hard_rules(swapped, finish_reason="stop", token_counter=word_counter)
    assert not ok and any(r.startswith("wrong_section_order") for r in reasons)

    # Too many bullets (> max_bullets)
    many_bullets = (
        "Progress\n" + "\n".join(f"- item {i}" for i in range(23)) + "\n\n"
        "Artifacts\n- a\n\nVerified checks\n- b\n\nOpen discrepancies\n- c\n\nActive constraints\n- d"
    )
    ok, reasons, _ = validate_summary_hard_rules(many_bullets, finish_reason="stop", token_counter=word_counter)
    assert not ok and any(r.startswith("too_many_bullets") for r in reasons)

    # Past-tense "- Read ..." and negated constraint "no investment recommendations" must NOT false-positive.
    past_read_and_constraint = VALID_V2_SUMMARY.replace(
        "- Parsed 3 source ledgers and reconciled 120 entries.",
        "- Read all seven input files; no input files modified.",
    ).replace(
        "- Must preserve exact sheet names and two-decimal currency formatting.",
        "- Report factual metrics only with no investment recommendations.",
    )
    ok, reasons, _ = validate_summary_hard_rules(past_read_and_constraint, finish_reason="stop", token_counter=word_counter)
    assert ok and reasons == []

    # Unnegated "Recommendation:" / "Suggestion:" MUST still be rejected.
    rec_heading = VALID_V2_SUMMARY.replace("- None.", "- Recommendation: re-check sheet totals.")
    ok, reasons, _ = validate_summary_hard_rules(rec_heading, finish_reason="stop", token_counter=word_counter)
    assert not ok and "contains_future_suggestion" in reasons

    # Markdown table dump
    table_dump = VALID_V2_SUMMARY + "\n| col1 | col2 |\n| --- | --- |\n| 1 | 2 |"
    ok, reasons, _ = validate_summary_hard_rules(table_dump, finish_reason="stop", token_counter=word_counter)
    assert not ok and "raw_table_or_tuple_dump" in reasons

    # Tuple row dump
    tuple_dump = VALID_V2_SUMMARY + "\n('a', 1)\n('b', 2)\n('c', 3)\n('d', 4)"
    ok, reasons, _ = validate_summary_hard_rules(tuple_dump, finish_reason="stop", token_counter=word_counter)
    assert not ok and "raw_table_or_tuple_dump" in reasons

    # Future suggestion
    future = VALID_V2_SUMMARY.replace("- None.", "- Next steps: you should re-run the validator.")
    ok, reasons, _ = validate_summary_hard_rules(future, finish_reason="stop", token_counter=word_counter)
    assert not ok and "contains_future_suggestion" in reasons


def test_deterministic_rolling_extraction_cache_retry_and_no_traj_pollution(tmp_path, monkeypatch):
    # Ensure WB_OFFICE_TRAJECTORY_LOG is never written during offline extraction.
    sentinel_traj = tmp_path / "should-not-be-written.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(sentinel_traj))

    trial_dir = _write_synthetic_trial(tmp_path / "runs", "trade-pnl-positions-L4-007", num_tool_turns=20)
    bundle = load_trial_bundle(trial_dir)
    cache = CandidateCache(tmp_path / "cache.jsonl")
    calls: list[tuple[int, int, str]] = []

    def teacher_fn(student_prompt: str, boundary_seq: int, prompt_hash: str, attempt: int, prev_reasons):
        calls.append((boundary_seq, attempt, prompt_hash))
        # Verify byte-alignment with COMEM_PROMPTS["office-task-state-v2"].
        assert student_prompt.startswith(OFFICE_TASK_STATE_V2_PROMPT.split("{conversation}")[0])
        # On first boundary (attempt 0), emit an invalid summary to exercise corrective retry!
        if len(calls) == 1 and attempt == 0:
            return {"summary": "Missing sections", "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 10}
        return {
            "summary": VALID_V2_SUMMARY.replace("120 entries", f"entries up to seq {boundary_seq}"),
            "finish_reason": "stop",
            "prompt_tokens": 120,
            "completion_tokens": 45,
        }

    accepted, records = extract_boundaries_for_trial(
        bundle,
        teacher_fn=teacher_fn,
        token_counter=lambda s: len(s.split()),
        cache=cache,
        step_k=6,
        per_result_char_cap=12000,
        max_retries_on_filter=1,
    )
    assert not sentinel_traj.exists()
    # With 20 turns (19 confirmed) and K=6: boundaries at confirmed=12 (cov=6, seq=13) and confirmed=18 (cov=12, seq=19).
    assert [s["boundary_seq"] for s in accepted] == [13, 19]
    assert [s["covered_turns"] for s in accepted] == [6, 12]
    assert len(calls) == 3  # boundary 1 attempt 0 + retry 1, boundary 2 attempt 0
    # SFT user message preserves the exact unedited student_prompt (no retry notice leaked into student input).
    assert "Correction notice:" not in accepted[0]["messages"][0]["content"]
    assert accepted[0]["messages"][1]["content"].startswith("Progress\n")

    # Second run using the same cache must make ZERO teacher API calls and yield identical samples.
    calls_before = len(calls)
    reloaded_cache = CandidateCache(tmp_path / "cache.jsonl")
    accepted_2, _ = extract_boundaries_for_trial(
        bundle,
        teacher_fn=teacher_fn,
        token_counter=lambda s: len(s.split()),
        cache=reloaded_cache,
        step_k=6,
        per_result_char_cap=12000,
        max_retries_on_filter=1,
    )
    assert len(calls) == calls_before
    assert accepted_2 == accepted


def test_build_sft_dataset_probe_whole_task_split_and_provenance(tmp_path):
    run_root = tmp_path / "stage1-run"
    task_ids = [
        "trade-pnl-positions-L4-007",          # data-file-ops
        "news-event-multifile-extract-L4-013",  # doc-ops
        "calendar-dida-sync-state",             # automation-workdir
        "channel-period-compare-L4-017",        # data-file-ops
    ]
    for tid in task_ids:
        _write_synthetic_trial(run_root, tid, num_tool_turns=15, reward=0.95)

    def teacher_fn(student_prompt: str, boundary_seq: int, prompt_hash: str, attempt: int, prev_reasons):
        return {
            "summary": VALID_V2_SUMMARY.replace("120 entries", f"entries seq {boundary_seq}"),
            "finish_reason": "stop",
            "prompt_tokens": 200,
            "completion_tokens": 55,
        }

    def fake_actor_probe(projected_messages, tools):
        # At trigger step 13 (13 turns, 6 covered -> 2 prefix + 1 summary + 7*2 = 17 messages),
        # reference calls `echo next-13`. At t_end (step 15 -> 2 + 1 + 9*2 = 21 messages), stop.
        if len(projected_messages) >= 21:
            return {"role": "assistant", "content": "Done."}, "stop"
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "p1",
                "type": "function",
                "function": {"name": "Bash", "arguments": json.dumps({"command": "echo next-13"})},
            }],
        }, "tool_calls"

    out_dir = tmp_path / "sft_out"
    res = build_sft_dataset(
        run_dirs=[run_root],
        output_dir=out_dir,
        teacher_fn=teacher_fn,
        token_counter=lambda s: len(s.split()),
        tokenizer_source="test:word_counter",
        mode="probe",
        step_k=6,
        val_task_count=2,
        probe_limit=10,
        actor_probe_fn=fake_actor_probe,
    )

    qc = res["qc"]
    assert qc["mode"] == "probe"
    assert qc["prompt_token_stats"]["all_accepted"]["count"] == 4
    assert qc["prompt_token_stats"]["over_32k_count"] == 0
    assert qc["splits"]["train_count"] == 2
    assert qc["splits"]["val_count"] == 2
    assert not (set(qc["splits"]["train_tasks"]) & set(qc["splits"]["val_tasks"]))
    assert qc["probe_metrics"]["trigger_checked"] == 4
    assert qc["probe_metrics"]["trigger_action_matched"] == 4
    assert qc["probe_metrics"]["stop_check_eligible"] == 4
    assert qc["probe_metrics"]["stop_check_passed"] == 4

    # Provenance SHA-256 verification succeeds cleanly, then detects tampering on output or source.
    prov_path = out_dir / "provenance.json"
    verify_provenance(prov_path)

    # Tamper output file -> must fail!
    train_path = out_dir / "sft_train.jsonl"
    orig_train = train_path.read_text(encoding="utf-8")
    train_path.write_text(orig_train + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_provenance(prov_path)
    train_path.write_text(orig_train, encoding="utf-8")
    verify_provenance(prov_path)

    # Tamper source trajectory -> must fail!
    src_traj = run_root / task_ids[0] / "trial-trajectory.jsonl"
    src_traj.write_text(src_traj.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch for source"):
        verify_provenance(prov_path)


def test_compare_actor_actions_and_disjoint_split_assertion():
    ref = {"tool_calls": [{"function": {"name": "Read", "arguments": json.dumps({"file_path": "/a/b.csv"})}}]}
    same = {"tool_calls": [{"function": {"name": "Read", "arguments": json.dumps({"file_path": "/a/b.csv"})}}]}
    diff_path = {"tool_calls": [{"function": {"name": "Read", "arguments": json.dumps({"file_path": "/a/other.csv"})}}]}
    assert compare_actor_actions(ref, "tool_calls", same, "tool_calls")["action_match"] is True
    assert compare_actor_actions(ref, "tool_calls", diff_path, "tool_calls")["action_match"] is False

    with pytest.raises(ValueError, match="overlapping tasks"):
        assert_disjoint_splits(
            [{"task_id": "calendar-dida-sync-state"}],
            [{"task_id": "calendar-dida-sync-state"}],
        )


def test_loss_mask_builder_and_mandatory_invariants():
    tok = _FakeQwen35Tokenizer()
    record = {
        "id": "trade-pnl-positions-L4-007::seq13::cov6",
        "task_id": "trade-pnl-positions-L4-007",
        "messages": [
            {"role": "user", "content": COMEM_PROMPTS["office-task-state-v2"].format(conversation="[Step 1] ok")},
            {"role": "assistant", "content": VALID_V2_SUMMARY},
        ],
    }
    examples, skipped = prepare_tokenized_dataset([record], tok, max_seq_len=4096)
    assert len(examples) == 1 and skipped == []
    ex = examples[0]
    p_len = ex["prompt_token_count"]
    assert all(lbl == -100 for lbl in ex["labels"][:p_len])
    assert all(lbl != -100 for lbl in ex["labels"][p_len:])
    assert ex["labels"][p_len:] == ex["input_ids"][p_len:]
    assert ex["labels"][-1] == tok.eos_token_id
    # Verify <think>\n\n</think>\n\n prefix was masked with -100 (NOT in supervised labels).
    supervised_text = tok.decode(ex["labels"][p_len:], skip_special_tokens=False)
    assert "<think>" not in supervised_text
    assert "<|im_start|>" not in supervised_text
    assert supervised_text.startswith("Progress\n")
    assert supervised_text.endswith("<|im_end|>")

    # Mutation 1: prompt token leaked into loss -> assertion fails.
    bad_prompt = {**ex, "labels": list(ex["labels"])}
    bad_prompt["labels"][0] = bad_prompt["input_ids"][0]
    with pytest.raises(AssertionError, match="Prompt/system/user token leaked"):
        assert_loss_mask_invariants(bad_prompt, eos_token_id=tok.eos_token_id, tokenizer=tok)

    # Mutation 2: -100 inside assistant target -> assertion fails.
    bad_target = {**ex, "labels": list(ex["labels"])}
    bad_target["labels"][p_len] = -100
    with pytest.raises(AssertionError, match="Found masked"):
        assert_loss_mask_invariants(bad_target, eos_token_id=tok.eos_token_id, tokenizer=tok)

    # Mutation 3: EOS stripped from target -> assertion fails.
    no_eos = {
        **ex,
        "input_ids": [i for i in ex["input_ids"] if i != tok.eos_token_id],
        "labels": [l for l in ex["labels"] if l != tok.eos_token_id],
        "attention_mask": [1] * sum(1 for i in ex["input_ids"] if i != tok.eos_token_id),
    }
    no_eos["prompt_token_count"] = sum(1 for i in ex["input_ids"][:p_len] if i != tok.eos_token_id)
    with pytest.raises(AssertionError, match="EOS token"):
        assert_loss_mask_invariants(no_eos, eos_token_id=tok.eos_token_id, tokenizer=tok)

    # Overlong example fails closed instead of truncating target/EOS.
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        build_supervised_example(record, tok, max_seq_len=10)
    kept, skipped_ids = prepare_tokenized_dataset([record], tok, max_seq_len=10, skip_overlong=True)
    assert kept == [] and skipped_ids == [record["id"]]

    # Embedded EOS inside assistant target -> assertion fails.
    embedded_eos = {
        **ex,
        "input_ids": ex["input_ids"][:p_len] + [tok.eos_token_id] + ex["input_ids"][p_len:],
        "labels": ex["labels"][:p_len] + [tok.eos_token_id] + ex["labels"][p_len:],
        "attention_mask": ex["attention_mask"] + [1],
    }
    with pytest.raises(AssertionError, match="Embedded EOS token"):
        assert_loss_mask_invariants(embedded_eos, eos_token_id=tok.eos_token_id, tokenizer=tok)


def test_hard_rule_filter_rejects_raw_leaks_bare_headings_bullet_tuples_and_imperatives():
    word_counter = lambda s: len(s.split())

    # Raw </think> caught even when sanitized summary is clean.
    ok, reasons, _ = validate_summary_hard_rules(
        VALID_V2_SUMMARY,
        raw_summary=VALID_V2_SUMMARY + "\n</think>",
        finish_reason="stop",
        token_counter=word_counter,
    )
    assert not ok and "contains_think_tag" in reasons

    # Reserved chat tokens (<|im_end|>, <|im_start|>) rejected.
    ok, reasons, _ = validate_summary_hard_rules(
        VALID_V2_SUMMARY.replace("120 entries", "120 <|im_end|> entries"),
        finish_reason="stop",
        token_counter=word_counter,
    )
    assert not ok and "contains_reserved_chat_token" in reasons

    # Bare 5 headings with 0 bullets rejected.
    bare = "Progress\n\nArtifacts\n\nVerified checks\n\nOpen discrepancies\n\nActive constraints"
    ok, reasons, _ = validate_summary_hard_rules(bare, finish_reason="stop", token_counter=word_counter)
    assert not ok and any(r.startswith("empty_sections:") for r in reasons)

    # Bullet-wrapped tuple dump rejected.
    bullet_tuples = (
        "Progress\n- ('r1', 10)\n- ('r2', 20)\n- ('r3', 30)\n- ('r4', 40)\n\n"
        "Artifacts\n- a.xlsx\n\nVerified checks\n- None.\n\nOpen discrepancies\n- None.\n\nActive constraints\n- None."
    )
    ok, reasons, _ = validate_summary_hard_rules(bullet_tuples, finish_reason="stop", token_counter=word_counter)
    assert not ok and "raw_table_or_tuple_dump" in reasons

    # Imperative next-step bullet (including bold-wrapped `- **Run** ...`) rejected.
    for imp_line in (
        "- Run the verification script on output/reconciled.xlsx.",
        "- **Run** the verification script on output/reconciled.xlsx.",
    ):
        imperative = VALID_V2_SUMMARY.replace(
            "- Parsed 3 source ledgers and reconciled 120 entries.",
            imp_line,
        )
        ok, reasons, _ = validate_summary_hard_rules(imperative, finish_reason="stop", token_counter=word_counter)
        assert not ok and "contains_future_suggestion" in reasons

    # Bullet-wrapped 3-column CSV dump (>=5 consecutive lines) rejected.
    csv_dump = (
        "Progress\n- a,1,100\n- b,2,200\n- c,3,300\n- d,4,400\n- e,5,500\n\n"
        "Artifacts\n- a.csv\n\nVerified checks\n- None.\n\nOpen discrepancies\n- None.\n\nActive constraints\n- None."
    )
    ok, reasons, _ = validate_summary_hard_rules(csv_dump, finish_reason="stop", token_counter=word_counter)
    assert not ok and "raw_table_or_tuple_dump" in reasons


def test_multi_boundary_unchanged_summary_attributes_earlier_committed_boundary(tmp_path):
    """If one request confirms 2 boundaries and boundary 2 returns identical summary (rejected by
    OfficeCoMemCore as unchanged_summary), the emitted SFT sample must attribute boundary 1's
    prompt and target_covered_turns=2, NOT boundary 2."""
    trial_dir = tmp_path / "trade-pnl-positions-L4-007"
    trial_dir.mkdir()
    tools = [{
        "type": "function",
        "function": {
            "name": "Bash",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            "strict": True,
        },
    }]
    schema_hash = _canonical_tools_hash(tools)
    (trial_dir / "tools-schema.json").write_text(
        json.dumps({"tools_schema_hash": schema_hash, "tools": tools}), encoding="utf-8",
    )
    (trial_dir / "report.json").write_text(json.dumps({
        "task_id": "trade-pnl-positions-L4-007",
        "normal_termination": True,
        "scores": [{"reward": 0.95}],
        "strict_audit": {"all_strict": True},
        "docker": {"cleanup_passed": True},
    }), encoding="utf-8")

    # Request 1 presents turns 1..6 all at once (pending), Request 2 repeats turns 1..6
    # confirming all 6 turns in ONE observe() call -> crosses step_k=2 boundaries at target_cover=2 AND target_cover=4!
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(1, 7):
        msgs = msgs + _tool_turn(i, f"unique-output-{i}")
    events = [
        {
            "event": "actor_step",
            "task_id": "trade-pnl-positions-L4-007",
            "sequence": 1,
            "tools_schema_hash": schema_hash,
            "finish_reason": "tool_calls",
            "original_messages": msgs,
            "projected_messages": msgs,
            "assistant_message": {"role": "assistant", "content": "step 1"},
        },
        {
            "event": "actor_step",
            "task_id": "trade-pnl-positions-L4-007",
            "sequence": 2,
            "tools_schema_hash": schema_hash,
            "finish_reason": "stop",
            "original_messages": msgs,
            "projected_messages": msgs,
            "assistant_message": {"role": "assistant", "content": "done"},
        },
    ]
    (trial_dir / "trial-trajectory.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8",
    )
    bundle = load_trial_bundle(trial_dir)
    seen_prompts: list[str] = []

    def identical_teacher(student_prompt, boundary_seq, prompt_hash, attempt, prev_reasons):
        seen_prompts.append(student_prompt)
        # Return identical valid summary for BOTH boundary 1 (cov=2) and boundary 2 (cov=4).
        return {"summary": VALID_V2_SUMMARY, "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 30}

    accepted, records = extract_boundaries_for_trial(
        bundle,
        teacher_fn=identical_teacher,
        token_counter=lambda s: len(s.split()),
        cache=CandidateCache(None),
        step_k=2,
        max_retries_on_filter=0,
    )
    assert len(seen_prompts) == 2
    assert len(records) == 2
    assert records[0]["target_covered_turns"] == 2 and records[0]["committed"] is True
    assert records[1]["target_covered_turns"] == 4 and records[1]["committed"] is False
    assert records[1]["filter_reasons"] == ["unchanged_summary"]
    assert len(accepted) == 1
    assert accepted[0]["covered_turns"] == 2
    # Must contain boundary 1's prompt (only turns 1..2), NOT boundary 2's prompt (turns 1..4)!
    assert "unique-output-2" in accepted[0]["messages"][0]["content"]
    assert "unique-output-4" not in accepted[0]["messages"][0]["content"]


def test_candidate_cache_fingerprint_isolation_and_truncated_tail_recovery(tmp_path):
    cache_path = tmp_path / "cache.jsonl"
    fp_a = _teacher_fingerprint("model-a", teacher_temperature=0.2)
    fp_b = _teacher_fingerprint("model-b", teacher_temperature=0.2)
    assert fp_a != fp_b

    k_a = CandidateCache.make_key("abcd1234", 13, fp_a, "hash1")
    k_b = CandidateCache.make_key("abcd1234", 13, fp_b, "hash1")
    assert k_a != k_b

    cache = CandidateCache(cache_path)
    cache.put(k_a, {"summary": "from model-a", "finish_reason": "stop"})
    # Simulate crash leaving a truncated trailing JSONL line.
    with cache_path.open("a", encoding="utf-8") as stream:
        stream.write('{"cache_key": "partial-truncated-line')

    recovered = CandidateCache(cache_path)
    assert recovered.truncated_lines_skipped == 1
    assert recovered.get(k_a)["summary"] == "from model-a"
    assert recovered.get(k_b) is None
    # Appending after crash recovery must stay valid JSONL on subsequent reload.
    recovered.put(k_b, {"summary": "from model-b", "finish_reason": "stop"})
    reopened = CandidateCache(cache_path)
    assert reopened.truncated_lines_skipped == 0
    assert reopened.get(k_a)["summary"] == "from model-a"
    assert reopened.get(k_b)["summary"] == "from model-b"


def test_probe_bash_command_comparison_and_missing_tools_fail_closed(tmp_path):
    bash_a = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "python script_a.py"})}}]}
    bash_b = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "python script_b.py"})}}]}
    bash_rm = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "rm -rf output/"})}}]}
    bash_v1 = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "python verify.py output.xlsx"})}}]}
    bash_v2 = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "python verify.py unrelated.xlsx"})}}]}
    bash_cp1 = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "cp a.txt b.txt"})}}]}
    bash_cp2 = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({"command": "cp b.txt a.txt"})}}]}
    assert compare_actor_actions(bash_a, "tool_calls", bash_a, "tool_calls")["action_match"] is True
    assert compare_actor_actions(bash_a, "tool_calls", bash_b, "tool_calls")["action_match"] is False
    assert compare_actor_actions(bash_a, "tool_calls", bash_rm, "tool_calls")["action_match"] is False
    assert compare_actor_actions(bash_v1, "tool_calls", bash_v2, "tool_calls")["action_match"] is False
    assert compare_actor_actions(bash_cp1, "tool_calls", bash_cp2, "tool_calls")["action_match"] is False

    # Inline Python heredocs (with expressions like p.slide_width/p.slide_height, s.shapes, .//p:cNvPr)
    # must not create spurious path mismatches when running the same build script & output file.
    heredoc_ref = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({
        "command": (
            "cd /workspace && python3 /tmp/build.py && python3 - <<'EOF'\n"
            "from pptx import Presentation\n"
            "p = Presentation('output/board.pptx')\n"
            "print(p.slide_width/p.slide_height, len(s.shapes), './/p:cNvPr')\n"
            "EOF\nls -lh output/board.pptx"
        )
    })}}]}
    heredoc_pred = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({
        "command": (
            "cd /workspace && python3 /tmp/build.py && ls -lh output/board.pptx && python3 - <<'EOF'\n"
            "print('ok')\n"
            "EOF"
        )
    })}}]}
    assert compare_actor_actions(heredoc_ref, "tool_calls", heredoc_pred, "tool_calls")["action_match"] is True

    # Swapped deliverable file path INSIDE heredoc must still fail comparison.
    heredoc_swapped = {"tool_calls": [{"function": {"name": "Bash", "arguments": json.dumps({
        "command": (
            "cd /workspace && python3 /tmp/build.py && python3 - <<'EOF'\n"
            "from pptx import Presentation\n"
            "p = Presentation('output/other_board.pptx')\n"
            "EOF"
        )
    })}}]}
    assert compare_actor_actions(heredoc_ref, "tool_calls", heredoc_swapped, "tool_calls")["action_match"] is False

    # Multiplicity mismatch (1 Bash call vs 2 Bash calls).
    two_bash = {"tool_calls": bash_a["tool_calls"] * 2}
    assert compare_actor_actions(bash_a, "tool_calls", two_bash, "tool_calls")["action_match"] is False

    # Missing tools-schema.json in --mode probe fails closed.
    trial_dir = _write_synthetic_trial(tmp_path, "calendar-dida-sync-state", num_tool_turns=14)
    (trial_dir / "tools-schema.json").unlink()
    bundle = load_trial_bundle(trial_dir)
    with pytest.raises(ValueError, match="tools-schema.json is required for --mode probe"):
        extract_boundaries_for_trial(
            bundle,
            teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
            token_counter=lambda s: len(s.split()),
            cache=CandidateCache(None),
            mode="probe",
            actor_probe_fn=lambda _m, _t: ({"role": "assistant", "content": "ok"}, "stop"),
        )


def test_training_provenance_fails_closed_when_missing_or_unbound(tmp_path):
    train_file = tmp_path / "sft_train.jsonl"
    train_file.write_text(
        json.dumps({
            "id": "x",
            "task_id": "calendar-dida-sync-state",
            "source_trajectory_sha256": "0" * 64,
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": VALID_V2_SUMMARY}],
        }) + "\n",
        encoding="utf-8",
    )
    # Missing provenance.json fails closed unless no_verify_provenance=True.
    with pytest.raises(FileNotFoundError, match="Required provenance.json not found"):
        resolve_provenance_path(train_file)
    assert resolve_provenance_path(train_file, no_verify_provenance=True) is None

    # Build a valid provenance manifest, then inject an unbound source_trajectory_sha256 row.
    run_root = tmp_path / "runs"
    _write_synthetic_trial(run_root, "calendar-dida-sync-state", num_tool_turns=14)
    _write_synthetic_trial(run_root, "trade-pnl-positions-L4-007", num_tool_turns=14)
    out_dir = tmp_path / "out"
    build_sft_dataset(
        run_dirs=[run_root],
        output_dir=out_dir,
        teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
        token_counter=lambda s: len(s.split()),
        tokenizer_source="test:word",
        val_task_count=1,
    )
    train_rows = load_sft_jsonl(out_dir / "sft_train.jsonl")
    val_rows = load_sft_jsonl(out_dir / "sft_val.jsonl")
    verify_training_provenance(
        out_dir / "provenance.json",
        train_file=out_dir / "sft_train.jsonl",
        val_file=out_dir / "sft_val.jsonl",
        train_records=train_rows,
        val_records=val_rows,
    )
    tampered_row = [{**train_rows[0], "source_trajectory_sha256": "f" * 64}]
    with pytest.raises(ValueError, match="Unbound train record"):
        verify_training_provenance(
            out_dir / "provenance.json",
            train_file=out_dir / "sft_train.jsonl",
            val_file=out_dir / "sft_val.jsonl",
            train_records=tampered_row,
            val_records=val_rows,
        )


def test_shifted_supervised_window_lora_scope_and_use_cache_helpers():
    import math
    import re
    from types import SimpleNamespace

    # Verify shifted_supervised_window matches full-sequence shifted cross-entropy mathematically.
    seq_len, prompt_len, vocab = 12, 7, 5
    logits_to_keep, full_start, target_start = shifted_supervised_window(seq_len, prompt_len)
    n_sup = seq_len - prompt_len
    assert (logits_to_keep, full_start, target_start) == (6, 6, 7)

    # Synthetic deterministic logits [seq_len, vocab] and labels [-100]*prompt_len + targets.
    full_logits = [[(t * 0.3 + v * 0.7) % 2.1 for v in range(vocab)] for t in range(seq_len)]
    targets = [1, 3, 0, 4, 2]
    labels = [-100] * prompt_len + targets

    def ce_row(row: list[float], tgt: int) -> float:
        m = max(row)
        lse = m + math.log(sum(math.exp(x - m) for x in row))
        return -(row[tgt] - lse)

    # Full-sequence shifted CE over all positions where label != -100:
    full_losses = [
        ce_row(full_logits[t], labels[t + 1])
        for t in range(seq_len - 1)
        if labels[t + 1] != -100
    ]
    # Kept-window CE using logits[-logits_to_keep:][:-1] vs labels[target_start:]:
    kept_logits = full_logits[-logits_to_keep:]
    kept_losses = [
        ce_row(kept_logits[i], labels[target_start + i])
        for i in range(n_sup)
    ]
    assert len(full_losses) == len(kept_losses) == n_sup
    assert math.isclose(sum(full_losses) / n_sup, sum(kept_losses) / n_sup, rel_tol=1e-12, abs_tol=1e-12)

    # Verify LoRA target scoping regex matches language_model.layers.* ONLY (never visual or mtp).
    class _FakeQwen35Model:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True))

        def named_modules(self):
            return [
                ("model.language_model.layers.3.self_attn.q_proj", None),
                ("model.language_model.layers.0.mlp.gate_proj", None),
                ("model.visual.blocks.0.attn.qkv", None),
                ("mtp.layers.0.self_attn.q_proj", None),
            ]

    fake_model = _FakeQwen35Model()
    pattern = select_lora_target_modules(fake_model, ("q_proj",))
    assert pattern == LANGUAGE_MODEL_LORA_REGEX
    assert re.search(pattern, "model.language_model.layers.3.self_attn.q_proj")
    assert re.search(pattern, "model.language_model.layers.0.mlp.gate_proj")
    assert not re.search(pattern, "model.visual.blocks.0.attn.qkv")
    assert not re.search(pattern, "mtp.layers.0.self_attn.q_proj")

    _set_use_cache(fake_model, False)
    assert fake_model.config.use_cache is False
    assert fake_model.config.text_config.use_cache is False
    _set_use_cache(fake_model, True)
    assert fake_model.config.use_cache is True
    assert fake_model.config.text_config.use_cache is True


def test_jsonl_readers_handle_unicode_line_separators_and_require_schema_hash(tmp_path):
    # U+2028 / U+2029 inside JSON string literals must NOT split JSONL lines.
    trial_dir = _write_synthetic_trial(tmp_path, "calendar-dida-sync-state", num_tool_turns=3)
    traj_path = trial_dir / "trial-trajectory.jsonl"
    raw = traj_path.read_text(encoding="utf-8").replace("result-001", "line1\u2028line2\u2029end")
    traj_path.write_text(raw, encoding="utf-8")
    bundle = load_trial_bundle(trial_dir)
    assert len(bundle["actor_steps"]) == 3
    assert "line1\u2028line2\u2029end" in json.dumps(bundle["actor_steps"][0], ensure_ascii=False)

    # SFT JSONL reader also handles U+2028 and computes exact byte SHA-256.
    sft_path = tmp_path / "u2028.jsonl"
    sft_path.write_text(
        json.dumps(
            {
                "id": "u1",
                "task_id": "calendar-dida-sync-state",
                "messages": [
                    {"role": "user", "content": "doc\u2028sep"},
                    {"role": "assistant", "content": VALID_V2_SUMMARY},
                ],
            },
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    rows, digest = load_sft_jsonl_with_sha256(sft_path)
    assert len(rows) == 1 and digest == sha256_file(sft_path)

    # Missing tools_schema_hash on an actor_step fails closed when tools-schema.json exists.
    events = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").split("\n") if ln.strip()]
    events[0].pop("tools_schema_hash")
    traj_path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    with pytest.raises(ValueError, match="tools_schema_hash mismatch"):
        load_trial_bundle(trial_dir)


def test_probe_stop_check_does_not_misattribute_or_drop_earlier_sample(tmp_path):
    """When boundary 1 passes trigger check, boundary 2 fails trigger check under filter_by_probe=True,
    and t_end fails stop_check, boundary 1 must NOT be blamed or popped."""
    trial_dir = _write_synthetic_trial(tmp_path, "trade-pnl-positions-L4-007", num_tool_turns=20)
    bundle = load_trial_bundle(trial_dir)
    probe_calls = 0

    def selective_actor_probe(projected_messages, tools):
        nonlocal probe_calls
        probe_calls += 1
        if probe_calls == 1:
            # Boundary 1 (seq 13): matches reference `echo next-13`.
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "p1",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": json.dumps({"command": "echo next-13"})},
                }],
            }, "tool_calls"
        # Boundary 2 (seq 19): wrong command -> fails trigger check and is dropped from accepted_samples.
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "p2",
                "type": "function",
                "function": {"name": "Bash", "arguments": json.dumps({"command": "rm -rf /tmp/wrong"})},
            }],
        }, "tool_calls"

    accepted, _ = extract_boundaries_for_trial(
        bundle,
        teacher_fn=lambda _p, seq, *_: {
            "summary": VALID_V2_SUMMARY.replace("120 entries", f"entries seq {seq}"),
            "finish_reason": "stop",
        },
        token_counter=lambda s: len(s.split()),
        cache=CandidateCache(None),
        step_k=6,
        mode="probe",
        filter_by_probe=True,
        actor_probe_fn=selective_actor_probe,
    )
    # Boundary 1 must remain accepted and have NO stop_check attached (since boundary 2 was active at t_end).
    assert len(accepted) == 1
    assert accepted[0]["boundary_seq"] == 13
    assert "stop_check" not in (accepted[0].get("probe") or {})
    assert probe_calls == 2  # stop_check was NOT run on boundary 1


def test_compute_supervised_loss_direct_paths_and_refusal(monkeypatch):
    """Exercise compute_supervised_loss() directly for logits_to_keep, backbone+lm_head, and fail-closed refusal."""
    import sys
    from types import ModuleType, SimpleNamespace

    class _FakeTensor:
        def __init__(self, data):
            self.data = data

        @property
        def shape(self):
            if isinstance(self.data[0], list) and isinstance(self.data[0][0], list):
                return (len(self.data), len(self.data[0]), len(self.data[0][0]))
            return (len(self.data), len(self.data[0]))

        def size(self, dim):
            return self.shape[dim]

        def __getitem__(self, item):
            b, s, *rest = item
            sliced = self.data[0][s]
            return _FakeTensor([sliced])

        def reshape(self, *shape):
            if len(shape) == 2:
                return _FakeTensor([row for row in self.data[0]])
            return _FakeTensor(list(self.data[0]))

        def float(self):
            return self

    ce_calls: list[tuple[Any, Any]] = []

    fake_f = ModuleType("torch.nn.functional")
    def _fake_ce(logits, targets, reduction="mean"):
        ce_calls.append((logits.data, targets.data))
        return 0.5
    fake_f.cross_entropy = _fake_ce
    fake_nn = ModuleType("torch.nn")
    fake_nn.functional = fake_f
    fake_torch = ModuleType("torch")
    fake_torch.nn = fake_nn
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)

    seq_len, prompt_len, vocab = 8, 5, 4
    full_logits_rows = [[float(t * 10 + v) for v in range(vocab)] for t in range(seq_len)]
    input_ids = _FakeTensor([list(range(seq_len))])
    attention_mask = _FakeTensor([[1] * seq_len])
    labels = _FakeTensor([[-100] * prompt_len + [1, 2, 3]])

    # Path 1: logits_to_keep honored -> returns exact n_sup rows [4, 5, 6] paired with targets [1, 2, 3].
    class _KeepModel:
        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            return SimpleNamespace(logits=_FakeTensor([full_logits_rows[-logits_to_keep:]]))
        def __call__(self, *a, **kw):
            return self.forward(*a, **kw)

    loss, shift_logits = compute_supervised_loss(
        _KeepModel(), input_ids=input_ids, attention_mask=attention_mask, labels=labels, prompt_len=prompt_len,
    )
    assert loss == 0.5
    assert shift_logits.shape == (1, 3, vocab)
    assert ce_calls[-1] == (full_logits_rows[4:7], [1, 2, 3])

    # Path 2: model ignores logits_to_keep -> MUST fail closed instead of accepting full logits.
    class _IgnoringKeepModel:
        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            return SimpleNamespace(logits=_FakeTensor([full_logits_rows]))
        def __call__(self, *a, **kw):
            return self.forward(*a, **kw)

    with pytest.raises(RuntimeError, match="ignored logits_to_keep"):
        compute_supervised_loss(
            _IgnoringKeepModel(), input_ids=input_ids, attention_mask=attention_mask, labels=labels, prompt_len=prompt_len,
        )

    # Path 3: no logits_to_keep, uses (backbone, lm_head) slice ONLY on [prompt_len-1 : seq_len-1].
    lm_head_seen_lengths: list[int] = []

    class _BackboneModel:
        def model(self, input_ids, attention_mask, use_cache=False):
            return SimpleNamespace(last_hidden_state=_FakeTensor([full_logits_rows]))

        def get_output_embeddings(self):
            def _lm_head(hidden):
                lm_head_seen_lengths.append(hidden.shape[1])
                return hidden
            return _lm_head

        def forward(self, input_ids, attention_mask):
            raise AssertionError("Full-sequence forward must not be called")

    loss_b, shift_b = compute_supervised_loss(
        _BackboneModel(), input_ids=input_ids, attention_mask=attention_mask, labels=labels, prompt_len=prompt_len,
    )
    assert loss_b == 0.5
    assert lm_head_seen_lengths == [3]
    assert ce_calls[-1] == (full_logits_rows[4:7], [1, 2, 3])

    # Path 4: neither logits_to_keep nor backbone/lm_head -> fails closed (never full forward).
    class _UnsupportedModel:
        def forward(self, input_ids, attention_mask):
            raise AssertionError("Full-sequence forward must not be called")

    with pytest.raises(RuntimeError, match="refusing to materialize full-sequence vocab logits"):
        compute_supervised_loss(
            _UnsupportedModel(), input_ids=input_ids, attention_mask=attention_mask, labels=labels, prompt_len=prompt_len,
        )


def test_require_actor_model_filters_mismatched_and_records_skip_reasons(tmp_path):
    run_root = tmp_path / "stage1-mixed"
    _write_synthetic_trial(
        run_root, "trade-pnl-positions-L4-007", num_tool_turns=14, reward=0.95, actor_model="deepseek-v4.1-flash",
    )
    _write_synthetic_trial(
        run_root, "calendar-dida-sync-state", num_tool_turns=14, reward=0.95, actor_model="deepseek-chat",
    )
    _write_synthetic_trial(
        run_root, "channel-period-compare-L4-017", num_tool_turns=14, reward=0.95, actor_model=None,
    )

    ok_match, reasons_match = is_admitted_stage1_trial(
        "trade-pnl-positions-L4-007",
        {
            "normal_termination": True,
            "strict_audit": {"all_strict": True},
            "docker": {"cleanup_passed": True},
            "scores": [{"reward": 0.95}],
            "actor_model": "deepseek-v4.1-flash",
        },
        require_actor_model="deepseek-v4.1-flash",
    )
    assert ok_match and reasons_match == []

    ok_mismatch, reasons_mismatch = is_admitted_stage1_trial(
        "calendar-dida-sync-state",
        {
            "normal_termination": True,
            "strict_audit": {"all_strict": True},
            "docker": {"cleanup_passed": True},
            "scores": [{"reward": 0.95}],
            "actor_model": "deepseek-chat",
        },
        require_actor_model="deepseek-v4.1-flash",
    )
    assert not ok_mismatch
    assert "actor_model_mismatch:deepseek-chat!=deepseek-v4.1-flash" in reasons_mismatch

    out_dir = tmp_path / "sft-v2-out"
    res = build_sft_dataset(
        run_dirs=[run_root],
        output_dir=out_dir,
        teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
        token_counter=lambda s: len(s.split()),
        tokenizer_source="test:word",
        require_actor_model="deepseek-v4.1-flash",
        val_task_count=0,
    )
    qc = res["qc"]
    assert qc["source_trials"]["discovered"] == 3
    assert qc["source_trials"]["admitted"] == 1
    assert qc["source_trials"]["active"] == 1
    assert qc["source_trials"]["require_actor_model"] == "deepseek-v4.1-flash"
    skipped_by_task = {item["task_id"]: item["reasons"] for item in qc["source_trials"]["skipped"]}
    assert set(skipped_by_task.keys()) == {"calendar-dida-sync-state", "channel-period-compare-L4-017"}
    assert any("actor_model_mismatch:deepseek-chat!=deepseek-v4.1-flash" in r for r in skipped_by_task["calendar-dida-sync-state"])
    assert any("actor_model_mismatch:missing!=deepseek-v4.1-flash" in r for r in skipped_by_task["channel-period-compare-L4-017"])
    assert qc["splits"]["train_tasks"] == ["trade-pnl-positions-L4-007"]

    # If ALL trials fail require_actor_model, fail closed with clear error.
    with pytest.raises(ValueError, match="actor_model='other-model'"):
        build_sft_dataset(
            run_dirs=[run_root],
            output_dir=tmp_path / "sft-empty",
            teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
            token_counter=lambda s: len(s.split()),
            tokenizer_source="test:word",
            require_actor_model="other-model",
        )


def test_teacher_candidates_ranking_probe_selection_and_resumable_cache(tmp_path):
    """Multi-candidate generation picks the best candidate by: probe/stop pass > higher adapted_score > shorter > lower idx."""
    trial_dir = _write_synthetic_trial(tmp_path / "runs", "trade-pnl-positions-L4-007", num_tool_turns=15)
    bundle = load_trial_bundle(trial_dir)
    cache_path = tmp_path / "multi_cache.jsonl"
    cache = CandidateCache(cache_path)

    # Candidate 0: valid, shorter, passes trigger, FAILS stop check (mentions unresolved discrepancy).
    cand0_summary = VALID_V2_SUMMARY.replace("- None.", "- Pending audit on ledger sheet.")
    # Candidate 1: valid, slightly longer, passes trigger AND PASSES stop check.
    cand1_summary = VALID_V2_SUMMARY.replace(
        "reconciled 120 entries.",
        "reconciled 120 entries across Q1 Q2 Q3 ledgers with exact row totals.",
    )
    # Candidate 2: valid, passes trigger AND PASSES stop check, AND is shorter than candidate 1 -> MUST WIN!
    cand2_summary = VALID_V2_SUMMARY.replace("120 entries", "120 rows")

    teacher_calls: list[int] = []

    def multi_teacher(student_prompt, boundary_seq, prompt_hash, attempt, prev_reasons, *, candidate_idx=0):
        teacher_calls.append(candidate_idx)
        by_idx = {0: cand0_summary, 1: cand1_summary, 2: cand2_summary}
        return {"summary": by_idx[candidate_idx], "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 40}

    probe_calls = 0

    def selective_probe(projected_messages, tools):
        nonlocal probe_calls
        probe_calls += 1
        summary_msg = projected_messages[2]["content"]
        # At t_end (len >= 21): fail stop for cand0, pass stop for cand1 & cand2.
        if len(projected_messages) >= 21:
            if "Pending audit" in summary_msg:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "loop",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": json.dumps({"command": "echo recheck"})},
                    }],
                }, "tool_calls"
            return {"role": "assistant", "content": "All deliverables verified."}, "stop"
        # At trigger step 13: all candidates match reference `echo next-13`.
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "t1",
                "type": "function",
                "function": {"name": "Bash", "arguments": json.dumps({"command": "echo next-13"})},
            }],
        }, "tool_calls"

    accepted, records = extract_boundaries_for_trial(
        bundle,
        teacher_fn=multi_teacher,
        token_counter=lambda s: len(s.split()),
        cache=cache,
        step_k=6,
        teacher_candidates=3,
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        actor_probe_fn=selective_probe,
    )
    assert sorted(teacher_calls) == [0, 1, 2]
    # 3 distinct candidates x (1 trigger + 1 stop) = 6 probe calls, ZERO duplicate re-probing of winner!
    assert probe_calls == 6
    assert len(accepted) == 1
    assert accepted[0]["messages"][1]["content"] == cand2_summary
    assert records[0]["selected_candidate_idx"] == 2
    assert records[0]["candidates_evaluated"] == 3
    assert records[0]["candidates_passed_hard_rules"] == 3
    assert records[0]["probe"]["stop_check"]["passed"] is True
    assert records[0]["probe"]["adapted_score"] == 10.0

    # Reload cache from disk -> ZERO new teacher calls, identical winning sample!
    calls_before = len(teacher_calls)
    reloaded = CandidateCache(cache_path)
    accepted_2, _ = extract_boundaries_for_trial(
        bundle,
        teacher_fn=multi_teacher,
        token_counter=lambda s: len(s.split()),
        cache=reloaded,
        step_k=6,
        teacher_candidates=3,
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        actor_probe_fn=selective_probe,
    )
    assert len(teacher_calls) == calls_before
    assert accepted_2 == accepted


def test_min_probe_adapted_score_and_hard_stop_check_filtering(tmp_path):
    """min_probe_adapted_score admits partial-match triggers (>= threshold) while keeping stop_check mandatory."""
    # Verify evaluate_probe_trigger + probe_trigger_passes on equivalent-ish Bash command.
    ref_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "r1",
            "type": "function",
            "function": {"name": "Bash", "arguments": json.dumps({"command": "python3 run.py output/report.csv"})},
        }],
    }
    # Slight flag difference: binary action_match=False, adapted_score > 6.0 (same cmd & path!).
    near_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "p1",
            "type": "function",
            "function": {"name": "Bash", "arguments": json.dumps({"command": "python3 -u run.py ./output/report.csv"})},
        }],
    }
    wrong_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "p2",
            "type": "function",
            "function": {"name": "Bash", "arguments": json.dumps({"command": "rm -rf other.xlsx"})},
        }],
    }
    near_cmp = evaluate_probe_trigger(ref_msg, "tool_calls", near_msg, "tool_calls")
    wrong_cmp = evaluate_probe_trigger(ref_msg, "tool_calls", wrong_msg, "tool_calls")
    assert near_cmp["action_match"] is False
    assert near_cmp["adapted_score"] >= 6.0
    assert wrong_cmp["adapted_score"] < 6.0
    # Default (min_probe_adapted_score=None) remains strict binary match (backward compatible).
    assert probe_trigger_passes(near_cmp, min_probe_adapted_score=None) is False
    # With threshold 6.0, near match passes while wrong action still fails.
    assert probe_trigger_passes(near_cmp, min_probe_adapted_score=6.0) is True
    assert probe_trigger_passes(wrong_cmp, min_probe_adapted_score=6.0) is False

    # End-to-end: trigger passes via adapted_score >= 6.0, stop_check FAILS -> MUST be dropped!
    trial_dir = _write_synthetic_trial(tmp_path / "runs", "channel-period-compare-L4-017", num_tool_turns=15)
    # Replace step 13 reference command with a path-bearing command so near_msg gets adapted_score >= 6.0.
    traj_path = trial_dir / "trial-trajectory.jsonl"
    events = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    events[12]["assistant_message"] = ref_msg
    traj_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    bundle = load_trial_bundle(trial_dir)

    def near_trigger_bad_stop(projected_messages, tools):
        if len(projected_messages) >= 21:
            return wrong_msg, "tool_calls"  # fails stop_check!
        return near_msg, "tool_calls"

    def near_trigger_good_stop(projected_messages, tools):
        if len(projected_messages) >= 21:
            return {"role": "assistant", "content": "Done."}, "stop"
        return near_msg, "tool_calls"

    acc_bad_stop, rec_bad_stop = extract_boundaries_for_trial(
        bundle,
        teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
        token_counter=lambda s: len(s.split()),
        cache=CandidateCache(None),
        step_k=6,
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        actor_probe_fn=near_trigger_bad_stop,
    )
    assert acc_bad_stop == []
    assert rec_bad_stop[0]["probe"]["trigger_passed"] is True
    assert rec_bad_stop[0]["probe"]["adapted_score"] >= 6.0
    assert rec_bad_stop[0]["probe"]["stop_check"]["passed"] is False

    acc_good_stop, rec_good_stop = extract_boundaries_for_trial(
        bundle,
        teacher_fn=lambda *_: {"summary": VALID_V2_SUMMARY, "finish_reason": "stop"},
        token_counter=lambda s: len(s.split()),
        cache=CandidateCache(None),
        step_k=6,
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        actor_probe_fn=near_trigger_good_stop,
    )
    assert len(acc_good_stop) == 1
    assert rec_good_stop[0]["probe"]["trigger_passed"] is True
    assert rec_good_stop[0]["probe"]["stop_check"]["passed"] is True


def test_length_tightening_retry_feedback_and_student_prompt_invariance(tmp_path):
    """Tightened max_summary_tokens instructs teacher concisely while keeping saved student prompt byte-identical."""
    base_student = OFFICE_TASK_STATE_V2_PROMPT.format(conversation="[Step 1] ok")
    # Default 1500 at attempt 0 returns byte-identical prompt.
    assert _build_effective_teacher_prompt(base_student, 0, None, max_summary_tokens=1500) == base_student
    # Tightened <1500 at attempt 0 appends teacher-only conciseness guidance.
    tight_p0 = _build_effective_teacher_prompt(base_student, 0, None, max_summary_tokens=1100)
    assert tight_p0.startswith(base_student)
    assert "1100 tokens" in tight_p0
    assert "Open discrepancies" in tight_p0
    # Retry prompt mentions exact token cap, paths, config/rule values, verified checks, and Open discrepancies: None.
    retry_p1 = _build_effective_teacher_prompt(
        base_student, 1, ["summary_too_long:1250>1100"], max_summary_tokens=1100,
    )
    assert "1100 tokens" in retry_p1
    assert "exact file paths" in retry_p1
    assert "config/rule values" in retry_p1
    assert "verified checks" in retry_p1
    assert "`- None.` under Open discrepancies" in retry_p1

    # Verify make_teacher_callable forwards tightened prompt & candidate temperature variation while saved X_t is untouched.
    sent_bodies: list[dict[str, Any]] = []

    class _FakeClient:
        def complete(self, body: dict[str, Any]) -> dict[str, Any]:
            sent_bodies.append(body)
            summary = (
                VALID_V2_SUMMARY + (" extra" * 80)
                if len(sent_bodies) == 1
                else VALID_V2_SUMMARY
            )
            return {
                "choices": [{"message": {"content": summary}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                "_latency_ms": 10,
            }

    trial_dir = _write_synthetic_trial(tmp_path / "runs", "trade-pnl-positions-L4-007", num_tool_turns=14)
    bundle = load_trial_bundle(trial_dir)
    teacher_fn = make_teacher_callable(
        _FakeClient(),  # type: ignore[arg-type]
        temperature=0.2,
        max_summary_tokens=80,
    )
    accepted, records = extract_boundaries_for_trial(
        bundle,
        teacher_fn=teacher_fn,
        token_counter=lambda s: len(s.split()),
        cache=CandidateCache(None),
        step_k=6,
        max_summary_tokens=80,
        max_retries_on_filter=1,
    )
    assert len(sent_bodies) == 2
    assert "Conciseness note:" in sent_bodies[0]["messages"][0]["content"]
    assert "Correction notice:" in sent_bodies[1]["messages"][0]["content"]
    assert "80 tokens" in sent_bodies[1]["messages"][0]["content"]
    assert len(accepted) == 1
    # Saved student input X_t MUST NOT contain teacher-only notes!
    saved_user_prompt = accepted[0]["messages"][0]["content"]
    assert "Conciseness note:" not in saved_user_prompt
    assert "Correction notice:" not in saved_user_prompt
    assert saved_user_prompt.startswith(OFFICE_TASK_STATE_V2_PROMPT.split("{conversation}")[0])
    assert records[0]["attempts"][0]["passed"] is False
    assert records[0]["attempts"][1]["passed"] is True


def test_workers_concurrent_execution_matches_serial_and_preserves_cache_and_env(tmp_path, monkeypatch):
    import threading
    import time

    sentinel_traj = tmp_path / "should-not-exist-parallel.jsonl"
    monkeypatch.setenv("WB_OFFICE_TRAJECTORY_LOG", str(sentinel_traj))

    run_root = tmp_path / "stage1-parallel"
    task_ids = [
        "trade-pnl-positions-L4-007",
        "news-event-multifile-extract-L4-013",
        "calendar-dida-sync-state",
        "channel-period-compare-L4-017",
    ]
    for tid in task_ids:
        _write_synthetic_trial(run_root, tid, num_tool_turns=15, reward=0.95)

    active_lock = threading.Lock()
    active_count = 0
    peak_active = 0

    def slow_teacher(student_prompt, boundary_seq, prompt_hash, attempt, prev_reasons, *, candidate_idx=0):
        nonlocal active_count, peak_active
        with active_lock:
            active_count += 1
            peak_active = max(peak_active, active_count)
        try:
            time.sleep(0.02)
            # Candidate 1 is shorter than candidate 0 so candidate 1 wins deterministically.
            text = (
                VALID_V2_SUMMARY.replace("120 entries", f"120 entries seq {boundary_seq} detail extra words")
                if candidate_idx == 0
                else VALID_V2_SUMMARY.replace("120 entries", f"seq {boundary_seq}")
            )
            return {"summary": text, "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 30}
        finally:
            with active_lock:
                active_count -= 1

    def fast_probe(projected_messages, tools):
        time.sleep(0.01)
        if len(projected_messages) >= 21:
            return {"role": "assistant", "content": "Done."}, "stop"
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "p1",
                "type": "function",
                "function": {"name": "Bash", "arguments": json.dumps({"command": "echo next-13"})},
            }],
        }, "tool_calls"

    out_serial = tmp_path / "out_serial"
    res_serial = build_sft_dataset(
        run_dirs=[run_root],
        output_dir=out_serial,
        teacher_fn=slow_teacher,
        token_counter=lambda s: len(s.split()),
        tokenizer_source="test:word",
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        teacher_candidates=2,
        probe_limit=0,
        val_task_count=1,
        actor_probe_fn=fast_probe,
        workers=1,
    )

    peak_active = 0
    out_parallel = tmp_path / "out_parallel"
    res_parallel = build_sft_dataset(
        run_dirs=[run_root],
        output_dir=out_parallel,
        teacher_fn=slow_teacher,
        token_counter=lambda s: len(s.split()),
        tokenizer_source="test:word",
        mode="probe",
        filter_by_probe=True,
        min_probe_adapted_score=6.0,
        teacher_candidates=2,
        probe_limit=0,
        val_task_count=1,
        actor_probe_fn=fast_probe,
        workers=6,
    )

    assert peak_active >= 2
    assert not sentinel_traj.exists()
    import os
    assert os.environ.get("WB_OFFICE_TRAJECTORY_LOG") == str(sentinel_traj)

    # Train, val, and boundary_audit outputs MUST be byte-identical between workers=1 and workers=6!
    for fname in ("sft_train.jsonl", "sft_val.jsonl", "boundary_audit.jsonl"):
        assert (out_parallel / fname).read_text(encoding="utf-8") == (out_serial / fname).read_text(encoding="utf-8")

    # Cache written concurrently must parse cleanly with zero truncated/corrupted lines.
    reloaded = CandidateCache(out_parallel / "teacher_cache.jsonl")
    assert reloaded.truncated_lines_skipped == 0
    assert res_parallel["qc"]["splits"]["train_count"] == res_serial["qc"]["splits"]["train_count"]

    # Provenance verification from train_comem_sft.py succeeds on v2 parallel output!
    train_rows, train_sha = load_sft_jsonl_with_sha256(out_parallel / "sft_train.jsonl")
    val_rows, val_sha = load_sft_jsonl_with_sha256(out_parallel / "sft_val.jsonl")
    verify_training_provenance(
        out_parallel / "provenance.json",
        train_file=out_parallel / "sft_train.jsonl",
        val_file=out_parallel / "sft_val.jsonl",
        train_records=train_rows,
        val_records=val_rows,
        train_sha256=train_sha,
        val_sha256=val_sha,
    )


def test_train_comem_sft_merged_output_overwrite_guard(tmp_path):
    """train_comem_sft.py refuses to clobber an existing non-empty merged checkpoint (e.g. v1) unless --overwrite-merged."""
    fresh_v2 = tmp_path / "qwen35-4b-merged-v2"
    assert_merged_output_safe(fresh_v2, overwrite_merged=False)

    empty_v2 = tmp_path / "empty-v2"
    empty_v2.mkdir()
    assert_merged_output_safe(empty_v2, overwrite_merged=False)

    existing_v1 = tmp_path / "qwen35-4b-merged-v1"
    existing_v1.mkdir()
    (existing_v1 / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to clobber existing checkpoint"):
        assert_merged_output_safe(existing_v1, overwrite_merged=False)
    # Explicit overwrite_merged=True is allowed.
    assert_merged_output_safe(existing_v1, overwrite_merged=True)

    # Non-directory path fails closed.
    bad_file = tmp_path / "not-a-dir"
    bad_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        assert_merged_output_safe(bad_file, overwrite_merged=True)



