"""Replay one frozen Office Actor action for each sampled CoMem summary."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import re
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    OfficeCoMemCore,
    _sanitize_summary_tail,
)
from mem_demo.benchmarks.workbuddy_office.strict_proxy import (
    ToolArgumentsDecodeError,
    normalized_response,
    prepare_request,
)
from mem_demo.credentials import load_credentials, resolve_credential
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import completed_tool_turns
from scripts.workbuddy_office.comem_office_action import score_office_action
from scripts.workbuddy_office.build_comem_sft_dataset import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_KEY_FILE,
    DEFAULT_MAAS_URL,
    PROMPT_VERSION,
    OpenAICompatibleChatClient,
    _normalize_actor_messages,
    assert_allowed_train_task,
    compare_actor_actions,
    extract_task_reward,
    iter_jsonl_lines,
    load_trial_bundle,
    sha256_text,
)


FROZEN_ACTOR_MODEL = "deepseek-v4.1-flash"
FROZEN_ACTOR = (FROZEN_ACTOR_MODEL, DEFAULT_MAAS_URL, DEFAULT_API_KEY_ENV)
ROUTE = "office-grpo-replay"
_SUMMARY_FRAME = re.compile(r"</?summary\b|<\|(?:im_start|im_end|endoftext)\|>", re.IGNORECASE)
_OFFICIAL_SCORER_PATH = Path(__file__).resolve().parents[2] / (
    "upstream/CoMem/training/agent_system/multi_turn_rollout/swe_function_match_v2.py"
)


def _read_sft_artifact(root: Path, name: str, provenance: dict[str, Any]) -> str:
    raw = (root / name).read_bytes()
    text = raw.decode("utf-8")
    if sha256_text(text) != provenance["outputs"][name]["sha256"]:
        raise ValueError(f"Stage 2 artifact checksum mismatch: {name}")
    return text


def _load_source(source: dict[str, Any], *, require_admitted: bool = True) -> dict[str, Any]:
    trial_dir = Path(source["trial_dir"])
    bundle = load_trial_bundle(trial_dir, require_admitted=require_admitted)
    for key in ("task_id", "admitted", "trajectory_sha256", "tools_schema_sha256", "report_sha256"):
        if bundle[key] != source[key]:
            raise ValueError(f"Stage 1 provenance mismatch for {source['task_id']}: {key}")
    report = bundle["report"]
    if report.get("baseline") not in (None, "full") or any(
        step.get("projected_messages") != _normalize_actor_messages(step["original_messages"])
        for step in bundle["actor_steps"]
    ):
        raise ValueError(f"Stage 1 source must be full context: {source['task_id']}")
    bundle["actor_config"] = tuple(report.get(key) for key in ("actor_model", "upstream_url", "api_key_env"))
    steps = {}
    for index, event in enumerate(bundle["actor_steps"], start=1):
        if event.get("duplicate") is True:
            continue
        sequence = event.get("sequence")
        sequence = sequence if isinstance(sequence, int) else index
        if sequence in steps:
            raise ValueError(f"Ambiguous Stage 1 actor sequence for {source['task_id']}: {sequence}")
        steps[sequence] = event
    bundle["steps"] = steps
    return bundle


def load_office_examples(
    path: Path,
    *,
    require_actor_model: str | None = None,
    min_source_reward: float | None = None,
    max_per_task: int | None = None,
) -> list[dict[str, Any]]:
    """Select exact Stage 2 training prompts from admitted, same-Actor Stage 1 traces."""
    if require_actor_model is not None:
        if not isinstance(require_actor_model, str) or not require_actor_model.strip():
            raise ValueError("require_actor_model must be a non-empty string")
        expected_actor = (require_actor_model.strip(), DEFAULT_MAAS_URL, DEFAULT_API_KEY_ENV)
    else:
        expected_actor = FROZEN_ACTOR
    if min_source_reward is not None and (not isinstance(min_source_reward, (int, float)) or isinstance(min_source_reward, bool) or not 0.0 <= float(min_source_reward) <= 1.0):
        raise ValueError("min_source_reward must be in [0, 1]")
    if max_per_task is not None and (type(max_per_task) is not int or max_per_task < 1):
        raise ValueError("max_per_task must be a positive integer")
    root = path.parent if path.name == "sft_train.jsonl" else path
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("schema_version") != "comem-sft-provenance-v1":
        raise ValueError("Unsupported Stage 2 provenance schema")
    if provenance["config"]["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Stage 2 compressor prompt version differs from the Office replay contract")
    qc = json.loads(_read_sft_artifact(root, "dataset_qc.json", provenance))
    train_tasks = set(qc["splits"]["train_tasks"])
    if train_tasks.intersection(qc["splits"]["val_tasks"]):
        raise ValueError("Stage 2 training and validation tasks overlap")
    for task_id in train_tasks:
        assert_allowed_train_task(task_id)

    boundaries = {}
    for line in iter_jsonl_lines(_read_sft_artifact(root, "boundary_audit.jsonl", provenance)):
        row = json.loads(line)
        if row.get("final_visible_for_seq") is True:
            if row["id"] in boundaries:
                raise ValueError(f"Duplicate Stage 2 final-visible boundary: {row['id']}")
            boundaries[row["id"]] = row

    sources = {source["trajectory_sha256"]: source for source in provenance["sources"]}
    loaded_sources = {}
    examples = []
    seen = set()
    for line in iter_jsonl_lines(_read_sft_artifact(root, "sft_train.jsonl", provenance)):
        row = json.loads(line)
        example_id, task_id, digest = row["id"], row["task_id"], row["source_trajectory_sha256"]
        if example_id in seen or task_id not in train_tasks:
            raise ValueError(f"Unexpected Stage 2 training row: {example_id}")
        seen.add(example_id)
        source = sources[digest]
        if task_id != source["task_id"]:
            raise ValueError(f"Stage 2 source task mismatch: {example_id}")
        if min_source_reward is None and source["admitted"] is not True:
            continue
        if digest not in loaded_sources:
            loaded_sources[digest] = _load_source(source, require_admitted=(min_source_reward is None))
        bundle = loaded_sources[digest]
        if bundle["actor_config"] != expected_actor:
            continue
        if min_source_reward is not None:
            rep = bundle["report"]
            if (
                rep.get("normal_termination") is not True
                or not isinstance(rep.get("strict_audit"), dict)
                or rep["strict_audit"].get("all_strict") is not True
                or not isinstance(rep.get("docker"), dict)
                or rep["docker"].get("cleanup_passed") is not True
            ):
                continue
            rew = extract_task_reward(rep)
            if rew is None or rew < float(min_source_reward):
                continue

        boundary = boundaries[example_id]
        sequence, covered_turns = row["boundary_seq"], row["covered_turns"]
        if any(row[key] != boundary[key] for key in (
            "task_id", "source_trajectory_sha256", "boundary_seq", "covered_turns", "prompt_hash",
        )) or boundary["target_covered_turns"] != covered_turns or boundary["committed"] is not True:
            raise ValueError(f"Stage 2 boundary mismatch: {example_id}")
        step = bundle["steps"][sequence]
        history = step["original_messages"]
        if type(covered_turns) is not int or not 0 < covered_turns <= len(completed_tool_turns(history)):
            raise ValueError(f"Stage 1 Actor history does not contain the compression boundary: {example_id}")
        tools = bundle["tools_schema"]["tools"]
        if not tools or any(tool["function"].get("strict") is not True for tool in tools):
            raise ValueError(f"Strict Office tools are required: {example_id}")
        prompt, teacher = row["messages"]
        if (
            prompt["role"] != "user" or teacher["role"] != "assistant"
            or sha256_text(prompt["content"]) != row["prompt_hash"]
        ):
            raise ValueError(f"Stage 2 prompt mismatch: {example_id}")
        examples.append({
            "example_id": example_id,
            "prompt": prompt["content"],
            "prompt_tokens": row["prompt_tokens"],
            "prompt_sha256": row["prompt_hash"],
            "teacher_summary": teacher["content"],
            "source_trajectory_sha256": digest,
            "task_id": task_id,
            "instruction": bundle["instruction"],
            "history": history,
            "tools": tools,
            "boundary_seq": sequence,
            "covered_turns": covered_turns,
            "reference": step["assistant_message"],
            "reference_finish_reason": step["finish_reason"],
        })
    if not examples:
        raise ValueError("Stage 2 training split has no admitted fixed-prefix examples with the frozen Actor")
    if max_per_task is not None:
        by_task: dict[str, list[dict[str, Any]]] = {}
        for item in examples:
            by_task.setdefault(item["task_id"], []).append(item)
        capped: list[dict[str, Any]] = []
        for task_id in sorted(by_task):
            # Prefer stop boundaries first, then deterministic order across trajectories/sequences.
            ordered = sorted(
                by_task[task_id],
                key=lambda r: (
                    0 if r["reference_finish_reason"] == "stop" else 1,
                    r["boundary_seq"],
                    r["source_trajectory_sha256"],
                    r["example_id"],
                ),
            )
            capped.extend(ordered[:max_per_task])
        examples = capped
    return sorted(examples, key=lambda row: (row["prompt_tokens"], row["example_id"]))


def _append_audit(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


@cache
def _load_official_scorer() -> ModuleType:
    # Import the standalone implementation without initializing the veRL rollout package.
    spec = spec_from_file_location("comem_swe_function_match_v2", _OFFICIAL_SCORER_PATH)
    if spec is None or spec.loader is None or not _OFFICIAL_SCORER_PATH.is_file():
        raise FileNotFoundError(f"CoMem official scorer missing: {_OFFICIAL_SCORER_PATH}")
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def score_official_action(reference: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Apply the upstream SWE-bench scorer to the first native tool call."""
    scorer = _load_official_scorer()
    _, expected = scorer.parse_action({"choices": [{"message": reference}]}, use_tool_call=True)
    _, predicted = scorer.parse_action({"choices": [{"message": candidate}]}, use_tool_call=True)
    return scorer.action_consistency_reward_detailed(predicted, expected)


def build_office_reward(
    examples: list[dict[str, Any]],
    output_dir: Path,
    *,
    max_requests: int = 16,
    reward_scheme: str = "binary",
    actor_retries: int = 0,
    actor_temperature: float | None = None,
    max_workers: int = 1,
    require_actor_model: str | None = None,
    on_audit: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[..., list[float]]:
    """Score match against the archived next action, without running its tools."""
    if max_requests <= 0:
        raise ValueError("Office reward request budget must be positive")
    if reward_scheme not in ("binary", "official", "adapted"):
        raise ValueError(f"Unknown Office reward scheme: {reward_scheme}")
    if actor_temperature is not None:
        if isinstance(actor_temperature, bool) or not isinstance(actor_temperature, (int, float)) or actor_temperature < 0:
            raise ValueError("Office Actor temperature must be a non-negative number")
        actor_temperature = float(actor_temperature)
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("Office reward max_workers must be a positive integer")
    if require_actor_model is not None:
        if not isinstance(require_actor_model, str) or not require_actor_model.strip():
            raise ValueError("require_actor_model must be a non-empty string")
        if require_actor_model.strip() != FROZEN_ACTOR_MODEL:
            raise ValueError(
                f"Office reward requires frozen Actor {FROZEN_ACTOR_MODEL!r}, got {require_actor_model!r}"
            )
    scorer = _load_official_scorer() if reward_scheme != "binary" else None
    by_example_id = {row["example_id"]: row for row in examples}
    if not by_example_id or len(by_example_id) != len(examples):
        raise ValueError("Office reward requires nonempty examples with unique IDs")
    key = resolve_credential(DEFAULT_API_KEY_ENV, load_credentials(DEFAULT_KEY_FILE))
    if not key:
        raise RuntimeError(f"Credential unavailable for {DEFAULT_API_KEY_ENV}")
    client = OpenAICompatibleChatClient(
        url=DEFAULT_MAAS_URL, model=FROZEN_ACTOR_MODEL, api_key=key, timeout_seconds=120, max_retries=actor_retries,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "office_rewards.jsonl"
    request_count = 0
    state_lock = threading.Lock()

    def log_audit(record: dict[str, Any]) -> None:
        _append_audit(audit_path, record)
        if on_audit is not None:
            on_audit(record)

    def _prepare_item(raw: Any, sample_id: str, stopped: bool) -> dict[str, Any]:
        row = by_example_id[sample_id]
        if not isinstance(raw, str):
            raise TypeError("Office reward expects text completions")
        summary = _sanitize_summary_tail(raw)
        audit = {key: row[key] for key in (
            "example_id", "task_id", "source_trajectory_sha256", "prompt_sha256", "boundary_seq",
            "covered_turns", "reference_finish_reason",
        )}
        audit.update(
            candidate_sha256=sha256_text(summary),
            actor_model=FROZEN_ACTOR_MODEL,
            reward_scheme=reward_scheme,
        )
        if actor_temperature is not None:
            audit["actor_temperature"] = actor_temperature
        if not stopped or not summary or _SUMMARY_FRAME.search(summary):
            reason = "length" if not stopped else "empty" if not summary else "summary_frame"
            return {
                "rejected": True,
                "reward": 0.0,
                "audit": {**audit, "status": "rejected_summary", "reason": reason, "reward": 0.0},
            }
        projector = OfficeCoMemCore(
            task=TaskSpec("workbuddy", "1.0", row["task_id"], row["instruction"]),
            summarizer=None, include_covered_steps=True,
        )
        projector.summary = summary
        projector.covered_turns = row["covered_turns"]
        projected = projector.project_request({"messages": row["history"]})
        payload = prepare_request({**projected, "model": ROUTE, "tools": row["tools"]}, ROUTE)
        payload["model"] = FROZEN_ACTOR_MODEL
        if actor_temperature is not None:
            payload["temperature"] = actor_temperature
        if payload["tools"] != row["tools"]:
            raise ValueError("Archived Office tool schema changed during strict replay")
        return {
            "rejected": False,
            "row": row,
            "sample_id": sample_id,
            "audit": audit,
            "payload": payload,
        }

    def _execute_item(item: dict[str, Any], request_number: int) -> tuple[float | None, dict[str, Any], str | None]:
        row = item["row"]
        audit = dict(item["audit"])
        started = time.monotonic()
        try:
            response = normalized_response(client.complete(item["payload"]))
            choice = response["choices"][0]
            flags = compare_actor_actions(
                row["reference"], row["reference_finish_reason"], choice["message"], choice["finish_reason"],
            )
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            if isinstance(exc, ToolArgumentsDecodeError):
                audit.update(exc.audit_metadata)
            return None, {
                **audit,
                "status": "actor_error",
                "request_number": request_number,
                "reason": reason,
                "actor_latency_ms": round((time.monotonic() - started) * 1000),
            }, f"Frozen Actor failed for {item['sample_id']}: {reason}"

        binary_reward = float(flags["action_match"])
        reward = binary_reward
        if scorer is not None:
            reward, details = score_official_action(row["reference"], choice["message"])
            audit.update(
                official_reward=reward,
                official_details=details,
                reference_tool_calls=len(row["reference"].get("tool_calls") or []),
                actor_tool_calls=len(choice["message"].get("tool_calls") or []),
            )
            if reward_scheme == "adapted":
                reward, details = score_office_action(
                    scorer, row["reference"], row["reference_finish_reason"],
                    choice["message"], choice["finish_reason"],
                )
                audit["adapted_details"] = details
        usage = response.get("usage") or {}
        record = {
            **audit,
            "status": "scored",
            "request_number": request_number,
            "reward": reward,
            "binary_reward": binary_reward,
            "actor_finish_reason": choice["finish_reason"],
            "actor_latency_ms": round((time.monotonic() - started) * 1000),
            "actor_prompt_tokens": usage.get("prompt_tokens"),
            "actor_completion_tokens": usage.get("completion_tokens"),
            **{name: flags[name] for name in ("action_match", "mode_match", "tools_match", "path_match", "bash_match")},
        }
        return reward, record, None

    def office_action_consistency_reward(
        *,
        completions: list[str],
        example_id: list[str],
        completion_ended: list[bool] | None = None,
        **_: Any,
    ) -> list[float]:
        nonlocal request_count
        ended = completion_ended if completion_ended is not None else [True] * len(completions)
        items = [
            _prepare_item(raw, sample_id, stopped)
            for raw, sample_id, stopped in zip(completions, example_id, ended, strict=True)
        ]

        if max_workers == 1:
            rewards: list[float] = []
            for item in items:
                if item["rejected"]:
                    with state_lock:
                        log_audit(item["audit"])
                    rewards.append(item["reward"])
                    continue
                with state_lock:
                    if request_count >= max_requests:
                        log_audit({**item["audit"], "status": "request_budget_exhausted"})
                        raise RuntimeError(f"Office reward exhausted its {max_requests}-request budget")
                    request_count += 1
                    req_num = request_count
                reward, record, error_msg = _execute_item(item, req_num)
                with state_lock:
                    log_audit(record)
                if error_msg is not None:
                    raise RuntimeError(error_msg) from None
                rewards.append(float(reward))
            return rewards

        # Reserve request slots atomically in input order so concurrent workers never overshoot max_requests.
        scheduled: list[tuple[int, dict[str, Any], int]] = []
        budget_exhausted_idx: int | None = None
        with state_lock:
            for idx, item in enumerate(items):
                if item["rejected"]:
                    continue
                if request_count >= max_requests:
                    budget_exhausted_idx = idx
                    break
                request_count += 1
                scheduled.append((idx, item, request_count))

        results: dict[int, tuple[float | None, dict[str, Any], str | None]] = {}
        if scheduled:
            pool_workers = min(max_workers, len(scheduled))
            with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                future_map = {
                    pool.submit(_execute_item, item, req_num): idx
                    for idx, item, req_num in scheduled
                }
                for future, idx in future_map.items():
                    results[idx] = future.result()

        rewards = []
        first_error: str | None = None
        with state_lock:
            for idx, item in enumerate(items):
                if budget_exhausted_idx is not None and idx == budget_exhausted_idx:
                    log_audit({**item["audit"], "status": "request_budget_exhausted"})
                    first_error = first_error or f"Office reward exhausted its {max_requests}-request budget"
                    break
                if item["rejected"]:
                    log_audit(item["audit"])
                    rewards.append(item["reward"])
                    continue
                reward, record, error_msg = results[idx]
                log_audit(record)
                if error_msg is not None:
                    first_error = first_error or error_msg
                else:
                    rewards.append(float(reward))
        if first_error is not None:
            raise RuntimeError(first_error) from None
        return rewards

    return office_action_consistency_reward
