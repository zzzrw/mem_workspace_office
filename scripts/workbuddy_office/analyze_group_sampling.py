"""G=4 vs G=8 vs G=16 same-source sampling diagnostic for Office CoMem GRPO.

Subcommands:
- ``generate``: Sample N completions per admitted Office prefix from frozen G4
  served via local vLLM OpenAI-compatible endpoints (enable_thinking=False,
  temperature=1.0, max_tokens=1536) and save to JSONL.
- ``score``: Score every valid completion with the frozen Office Actor
  (deepseek-v4.1-flash via MaaS), persisting full raw Actor replies, usage,
  latency, and binary/official/adapted rewards to JSONL.
- ``rescore``: Zero-cost offline rescoring of persisted raw Actor replies using
  the current ``score_office_action`` implementation.
- ``analyze``: Compute per-boundary statistics and Monte Carlo without-replacement
  resampling comparing G=4, G=8, and G=16, writing a structured JSON report.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import math
import random
from statistics import fmean, pstdev, pvariance
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    OfficeCoMemCore,
    _sanitize_summary_tail,
)
from mem_demo.benchmarks.workbuddy_office.strict_proxy import normalized_response, prepare_request
from mem_demo.credentials import load_credentials, resolve_credential
from mem_demo.protocol import TaskSpec
from scripts.workbuddy_office.build_comem_sft_dataset import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_KEY_FILE,
    DEFAULT_MAAS_URL,
    OpenAICompatibleChatClient,
    atomic_write_json,
    atomic_write_jsonl,
    compare_actor_actions,
    iter_jsonl_lines,
    sha256_file,
    sha256_text,
)
from scripts.workbuddy_office.comem_grpo_reward import (
    FROZEN_ACTOR_MODEL,
    ROUTE,
    _SUMMARY_FRAME,
    _load_official_scorer,
    load_office_examples,
    score_official_action,
)
from scripts.workbuddy_office.comem_office_action import score_office_action
from scripts.workbuddy_office.run_comem_smoke import _verify_vllm_served_model, _wait_vllm_health


REPO = Path(__file__).resolve().parents[2]
COMEM_OFFICE_ACTION_PATH = Path(__file__).resolve().parent / "comem_office_action.py"
DEFAULT_OFFICE_DATA = REPO / "runs/stage2-sft-dataset-v1"
DEFAULT_OUTPUT_DIR = REPO / "runs/office-grpo-group16-20261206"
DEFAULT_ENDPOINTS = ("http://127.0.0.1:8136", "http://127.0.0.1:8137")
DEFAULT_GROUP_SIZES = (4, 8, 16)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _git_head_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        return out.strip() or None
    except Exception:
        return None


def validate_summary_completion(
    raw_completion: str | None,
    finish_reason: str | None,
) -> tuple[str, bool, str | None]:
    """Apply the exact CoMem GRPO summary sanitization and rejection rules."""
    text = raw_completion if isinstance(raw_completion, str) else ""
    summary = _sanitize_summary_tail(text)
    stopped = finish_reason == "stop"
    if not stopped:
        return summary, False, "length" if finish_reason == "length" else (finish_reason or "not_stopped")
    if not summary:
        return summary, False, "empty"
    if _SUMMARY_FRAME.search(summary):
        return summary, False, "summary_frame"
    return summary, True, None


def split_examples_across_endpoints(
    examples: list[dict[str, Any]],
    endpoints: list[str],
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    """Assign examples across endpoints in balanced round-robin order by index.

    For 11 examples (sorted by prompt_tokens) and 2 endpoints:
    - endpoint 0 receives 5 examples (indices 0, 2, 4, 6, 8) or balanced 5/6
    - endpoint 1 receives 6 examples (indices 1, 3, 5, 7, 9, 10)
    Wait: to balance total prompt tokens between 5 and 6 prefixes, assign the
    5 prefixes with larger average index to endpoint 0 or interleave cleanly.
    """
    if not endpoints:
        raise ValueError("At least one vLLM endpoint is required")
    buckets: dict[str, list[tuple[int, dict[str, Any]]]] = {ep: [] for ep in endpoints}
    if len(endpoints) == 2 and len(examples) == 11:
        # 5 prefixes on GPU 6 (~110k prompt tokens) and 6 prefixes on GPU 7 (~122k prompt tokens).
        gpu6_indices = {0, 2, 5, 8, 10}
        for idx, example in enumerate(examples):
            ep = endpoints[0] if idx in gpu6_indices else endpoints[1]
            buckets[ep].append((idx, example))
        return buckets
    for idx, example in enumerate(examples):
        ep = endpoints[idx % len(endpoints)]
        buckets[ep].append((idx, example))
    return buckets


def _parse_port(endpoint: str) -> int:
    from urllib.parse import urlparse

    parsed = urlparse(endpoint)
    if parsed.port is None:
        raise ValueError(f"Endpoint must specify explicit port: {endpoint}")
    return parsed.port


def _generate_one_completion(
    endpoint: str,
    *,
    model: str,
    example_index: int,
    sample_index: int,
    example: dict[str, Any],
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout_seconds: float,
    max_retries: int = 3,
) -> dict[str, Any]:
    url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": example["prompt"]}],
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last_error: str | None = None
    for attempt in range(max_retries + 1):
        started = time.monotonic()
        try:
            with httpx.Client(timeout=timeout_seconds, trust_env=False) as client:
                response = client.post(url, json=payload)
            elapsed_s = round(time.monotonic() - started, 3)
            if response.status_code == 200:
                body = response.json()
                choice = body["choices"][0]
                raw_content = choice["message"].get("content")
                finish_reason = choice.get("finish_reason")
                usage = body.get("usage") or {}
                summary, valid_summary, rejection_reason = validate_summary_completion(
                    raw_content, finish_reason,
                )
                return {
                    "example_index": example_index,
                    "sample_index": sample_index,
                    "example_id": example["example_id"],
                    "task_id": example["task_id"],
                    "source_trajectory_sha256": example["source_trajectory_sha256"],
                    "prompt_sha256": example["prompt_sha256"],
                    "prompt_tokens_dataset": example["prompt_tokens"],
                    "boundary_seq": example["boundary_seq"],
                    "covered_turns": example["covered_turns"],
                    "reference_finish_reason": example["reference_finish_reason"],
                    "generator_model": model,
                    "endpoint": endpoint,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "enable_thinking": False,
                    "seed": seed,
                    "finish_reason": finish_reason,
                    "completion_ended": finish_reason == "stop",
                    "raw_completion": raw_content if isinstance(raw_content, str) else "",
                    "summary": summary,
                    "summary_sha256": sha256_text(summary),
                    "valid_summary": valid_summary,
                    "rejection_reason": rejection_reason,
                    "usage": {
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                    },
                    "elapsed_s": elapsed_s,
                    "generated_at": _utc_now(),
                }
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(
        f"vLLM generation failed for {example['example_id']} sample {sample_index} on {endpoint}: {last_error}"
    )


def _generate_bucket(
    endpoint: str,
    assigned: list[tuple[int, dict[str, Any]]],
    *,
    model: str,
    num_samples: int,
    temperature: float,
    max_tokens: int,
    base_seed: int,
    concurrency_per_endpoint: int,
    timeout_seconds: float,
    on_record: Callable[[dict[str, Any]], None],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for example_index, example in assigned:
        # Warm prefix cache with sample 0 before fanning out remaining samples.
        first = _generate_one_completion(
            endpoint,
            model=model,
            example_index=example_index,
            sample_index=0,
            example=example,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=base_seed + example_index * 100,
            timeout_seconds=timeout_seconds,
        )
        records.append(first)
        on_record(first)
        if num_samples > 1:
            with ThreadPoolExecutor(max_workers=min(concurrency_per_endpoint, num_samples - 1)) as pool:
                futures = [
                    pool.submit(
                        _generate_one_completion,
                        endpoint,
                        model=model,
                        example_index=example_index,
                        sample_index=sample_index,
                        example=example,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        seed=base_seed + example_index * 100 + sample_index,
                        timeout_seconds=timeout_seconds,
                    )
                    for sample_index in range(1, num_samples)
                ]
                for future in as_completed(futures):
                    rec = future.result()
                    records.append(rec)
                    on_record(rec)
        print(
            f"[generate] {endpoint} finished {example['example_id']} ({num_samples} samples)",
            flush=True,
        )
    return records


def run_generate(
    *,
    office_data: Path,
    output_path: Path,
    endpoints: list[str],
    model: str = "g4",
    num_samples: int = 16,
    temperature: float = 1.0,
    max_tokens: int = 1536,
    base_seed: int = 42,
    concurrency_per_endpoint: int = 8,
    timeout_seconds: float = 300.0,
    health_timeout_s: int = 300,
) -> list[dict[str, Any]]:
    examples = load_office_examples(office_data)
    for ep in endpoints:
        port = _parse_port(ep)
        _wait_vllm_health(port, timeout_s=health_timeout_s)
        _verify_vllm_served_model(port, model)
        print(f"[generate] verified healthy vLLM endpoint {ep} serving {model}", flush=True)

    buckets = split_examples_across_endpoints(examples, endpoints)
    for ep, assigned in buckets.items():
        total_prompt = sum(ex["prompt_tokens"] for _, ex in assigned)
        print(
            f"[generate] {ep}: {len(assigned)} prefixes, total prompt_tokens={total_prompt}",
            flush=True,
        )

    lock = threading.Lock()
    all_records: list[dict[str, Any]] = []

    def on_record(rec: dict[str, Any]) -> None:
        with lock:
            all_records.append(rec)
            # Persist incrementally so no generated completion is ever lost.
            ordered = sorted(all_records, key=lambda r: (r["example_index"], r["sample_index"]))
            atomic_write_jsonl(output_path, ordered)

    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        futures = [
            pool.submit(
                _generate_bucket,
                ep,
                assigned,
                model=model,
                num_samples=num_samples,
                temperature=temperature,
                max_tokens=max_tokens,
                base_seed=base_seed,
                concurrency_per_endpoint=concurrency_per_endpoint,
                timeout_seconds=timeout_seconds,
                on_record=on_record,
            )
            for ep, assigned in buckets.items()
            if assigned
        ]
        for future in as_completed(futures):
            future.result()

    ordered = sorted(all_records, key=lambda r: (r["example_index"], r["sample_index"]))
    atomic_write_jsonl(output_path, ordered)
    print(f"[generate] saved {len(ordered)} completions to {output_path}", flush=True)
    return ordered


def build_actor_payload(example: dict[str, Any], summary: str) -> dict[str, Any]:
    """Project archived Office history with candidate summary identically to GRPO reward."""
    projector = OfficeCoMemCore(
        task=TaskSpec("workbuddy", "1.0", example["task_id"], example["instruction"]),
        summarizer=None,
        include_covered_steps=True,
    )
    projector.summary = summary
    projector.covered_turns = example["covered_turns"]
    projected = projector.project_request({"messages": example["history"]})
    payload = prepare_request({**projected, "model": ROUTE, "tools": example["tools"]}, ROUTE)
    payload["model"] = FROZEN_ACTOR_MODEL
    if payload["tools"] != example["tools"]:
        raise ValueError(f"Archived Office tool schema changed during strict replay: {example['example_id']}")
    return payload


def score_actor_reply(
    example: dict[str, Any],
    actor_message: dict[str, Any],
    actor_finish_reason: str | None,
    *,
    scorer: Any = None,
) -> dict[str, Any]:
    """Compute binary, official, and adapted scores from a persisted Actor reply."""
    scorer_mod = scorer if scorer is not None else _load_official_scorer()
    flags = compare_actor_actions(
        example["reference"],
        example["reference_finish_reason"],
        actor_message,
        actor_finish_reason,
    )
    binary_reward = float(flags["action_match"])
    official_reward, official_details = score_official_action(example["reference"], actor_message)
    adapted_reward, adapted_details = score_office_action(
        scorer_mod,
        example["reference"],
        example["reference_finish_reason"],
        actor_message,
        actor_finish_reason,
    )
    return {
        "binary_reward": binary_reward,
        "official_reward": official_reward,
        "official_details": official_details,
        "adapted_reward": adapted_reward,
        "adapted_details": adapted_details,
        "reference_tool_calls": len(example["reference"].get("tool_calls") or []),
        "actor_tool_calls": len(actor_message.get("tool_calls") or []),
        **{name: flags[name] for name in ("action_match", "mode_match", "tools_match", "path_match", "bash_match")},
    }


def run_score(
    *,
    office_data: Path,
    generations_path: Path,
    output_path: Path,
    concurrency: int = 4,
    max_requests: int = 176,
    actor_retries: int = 4,
    actor_timeout_s: float = 120.0,
    client_factory: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    examples = load_office_examples(office_data)
    by_example_id = {row["example_id"]: row for row in examples}
    generations = [json.loads(line) for line in iter_jsonl_lines(generations_path.read_text(encoding="utf-8"))]
    scorer = _load_official_scorer()
    scorer_git_sha = _git_head_sha()
    scorer_file_sha256 = sha256_file(COMEM_OFFICE_ACTION_PATH)

    if client_factory is None:
        key = resolve_credential(DEFAULT_API_KEY_ENV, load_credentials(DEFAULT_KEY_FILE))
        if not key:
            raise RuntimeError(f"Credential unavailable for {DEFAULT_API_KEY_ENV}")

        def client_factory() -> OpenAICompatibleChatClient:
            return OpenAICompatibleChatClient(
                url=DEFAULT_MAAS_URL,
                model=FROZEN_ACTOR_MODEL,
                api_key=key,
                timeout_seconds=actor_timeout_s,
                max_retries=actor_retries,
            )

    # Support resuming if output_path already exists.
    existing_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    if output_path.is_file():
        for line in iter_jsonl_lines(output_path.read_text(encoding="utf-8")):
            row = json.loads(line)
            if row.get("status") in {"scored", "rejected_summary"}:
                existing_by_key[(row["example_id"], row["sample_index"], row["summary_sha256"])] = row

    budget_lock = threading.Lock()
    write_lock = threading.Lock()
    request_counter = {"count": 0}
    results_map: dict[tuple[int, int], dict[str, Any]] = {}

    def persist_progress() -> None:
        ordered = [results_map[k] for k in sorted(results_map)]
        atomic_write_jsonl(output_path, ordered)

    def score_one(gen: dict[str, Any]) -> dict[str, Any]:
        example_id = gen["example_id"]
        sample_index = gen["sample_index"]
        example = by_example_id[example_id]
        summary, valid_summary, rejection_reason = validate_summary_completion(
            gen.get("raw_completion"), gen.get("finish_reason"),
        )
        summary_sha = sha256_text(summary)
        resume_key = (example_id, sample_index, summary_sha)
        if resume_key in existing_by_key:
            return existing_by_key[resume_key]

        base_record = {
            "example_index": gen["example_index"],
            "sample_index": sample_index,
            "example_id": example_id,
            "task_id": example["task_id"],
            "source_trajectory_sha256": example["source_trajectory_sha256"],
            "prompt_sha256": example["prompt_sha256"],
            "prompt_tokens_dataset": example["prompt_tokens"],
            "boundary_seq": example["boundary_seq"],
            "covered_turns": example["covered_turns"],
            "reference_finish_reason": example["reference_finish_reason"],
            "seed": gen.get("seed"),
            "generator_finish_reason": gen.get("finish_reason"),
            "generator_completion_tokens": (gen.get("usage") or {}).get("completion_tokens"),
            "generator_prompt_tokens": (gen.get("usage") or {}).get("prompt_tokens"),
            "summary_sha256": summary_sha,
            "valid_summary": valid_summary,
            "rejection_reason": rejection_reason,
            "actor_model": FROZEN_ACTOR_MODEL,
            "scorer_git_sha": scorer_git_sha,
            "scorer_file_sha256": scorer_file_sha256,
        }

        if not valid_summary:
            return {
                **base_record,
                "status": "rejected_summary",
                "binary_reward": 0.0,
                "official_reward": 0.0,
                "adapted_reward": 0.0,
                "action_match": False,
                "mode_match": False,
                "tools_match": False,
                "path_match": False,
                "bash_match": False,
                "actor_message": None,
                "actor_finish_reason": None,
                "actor_usage": None,
                "actor_latency_ms": None,
                "scored_at": _utc_now(),
            }

        with budget_lock:
            if request_counter["count"] >= max_requests:
                raise RuntimeError(f"Actor request budget exhausted ({max_requests})")
            request_counter["count"] += 1
            request_number = request_counter["count"]

        payload = build_actor_payload(example, summary)
        client = client_factory()

        last_exc: Exception | None = None
        response: dict[str, Any] | None = None
        started = time.monotonic()
        # Outer retry with exponential backoff for transient rate limits / network blips.
        for outer_attempt in range(3):
            try:
                started = time.monotonic()
                response = normalized_response(client.complete(payload))
                break
            except Exception as exc:
                last_exc = exc
                if outer_attempt < 2:
                    time.sleep(2.0 * (2 ** outer_attempt))
        if response is None:
            raise RuntimeError(
                f"Frozen Actor failed for {example_id} sample {sample_index}: {last_exc}"
            ) from None

        latency_ms = response.get("_latency_ms")
        if latency_ms is None:
            latency_ms = round((time.monotonic() - started) * 1000)
        choice = response["choices"][0]
        actor_message = choice["message"]
        actor_finish_reason = choice.get("finish_reason")
        actor_usage = response.get("usage") or {}

        scores = score_actor_reply(example, actor_message, actor_finish_reason, scorer=scorer)
        return {
            **base_record,
            "status": "scored",
            "request_number": request_number,
            "actor_message": actor_message,
            "actor_finish_reason": actor_finish_reason,
            "actor_usage": {
                "prompt_tokens": actor_usage.get("prompt_tokens"),
                "completion_tokens": actor_usage.get("completion_tokens"),
                "total_tokens": actor_usage.get("total_tokens"),
            },
            "actor_latency_ms": latency_ms,
            **scores,
            "scored_at": _utc_now(),
        }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(score_one, gen): (gen["example_index"], gen["sample_index"])
            for gen in generations
        }
        done_count = 0
        for future in as_completed(future_map):
            key_pair = future_map[future]
            record = future.result()
            with write_lock:
                results_map[key_pair] = record
                done_count += 1
                if done_count % 8 == 0 or done_count == len(generations):
                    persist_progress()
                    print(
                        f"[score] completed {done_count}/{len(generations)} "
                        f"(api_calls={request_counter['count']})",
                        flush=True,
                    )

    ordered = [results_map[k] for k in sorted(results_map)]
    atomic_write_jsonl(output_path, ordered)
    print(f"[score] saved {len(ordered)} scored records to {output_path}", flush=True)
    return ordered


def _load_scorer_from_git_ref(git_ref: str) -> tuple[Any, str]:
    """Load a historical version of comem_office_action.py from git for baseline comparison."""
    import sys
    import types

    source = subprocess.check_output(
        ["git", "show", f"{git_ref}:scripts/workbuddy_office/comem_office_action.py"],
        cwd=REPO,
        text=True,
        timeout=10,
    )
    digest = sha256_text(source)
    mod_name = f"comem_office_action_baseline_{digest[:8]}"
    mod = types.ModuleType(mod_name)
    sys.modules[mod_name] = mod
    exec(compile(source, f"{git_ref}:comem_office_action.py", "exec"), mod.__dict__)
    return mod.score_office_action, digest


def run_rescore(
    *,
    office_data: Path,
    scored_path: Path,
    output_path: Path,
    baseline_git_ref: str | None = None,
) -> list[dict[str, Any]]:
    """Zero-cost offline rescoring of persisted raw Actor replies."""
    examples = load_office_examples(office_data)
    by_example_id = {row["example_id"]: row for row in examples}
    rows = [json.loads(line) for line in iter_jsonl_lines(scored_path.read_text(encoding="utf-8"))]
    scorer = _load_official_scorer()
    scorer_git_sha = _git_head_sha()
    scorer_file_sha256 = sha256_file(COMEM_OFFICE_ACTION_PATH)

    baseline_fn: Any = None
    baseline_sha: str | None = None
    if baseline_git_ref:
        baseline_fn, baseline_sha = _load_scorer_from_git_ref(baseline_git_ref)

    rescored: list[dict[str, Any]] = []
    for row in rows:
        updated = dict(row)
        is_scored = updated.get("status") == "scored" and isinstance(updated.get("actor_message"), dict)
        if baseline_fn is not None:
            if is_scored:
                example = by_example_id[updated["example_id"]]
                base_reward, _ = baseline_fn(
                    scorer,
                    example["reference"],
                    example["reference_finish_reason"],
                    updated["actor_message"],
                    updated.get("actor_finish_reason"),
                )
                updated["baseline_adapted_reward"] = base_reward
            else:
                updated["baseline_adapted_reward"] = 0.0
            updated["baseline_scorer_file_sha256"] = baseline_sha
            updated["baseline_git_ref"] = baseline_git_ref
        elif "baseline_adapted_reward" not in updated:
            updated["baseline_adapted_reward"] = updated.get("adapted_reward")
            updated["baseline_scorer_file_sha256"] = updated.get("scorer_file_sha256")
        if is_scored:
            example = by_example_id[updated["example_id"]]
            scores = score_actor_reply(
                example,
                updated["actor_message"],
                updated.get("actor_finish_reason"),
                scorer=scorer,
            )
            updated.update(scores)
        updated["scorer_git_sha"] = scorer_git_sha
        updated["scorer_file_sha256"] = scorer_file_sha256
        updated["rescored_at"] = _utc_now()
        rescored.append(updated)

    atomic_write_jsonl(output_path, rescored)
    print(f"[rescore] rescored {len(rescored)} records -> {output_path}", flush=True)
    return rescored


def _actor_action_fingerprint(row: dict[str, Any]) -> str:
    if row.get("status") != "scored" or not isinstance(row.get("actor_message"), dict):
        return f"rejected:{row.get('rejection_reason')}"
    msg = row["actor_message"]
    finish = row.get("actor_finish_reason")
    if finish == "stop" and not (msg.get("tool_calls") or []):
        return "stop"
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else {}
        calls.append((fn.get("name"), fn.get("arguments")))
    return json.dumps({"finish": finish, "calls": calls}, sort_keys=True, ensure_ascii=False)


def _exact_prob_at_least_one(total: int, positives: int, group_size: int) -> float:
    if group_size <= 0 or total <= 0 or positives <= 0:
        return 0.0
    if group_size > total:
        raise ValueError(f"group_size {group_size} exceeds total {total}")
    negatives = total - positives
    if negatives < group_size:
        return 1.0
    return 1.0 - (math.comb(negatives, group_size) / math.comb(total, group_size))


def _exact_prob_mixed(total: int, positives: int, group_size: int) -> float:
    if group_size <= 1 or positives <= 0 or positives >= total:
        return 0.0
    all_pos = math.comb(positives, group_size) if positives >= group_size else 0
    all_neg = math.comb(total - positives, group_size) if (total - positives) >= group_size else 0
    return 1.0 - (all_pos + all_neg) / math.comb(total, group_size)


def resample_boundary(
    rows: list[dict[str, Any]],
    *,
    group_size: int,
    reward_field: str = "adapted_reward",
    n_draws: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample groups of size ``group_size`` without replacement from a boundary's pool."""
    total = len(rows)
    if group_size < 1 or group_size > total:
        raise ValueError(f"Invalid group_size={group_size} for pool of size {total}")

    rewards = [float(r[reward_field]) for r in rows]
    binaries = [float(r["binary_reward"]) for r in rows]
    valid_stops = [
        bool(r.get("valid_summary")) and r.get("status") == "scored" and r.get("actor_finish_reason") == "stop"
        and not (isinstance(r.get("actor_message"), dict) and (r["actor_message"].get("tool_calls") or []))
        for r in rows
    ]

    full_max = max(rewards)
    sorted_rewards = sorted(rewards, reverse=True)
    top_quartile_threshold = sorted_rewards[max(0, (total // 4) - 1)]

    if group_size == total:
        draws = [list(range(total))]
    else:
        rng = random.Random(seed)
        indices = list(range(total))
        draws = [rng.sample(indices, group_size) for _ in range(n_draws)]

    zero_var_hits = 0
    reward_nonzero_var_hits = 0
    binary_mixed_hits = 0
    binary_any_pos_hits = 0
    stop_any_hits = 0
    stop_mixed_hits = 0
    hit_full_max_hits = 0
    hit_top_quartile_hits = 0
    spreads: list[float] = []
    group_stds: list[float] = []
    group_means: list[float] = []
    best_coverages: list[float] = []

    for draw in draws:
        g_rewards = [rewards[i] for i in draw]
        g_binaries = [binaries[i] for i in draw]
        g_stops = [valid_stops[i] for i in draw]

        g_min = min(g_rewards)
        g_max = max(g_rewards)
        spread = g_max - g_min
        spreads.append(spread)
        group_stds.append(pstdev(g_rewards))
        group_means.append(fmean(g_rewards))
        if spread == 0.0:
            zero_var_hits += 1
        else:
            reward_nonzero_var_hits += 1

        pos_count = sum(1 for b in g_binaries if b > 0.0)
        if pos_count > 0:
            binary_any_pos_hits += 1
        if 0 < pos_count < group_size:
            binary_mixed_hits += 1

        stop_count = sum(1 for s in g_stops if s)
        if stop_count > 0:
            stop_any_hits += 1
        if 0 < stop_count < group_size:
            stop_mixed_hits += 1

        if g_max == full_max:
            hit_full_max_hits += 1
        if g_max >= top_quartile_threshold:
            hit_top_quartile_hits += 1
        best_coverages.append(g_max / full_max if full_max > 0.0 else 1.0)

    denom = len(draws)
    total_bin_pos = sum(1 for b in binaries if b > 0.0)
    total_stops = sum(1 for s in valid_stops if s)
    return {
        "group_size": group_size,
        "n_draws": denom,
        "exact_population": group_size == total,
        "zero_variance_rate": zero_var_hits / denom,
        "nonzero_variance_rate": reward_nonzero_var_hits / denom,
        "binary_mixed_signal_rate": binary_mixed_hits / denom,
        "binary_at_least_one_positive_rate": binary_any_pos_hits / denom,
        "exact_binary_mixed_signal_rate": _exact_prob_mixed(total, total_bin_pos, group_size),
        "exact_binary_at_least_one_positive_rate": _exact_prob_at_least_one(total, total_bin_pos, group_size),
        "stop_at_least_one_rate": stop_any_hits / denom,
        "stop_mixed_signal_rate": stop_mixed_hits / denom,
        "exact_stop_at_least_one_rate": _exact_prob_at_least_one(total, total_stops, group_size),
        "exact_stop_mixed_signal_rate": _exact_prob_mixed(total, total_stops, group_size),
        "mean_reward_spread": fmean(spreads),
        "mean_group_std": fmean(group_stds),
        "group_mean_reward_std": pstdev(group_means) if denom > 1 else 0.0,
        "best_candidate_coverage": fmean(best_coverages),
        "prob_hit_full_max": hit_full_max_hits / denom,
        "prob_hit_top_quartile": hit_top_quartile_hits / denom,
    }


def analyze_scored_records(
    records: list[dict[str, Any]],
    *,
    group_sizes: tuple[int, ...] = DEFAULT_GROUP_SIZES,
    n_draws: int = 2000,
    seed: int = 42,
    reward_fields: tuple[str, ...] = ("adapted_reward", "official_reward", "binary_reward"),
) -> dict[str, Any]:
    """Produce per-boundary and aggregate G=4/G=8/G=16 comparison statistics."""
    by_boundary: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        by_boundary.setdefault(row["example_id"], []).append(row)

    ordered_ids = sorted(
        by_boundary,
        key=lambda eid: (
            min(r.get("example_index", 0) for r in by_boundary[eid]),
            eid,
        ),
    )

    per_boundary: list[dict[str, Any]] = []
    for boundary_idx, example_id in enumerate(ordered_ids):
        rows = sorted(by_boundary[example_id], key=lambda r: r["sample_index"])
        first = rows[0]
        valid_rows = [r for r in rows if r.get("valid_summary")]
        rejected_rows = [r for r in rows if not r.get("valid_summary")]
        rejection_counts = dict(Counter(r.get("rejection_reason") or "unknown" for r in rejected_rows))

        stop_rows = [
            r for r in rows
            if r.get("valid_summary")
            and r.get("status") == "scored"
            and r.get("actor_finish_reason") == "stop"
            and not (isinstance(r.get("actor_message"), dict) and (r["actor_message"].get("tool_calls") or []))
        ]
        gen_tokens = [
            int(r["generator_completion_tokens"])
            for r in rows
            if r.get("generator_completion_tokens") is not None
        ]

        reward_summaries: dict[str, dict[str, Any]] = {}
        resampling_by_metric: dict[str, dict[str, dict[str, Any]]] = {}
        for field in reward_fields:
            vals = [float(r[field]) for r in rows]
            var = pvariance(vals)
            reward_summaries[field] = {
                "min": min(vals),
                "mean": fmean(vals),
                "max": max(vals),
                "std": pstdev(vals),
                "variance": var,
                "spread": max(vals) - min(vals),
                "zero_variance": var == 0.0,
                "nonzero_count": sum(1 for v in vals if v > 0.0),
                "values": vals,
            }
            resampling_by_metric[field] = {}
            for g in group_sizes:
                resampling_by_metric[field][f"G={g}"] = resample_boundary(
                    rows,
                    group_size=g,
                    reward_field=field,
                    n_draws=n_draws,
                    seed=seed + boundary_idx * 31 + g,
                )

        per_boundary.append({
            "example_index": first.get("example_index"),
            "example_id": example_id,
            "task_id": first["task_id"],
            "boundary_seq": first["boundary_seq"],
            "covered_turns": first["covered_turns"],
            "reference_finish_reason": first["reference_finish_reason"],
            "prompt_tokens_dataset": first.get("prompt_tokens_dataset"),
            "total_samples": len(rows),
            "valid_count": len(valid_rows),
            "rejected_count": len(rejected_rows),
            "rejection_reasons": rejection_counts,
            "distinct_summaries_all": len({r["summary_sha256"] for r in rows}),
            "distinct_summaries_valid": len({r["summary_sha256"] for r in valid_rows}),
            "distinct_actor_actions": len({_actor_action_fingerprint(r) for r in rows}),
            "binary_match_count": sum(1 for r in rows if float(r["binary_reward"]) > 0.0),
            "binary_match_rate": sum(1 for r in rows if float(r["binary_reward"]) > 0.0) / len(rows),
            "mode_match_count": sum(1 for r in rows if r.get("mode_match")),
            "tools_match_count": sum(1 for r in rows if r.get("tools_match")),
            "path_match_count": sum(1 for r in rows if r.get("path_match")),
            "bash_match_count": sum(1 for r in rows if r.get("bash_match")),
            "actor_stop_count": len(stop_rows),
            "actor_stop_rate": len(stop_rows) / len(rows),
            "completion_tokens": {
                "min": min(gen_tokens) if gen_tokens else None,
                "mean": round(fmean(gen_tokens), 2) if gen_tokens else None,
                "max": max(gen_tokens) if gen_tokens else None,
            },
            "rewards": reward_summaries,
            "resampling": resampling_by_metric,
        })

    # Aggregate across all 11 boundaries for each reward metric and group size.
    aggregate_by_metric: dict[str, dict[str, dict[str, Any]]] = {}
    for field in reward_fields:
        aggregate_by_metric[field] = {}
        for g in group_sizes:
            key = f"G={g}"
            entries = [b["resampling"][field][key] for b in per_boundary]
            stop_boundaries = [b for b in per_boundary if b["reference_finish_reason"] == "stop"]
            stop_entries = [b["resampling"][field][key] for b in stop_boundaries]
            aggregate_by_metric[field][key] = {
                "group_size": g,
                "num_boundaries": len(per_boundary),
                "mean_zero_variance_rate": fmean(e["zero_variance_rate"] for e in entries),
                "mean_nonzero_variance_rate": fmean(e["nonzero_variance_rate"] for e in entries),
                "mean_binary_mixed_signal_rate": fmean(e["binary_mixed_signal_rate"] for e in entries),
                "mean_binary_at_least_one_positive_rate": fmean(
                    e["binary_at_least_one_positive_rate"] for e in entries
                ),
                "mean_reward_spread": fmean(e["mean_reward_spread"] for e in entries),
                "mean_group_std": fmean(e["mean_group_std"] for e in entries),
                "mean_group_mean_reward_std": fmean(e["group_mean_reward_std"] for e in entries),
                "mean_best_candidate_coverage": fmean(e["best_candidate_coverage"] for e in entries),
                "mean_prob_hit_full_max": fmean(e["prob_hit_full_max"] for e in entries),
                "mean_prob_hit_top_quartile": fmean(e["prob_hit_top_quartile"] for e in entries),
                "stop_boundary_at_least_one_stop_rate": (
                    fmean(e["stop_at_least_one_rate"] for e in stop_entries) if stop_entries else None
                ),
                "stop_boundary_mixed_signal_rate": (
                    fmean(e["stop_mixed_signal_rate"] for e in stop_entries) if stop_entries else None
                ),
            }

    # Usage summary.
    scored_rows = [r for r in records if r.get("status") == "scored"]
    usage_summary = {
        "total_completions": len(records),
        "valid_completions": sum(1 for r in records if r.get("valid_summary")),
        "rejected_completions": sum(1 for r in records if not r.get("valid_summary")),
        "actor_api_calls": len(scored_rows),
        "generator_prompt_tokens_total": sum(
            int(r["generator_prompt_tokens"]) for r in records if r.get("generator_prompt_tokens") is not None
        ),
        "generator_completion_tokens_total": sum(
            int(r["generator_completion_tokens"]) for r in records if r.get("generator_completion_tokens") is not None
        ),
        "actor_prompt_tokens_total": sum(
            int((r.get("actor_usage") or {}).get("prompt_tokens") or 0) for r in scored_rows
        ),
        "actor_completion_tokens_total": sum(
            int((r.get("actor_usage") or {}).get("completion_tokens") or 0) for r in scored_rows
        ),
        "actor_total_tokens_total": sum(
            int((r.get("actor_usage") or {}).get("total_tokens") or 0) for r in scored_rows
        ),
        "actor_mean_latency_ms": (
            round(fmean(float(r["actor_latency_ms"]) for r in scored_rows if r.get("actor_latency_ms") is not None), 1)
            if any(r.get("actor_latency_ms") is not None for r in scored_rows)
            else None
        ),
    }

    scorer_versions = sorted({r.get("scorer_file_sha256") for r in records if r.get("scorer_file_sha256")})
    git_shas = sorted({r.get("scorer_git_sha") for r in records if r.get("scorer_git_sha")})

    return {
        "schema_version": "office-group16-analysis-v1",
        "generated_at": _utc_now(),
        "config": {
            "group_sizes": list(group_sizes),
            "n_draws": n_draws,
            "seed": seed,
            "reward_fields": list(reward_fields),
            "scorer_git_shas": git_shas,
            "scorer_file_sha256s": scorer_versions,
        },
        "usage_summary": usage_summary,
        "aggregate_comparison": aggregate_by_metric,
        "per_boundary": per_boundary,
    }


def run_analyze(
    *,
    scored_path: Path,
    output_path: Path,
    group_sizes: tuple[int, ...] = DEFAULT_GROUP_SIZES,
    n_draws: int = 2000,
    seed: int = 42,
    include_baseline: bool = False,
) -> dict[str, Any]:
    records = [json.loads(line) for line in iter_jsonl_lines(scored_path.read_text(encoding="utf-8"))]
    reward_fields: list[str] = ["adapted_reward", "official_reward", "binary_reward"]
    if include_baseline and records and all("baseline_adapted_reward" in r for r in records):
        reward_fields.append("baseline_adapted_reward")
    report = analyze_scored_records(
        records,
        group_sizes=group_sizes,
        n_draws=n_draws,
        seed=seed,
        reward_fields=tuple(reward_fields),
    )
    atomic_write_json(output_path, report)
    print(f"[analyze] saved report to {output_path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_gen = subparsers.add_parser("generate", help="Generate 16 completions per boundary via vLLM")
    p_gen.add_argument("--office-data", type=Path, default=DEFAULT_OFFICE_DATA)
    p_gen.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "generations_176.jsonl")
    p_gen.add_argument("--endpoints", nargs="+", default=list(DEFAULT_ENDPOINTS))
    p_gen.add_argument("--model", default="g4")
    p_gen.add_argument("--num-samples", type=int, default=16)
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--max-tokens", type=int, default=1536)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--concurrency-per-endpoint", type=int, default=8)
    p_gen.add_argument("--timeout-seconds", type=float, default=300.0)
    p_gen.add_argument("--health-timeout-seconds", type=int, default=300)

    p_score = subparsers.add_parser("score", help="Score valid completions with frozen Actor")
    p_score.add_argument("--office-data", type=Path, default=DEFAULT_OFFICE_DATA)
    p_score.add_argument("--generations", type=Path, default=DEFAULT_OUTPUT_DIR / "generations_176.jsonl")
    p_score.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_176.jsonl")
    p_score.add_argument("--concurrency", type=int, default=4)
    p_score.add_argument("--max-requests", type=int, default=176)
    p_score.add_argument("--actor-retries", type=int, default=4)
    p_score.add_argument("--actor-timeout-seconds", type=float, default=120.0)

    p_rescore = subparsers.add_parser("rescore", help="Offline rescore persisted Actor replies")
    p_rescore.add_argument("--office-data", type=Path, default=DEFAULT_OFFICE_DATA)
    p_rescore.add_argument("--scored", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_176.jsonl")
    p_rescore.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_176.jsonl")
    p_rescore.add_argument("--baseline-git-ref", default=None, help="Optional git ref to also compute baseline_adapted_reward")

    p_an = subparsers.add_parser("analyze", help="Run G=4 vs G=8 vs G=16 resampling analysis")
    p_an.add_argument("--scored", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_176.jsonl")
    p_an.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "group16_analysis.json")
    p_an.add_argument("--group-sizes", type=int, nargs="+", default=list(DEFAULT_GROUP_SIZES))
    p_an.add_argument("--n-draws", type=int, default=2000)
    p_an.add_argument("--seed", type=int, default=42)
    p_an.add_argument("--include-baseline", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "generate":
        run_generate(
            office_data=args.office_data,
            output_path=args.output,
            endpoints=list(args.endpoints),
            model=args.model,
            num_samples=args.num_samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            base_seed=args.seed,
            concurrency_per_endpoint=args.concurrency_per_endpoint,
            timeout_seconds=args.timeout_seconds,
            health_timeout_s=args.health_timeout_seconds,
        )
    elif args.command == "score":
        run_score(
            office_data=args.office_data,
            generations_path=args.generations,
            output_path=args.output,
            concurrency=args.concurrency,
            max_requests=args.max_requests,
            actor_retries=args.actor_retries,
            actor_timeout_s=args.actor_timeout_seconds,
        )
    elif args.command == "rescore":
        run_rescore(
            office_data=args.office_data,
            scored_path=args.scored,
            output_path=args.output,
            baseline_git_ref=args.baseline_git_ref,
        )
    elif args.command == "analyze":
        run_analyze(
            scored_path=args.scored,
            output_path=args.output,
            group_sizes=tuple(args.group_sizes),
            n_draws=args.n_draws,
            seed=args.seed,
            include_baseline=args.include_baseline,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
