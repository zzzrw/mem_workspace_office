"""Unit tests for multi-GPU vLLM GRPO scaling, parallel MaaS scoring, and exact GRPO math."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from scripts.workbuddy_office import comem_grpo_reward, comem_grpo_vllm, train_comem_grpo


# ---------------------------------------------------------------------------
# 1. Group advantages & truncated completion masking
# ---------------------------------------------------------------------------


def test_compute_group_advantages_normalizes_and_handles_zero_variance():
    advs, mean_r, std_r = comem_grpo_vllm.compute_group_advantages([0.0, 10.0, 10.0, 0.0], eps=1e-4)
    assert mean_r == pytest.approx(5.0)
    expected_std = math.sqrt(sum((x - 5.0) ** 2 for x in (0.0, 10.0, 10.0, 0.0)) / 3.0)
    assert std_r == pytest.approx(expected_std)
    assert advs[0] == pytest.approx(-5.0 / (expected_std + 1e-4))
    assert advs[1] == pytest.approx(5.0 / (expected_std + 1e-4))
    assert sum(advs) == pytest.approx(0.0, abs=1e-9)

    zero_advs, z_mean, z_std = comem_grpo_vllm.compute_group_advantages([4.2, 4.2, 4.2, 4.2])
    assert zero_advs == [0.0, 0.0, 0.0, 0.0]
    assert z_mean == pytest.approx(4.2)
    assert z_std == 0.0

    unscaled, _, _ = comem_grpo_vllm.compute_group_advantages([1.0, 3.0], scale_rewards="none")
    assert unscaled == pytest.approx([-1.0, 1.0])

    with pytest.raises(ValueError):
        comem_grpo_vllm.compute_group_advantages([])
    with pytest.raises(ValueError):
        comem_grpo_vllm.compute_group_advantages([1.0, float("nan")])


def test_build_completion_mask_handles_truncation():
    assert comem_grpo_vllm.build_completion_mask([10, 11, 12], ended=True, mask_truncated=True) == [1, 1, 1]
    assert comem_grpo_vllm.build_completion_mask([10, 11, 12], ended=False, mask_truncated=True) == [0, 0, 0]
    assert comem_grpo_vllm.build_completion_mask([10, 11, 12], ended=False, mask_truncated=False) == [1, 1, 1]
    assert comem_grpo_vllm.build_completion_mask([], ended=False, mask_truncated=True) == []


# ---------------------------------------------------------------------------
# 2. Exact GRPO clipped surrogate loss + Schulman k3 KL + DDP-safe zero mask
# ---------------------------------------------------------------------------


def test_compute_grpo_loss_clipped_surrogate_and_k3_kl():
    torch = pytest.importorskip("torch")

    # Positive advantage with ratio > 1 + eps_high -> high-clipped to 1.2
    old_lp = torch.tensor([-2.0, -2.0, -2.0])
    cur_lp = torch.tensor([-1.5, -2.0, -2.0], requires_grad=True)  # exp(0.5) = 1.6487 > 1.2
    ref_lp = torch.tensor([-2.0, -2.0, -2.0])
    mask = torch.tensor([1, 1, 1])

    out = comem_grpo_vllm.compute_grpo_loss(
        cur_lp, old_lp, ref_lp, mask, advantage=2.0, beta=0.1, epsilon_low=0.2, epsilon_high=0.2,
    )
    # Token 0 clipped: -min(1.6487*2, 1.2*2) = -2.4; tokens 1,2 unclipped: -2.0 each -> pg_mean = -6.4/3
    assert out["pg_loss"].item() == pytest.approx(-6.4 / 3.0, rel=1e-5)
    # Token 0 KL: exp(-0.5) - (-0.5) - 1; tokens 1,2 KL: 0
    expected_kl = (math.exp(-0.5) - (-0.5) - 1.0) / 3.0
    assert out["kl"].item() == pytest.approx(expected_kl, rel=1e-5)
    assert out["loss"].item() == pytest.approx(-6.4 / 3.0 + 0.1 * expected_kl, rel=1e-5)
    assert out["clip_high"].item() == pytest.approx(1.0 / 3.0)
    assert out["clip_low"].item() == pytest.approx(0.0)
    assert out["clip_region"].item() == pytest.approx(1.0 / 3.0)

    out["loss"].backward()
    assert cur_lp.grad is not None
    # On clipped token 0, pg grad is 0, only KL grad remains: beta * (-exp(-0.5) + 1) / 3
    expected_grad0 = 0.1 * (-math.exp(-0.5) + 1.0) / 3.0
    assert cur_lp.grad[0].item() == pytest.approx(expected_grad0, rel=1e-5)
    # On unclipped token 1 (ratio=1, ref==cur): pg grad = -adv/3 = -2/3, kl grad = 0
    assert cur_lp.grad[1].item() == pytest.approx(-2.0 / 3.0, rel=1e-5)


def test_compute_grpo_loss_negative_advantage_low_clip_and_zero_mask_ddp_safety():
    torch = pytest.importorskip("torch")

    # Negative advantage with ratio < 1 - eps_low -> low-clipped to 0.8
    old_lp = torch.tensor([-1.0, -1.0])
    cur_lp = torch.tensor([-1.5, -1.0], requires_grad=True)  # exp(-0.5) = 0.6065 < 0.8
    mask = torch.tensor([1, 1])
    out = comem_grpo_vllm.compute_grpo_loss(
        cur_lp, old_lp, None, mask, advantage=-3.0, beta=0.0, epsilon_low=0.2, epsilon_high=0.2,
    )
    # Token 0: min(0.6065*-3=-1.8196, 0.8*-3=-2.4) = -2.4 -> -(-2.4) = +2.4
    # Token 1: -(-3.0) = +3.0 -> mean = 2.7
    assert out["loss"].item() == pytest.approx(2.7, rel=1e-5)
    assert out["clip_low"].item() == pytest.approx(0.5)

    # Zero mask (truncated completion): loss must be 0.0 AND backward() must succeed cleanly with zero grads.
    cur_lp_masked = torch.tensor([-1.2, -0.8, -2.1], requires_grad=True)
    zero_mask = torch.tensor([0, 0, 0])
    out_zero = comem_grpo_vllm.compute_grpo_loss(
        cur_lp_masked, cur_lp_masked.detach(), cur_lp_masked.detach(), zero_mask, advantage=1.5, beta=0.05,
    )
    assert out_zero["loss"].item() == 0.0
    assert out_zero["valid_tokens"].item() == 0.0
    out_zero["loss"].backward()
    assert cur_lp_masked.grad is not None
    assert torch.all(cur_lp_masked.grad == 0.0)


def test_compute_completion_logps_uses_logits_to_keep_and_ddp_unwrap():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    class TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab, bias=False)
            self.seen_logits_to_keep: list[int] = []

        def forward(self, input_ids, attention_mask=None, logits_to_keep=0, use_cache=False):
            self.seen_logits_to_keep.append(int(logits_to_keep))
            h = self.emb(input_ids)
            if logits_to_keep:
                h = h[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=self.head(h))

    class FakeDDPWrapper(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args, **kwargs):
            return self.module(*args, **kwargs)

    torch.manual_seed(0)
    base = TinyCausalLM()
    wrapped = FakeDDPWrapper(base)
    prompt_ids = [1, 2, 3, 4, 5, 6]
    comp_ids = [7, 8, 9, 10, 11]

    logps = comem_grpo_vllm.compute_completion_logps(
        wrapped, prompt_ids, comp_ids, device=torch.device("cpu"), chunk_size=2,
    )
    assert base.seen_logits_to_keep == [len(comp_ids) + 1]

    full_ids = torch.tensor([prompt_ids + comp_ids])
    full_logits = base.head(base.emb(full_ids))
    shift_logits = full_logits[:, len(prompt_ids) - 1 : -1, :]
    expected = F.log_softmax(shift_logits, dim=-1).gather(-1, torch.tensor([comp_ids]).unsqueeze(-1)).squeeze(0).squeeze(-1)
    assert torch.allclose(logps, expected, atol=1e-6)


def test_shard_items_for_ddp_even_and_uneven():
    items = [
        {"prompt_ids": [1, 2, 3], "completion_ids": [4, 5], "mask": [1, 1], "advantage": float(i)}
        for i in range(8)
    ]
    r0 = comem_grpo_vllm.shard_items_for_ddp(items, world_size=2, rank=0)
    r1 = comem_grpo_vllm.shard_items_for_ddp(items, world_size=2, rank=1)
    assert len(r0) == 4 and len(r1) == 4
    assert all(not x["is_dummy"] for x in r0 + r1)
    assert [x["advantage"] for x in r0] == [0.0, 2.0, 4.0, 6.0]
    assert [x["advantage"] for x in r1] == [1.0, 3.0, 5.0, 7.0]

    odd_items = items[:3]
    o0 = comem_grpo_vllm.shard_items_for_ddp(odd_items, world_size=2, rank=0)
    o1 = comem_grpo_vllm.shard_items_for_ddp(odd_items, world_size=2, rank=1)
    assert len(o0) == len(o1) == 2
    assert o0[0]["is_dummy"] is False and o0[1]["is_dummy"] is False
    assert o1[0]["is_dummy"] is False and o1[1]["is_dummy"] is True
    assert o1[1]["mask"] == [0]


def test_train_step_skips_masked_items_without_updating_momentum(monkeypatch):
    torch = pytest.importorskip("torch")
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.9)
    forwarded = []

    def fake_logps(model, prompt_ids, completion_ids, *, device, chunk_size):
        forwarded.append(completion_ids)
        return parameter.reshape(1)

    monkeypatch.setattr(comem_grpo_vllm, "compute_completion_logps", fake_logps)
    rank_args = {
        "model": None,
        "base_peft": None,
        "optimizer": optimizer,
        "trainable_params": [parameter],
        "device": torch.device("cpu"),
        "world_size": 1,
        "rank": 0,
        "config": SimpleNamespace(
            ppo_epochs=1, beta=0.0, logp_chunk_size=1, epsilon_low=0.2, epsilon_high=0.2, grad_clip=10.0,
        ),
    }
    active = {"prompt_ids": [1], "completion_ids": [2], "mask": [1], "advantage": 2.0}
    truncated = {"prompt_ids": [1], "completion_ids": [3], "mask": [0], "advantage": -2.0}
    update = comem_grpo_vllm._run_train_step_on_rank(step_items=[active, truncated], **rank_args)
    assert update["loss"] == pytest.approx(-1.0)
    assert update["optimizer_updates"] == 1
    assert parameter.item() == pytest.approx(0.1)

    no_update = comem_grpo_vllm._run_train_step_on_rank(step_items=[truncated], **rank_args)
    assert no_update["optimizer_updates"] == 0
    assert parameter.item() == pytest.approx(0.1)
    assert forwarded == [[2]]


def test_failed_vllm_training_preserves_partial_metrics(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "run"

    def failed_update(args, report):
        train_comem_grpo.atomic_write_json(
            args.output_dir / "metrics.json", {**report, "phase": "training", "completed_steps": 1},
        )
        raise RuntimeError("rank exited")

    monkeypatch.setattr(train_comem_grpo, "_vllm_multi_gpu_update", failed_update)
    with pytest.raises(RuntimeError, match="rank exited"):
        train_comem_grpo.main(["--backend", "vllm", "--model-dir", str(model_dir), "--output-dir", str(output_dir)])
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "error"
    assert metrics["phase"] == "training"
    assert metrics["completed_steps"] == 1


def test_ddp_launcher_closes_owned_rollouts_when_interrupted(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import torch.multiprocessing as mp

    events = []

    class FakeCluster:
        clients = [SimpleNamespace(base_url="http://127.0.0.1:8140")]

        def __enter__(self):
            events.append("rollouts_started")
            return self

        def __exit__(self, *_):
            events.append("rollouts_closed")

    class FakeWorker:
        def is_alive(self):
            return "worker_terminated" not in events

        def terminate(self):
            events.append("worker_terminated")

        def join(self, timeout):
            events.append("worker_joined")

    class FakeWorkers:
        processes = [FakeWorker()]

        def join(self):
            raise KeyboardInterrupt

    def fake_spawn(worker_entrypoint, args, nprocs, join):
        assert args[2]["rollout_urls"] == ["http://127.0.0.1:8140"]
        assert nprocs == 2 and join is False
        return FakeWorkers()

    monkeypatch.setattr(comem_grpo_vllm, "_make_rollout_cluster", lambda _: FakeCluster())
    monkeypatch.setattr(comem_grpo_vllm, "query_gpu_memory_used", lambda: {5: 4, 6: 4})
    monkeypatch.setattr(mp, "spawn", fake_spawn)
    config = comem_grpo_vllm.VllmGrpoConfig(
        model_dir=tmp_path, output_dir=tmp_path,
        topology=comem_grpo_vllm.GpuTopology("custom", (4,), (5, 6), (), managed=True),
    )
    with pytest.raises(KeyboardInterrupt):
        comem_grpo_vllm.run_vllm_grpo_training(
            config=config, rows=[], examples=[], mode="synthetic", reward_kwargs={},
            tensorboard_dir=None, base_report={"status": "started"},
        )
    assert events == ["rollouts_started", "worker_terminated", "worker_joined", "rollouts_closed"]


# ---------------------------------------------------------------------------
# 3. Parallel MaaS Actor reward scoring (ordering, thread safety, budget cap)
# ---------------------------------------------------------------------------


def _make_dummy_office_example(example_id: str = "ex-parallel") -> dict:
    from mem_demo.benchmarks.workbuddy_office.strict_proxy import ALLOWED_TOOLS

    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Office tool {name}",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
            },
        }
        for name in sorted(ALLOWED_TOOLS)
    ]
    return {
        "example_id": example_id,
        "task_id": "dummy-task",
        "source_trajectory_sha256": "abc123",
        "prompt_sha256": "def456",
        "boundary_seq": 6,
        "covered_turns": 1,
        "instruction": "Complete the worksheet.",
        "history": [
            {"role": "system", "content": "You are an office agent."},
            {"role": "user", "content": "Complete the worksheet."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path":"a.csv"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
        "tools": tools,
        "reference": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "ref1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path":"target.csv"}'}},
            ],
        },
        "reference_finish_reason": "tool_calls",
    }


def test_parallel_office_reward_preserves_order_and_enforces_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(comem_grpo_reward, "load_credentials", lambda _: {"MAAS_API_KEY": "test-key"})
    monkeypatch.setattr(comem_grpo_reward, "resolve_credential", lambda env, creds: "test-key")

    call_lock = threading.Lock()
    call_count = 0
    active_threads = 0
    max_concurrent = 0

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def complete(self, payload):
            nonlocal call_count, active_threads, max_concurrent
            with call_lock:
                call_count += 1
                active_threads += 1
                max_concurrent = max(max_concurrent, active_threads)
            try:
                # Extract summary marker from projected user message to control latency & outcome
                blob = json.dumps(payload["messages"])
                if "SLOW_MATCH" in blob:
                    time.sleep(0.08)
                    arg = '{"file_path":"target.csv"}'
                elif "FAST_MISS" in blob:
                    time.sleep(0.01)
                    arg = '{"file_path":"wrong.csv"}'
                else:
                    time.sleep(0.03)
                    arg = '{"file_path":"target.csv"}'
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "Read", "arguments": arg}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            finally:
                with call_lock:
                    active_threads -= 1

    monkeypatch.setattr(comem_grpo_reward, "OpenAICompatibleChatClient", FakeClient)

    audits: list[dict] = []
    score_fn = comem_grpo_reward.build_office_reward(
        [_make_dummy_office_example()],
        tmp_path / "out-order",
        max_requests=10,
        reward_scheme="binary",
        max_workers=4,
        require_actor_model=comem_grpo_reward.FROZEN_ACTOR_MODEL,
        on_audit=audits.append,
    )

    completions = ["SLOW_MATCH", "FAST_MISS", "TRUNCATED", "MED_MATCH", ""]
    ended = [True, True, False, True, True]
    rewards = score_fn(completions=completions, example_id=["ex-parallel"] * 5, completion_ended=ended)

    assert rewards == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert call_count == 3  # Rejected items must not consume request budget
    assert max_concurrent >= 2  # Actually executed in parallel
    assert [a["status"] for a in audits] == ["scored", "scored", "rejected_summary", "scored", "rejected_summary"]
    assert [a["reward"] for a in audits] == [1.0, 0.0, 0.0, 1.0, 0.0]

    # Strict budget cap under parallel execution: max_requests=2 with 5 valid completions must never exceed 2 calls.
    call_count = 0
    budget_audits: list[dict] = []
    tight_score = comem_grpo_reward.build_office_reward(
        [_make_dummy_office_example()],
        tmp_path / "out-budget",
        max_requests=2,
        reward_scheme="binary",
        max_workers=4,
        on_audit=budget_audits.append,
    )
    with pytest.raises(RuntimeError, match="exhausted its 2-request budget"):
        tight_score(
            completions=["SLOW_MATCH", "FAST_MISS", "MED_MATCH", "SLOW_MATCH", "FAST_MISS"],
            example_id=["ex-parallel"] * 5,
            completion_ended=[True] * 5,
        )
    assert call_count == 2
    assert [a["status"] for a in budget_audits] == ["scored", "scored", "request_budget_exhausted"]


def test_build_office_reward_validates_workers_and_actor_model(tmp_path):
    dummy = [_make_dummy_office_example()]
    for bad_workers in (0, -2, True):
        with pytest.raises(ValueError, match="max_workers"):
            comem_grpo_reward.build_office_reward(dummy, tmp_path, max_workers=bad_workers)
    with pytest.raises(ValueError, match="frozen Actor"):
        comem_grpo_reward.build_office_reward(dummy, tmp_path, require_actor_model="deepseek-chat")


def test_parallel_office_reward_audits_sibling_calls_after_actor_error(tmp_path, monkeypatch):
    monkeypatch.setattr(comem_grpo_reward, "load_credentials", lambda _: {})
    monkeypatch.setattr(comem_grpo_reward, "resolve_credential", lambda env, creds: "test-key")

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def complete(self, payload):
            example = _make_dummy_office_example()
            reply = example["reference"]
            if any("BROKEN" in (message.get("content") or "") for message in payload["messages"]):
                reply["tool_calls"][0]["function"]["arguments"] = "{private body"
            return {"choices": [{"message": reply, "finish_reason": "tool_calls"}]}

    monkeypatch.setattr(comem_grpo_reward, "OpenAICompatibleChatClient", FakeClient)
    audits = []
    score_fn = comem_grpo_reward.build_office_reward(
        [_make_dummy_office_example()], tmp_path, max_workers=2, on_audit=audits.append,
    )
    with pytest.raises(RuntimeError, match="Frozen Actor failed.*ToolArgumentsDecodeError"):
        score_fn(completions=["BROKEN", "MATCH"], example_id=["ex-parallel"] * 2)

    assert [entry["status"] for entry in audits] == ["actor_error", "scored"]
    assert [entry["request_number"] for entry in audits] == [1, 2]
    assert audits[0]["tool_name"] == "Read"
    audit_text = (tmp_path / "office_rewards.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line) for line in audit_text.splitlines()] == audits
    assert "private body" not in audit_text


# ---------------------------------------------------------------------------
# 4. vLLM LoRA hot-reload protocol & parallel rollout batching (mocked HTTP)
# ---------------------------------------------------------------------------


def test_vllm_cluster_hot_reload_and_parallel_rollouts(tmp_path):
    server_states = {
        "http://mock-vllm-0": {"models": ["base-policy"], "loads": [], "unloads": [], "completions": []},
        "http://mock-vllm-1": {"models": ["base-policy"], "loads": [], "unloads": [], "completions": []},
    }

    def make_transport(server_url: str) -> httpx.MockTransport:
        state = server_states[server_url]

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/health":
                return httpx.Response(200)
            if path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": m} for m in state["models"]]})
            if path == "/v1/load_lora_adapter":
                body = json.loads(request.content.decode("utf-8"))
                state["loads"].append(body)
                if body["lora_name"] not in state["models"]:
                    state["models"].append(body["lora_name"])
                return httpx.Response(200, text="Success")
            if path == "/v1/unload_lora_adapter":
                body = json.loads(request.content.decode("utf-8"))
                state["unloads"].append(body["lora_name"])
                if body["lora_name"] in state["models"]:
                    state["models"].remove(body["lora_name"])
                return httpx.Response(200, text="Success")
            if path == "/v1/completions":
                body = json.loads(request.content.decode("utf-8"))
                state["completions"].append(body)
                n = body["n"]
                # Return choices out of order intentionally to verify index sorting,
                # and omit trailing EOS on choice 0 (finish_reason=stop) to verify EOS append.
                choices = [
                    {
                        "index": 1,
                        "text": f"len-trunc-{body['model']}",
                        "token_ids": [101, 102, 103],
                        "finish_reason": "length",
                    },
                    {
                        "index": 0,
                        "text": f"clean-stop-{body['model']}",
                        "token_ids": [201, 202],
                        "finish_reason": "stop",
                    },
                ][:n]
                return httpx.Response(200, json={"choices": choices})
            return httpx.Response(404)

        return httpx.MockTransport(handler)

    clients = [
        comem_grpo_vllm.VllmRolloutClient(url, transport=make_transport(url))
        for url in server_states
    ]
    topology = comem_grpo_vllm.GpuTopology(
        mode="external", rollout_gpus=(), train_gpus=(6, 7), vllm_urls=tuple(server_states), managed=False,
    )
    sync_dir = tmp_path / "sync"
    adapter_v0 = tmp_path / "adapter_v0"
    adapter_v0.mkdir()
    (adapter_v0 / "adapter_model.safetensors").write_bytes(b"weights-step-0")
    (adapter_v0 / "adapter_config.json").write_text('{"r": 16}')

    adapter_v1 = tmp_path / "adapter_v1"
    adapter_v1.mkdir()
    (adapter_v1 / "adapter_model.safetensors").write_bytes(b"weights-step-1-updated")
    (adapter_v1 / "adapter_config.json").write_text('{"r": 16}')

    with comem_grpo_vllm.VllmRolloutCluster(
        topology=topology,
        model_dir=tmp_path,
        sync_dir=sync_dir,
        container_sync_dir="/lora_sync",
        clients=clients,
    ) as cluster:
        info0 = cluster.sync_lora_adapter(adapter_v0, step=0)
        assert info0["lora_name"] == "policy-step-0000"
        for url, state in server_states.items():
            assert state["loads"][-1] == {"lora_name": "policy-step-0000", "lora_path": "/lora_sync/step_0000"}
            assert "policy-step-0000" in state["models"]

        prompts = [
            {"example_id": "p0", "prompt_ids": [10, 20, 30]},
            {"example_id": "p1", "prompt_ids": [40, 50, 60]},
        ]
        batch = cluster.generate_batch(
            prompts,
            model_name=info0["lora_name"],
            num_generations=2,
            max_completion_length=32,
            temperature=1.0,
            seed=42,
            suppress_tokens=[999],
            eos_token_ids=[248046],
        )
        assert len(batch) == 2
        # Verify both servers received one prompt each with logit_bias & exact prompt_ids
        assert len(server_states["http://mock-vllm-0"]["completions"]) == 1
        assert len(server_states["http://mock-vllm-1"]["completions"]) == 1
        req0 = server_states["http://mock-vllm-0"]["completions"][0]
        assert req0["prompt"] == [10, 20, 30]
        assert req0["logit_bias"] == {"999": -100.0}
        assert req0["return_token_ids"] is True
        # Choice 0 was re-sorted to index 0 and had EOS 248046 appended
        assert batch[0][0]["ended"] is True
        assert batch[0][0]["token_ids"] == [201, 202, 248046]
        assert batch[0][1]["ended"] is False
        assert batch[0][1]["token_ids"] == [101, 102, 103]

        # Step 1 hot-reload must load new adapter with new hash AND unload step 0
        info1 = cluster.sync_lora_adapter(adapter_v1, step=1)
        assert info1["lora_name"] == "policy-step-0001"
        assert info1["adapter_sha256"] != info0["adapter_sha256"]
        for state in server_states.values():
            assert state["unloads"] == ["policy-step-0000"]
            assert "policy-step-0000" not in state["models"]
            assert "policy-step-0001" in state["models"]


# ---------------------------------------------------------------------------
# 5. 2-GPU / 4-GPU topology resolution & CLI validation
# ---------------------------------------------------------------------------


def test_resolve_gpu_topology_4gpu_preferred_and_2gpu_fallback():
    # 4-GPU preferred when >=4 allowed GPUs are free
    topo4 = comem_grpo_vllm.resolve_gpu_topology(
        auto_gpus=True, allowed_gpus=(0, 4, 5, 6, 7), free_gpus=(0, 4, 5, 6, 7),
    )
    assert topo4.mode == "4gpu"
    assert topo4.rollout_gpus == (0, 4)
    assert topo4.train_gpus == (5, 6)
    assert topo4.managed is True

    # 2-GPU automatic fallback when only 2 allowed GPUs are free
    topo2 = comem_grpo_vllm.resolve_gpu_topology(
        auto_gpus=True, allowed_gpus=(0, 4, 5, 6, 7), free_gpus=(6, 7),
    )
    assert topo2.mode == "2gpu"
    assert topo2.rollout_gpus == (6,)
    assert topo2.train_gpus == (7,)
    assert topo2.managed is True

    # Fail closed if < 2 free GPUs
    with pytest.raises(RuntimeError, match="at least 2 free GPUs"):
        comem_grpo_vllm.resolve_gpu_topology(auto_gpus=True, free_gpus=(7,))

    # Reject overlapping rollout & train GPUs
    with pytest.raises(ValueError, match="disjoint"):
        comem_grpo_vllm.resolve_gpu_topology(rollout_gpus=(6,), train_gpus=(6,))

    # Reject forbidden GPU outside allowed_gpus
    with pytest.raises(ValueError, match="outside allowed GPUs"):
        comem_grpo_vllm.resolve_gpu_topology(rollout_gpus=(1,), train_gpus=(7,), allowed_gpus=(0, 4, 5, 6, 7))

    # External vLLM URLs
    topo_ext = comem_grpo_vllm.resolve_gpu_topology(
        vllm_urls=("http://127.0.0.1:8140/",), train_gpus=(7,),
    )
    assert topo_ext.mode == "external"
    assert topo_ext.managed is False
    assert topo_ext.vllm_urls == ("http://127.0.0.1:8140",)
    assert topo_ext.train_gpus == (7,)


def test_train_cli_validation_for_scaler_flags(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")

    # Group size outside 2..16 rejected
    for bad_g in ("1", "17"):
        with pytest.raises(SystemExit):
            train_comem_grpo.main([
                "--model-dir", str(model_dir),
                "--output-dir", str(tmp_path / f"bad-g-{bad_g}"),
                "--num-generations", bad_g,
            ])

    # --backend trl cannot be combined with --auto-gpus
    with pytest.raises(SystemExit):
        train_comem_grpo.main([
            "--model-dir", str(model_dir),
            "--output-dir", str(tmp_path / "bad-backend"),
            "--backend", "trl",
            "--auto-gpus",
        ])

    # Invalid URL rejected
    with pytest.raises(SystemExit):
        train_comem_grpo.main([
            "--model-dir", str(model_dir),
            "--output-dir", str(tmp_path / "bad-url"),
            "--vllm-urls", "ftp://127.0.0.1:8140",
        ])

    # Parser accepts full 4-GPU / 2-GPU flags cleanly
    parser = train_comem_grpo.build_parser()
    parsed = parser.parse_args([
        "--mode", "office",
        "--model-dir", str(model_dir),
        "--output-dir", str(tmp_path / "ok-out"),
        "--num-generations", "16",
        "--epochs", "2",
        "--prompts-per-step", "4",
        "--actor-workers", "8",
        "--actor-temperature", "0.0",
        "--auto-gpus",
        "--allowed-gpus", "0,4,5,6,7",
    ])
    assert parsed.num_generations == 16
    assert parsed.prompts_per_step == 4
    assert parsed.actor_workers == 8
    assert parsed.actor_temperature == 0.0
    assert train_comem_grpo._resolve_backend(parsed) == "vllm"


def test_prepare_vllm_model_mounts_uses_zero_copy_weight_overlay(tmp_path):
    model_dir = tmp_path / "merged_v2"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5"}')
    (model_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen3_5Tokenizer"}')
    (model_dir / "model.safetensors").write_bytes(b"fake-weights-payload")

    tok_dir = tmp_path / "base_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}')
    (tok_dir / "tokenizer.json").write_text("{}")
    (tok_dir / "model.safetensors").write_bytes(b"should-not-copy")

    staging = tmp_path / "staging"
    mounts = comem_grpo_vllm.prepare_vllm_model_mounts(model_dir, tok_dir, staging)
    assert mounts == [
        (staging.resolve(), "/model"),
        ((model_dir / "model.safetensors").resolve(), "/model/model.safetensors"),
    ]
    assert json.loads((staging / "tokenizer_config.json").read_text())["tokenizer_class"] == "Qwen2Tokenizer"
    assert json.loads((staging / "config.json").read_text())["model_type"] == "qwen3_5"
    # Zero-copy: staged weight placeholder must be 0 bytes (overlaid by bind mount).
    assert (staging / "model.safetensors").stat().st_size == 0

