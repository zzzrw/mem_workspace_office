"""Decoupled multi-GPU vLLM rollout + PyTorch/PEFT GRPO training engine.

Supports:
- 4-GPU preferred topology: 2 managed vLLM rollout GPUs + 2 DDP training GPUs.
- 2-GPU automatic fallback topology: 1 managed vLLM rollout GPU + 1 training GPU.
- External vLLM endpoints (``--vllm-urls``) for pre-started servers or mock tests.
- Exact micro-batched (``B=1``) completion logprobs via ``logits_to_keep`` + chunked
  cross-entropy (never materializing full ``[1, prompt_len, vocab_size]`` logits).
- Zero-extra-memory reference logprobs via PEFT ``model.disable_adapter()``.
- Exact clipped GRPO surrogate loss + Schulman k3 KL penalty + truncated-completion
  masking + group advantage normalization with zero-variance protection.
- Atomic versioned LoRA adapter hot-reload across all vLLM rollout servers after
  every optimizer step (fresh ``lora_name`` per step to prevent stale prefix-cache
  reuse across policy updates, unloading previous step adapters automatically).
"""

from __future__ import annotations

import atexit
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import socket
from statistics import pvariance
import subprocess
import tempfile
import time
from typing import Any
import uuid

import httpx

from scripts.workbuddy_office.comem_grpo_tensorboard import add_rollout_scalars, add_scalars
from scripts.workbuddy_office.train_comem_sft import (
    DEFAULT_LORA_TARGET_MODULES,
    _load_base_model,
    _model_accepts_logits_to_keep,
    _resolve_backbone_and_lm_head,
    atomic_write_json,
    select_lora_target_modules,
    shifted_supervised_window,
)


DEFAULT_VLLM_IMAGE = "sha256:22bea3378819e053d989c577bcea71ded9cc80b7e63c7abb359389d673787f18"
DEFAULT_VLLM_BASE_MODEL_NAME = "base-policy"
DEFAULT_VLLM_FALLBACK_TOKENIZER_DIRS: tuple[Path, ...] = (
    Path("/data3/zrw/models/Qwen3.5-4B"),
    Path("runs/stage35-dev-regression-20261206-003947/serving-model"),
)
DEFAULT_MAX_FREE_GPU_MIB = 256
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuTopology:
    """Resolved rollout + training GPU layout."""

    mode: str  # "4gpu", "2gpu", "custom", "external"
    rollout_gpus: tuple[int, ...]
    train_gpus: tuple[int, ...]
    vllm_urls: tuple[str, ...]
    managed: bool


@dataclass(frozen=True)
class VllmGrpoConfig:
    """Configuration for decoupled vLLM rollout + PyTorch/PEFT GRPO training."""

    model_dir: Path
    output_dir: Path
    topology: GpuTopology
    num_generations: int = 8
    prompts_per_step: int = 2
    epochs: int = 1
    max_steps: int = 0
    ppo_epochs: int = 1
    max_prompt_tokens: int = 29_000
    max_completion_length: int = 1536
    temperature: float = 1.0
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    beta: float = 0.01
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    grad_clip: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    seed: int = 42
    mask_truncated_completions: bool = True
    scale_rewards: str = "group"
    save_every: int = 0
    vllm_image: str = DEFAULT_VLLM_IMAGE
    vllm_tokenizer_dir: Path | None = None
    vllm_sync_dir: Path | None = None
    vllm_container_sync_dir: str = "/lora_sync"
    vllm_gpu_memory_utilization: float = 0.80
    vllm_max_model_len: int | None = None
    vllm_port_base: int = 8140
    vllm_startup_timeout_s: int = 360
    vllm_request_timeout_s: float = 600.0
    logp_chunk_size: int = 256


def parse_gpu_id_list(spec: str | None) -> tuple[int, ...] | None:
    """Parse a comma-separated list of non-negative GPU indices."""
    if spec is None:
        return None
    parts = [part.strip() for part in spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("GPU ID list must not be empty")
    ids: list[int] = []
    seen: set[int] = set()
    for part in parts:
        try:
            gpu_id = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid GPU ID {part!r}") from exc
        if gpu_id < 0:
            raise ValueError(f"GPU ID must be non-negative, got {gpu_id}")
        if gpu_id in seen:
            raise ValueError(f"Duplicate GPU ID {gpu_id} in {spec!r}")
        seen.add(gpu_id)
        ids.append(gpu_id)
    return tuple(ids)


def parse_url_list(spec: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated list of HTTP(S) vLLM base URLs."""
    if spec is None:
        return None
    urls = [part.strip().rstrip("/") for part in spec.split(",") if part.strip()]
    if not urls:
        raise ValueError("vLLM URL list must not be empty")
    for url in urls:
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError(f"Invalid vLLM URL {url!r}; expected http:// or https://")
    return tuple(urls)


def query_gpu_memory_used() -> dict[int, int]:
    """Return ``{physical_gpu_index: memory_used_mib}`` from ``nvidia-smi``."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    usage: dict[int, int] = {}
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            usage[int(parts[0])] = int(parts[1])
    return usage


def query_free_gpus(
    allowed_gpus: Sequence[int] | None = None,
    *,
    max_used_mib: int = DEFAULT_MAX_FREE_GPU_MIB,
) -> list[int]:
    """Return sorted physical GPU IDs currently using at most ``max_used_mib`` MiB."""
    usage = query_gpu_memory_used()
    allowed = set(allowed_gpus) if allowed_gpus is not None else None
    return sorted(
        gpu_id
        for gpu_id, used in usage.items()
        if used <= max_used_mib and (allowed is None or gpu_id in allowed)
    )


def _require_free_training_gpus(gpu_ids: Sequence[int]) -> None:
    gpu_usage = query_gpu_memory_used()
    for gpu_id in gpu_ids:
        used = gpu_usage.get(gpu_id)
        if used is None:
            raise RuntimeError(f"Training GPU {gpu_id} not found in nvidia-smi")
        if used > DEFAULT_MAX_FREE_GPU_MIB:
            raise RuntimeError(
                f"Training GPU {gpu_id} already uses {used} MiB, above the {DEFAULT_MAX_FREE_GPU_MIB} MiB limit"
            )


def resolve_gpu_topology(
    *,
    rollout_gpus: Sequence[int] | None = None,
    train_gpus: Sequence[int] | None = None,
    vllm_urls: Sequence[str] | None = None,
    auto_gpus: bool = False,
    allowed_gpus: Sequence[int] | None = None,
    free_gpus: Sequence[int] | None = None,
    max_used_mib: int = DEFAULT_MAX_FREE_GPU_MIB,
) -> GpuTopology:
    """Resolve and validate a 4-GPU (preferred), 2-GPU (fallback), custom, or external topology."""
    allowed_set = set(allowed_gpus) if allowed_gpus is not None else None
    if vllm_urls and rollout_gpus:
        raise ValueError("Cannot specify both --vllm-urls and --rollout-gpus")

    if vllm_urls:
        if train_gpus is None:
            if auto_gpus:
                avail = list(free_gpus) if free_gpus is not None else query_free_gpus(
                    allowed_gpus=allowed_gpus, max_used_mib=max_used_mib,
                )
                if not avail:
                    raise RuntimeError("No free training GPUs available for external vLLM mode")
                chosen_train = tuple(avail[: min(2, len(avail))])
            else:
                chosen_train = (0,)
        else:
            chosen_train = tuple(train_gpus)
        if not chosen_train:
            raise ValueError("At least one training GPU is required")
        if allowed_set is not None and any(g not in allowed_set for g in chosen_train):
            raise ValueError(f"Training GPUs {chosen_train} outside allowed GPUs {sorted(allowed_set)}")
        return GpuTopology(
            mode="external",
            rollout_gpus=(),
            train_gpus=chosen_train,
            vllm_urls=tuple(u.rstrip("/") for u in vllm_urls),
            managed=False,
        )

    if auto_gpus:
        if rollout_gpus or train_gpus:
            raise ValueError("Cannot combine --auto-gpus with explicit --rollout-gpus or --train-gpus")
        avail = list(free_gpus) if free_gpus is not None else query_free_gpus(
            allowed_gpus=allowed_gpus, max_used_mib=max_used_mib,
        )
        if allowed_set is not None:
            avail = [g for g in avail if g in allowed_set]
        if len(avail) >= 4:
            return GpuTopology(
                mode="4gpu",
                rollout_gpus=(avail[0], avail[1]),
                train_gpus=(avail[2], avail[3]),
                vllm_urls=(),
                managed=True,
            )
        if len(avail) >= 2:
            return GpuTopology(
                mode="2gpu",
                rollout_gpus=(avail[0],),
                train_gpus=(avail[1],),
                vllm_urls=(),
                managed=True,
            )
        raise RuntimeError(
            f"Multi-GPU vLLM GRPO requires at least 2 free GPUs (4 preferred), found {len(avail)}: {avail}"
        )

    if not rollout_gpus or not train_gpus:
        raise ValueError("Managed vLLM mode requires both --rollout-gpus and --train-gpus (or --auto-gpus)")
    r_tuple = tuple(rollout_gpus)
    t_tuple = tuple(train_gpus)
    if set(r_tuple) & set(t_tuple):
        raise ValueError(f"Rollout GPUs {r_tuple} and training GPUs {t_tuple} must be disjoint")
    if allowed_set is not None:
        disallowed = [g for g in (*r_tuple, *t_tuple) if g not in allowed_set]
        if disallowed:
            raise ValueError(f"Requested GPUs {disallowed} outside allowed GPUs {sorted(allowed_set)}")
    if len(r_tuple) == 2 and len(t_tuple) == 2:
        mode = "4gpu"
    elif len(r_tuple) == 1 and len(t_tuple) == 1:
        mode = "2gpu"
    else:
        mode = "custom"
    return GpuTopology(
        mode=mode,
        rollout_gpus=r_tuple,
        train_gpus=t_tuple,
        vllm_urls=(),
        managed=True,
    )


def physical_to_torch_device_index(physical_gpu_id: int) -> int:
    """Map a physical GPU ID to the local PyTorch CUDA index respecting ``CUDA_VISIBLE_DEVICES``."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return physical_gpu_id
    entries = [part.strip() for part in visible.split(",") if part.strip()]
    target = str(physical_gpu_id)
    if target in entries:
        return entries.index(target)
    raise RuntimeError(
        f"Physical GPU {physical_gpu_id} is not exposed in CUDA_VISIBLE_DEVICES={visible!r}"
    )


def prepare_vllm_model_mounts(
    model_dir: Path,
    tokenizer_dir: Path | None,
    staging_dir: Path,
) -> list[tuple[Path, str]]:
    """Build read-only Docker bind mounts for ``/model`` with zero-copy weight overlays.

    When ``model_dir`` uses Transformers v5 ``Qwen3_5Tokenizer`` (incompatible with vLLM's
    bundled Transformers 4.x ``AutoProcessor``/``AutoTokenizer``), stages the small
    v4-compatible tokenizer/processor metadata from ``tokenizer_dir`` alongside ``model_dir``'s
    ``config.json``, and bind-mounts each ``*.safetensors`` weight shard directly over
    ``/model/<shard>`` with zero weight copying.
    """
    model_dir = model_dir.resolve()
    if tokenizer_dir is None:
        return [(model_dir, "/model")]

    tokenizer_dir = tokenizer_dir.resolve()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Copy small metadata/tokenizer/processor files from tokenizer_dir (skipping weight shards).
    for item in sorted(tokenizer_dir.iterdir()):
        if not item.is_file():
            continue
        if item.suffix == ".safetensors" or item.name.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(item, staging_dir / item.name)

    # Ensure model_dir's own model config & shard index take precedence.
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        src = model_dir / name
        if src.is_file():
            shutil.copy2(src, staging_dir / name)

    mounts: list[tuple[Path, str]] = [(staging_dir.resolve(), "/model")]
    weight_files = sorted(p for p in model_dir.iterdir() if p.is_file() and p.suffix == ".safetensors")
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {model_dir}")
    for weight_file in weight_files:
        # Empty placeholder file so Docker bind-mount target exists inside read-only /model.
        (staging_dir / weight_file.name).touch()
        mounts.append((weight_file.resolve(), f"/model/{weight_file.name}"))
    return mounts


def resolve_vllm_tokenizer_dir(
    model_dir: Path,
    explicit_tokenizer_dir: Path | None = None,
) -> Path | None:
    """Return a vLLM-compatible tokenizer dir if ``model_dir`` uses Transformers v5 ``Qwen3_5Tokenizer``."""
    if explicit_tokenizer_dir is not None:
        if not (explicit_tokenizer_dir / "tokenizer_config.json").is_file():
            raise ValueError(f"--vllm-tokenizer-dir missing tokenizer_config.json: {explicit_tokenizer_dir}")
        return explicit_tokenizer_dir
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if not tok_cfg_path.is_file():
        return None
    try:
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if tok_cfg.get("tokenizer_class") != "Qwen3_5Tokenizer":
        return None
    for candidate in DEFAULT_VLLM_FALLBACK_TOKENIZER_DIRS:
        if (candidate / "tokenizer_config.json").is_file():
            return candidate.resolve()
    raise RuntimeError(
        f"Model {model_dir} uses tokenizer_class='Qwen3_5Tokenizer' which vLLM's bundled Transformers "
        "cannot load directly; pass --vllm-tokenizer-dir pointing to a Qwen2Tokenizer-compatible directory."
    )


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-4,
    scale_rewards: str = "group",
) -> tuple[list[float], float, float]:
    """Compute per-group GRPO advantages, returning ``(advantages, mean, std)``.

    Uses sample standard deviation (matching PyTorch/TRL ``rewards.std()``) and
    guarantees exact ``0.0`` advantages whenever all group rewards are identical.
    """
    if not rewards:
        raise ValueError("Group rewards must be non-empty")
    vals = [float(r) for r in rewards]
    if any(not math.isfinite(r) for r in vals):
        raise ValueError("All group rewards must be finite")
    if scale_rewards not in ("group", "none"):
        raise ValueError(f"Unsupported scale_rewards={scale_rewards!r}")
    mean_r = sum(vals) / len(vals)
    if len(vals) == 1 or all(r == vals[0] for r in vals):
        return [0.0] * len(vals), mean_r, 0.0
    sample_var = sum((r - mean_r) ** 2 for r in vals) / (len(vals) - 1)
    std_r = math.sqrt(max(0.0, sample_var))
    if scale_rewards == "none":
        return [r - mean_r for r in vals], mean_r, std_r
    return [(r - mean_r) / (std_r + eps) for r in vals], mean_r, std_r


def build_completion_mask(
    completion_ids: Sequence[int],
    *,
    ended: bool,
    mask_truncated: bool,
) -> list[int]:
    """Build per-token loss mask, zeroing truncated completions when ``mask_truncated=True``."""
    length = len(completion_ids)
    if length == 0:
        return []
    if mask_truncated and not ended:
        return [0] * length
    return [1] * length


def compute_grpo_loss(
    per_token_logps: Any,
    old_per_token_logps: Any,
    ref_per_token_logps: Any | None,
    completion_mask: Any,
    advantage: float | Any,
    *,
    beta: float = 0.01,
    epsilon_low: float = 0.2,
    epsilon_high: float = 0.2,
) -> dict[str, Any]:
    """Compute exact clipped GRPO surrogate loss + Schulman k3 KL penalty for one completion.

    Preserves autograd graph connectivity even when ``completion_mask`` is all zeros
    so PyTorch DDP backward never deadlocks on masked-out truncated completions.
    """
    import torch

    mask = completion_mask.to(dtype=torch.float32, device=per_token_logps.device)
    adv = (
        advantage.to(dtype=torch.float32, device=per_token_logps.device)
        if isinstance(advantage, torch.Tensor)
        else torch.tensor(float(advantage), dtype=torch.float32, device=per_token_logps.device)
    )
    log_ratio = (per_token_logps.float() - old_per_token_logps.float()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_pg = -torch.minimum(surr1, surr2)

    if beta != 0.0:
        if ref_per_token_logps is None:
            raise ValueError("ref_per_token_logps is required when beta > 0")
        delta = (ref_per_token_logps.float() - per_token_logps.float()).clamp(min=-20.0, max=20.0)
        per_token_kl = torch.exp(delta) - delta - 1.0
        per_token_total = per_token_pg + float(beta) * per_token_kl
    else:
        per_token_kl = torch.zeros_like(per_token_pg)
        per_token_total = per_token_pg

    valid_tokens = mask.sum()
    denom = valid_tokens.clamp(min=1.0)
    loss = (per_token_total * mask).sum() / denom
    pg_loss = (per_token_pg * mask).sum() / denom
    kl_mean = (per_token_kl * mask).sum() / denom

    is_low_clipped = (ratio < (1.0 - epsilon_low)) & (adv < 0)
    is_high_clipped = (ratio > (1.0 + epsilon_high)) & (adv > 0)
    is_region_clipped = is_low_clipped | is_high_clipped
    clip_low = (is_low_clipped.float() * mask).sum() / denom
    clip_high = (is_high_clipped.float() * mask).sum() / denom
    clip_region = (is_region_clipped.float() * mask).sum() / denom

    return {
        "loss": loss,
        "pg_loss": pg_loss.detach(),
        "kl": kl_mean.detach(),
        "clip_low": clip_low.detach(),
        "clip_high": clip_high.detach(),
        "clip_region": clip_region.detach(),
        "valid_tokens": valid_tokens.detach(),
    }


def compute_completion_logps(
    model: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    device: Any,
    chunk_size: int = 256,
) -> Any:
    """Compute exact per-token log-probabilities for ``completion_ids`` without full-prompt logits.

    Uses ``logits_to_keep = len(completion_ids) + 1`` (or backbone+lm_head slicing fallback)
    and chunked ``-F.cross_entropy`` along the completion dimension to stay memory-minimal
    even at 29K+ prompt lengths with 248K vocabulary size.
    """
    import torch
    import torch.nn.functional as F

    prompt_len = len(prompt_ids)
    comp_len = len(completion_ids)
    if prompt_len < 1 or comp_len < 1:
        raise ValueError(f"Expected non-empty prompt and completion, got prompt={prompt_len}, comp={comp_len}")

    seq_len = prompt_len + comp_len
    logits_to_keep, full_logit_start, target_start = shifted_supervised_window(seq_len, prompt_len)
    input_ids = torch.tensor([list(prompt_ids) + list(completion_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    target_ids = input_ids[:, target_start:]

    unwrapped = getattr(model, "module", model)
    if _model_accepts_logits_to_keep(unwrapped):
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            use_cache=False,
        )
        logits = out.logits
        if int(logits.shape[1]) != logits_to_keep:
            raise RuntimeError(
                f"Model ignored logits_to_keep={logits_to_keep} and returned shape {tuple(logits.shape)}"
            )
        shift_logits = logits[:, :-1, :]
    else:
        backbone, lm_head = _resolve_backbone_and_lm_head(unwrapped)
        if backbone is None or lm_head is None:
            raise RuntimeError("Model supports neither logits_to_keep nor (backbone, lm_head) slicing")
        hidden_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden_states = hidden_out[0] if isinstance(hidden_out, tuple) else hidden_out.last_hidden_state
        shift_logits = lm_head(hidden_states[:, full_logit_start : seq_len - 1, :])

    vocab_size = int(shift_logits.shape[-1])
    chunks: list[torch.Tensor] = []
    step = max(1, int(chunk_size))
    for start in range(0, comp_len, step):
        end = min(start + step, comp_len)
        logit_slice = shift_logits[:, start:end, :].float().reshape(-1, vocab_size)
        target_slice = target_ids[:, start:end].reshape(-1)
        chunks.append(-F.cross_entropy(logit_slice, target_slice, reduction="none"))
    return torch.cat(chunks, dim=0)


def shard_items_for_ddp(
    items: Sequence[dict[str, Any]],
    world_size: int,
    rank: int,
) -> list[dict[str, Any]]:
    """Evenly shard micro-batch items across DDP ranks, padding with a zero-mask dummy if uneven."""
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"Invalid DDP rank={rank} for world_size={world_size}")
    if not items:
        return []
    padded = [dict(item, is_dummy=False) for item in items]
    rem = len(padded) % world_size
    if rem != 0:
        template = padded[0]
        dummy = {
            "prompt_ids": list(template["prompt_ids"][: min(8, len(template["prompt_ids"]))]),
            "completion_ids": list(template["completion_ids"][:1]),
            "mask": [0],
            "advantage": 0.0,
            "is_dummy": True,
        }
        padded.extend(dict(dummy) for _ in range(world_size - rem))
    return padded[rank::world_size]


def hash_adapter_dir(adapter_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all saved LoRA adapter files."""
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    digest = hashlib.sha256()
    files = sorted(p for p in adapter_dir.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Adapter directory is empty: {adapter_dir}")
    for file_path in files:
        rel = file_path.relative_to(adapter_dir).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with file_path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _find_free_loopback_port(start_port: int, exclude: set[int]) -> int:
    for port in range(start_port, start_port + 200):
        if port in exclude:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"Unable to find a free loopback port starting from {start_port}")


class VllmRolloutClient:
    """HTTP client for vLLM OpenAI-compatible rollout generation and runtime LoRA hot-reload."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def _client(self, timeout: float | None = None) -> httpx.Client:
        kwargs: dict[str, Any] = {
            "timeout": timeout if timeout is not None else self.timeout_seconds,
            "trust_env": False,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def health(self) -> bool:
        try:
            with self._client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        with self._client(timeout=30.0) as client:
            resp = client.get(f"{self.base_url}/v1/models")
            resp.raise_for_status()
            payload = resp.json()
        return [
            item["id"]
            for item in (payload.get("data") or [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    def load_lora_adapter(
        self,
        lora_name: str,
        lora_path: str,
        *,
        load_inplace: bool = False,
    ) -> None:
        body: dict[str, Any] = {"lora_name": lora_name, "lora_path": lora_path}
        if load_inplace:
            body["load_inplace"] = True
        with self._client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/v1/load_lora_adapter", json=body)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"vLLM {self.base_url} failed to load LoRA {lora_name!r} from {lora_path!r}: "
                    f"HTTP {resp.status_code} {resp.text[:500]}"
                )

    def unload_lora_adapter(self, lora_name: str) -> None:
        with self._client(timeout=60.0) as client:
            resp = client.post(f"{self.base_url}/v1/unload_lora_adapter", json={"lora_name": lora_name})
            if resp.status_code not in (200, 404):
                raise RuntimeError(
                    f"vLLM {self.base_url} failed to unload LoRA {lora_name!r}: "
                    f"HTTP {resp.status_code} {resp.text[:500]}"
                )

    def generate_completions(
        self,
        *,
        model: str,
        prompt_ids: list[int],
        n: int,
        max_tokens: int,
        temperature: float,
        seed: int | None = None,
        suppress_tokens: Sequence[int] = (),
        eos_token_ids: Sequence[int] = (),
        fallback_encode: Callable[[str], list[int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Sample ``n`` completions for exact ``prompt_ids`` via ``POST /v1/completions``."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": list(prompt_ids),
            "n": int(n),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "return_token_ids": True,
            "skip_special_tokens": True,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if suppress_tokens:
            payload["logit_bias"] = {str(int(tid)): -100.0 for tid in suppress_tokens}

        with self._client() as client:
            resp = client.post(f"{self.base_url}/v1/completions", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"vLLM {self.base_url} /v1/completions failed: HTTP {resp.status_code} {resp.text[:500]}"
                )
            data = resp.json()

        choices = sorted(data.get("choices") or [], key=lambda c: c.get("index", 0))
        if len(choices) != n:
            raise RuntimeError(f"Expected {n} choices from vLLM {self.base_url}, got {len(choices)}")

        eos_set = {int(tid) for tid in eos_token_ids if tid is not None}
        primary_eos = next(iter(eos_set), None)
        outputs: list[dict[str, Any]] = []
        for choice in choices:
            text = choice.get("text")
            if not isinstance(text, str):
                text = ""
            finish_reason = choice.get("finish_reason") or ""
            raw_ids = choice.get("token_ids")
            if isinstance(raw_ids, list) and all(isinstance(t, int) for t in raw_ids):
                token_ids = list(raw_ids)
            elif fallback_encode is not None:
                token_ids = list(fallback_encode(text))
            else:
                raise RuntimeError("vLLM response omitted token_ids and no fallback_encode was provided")

            ended = finish_reason == "stop" or (bool(token_ids) and token_ids[-1] in eos_set)
            if finish_reason == "stop" and primary_eos is not None and (not token_ids or token_ids[-1] not in eos_set):
                token_ids.append(primary_eos)
            if not token_ids:
                if primary_eos is None:
                    raise RuntimeError("Empty completion token_ids without a valid eos_token_id")
                token_ids = [primary_eos]
            outputs.append({
                "text": text,
                "token_ids": token_ids,
                "finish_reason": finish_reason,
                "ended": ended,
            })
        return outputs


class VllmRolloutCluster:
    """Manage 1 or more vLLM rollout servers (Docker-managed or external) and LoRA hot-reloading."""

    def __init__(
        self,
        *,
        topology: GpuTopology,
        model_dir: Path,
        sync_dir: Path,
        container_sync_dir: str = "/lora_sync",
        vllm_image: str = DEFAULT_VLLM_IMAGE,
        tokenizer_dir: Path | None = None,
        lora_r: int = 16,
        max_model_len: int = 32768,
        gpu_memory_utilization: float = 0.80,
        port_base: int = 8140,
        startup_timeout_s: int = 360,
        request_timeout_s: float = 600.0,
        log_dir: Path | None = None,
        clients: list[VllmRolloutClient] | None = None,
    ) -> None:
        self.topology = topology
        self.model_dir = model_dir.resolve()
        self.sync_dir = sync_dir.resolve()
        self.container_sync_dir = container_sync_dir.rstrip("/")
        self.vllm_image = vllm_image
        self.tokenizer_dir = tokenizer_dir
        self.lora_r = lora_r
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.port_base = port_base
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.log_dir = log_dir
        self._injected_clients = clients
        self.clients: list[VllmRolloutClient] = []
        self.container_names: list[str] = []
        self._active_lora_name: str | None = None
        self._staged_dirs: list[Path] = []
        self._closed = False

    def __enter__(self) -> VllmRolloutCluster:
        self.sync_dir.mkdir(parents=True, exist_ok=True)
        if self._injected_clients is not None:
            self.clients = list(self._injected_clients)
            return self
        if not self.topology.managed:
            self.clients = [
                VllmRolloutClient(url, timeout_seconds=self.request_timeout_s)
                for url in self.topology.vllm_urls
            ]
            for client in self.clients:
                if not client.health():
                    raise RuntimeError(f"External vLLM endpoint is not healthy: {client.base_url}")
            return self

        self._start_managed_containers()
        atexit.register(self.close)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _start_managed_containers(self) -> None:
        gpu_usage = query_gpu_memory_used()
        for gpu_id in self.topology.rollout_gpus:
            used = gpu_usage.get(gpu_id)
            if used is None:
                raise RuntimeError(f"Rollout GPU {gpu_id} not found in nvidia-smi")
            if used > DEFAULT_MAX_FREE_GPU_MIB:
                raise RuntimeError(
                    f"Refusing to start vLLM on occupied GPU {gpu_id} ({used} MiB used > {DEFAULT_MAX_FREE_GPU_MIB} MiB)"
                )

        run_tag = uuid.uuid4().hex[:8]
        used_ports: set[int] = set()
        resolved_tok_dir = resolve_vllm_tokenizer_dir(self.model_dir, self.tokenizer_dir)
        model_mounts = prepare_vllm_model_mounts(
            self.model_dir,
            resolved_tok_dir,
            self.sync_dir / ".vllm_serving_model",
        )
        started_pairs: list[tuple[str, VllmRolloutClient]] = []

        try:
            for gpu_id in self.topology.rollout_gpus:
                port = _find_free_loopback_port(self.port_base, used_ports)
                used_ports.add(port)
                name = f"zrw-comem-grpo-{run_tag}-gpu{gpu_id}"
                cmd = [
                    "docker", "run", "--detach", "--pull", "never",
                    "--name", name,
                    "--gpus", f"device={gpu_id}",
                    "--shm-size", "4g",
                    "--publish", f"127.0.0.1:{port}:8000",
                    "-e", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True",
                ]
                for src_path, dst_path in model_mounts:
                    cmd.extend(["--mount", f"type=bind,src={src_path},dst={dst_path},readonly"])
                cmd.extend([
                    "--mount", f"type=bind,src={self.sync_dir},dst={self.container_sync_dir},readonly",
                    self.vllm_image,
                    "--model", "/model",
                    "--served-model-name", DEFAULT_VLLM_BASE_MODEL_NAME,
                    "--dtype", "bfloat16",
                    "--max-model-len", str(self.max_model_len),
                    "--gpu-memory-utilization", str(self.gpu_memory_utilization),
                    "--enable-prefix-caching",
                    "--enable-lora",
                    "--max-lora-rank", str(self.lora_r),
                    "--max-loras", "2",
                    "--max-cpu-loras", "4",
                ])
                self.container_names.append(name)
                subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
                started_pairs.append((name, VllmRolloutClient(f"http://127.0.0.1:{port}", timeout_seconds=self.request_timeout_s)))

            deadline = time.monotonic() + self.startup_timeout_s
            pending = list(started_pairs)
            while pending and time.monotonic() < deadline:
                still_pending: list[tuple[str, VllmRolloutClient]] = []
                for name, client in pending:
                    if client.health():
                        continue
                    # Fail fast if the container crashed instead of waiting until timeout.
                    inspect_res = subprocess.run(
                        ["docker", "inspect", "--format", "{{.State.Running}}", name],
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    if inspect_res.returncode != 0 or inspect_res.stdout.strip() != "true":
                        logs = subprocess.run(
                            ["docker", "logs", "--tail", "40", name],
                            text=True,
                            capture_output=True,
                            check=False,
                        )
                        raise RuntimeError(
                            f"vLLM container {name} exited during startup:\n{logs.stdout}\n{logs.stderr}"
                        )
                    still_pending.append((name, client))
                pending = still_pending
                if pending:
                    time.sleep(2.0)

            if pending:
                names = [name for name, _ in pending]
                raise RuntimeError(f"vLLM containers {names} did not become healthy within {self.startup_timeout_s}s")

            self.clients = [client for _, client in started_pairs]
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for name in list(self.container_names):
            if self.log_dir is not None:
                try:
                    self.log_dir.mkdir(parents=True, exist_ok=True)
                    logs = subprocess.run(
                        ["docker", "logs", name],
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=15,
                    )
                    (self.log_dir / f"{name}.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
                except Exception:
                    pass
            for args, timeout in ((["stop", "--time", "20", name], 35), (["rm", "-f", name], 15)):
                try:
                    subprocess.run(["docker", *args], capture_output=True, timeout=timeout, check=False)
                except (OSError, subprocess.SubprocessError):
                    LOGGER.warning("Unable to %s owned vLLM container %s", args[0], name, exc_info=True)
        self.container_names.clear()

    def sync_lora_adapter(self, adapter_dir: Path, step: int) -> dict[str, Any]:
        """Atomically stage ``adapter_dir`` and hot-reload it on every vLLM server.

        Uses a unique ``policy-step-{step:04d}`` adapter name so vLLM allocates a fresh
        ``lora_int_id`` and never reuses stale prefix-cache KV blocks from earlier steps.
        """
        started = time.monotonic()
        lora_name = f"policy-step-{step:04d}"
        step_dir = self.sync_dir / f"step_{step:04d}"
        tmp_dir = self.sync_dir / f".tmp_step_{step:04d}_{uuid.uuid4().hex[:6]}"
        shutil.copytree(adapter_dir, tmp_dir)
        if step_dir.exists():
            shutil.rmtree(step_dir)
        os.rename(tmp_dir, step_dir)

        adapter_sha256 = hash_adapter_dir(step_dir)
        container_path = f"{self.container_sync_dir}/{step_dir.name}"

        def _load_one(client: VllmRolloutClient) -> None:
            client.load_lora_adapter(lora_name=lora_name, lora_path=container_path, load_inplace=False)
            models = client.list_models()
            if lora_name not in models:
                raise RuntimeError(
                    f"vLLM {client.base_url} did not advertise synced adapter {lora_name!r} in {models!r}"
                )

        with ThreadPoolExecutor(max_workers=max(1, len(self.clients))) as pool:
            futures = [pool.submit(_load_one, client) for client in self.clients]
            for fut in futures:
                fut.result()

        prev_lora = self._active_lora_name
        self._active_lora_name = lora_name
        if prev_lora is not None and prev_lora != lora_name:
            with ThreadPoolExecutor(max_workers=max(1, len(self.clients))) as pool:
                unload_futs = [pool.submit(client.unload_lora_adapter, prev_lora) for client in self.clients]
                for fut in unload_futs:
                    fut.result()

        self._staged_dirs.append(step_dir)
        while len(self._staged_dirs) > 2:
            old_dir = self._staged_dirs.pop(0)
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)

        return {
            "step": step,
            "lora_name": lora_name,
            "adapter_sha256": adapter_sha256,
            "sync_elapsed_s": round(time.monotonic() - started, 3),
            "urls": [client.base_url for client in self.clients],
        }

    def generate_batch(
        self,
        prompts: Sequence[dict[str, Any]],
        *,
        model_name: str,
        num_generations: int,
        max_completion_length: int,
        temperature: float,
        seed: int,
        suppress_tokens: Sequence[int] = (),
        eos_token_ids: Sequence[int] = (),
        fallback_encode: Callable[[str], list[int]] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Generate ``num_generations`` completions per prompt across all vLLM endpoints in parallel."""
        if not self.clients:
            raise RuntimeError("VllmRolloutCluster has no active clients")
        if not prompts:
            return []

        def _gen_one(idx: int, row: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
            client = self.clients[idx % len(self.clients)]
            completions = client.generate_completions(
                model=model_name,
                prompt_ids=row["prompt_ids"],
                n=num_generations,
                max_tokens=max_completion_length,
                temperature=temperature,
                seed=seed + idx * 1009,
                suppress_tokens=suppress_tokens,
                eos_token_ids=eos_token_ids,
                fallback_encode=fallback_encode,
            )
            return idx, completions

        ordered: list[list[dict[str, Any]] | None] = [None] * len(prompts)
        workers = min(len(self.clients), len(prompts))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(_gen_one, idx, row) for idx, row in enumerate(prompts)]
            for fut in futures:
                idx, comps = fut.result()
                ordered[idx] = comps
        return [comps for comps in ordered if comps is not None]


def _build_training_batches(
    rows: list[dict[str, Any]],
    *,
    epochs: int,
    prompts_per_step: int,
    max_steps: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Build deterministic shuffled optimizer-step prompt batches across epochs."""
    batches: list[list[dict[str, Any]]] = []
    for epoch in range(epochs):
        order = list(rows)
        rng = random.Random(seed + epoch * 9973)
        if len(order) > 1:
            rng.shuffle(order)
        for start in range(0, len(order), prompts_per_step):
            batches.append(order[start : start + prompts_per_step])
            if max_steps > 0 and len(batches) >= max_steps:
                return batches
    return batches


def _setup_peft_model(
    model_dir: Path,
    *,
    lora_r: int,
    lora_alpha: int,
    device: Any,
):
    from peft import LoraConfig, get_peft_model

    model = _load_base_model(str(model_dir), bf16=True)
    target_modules = select_lora_target_modules(model, DEFAULT_LORA_TARGET_MODULES)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, peft_config)
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    trainable = {name: param for name, param in peft_model.named_parameters() if param.requires_grad}
    if not trainable or any("lora_" not in name or "visual" in name or ".mtp." in name for name in trainable):
        raise RuntimeError("Expected trainable LoRA weights confined to the language model")

    peft_model.to(device)
    peft_model.train()
    return peft_model, trainable


def _run_train_step_on_rank(
    *,
    model: Any,
    base_peft: Any,
    optimizer: Any,
    trainable_params: list[Any],
    step_items: list[dict[str, Any]],
    device: Any,
    world_size: int,
    rank: int,
    config: VllmGrpoConfig,
) -> dict[str, float]:
    """Execute one micro-batched GRPO optimizer step on this rank (single-GPU or DDP)."""
    import torch
    import torch.distributed as dist

    # Keep the sampled batch denominator. A fully masked completion's contribution is zero.
    global_real_count = len(step_items)
    active_items = [item for item in step_items if any(item["mask"])]
    if not active_items or (config.beta == 0.0 and not any(item["advantage"] for item in active_items)):
        return {
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl": 0.0,
            "clip_region": 0.0,
            "valid_tokens": float(sum(sum(item["mask"]) for item in active_items) * config.ppo_epochs),
            "grad_norm": 0.0,
            "optimizer_updates": 0.0,
        }
    local_items = shard_items_for_ddp(active_items, world_size=world_size, rank=rank)

    # 1. Precompute frozen base-model reference logprobs via disable_adapter() (zero extra VRAM!).
    ref_logps_cpu: list[torch.Tensor | None] = [None] * len(local_items)
    if config.beta != 0.0:
        base_peft.eval()
        with torch.no_grad(), base_peft.disable_adapter():
            for idx, item in enumerate(local_items):
                if item["is_dummy"]:
                    continue
                ref_lp = compute_completion_logps(
                    base_peft,
                    item["prompt_ids"],
                    item["completion_ids"],
                    device=device,
                    chunk_size=config.logp_chunk_size,
                )
                ref_logps_cpu[idx] = ref_lp.detach().cpu()
                del ref_lp
        base_peft.train()

    # 2. Precompute exact old_per_token_logps when running multiple PPO inner epochs per rollout batch.
    old_logps_cpu: list[torch.Tensor | None] | None = None
    if config.ppo_epochs > 1:
        old_logps_cpu = [None] * len(local_items)
        base_peft.eval()
        with torch.no_grad():
            for idx, item in enumerate(local_items):
                if item["is_dummy"]:
                    continue
                old_lp = compute_completion_logps(
                    base_peft,
                    item["prompt_ids"],
                    item["completion_ids"],
                    device=device,
                    chunk_size=config.logp_chunk_size,
                )
                old_logps_cpu[idx] = old_lp.detach().cpu()
                del old_lp
        base_peft.train()

    # 3. Micro-batched forward + backward + gradient accumulation + optimizer update.
    loss_sum = 0.0
    pg_loss_sum = 0.0
    kl_sum = 0.0
    clip_region_sum = 0.0
    valid_tokens_sum = 0.0
    grad_norm_val = 0.0

    for _inner in range(config.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        for idx, item in enumerate(local_items):
            sync_ctx = (
                model.no_sync()
                if (world_size > 1 and hasattr(model, "no_sync") and idx < len(local_items) - 1)
                else nullcontext()
            )
            with sync_ctx:
                per_token_logps = compute_completion_logps(
                    model,
                    item["prompt_ids"],
                    item["completion_ids"],
                    device=device,
                    chunk_size=config.logp_chunk_size,
                )
                if old_logps_cpu is not None and old_logps_cpu[idx] is not None:
                    old_lp = old_logps_cpu[idx].to(device=device)
                else:
                    old_lp = per_token_logps.detach()

                if config.beta != 0.0:
                    if ref_logps_cpu[idx] is not None:
                        ref_lp = ref_logps_cpu[idx].to(device=device)
                    else:
                        ref_lp = per_token_logps.detach()
                else:
                    ref_lp = None

                mask_t = torch.tensor(item["mask"], dtype=torch.float32, device=device)
                out = compute_grpo_loss(
                    per_token_logps,
                    old_lp,
                    ref_lp,
                    mask_t,
                    item["advantage"],
                    beta=config.beta,
                    epsilon_low=config.epsilon_low,
                    epsilon_high=config.epsilon_high,
                )
                weight = 0.0 if item["is_dummy"] else (float(world_size) / float(global_real_count))
                scaled_loss = out["loss"] * weight
                scaled_loss.backward()

                if not item["is_dummy"]:
                    loss_sum += float(out["loss"].detach().item())
                    pg_loss_sum += float(out["pg_loss"].item())
                    kl_sum += float(out["kl"].item())
                    clip_region_sum += float(out["clip_region"].item())
                    valid_tokens_sum += float(out["valid_tokens"].item())

                del per_token_logps, old_lp, ref_lp, mask_t, out, scaled_loss

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip, error_if_nonfinite=True)
        grad_norm_val = float(grad_norm_t.item() if isinstance(grad_norm_t, torch.Tensor) else grad_norm_t)
        optimizer.step()

    stats = torch.tensor(
        [loss_sum, pg_loss_sum, kl_sum, clip_region_sum, valid_tokens_sum],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    total_sampled = global_real_count * config.ppo_epochs
    return {
        "loss": float(stats[0].item() / total_sampled),
        "pg_loss": float(stats[1].item() / total_sampled),
        "kl": float(stats[2].item() / total_sampled),
        "clip_region": float(stats[3].item() / total_sampled),
        "valid_tokens": float(stats[4].item()),
        "grad_norm": grad_norm_val,
        "optimizer_updates": float(config.ppo_epochs),
    }


def _ddp_worker_entry(
    rank: int,
    world_size: int,
    master_port: int,
    payload: dict[str, Any],
) -> None:
    """Entrypoint for ``torch.multiprocessing.spawn`` when ``len(train_gpus) >= 2``."""
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    config: VllmGrpoConfig = payload["config"]
    physical_gpu = config.topology.train_gpus[rank]
    local_dev_idx = physical_to_torch_device_index(physical_gpu)
    os.environ["LOCAL_RANK"] = str(local_dev_idx)
    torch.cuda.set_device(local_dev_idx)
    device = torch.device(f"cuda:{local_dev_idx}")

    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)
    try:
        # Rollout startup and Actor scoring can leave a training rank idle for minutes.
        # Coordinate these CPU operations without spinning a training GPU in an NCCL barrier.
        control_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
        _execute_vllm_grpo_loop(
            rank=rank,
            world_size=world_size,
            device=device,
            local_dev_idx=local_dev_idx,
            physical_gpu=physical_gpu,
            config=config,
            rows=payload["rows"],
            examples=payload["examples"],
            mode=payload["mode"],
            reward_kwargs=payload["reward_kwargs"],
            tensorboard_dir=payload["tensorboard_dir"],
            report_path=payload["report_path"],
            base_report=payload["base_report"],
            control_group=control_group,
            injected_cluster=(
                _make_rollout_cluster(config, clients=[
                    VllmRolloutClient(url, timeout_seconds=config.vllm_request_timeout_s)
                    for url in payload["rollout_urls"]
                ])
                if rank == 0
                else None
            ),
        )
    finally:
        dist.destroy_process_group()


def _make_rollout_cluster(
    config: VllmGrpoConfig, *, clients: list[VllmRolloutClient] | None = None,
) -> VllmRolloutCluster:
    max_model_len = config.vllm_max_model_len or min(
        131072,
        max(32768, config.max_prompt_tokens + config.max_completion_length + 1024),
    )
    return VllmRolloutCluster(
        topology=config.topology,
        model_dir=config.model_dir,
        sync_dir=config.vllm_sync_dir or (config.output_dir / "vllm_lora_sync"),
        container_sync_dir=config.vllm_container_sync_dir,
        vllm_image=config.vllm_image,
        tokenizer_dir=config.vllm_tokenizer_dir,
        lora_r=config.lora_r,
        max_model_len=max_model_len,
        gpu_memory_utilization=config.vllm_gpu_memory_utilization,
        port_base=config.vllm_port_base,
        startup_timeout_s=config.vllm_startup_timeout_s,
        request_timeout_s=config.vllm_request_timeout_s,
        log_dir=config.output_dir / "vllm_logs",
        clients=clients,
    )


def _execute_vllm_grpo_loop(
    *,
    rank: int,
    world_size: int,
    device: Any,
    local_dev_idx: int,
    physical_gpu: int,
    config: VllmGrpoConfig,
    rows: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    mode: str,
    reward_kwargs: dict[str, Any],
    tensorboard_dir: Path | None,
    report_path: Path,
    base_report: dict[str, Any],
    control_group: Any = None,
    injected_cluster: VllmRolloutCluster | None = None,
    injected_reward_fn: Callable[..., list[float]] | None = None,
) -> dict[str, Any] | None:
    """Core rank-0 + worker GRPO training loop shared by 1-GPU and multi-GPU DDP training."""
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoTokenizer, set_seed

    from scripts.workbuddy_office.comem_grpo_tensorboard import open_writer

    report = dict(base_report) if rank == 0 else {}

    def record_phase(phase: str) -> None:
        if rank == 0:
            report["phase"] = phase
            atomic_write_json(report_path, report)

    record_phase("loading_training_model")
    set_seed(config.seed + rank)
    torch.cuda.reset_peak_memory_stats(device)

    peft_model, trainable = _setup_peft_model(
        config.model_dir,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        device=device,
    )
    before = (
        {name: param.detach().to(device="cpu", copy=True) for name, param in trainable.items()}
        if rank == 0
        else {}
    )
    trainable_params = list(trainable.values())
    if world_size > 1:
        if not _model_accepts_logits_to_keep(peft_model):
            raise RuntimeError("DDP GRPO requires model.forward to support logits_to_keep")
        record_phase("constructing_ddp")
    model = (
        DDP(peft_model, device_ids=[local_dev_idx], output_device=local_dev_idx, find_unused_parameters=False)
        if world_size > 1
        else peft_model
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)

    writer = None
    audit_rows: list[dict[str, Any]] = []
    score_fn: Callable[..., list[float]] | None = None
    tokenizer: Any = None
    eos_ids: set[int] = set()
    suppress_tokens: list[int] = []
    prompt_lengths = {row["example_id"]: len(row["prompt_ids"]) for row in rows}
    step_batches = _build_training_batches(
        rows,
        epochs=config.epochs,
        prompts_per_step=config.prompts_per_step,
        max_steps=config.max_steps,
        seed=config.seed,
    )

    if rank == 0:
        tokenizer = AutoTokenizer.from_pretrained(config.model_dir, local_files_only=True, padding_side="left")
        base_cfg = peft_model.get_base_model().config
        gen_cfg = getattr(peft_model.get_base_model(), "generation_config", None)
        model_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        eos_candidates = model_eos if isinstance(model_eos, list) else ([model_eos] if model_eos is not None else [])
        eos_ids = {int(tid) for tid in (*eos_candidates, tokenizer.eos_token_id) if tid is not None}
        suppress_tokens = [
            int(token_id)
            for name in ("image_token_id", "video_token_id", "vision_start_token_id")
            if (token_id := getattr(base_cfg, name, None)) is not None
        ]

        if injected_reward_fn is not None:
            score_fn = injected_reward_fn
        elif mode == "office":
            from scripts.workbuddy_office.comem_grpo_reward import build_office_reward

            score_fn = build_office_reward(
                examples,
                config.output_dir,
                on_audit=audit_rows.append if tensorboard_dir is not None else None,
                **reward_kwargs,
            )
        else:
            from scripts.workbuddy_office.train_comem_grpo import synthetic_reward

            score_fn = synthetic_reward

        report.update(
            backend="vllm",
            topology=asdict(config.topology),
            gpu=torch.cuda.get_device_name(device),
            prompt_lengths=prompt_lengths,
            planned_steps=len(step_batches),
            trainable_parameters=sum(param.numel() for param in trainable.values()),
            lora_syncs=[],
            step_timings=[],
        )
        if len(rows) == 1:
            report.update(example_id=rows[0]["example_id"], prompt_tokens=len(rows[0]["prompt_ids"]))

    cluster_ctx = (injected_cluster or _make_rollout_cluster(config)) if rank == 0 else nullcontext()

    log_history: list[dict[str, Any]] = []
    loss_values: list[float] = []
    rollout_total_s = 0.0
    reward_total_s = 0.0
    train_total_s = 0.0
    sync_total_s = 0.0

    try:
        if rank == 0 and tensorboard_dir is not None:
            writer = open_writer(tensorboard_dir)
        if injected_cluster is None:
            record_phase("starting_rollout_servers")
        with cluster_ctx as cluster:
            # Initial LoRA sync (step 0) validates hot-reload end-to-end before step 1.
            active_model_name = DEFAULT_VLLM_BASE_MODEL_NAME
            if rank == 0:
                record_phase("synchronizing_initial_adapter")
                init_dir = config.output_dir / ".sync_staging"
                if init_dir.exists():
                    shutil.rmtree(init_dir)
                peft_model.save_pretrained(str(init_dir))
                sync_info = cluster.sync_lora_adapter(init_dir, step=0)
                shutil.rmtree(init_dir, ignore_errors=True)
                active_model_name = sync_info["lora_name"]
                sync_total_s += sync_info["sync_elapsed_s"]
                report["lora_syncs"].append(sync_info)
                record_phase("ready")

            if world_size > 1:
                dist.barrier(group=control_group)

            for step_idx, batch_rows in enumerate(step_batches, start=1):
                step_started = time.monotonic()
                step_items: list[dict[str, Any]] = []
                rollout_s = 0.0
                reward_s = 0.0

                if rank == 0:
                    report["current_step"] = step_idx
                    record_phase("generating_rollouts")
                    rollout_started = time.monotonic()
                    batch_completions = cluster.generate_batch(
                        batch_rows,
                        model_name=active_model_name,
                        num_generations=config.num_generations,
                        max_completion_length=config.max_completion_length,
                        temperature=config.temperature,
                        seed=config.seed + step_idx * 10007,
                        suppress_tokens=suppress_tokens,
                        eos_token_ids=sorted(eos_ids),
                        fallback_encode=lambda txt: tokenizer.encode(txt, add_special_tokens=False),
                    )
                    rollout_s = round(time.monotonic() - rollout_started, 3)
                    rollout_total_s += rollout_s

                    record_phase("scoring_rollouts")
                    reward_started_batch = time.monotonic()
                    for row, completions in zip(batch_rows, batch_completions, strict=True):
                        comp_texts = [c["text"] for c in completions]
                        comp_ids = [c["token_ids"] for c in completions]
                        comp_ended = [bool(c["ended"]) for c in completions]
                        group_reward_started = time.monotonic()
                        scores = score_fn(
                            completions=comp_texts,
                            completion_ids=comp_ids,
                            completion_ended=comp_ended,
                            example_id=[row["example_id"]] * len(completions),
                        )
                        if len(scores) != len(completions) or any(
                            val is None or not math.isfinite(val) for val in scores
                        ):
                            raise ValueError("Expected a finite reward for each sampled completion")
                        group_reward_s = round(time.monotonic() - group_reward_started, 3)
                        advantages, _mean_r, _std_r = compute_group_advantages(
                            scores,
                            scale_rewards=config.scale_rewards,
                        )
                        group_record = {
                            "example_id": row["example_id"],
                            "step": step_idx,
                            "lora_name": active_model_name,
                            "rewards": [float(s) for s in scores],
                            "reward_variance": pvariance(scores),
                            "distinct_completions": len({tuple(ids) for ids in comp_ids}),
                            "completion_tokens": [len(ids) for ids in comp_ids],
                            "completion_ended": comp_ended,
                            "reward_elapsed_s": group_reward_s,
                        }
                        report["groups"].append(group_record)
                        if writer is not None:
                            add_rollout_scalars(
                                writer,
                                group_record,
                                len(report["groups"]),
                                audit_rows,
                                prompt_tokens=prompt_lengths[row["example_id"]],
                            )
                            audit_rows.clear()
                            writer.flush()

                        for ids, ended, adv in zip(comp_ids, comp_ended, advantages, strict=True):
                            mask = build_completion_mask(
                                ids,
                                ended=ended,
                                mask_truncated=config.mask_truncated_completions,
                            )
                            step_items.append({
                                "prompt_ids": row["prompt_ids"],
                                "completion_ids": ids,
                                "mask": mask,
                                "advantage": float(adv),
                            })
                    reward_s = round(time.monotonic() - reward_started_batch, 3)
                    reward_total_s += reward_s

                record_phase("training")
                if world_size > 1:
                    broadcast_box = [step_items] if rank == 0 else [None]
                    dist.broadcast_object_list(broadcast_box, src=0, group=control_group)
                    step_items = broadcast_box[0]

                train_started = time.monotonic()
                step_metrics = _run_train_step_on_rank(
                    model=model,
                    base_peft=peft_model,
                    optimizer=optimizer,
                    trainable_params=trainable_params,
                    step_items=step_items,
                    device=device,
                    world_size=world_size,
                    rank=rank,
                    config=config,
                )
                train_s = round(time.monotonic() - train_started, 3)

                sync_s = 0.0
                if rank == 0:
                    train_total_s += train_s
                    loss_values.append(step_metrics["loss"])
                    step_entry = {
                        "step": step_idx,
                        **step_metrics,
                        "learning_rate": config.learning_rate,
                        "rollout_s": rollout_s,
                        "reward_s": reward_s,
                        "train_s": train_s,
                    }
                    log_history.append(step_entry)
                    adapter_to_sync = config.output_dir / ".sync_staging"
                    save_checkpoint = config.save_every > 0 and step_idx % config.save_every == 0
                    if save_checkpoint:
                        record_phase("saving_checkpoint")
                        ckpt_dir = config.output_dir / f"checkpoint-{step_idx}"
                        with tempfile.TemporaryDirectory(dir=config.output_dir, prefix=".checkpoint-") as staged:
                            staged_ckpt = Path(staged) / ckpt_dir.name
                            peft_model.save_pretrained(str(staged_ckpt / "adapter"))
                            atomic_write_json(
                                staged_ckpt / "trainer_state.json",
                                {"global_step": step_idx, "log_history": log_history},
                            )
                            staged_ckpt.rename(ckpt_dir)
                        report["latest_checkpoint"] = str(ckpt_dir)
                        adapter_to_sync = ckpt_dir / "adapter"
                    else:
                        peft_model.save_pretrained(str(adapter_to_sync))

                    # Sync updated LoRA weights to all vLLM rollout servers BEFORE next step!
                    record_phase("synchronizing_adapter")
                    sync_info = cluster.sync_lora_adapter(adapter_to_sync, step=step_idx)
                    if not save_checkpoint:
                        shutil.rmtree(adapter_to_sync, ignore_errors=True)
                    active_model_name = sync_info["lora_name"]
                    sync_s = sync_info["sync_elapsed_s"]
                    sync_total_s += sync_s
                    report["lora_syncs"].append(sync_info)

                    step_entry.update(sync_s=sync_s, step_total_s=round(time.monotonic() - step_started, 3))
                    report["step_timings"].append({
                        "step": step_idx,
                        "rollout_s": rollout_s,
                        "reward_s": reward_s,
                        "train_s": train_s,
                        "sync_s": sync_s,
                        "step_total_s": step_entry["step_total_s"],
                    })
                    if writer is not None:
                        add_scalars(writer, "train", {k: v for k, v in step_entry.items() if k != "step"}, step_idx)
                        writer.flush()

                    atomic_write_json(
                        config.output_dir / "trainer_state.json",
                        {"global_step": step_idx, "log_history": log_history},
                    )
                    report["completed_steps"] = step_idx
                    record_phase("ready")

                if world_size > 1:
                    dist.barrier(group=control_group)

            # Gather per-GPU peak memory across all training ranks.
            local_mem = {
                "rank": rank,
                "physical_gpu": physical_gpu,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
            }
            if world_size > 1:
                gathered_mem: list[dict[str, Any] | None] = [None] * world_size
                dist.all_gather_object(gathered_mem, local_mem, group=control_group)
                all_mem = [m for m in gathered_mem if m is not None]
            else:
                all_mem = [local_mem]

            if rank == 0:
                max_update = 0.0
                changed_tensors = 0
                for name, param in trainable.items():
                    update = (param.detach().to(device="cpu") - before[name]).abs().max().item()
                    if not math.isfinite(update):
                        raise RuntimeError(f"Non-finite adapter update in {name}")
                    max_update = max(max_update, update)
                    changed_tensors += int(update > 0)

                mean_loss = sum(loss_values) / max(1, len(loss_values))
                report.update(
                    optimizer_steps=len(step_batches),
                    optimizer_updates=sum(int(step["optimizer_updates"]) for step in log_history),
                    train_loss=mean_loss,
                    changed_adapter_tensors=changed_tensors,
                    max_abs_adapter_update=max_update,
                    per_gpu_peak_mib=all_mem,
                    peak_allocated_mib=max(m["peak_allocated_mib"] for m in all_mem),
                    peak_reserved_mib=max(m["peak_reserved_mib"] for m in all_mem),
                    timing_summary={
                        "rollout_total_s": round(rollout_total_s, 3),
                        "reward_total_s": round(reward_total_s, 3),
                        "train_total_s": round(train_total_s, 3),
                        "sync_total_s": round(sync_total_s, 3),
                    },
                )
                if not math.isfinite(mean_loss):
                    raise RuntimeError("Non-finite training loss in vLLM GRPO training")
                if not report["groups"] or all(group["reward_variance"] == 0 for group in report["groups"]):
                    report["status"] = "zero_reward_variance"
                elif not changed_tensors:
                    report["status"] = "no_adapter_update"
                else:
                    adapter_dir = config.output_dir / "adapter"
                    peft_model.save_pretrained(str(adapter_dir))
                    report.update(
                        status="ok",
                        adapter_dir=str(adapter_dir),
                        adapter_sha256=hash_adapter_dir(adapter_dir),
                    )
                record_phase("complete")
                return report
            return None
    finally:
        if writer is not None:
            writer.close()


def run_vllm_grpo_training(
    *,
    config: VllmGrpoConfig,
    rows: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    mode: str,
    reward_kwargs: dict[str, Any],
    tensorboard_dir: Path | None,
    base_report: dict[str, Any],
) -> dict[str, Any]:
    """Run decoupled vLLM + 1-GPU or multi-GPU DDP GRPO training and return updated report."""
    import torch
    import torch.multiprocessing as mp

    report_path = config.output_dir / "metrics.json"
    world_size = len(config.topology.train_gpus)
    base_report.update(topology=asdict(config.topology), phase="initializing_training_ranks")
    if world_size > 1:
        base_report["nccl_p2p_disable"] = os.environ.get("NCCL_P2P_DISABLE")
    atomic_write_json(report_path, base_report)
    _require_free_training_gpus(config.topology.train_gpus)
    if world_size == 1:
        physical_gpu = config.topology.train_gpus[0]
        local_dev_idx = physical_to_torch_device_index(physical_gpu)
        torch.cuda.set_device(local_dev_idx)
        device = torch.device(f"cuda:{local_dev_idx}")
        result = _execute_vllm_grpo_loop(
            rank=0,
            world_size=1,
            device=device,
            local_dev_idx=local_dev_idx,
            physical_gpu=physical_gpu,
            config=config,
            rows=rows,
            examples=examples,
            mode=mode,
            reward_kwargs=reward_kwargs,
            tensorboard_dir=tensorboard_dir,
            report_path=report_path,
            base_report=base_report,
        )
        assert result is not None
        return result

    # The launcher owns the rollout containers so rank failure cannot strand them.
    base_report["phase"] = "starting_rollout_servers"
    atomic_write_json(report_path, base_report)
    with _make_rollout_cluster(config) as cluster:
        _require_free_training_gpus(config.topology.train_gpus)
        base_report["phase"] = "initializing_training_ranks"
        atomic_write_json(report_path, base_report)
        master_port = _find_free_loopback_port(29500, set())
        payload = {
            "config": config,
            "rows": rows,
            "examples": examples,
            "mode": mode,
            "reward_kwargs": reward_kwargs,
            "tensorboard_dir": tensorboard_dir,
            "report_path": report_path,
            "base_report": base_report,
            "rollout_urls": [client.base_url for client in cluster.clients],
        }
        workers = mp.spawn(_ddp_worker_entry, args=(world_size, master_port, payload), nprocs=world_size, join=False)
        try:
            while not workers.join():
                pass
        finally:
            for worker in workers.processes:
                if worker.is_alive():
                    worker.terminate()
            for worker in workers.processes:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(timeout=5)
                    if worker.is_alive():
                        LOGGER.warning("Owned training process %s did not exit after SIGKILL", worker.pid)
    return json.loads(report_path.read_text(encoding="utf-8"))
