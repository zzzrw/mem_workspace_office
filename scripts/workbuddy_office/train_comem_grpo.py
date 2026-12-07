"""Run single-GPU (TRL) or fast multi-GPU (vLLM + PyTorch/PEFT DDP) LoRA GRPO training."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
from statistics import pvariance
import time
from typing import Any

from scripts.workbuddy_office.comem_grpo_tensorboard import add_rollout_scalars, add_scalars, open_writer
from scripts.workbuddy_office.comem_grpo_vllm import (
    DEFAULT_VLLM_IMAGE,
    VllmGrpoConfig,
    parse_gpu_id_list,
    parse_url_list,
    resolve_gpu_topology,
    run_vllm_grpo_training,
)
from scripts.workbuddy_office.train_comem_sft import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_MERGED_OUTPUT_DIR,
    _load_base_model,
    _peak_rss_mb,
    atomic_write_json,
    select_lora_target_modules,
)


SYNTHETIC_EXAMPLE = {
    "example_id": "synthetic-office-note",
    "prompt": (
        "Write a one-sentence handoff for your colleague. The expense worksheet "
        "has been reconciled and checked. The PDF export is still pending. "
        "Use your own wording and include both facts."
    ),
}


def synthetic_reward(*, completion_ids: list[list[int]], **_: Any) -> list[float]:
    """Rank distinct token sequences to exercise GRPO with a synthetic signal."""
    sequences = [tuple(ids) for ids in completion_ids]
    distinct = sorted(set(sequences))
    rank = {ids: i / max(1, len(distinct) - 1) for i, ids in enumerate(distinct)}
    return [rank[ids] for ids in sequences]


def _build_synthetic_example(tokenizer: Any, target_prompt_tokens: int) -> dict[str, Any]:
    """Return the default synthetic example, optionally padded to ``target_prompt_tokens`` for VRAM tests."""
    if target_prompt_tokens <= 0:
        return dict(SYNTHETIC_EXAMPLE)
    base_prompt = SYNTHETIC_EXAMPLE["prompt"]
    chunk = (
        "Turn log: Checked expense_q4_reconciled.xlsx row totals, verified vendor invoice checksums, "
        "confirmed tax subtotal matches ledger sheet, and noted pending PDF export in output/report.pdf.\n"
    )
    chunk_tokens = max(1, len(tokenizer.encode(chunk, add_special_tokens=False)))
    base_tokens = len(tokenizer.encode(base_prompt, add_special_tokens=False))
    # Leave ~64 tokens of headroom for chat template wrapper.
    needed = max(0, target_prompt_tokens - base_tokens - 64)
    repeats = needed // chunk_tokens
    padded = (chunk * repeats) + "\n" + base_prompt
    return {
        "example_id": f"synthetic-office-note-{target_prompt_tokens}tok",
        "prompt": padded,
    }


def _render_prompts(
    examples: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_prompt_tokens: int,
    check_trl_roundtrip: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    prompt_lengths: dict[str, int] = {}
    for example in examples:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if check_trl_roundtrip and tokenizer(text=prompt)["input_ids"] != token_ids:
            raise RuntimeError("TRL plain-text tokenization changes the rendered CoMEM prompt")
        example_id = example["example_id"]
        if len(token_ids) > max_prompt_tokens:
            raise ValueError(
                f"Rendered prompt {example_id} has {len(token_ids)} tokens, above cap {max_prompt_tokens}"
            )
        rows.append({"prompt": prompt, "prompt_ids": token_ids, "example_id": example_id})
        prompt_lengths[example_id] = len(token_ids)
    return rows, prompt_lengths


def _single_update(args: argparse.Namespace, report: dict[str, Any], writer: Any = None) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if os.environ.get("WORLD_SIZE", "1") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for single-GPU TRL mode")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GRPO training requires CUDA bf16 support")
    report.update(
        backend="trl",
        packages={name: version(name) for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")},
        gpu=torch.cuda.get_device_name(),
    )
    torch.cuda.reset_peak_memory_stats()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    audit_rows: list[dict[str, Any]] = []
    if args.mode == "office":
        from scripts.workbuddy_office.comem_grpo_reward import build_office_reward, load_office_examples

        examples = load_office_examples(
            args.office_data,
            require_actor_model=args.require_actor_model,
            min_source_reward=args.min_source_reward,
            max_per_task=args.max_examples_per_task,
        )
        if not args.all_office_examples and args.example_index >= len(examples):
            raise ValueError(f"Requested example index {args.example_index} with only {len(examples)} usable examples")
        if not args.all_office_examples:
            examples = [examples[args.example_index]]
        total_steps = args.max_steps if args.max_steps > 0 else math.ceil(len(examples) / args.prompts_per_step) * args.epochs
        default_budget = max(16, total_steps * args.prompts_per_step * args.num_generations)
        score = build_office_reward(
            examples,
            args.output_dir,
            reward_scheme=args.office_reward,
            max_requests=args.office_max_requests or default_budget,
            actor_retries=int(args.all_office_examples),
            actor_temperature=args.actor_temperature,
            max_workers=args.actor_workers,
            require_actor_model=args.require_actor_model,
            on_audit=audit_rows.append if writer is not None else None,
        )
    else:
        examples = [_build_synthetic_example(tokenizer, args.synthetic_prompt_tokens)]
        score = synthetic_reward

    rows, prompt_lengths = _render_prompts(
        examples,
        tokenizer,
        max_prompt_tokens=args.max_prompt_tokens,
        check_trl_roundtrip=True,
    )
    if len(rows) == 1:
        report.update(example_id=rows[0]["example_id"], prompt_tokens=next(iter(prompt_lengths.values())))
    report["prompt_lengths"] = prompt_lengths
    trl_rows = [{"prompt": row["prompt"], "example_id": row["example_id"]} for row in rows]

    model = _load_base_model(str(args.model_dir), bf16=True)
    target_modules = select_lora_target_modules(model, DEFAULT_LORA_TARGET_MODULES)
    model_eos = model.generation_config.eos_token_id
    eos_ids = set(model_eos if isinstance(model_eos, list) else [model_eos]) | {tokenizer.eos_token_id}
    suppress_tokens = [
        token_id for name in ("image_token_id", "video_token_id", "vision_start_token_id")
        if (token_id := getattr(model.config, name, None)) is not None
    ]

    def smoke_reward(*, completions: list[str], completion_ids: list[list[int]], **kwargs: Any) -> list[float]:
        ended = [bool(ids) and ids[-1] in eos_ids for ids in completion_ids]
        reward_started = time.monotonic()
        scores = score(completions=completions, completion_ids=completion_ids, completion_ended=ended, **kwargs)
        if len(scores) != len(completion_ids) or any(value is None or not math.isfinite(value) for value in scores):
            raise ValueError("Expected a finite reward for each sampled completion")
        group = {
            "example_id": kwargs["example_id"][0],
            "rewards": scores,
            "reward_variance": pvariance(scores),
            "distinct_completions": len({tuple(ids) for ids in completion_ids}),
            "completion_tokens": [len(ids) for ids in completion_ids],
            "completion_ended": ended,
            "reward_elapsed_s": round(time.monotonic() - reward_started, 3),
        }
        report["groups"].append(group)
        atomic_write_json(args.output_dir / "metrics.json", report)
        if writer is not None:
            add_rollout_scalars(
                writer,
                group,
                len(report["groups"]),
                audit_rows,
                prompt_tokens=prompt_lengths[group["example_id"]],
            )
            audit_rows.clear()
            writer.flush()
        return scores

    class TensorBoardScalars(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                add_scalars(writer, "train", logs, state.global_step)
                writer.flush()

    planned_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, math.ceil(len(trl_rows) / args.prompts_per_step) * args.epochs)
    )
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        seed=args.seed,
        max_steps=planned_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.num_generations * args.prompts_per_step,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta=args.beta,
        epsilon=args.epsilon,
        epsilon_high=args.epsilon_high,
        max_grad_norm=args.grad_clip,
        scale_rewards="group",
        loss_type="grpo",
        use_vllm=False,
        generation_kwargs={"use_cache": True, "suppress_tokens": suppress_tokens or None},
        mask_truncated_completions=args.mode == "office",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="steps" if args.save_every else "no",
        save_steps=args.save_every or 1,
        disable_tqdm=True,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(trl_rows),
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
        reward_funcs=smoke_reward,
        callbacks=[TensorBoardScalars()] if writer is not None else [],
    )
    trainable = {name: param for name, param in trainer.model.named_parameters() if param.requires_grad}
    if not trainable or any("lora_" not in name or "visual" in name or ".mtp." in name for name in trainable):
        raise RuntimeError("Expected trainable LoRA weights confined to the language model")
    before = {name: param.detach().to(device="cpu", copy=True) for name, param in trainable.items()}
    report["trainable_parameters"] = sum(param.numel() for param in trainable.values())

    result = trainer.train()
    max_update = 0.0
    changed_tensors = 0
    for name, param in trainable.items():
        update = (param.detach().to(device="cpu") - before[name]).abs().max().item()
        if not math.isfinite(update):
            raise RuntimeError(f"Non-finite adapter update in {name}")
        max_update = max(max_update, update)
        changed_tensors += update > 0
    report.update(
        optimizer_steps=result.global_step,
        train_loss=result.training_loss,
        changed_adapter_tensors=changed_tensors,
        max_abs_adapter_update=max_update,
    )
    if result.global_step != planned_steps or not math.isfinite(result.training_loss):
        raise RuntimeError(f"Expected {planned_steps} optimizer steps with finite training loss")
    if args.epochs == 1 and args.prompts_per_step == 1 and args.max_steps == 0:
        visited = [group["example_id"] for group in report["groups"]]
        if sorted(visited) != sorted(prompt_lengths):
            raise RuntimeError(f"Expected one group per selected training example, observed {visited}")
    if not report["groups"] or all(group["reward_variance"] == 0 for group in report["groups"]):
        report["status"] = "zero_reward_variance"
    elif not changed_tensors:
        report["status"] = "no_adapter_update"
    else:
        adapter_dir = args.output_dir / "adapter"
        trainer.save_model(str(adapter_dir))
        report.update(status="ok", adapter_dir=str(adapter_dir))


def _vllm_multi_gpu_update(args: argparse.Namespace, report: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer

    report["packages"] = {
        name: version(name)
        for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    if args.mode == "office":
        from scripts.workbuddy_office.comem_grpo_reward import load_office_examples

        examples = load_office_examples(
            args.office_data,
            require_actor_model=args.require_actor_model,
            min_source_reward=args.min_source_reward,
            max_per_task=args.max_examples_per_task,
        )
        if not args.all_office_examples and args.example_index >= len(examples):
            raise ValueError(f"Requested example index {args.example_index} with only {len(examples)} usable examples")
        if not args.all_office_examples:
            examples = [examples[args.example_index]]
    else:
        examples = [_build_synthetic_example(tokenizer, args.synthetic_prompt_tokens)]

    rows, _prompt_lengths = _render_prompts(
        examples,
        tokenizer,
        max_prompt_tokens=args.max_prompt_tokens,
        check_trl_roundtrip=False,
    )
    planned_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, math.ceil(len(rows) / args.prompts_per_step) * args.epochs)
    )
    default_budget = max(16, planned_steps * args.prompts_per_step * args.num_generations)
    reward_kwargs = {
        "reward_scheme": args.office_reward,
        "max_requests": args.office_max_requests or default_budget,
        "actor_retries": int(args.all_office_examples or planned_steps > 1),
        "actor_temperature": args.actor_temperature,
        "max_workers": args.actor_workers,
        "require_actor_model": args.require_actor_model,
    }
    topology = resolve_gpu_topology(
        rollout_gpus=parse_gpu_id_list(args.rollout_gpus),
        train_gpus=parse_gpu_id_list(args.train_gpus),
        vllm_urls=parse_url_list(args.vllm_urls),
        auto_gpus=args.auto_gpus,
        allowed_gpus=parse_gpu_id_list(args.allowed_gpus),
    )
    vllm_config = VllmGrpoConfig(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        topology=topology,
        num_generations=args.num_generations,
        prompts_per_step=args.prompts_per_step,
        epochs=args.epochs,
        max_steps=args.max_steps,
        ppo_epochs=args.ppo_epochs,
        max_prompt_tokens=args.max_prompt_tokens,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta=args.beta,
        epsilon_low=args.epsilon,
        epsilon_high=args.epsilon_high,
        grad_clip=args.grad_clip,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
        mask_truncated_completions=args.mode == "office",
        scale_rewards="group",
        save_every=args.save_every,
        vllm_image=args.vllm_image,
        vllm_tokenizer_dir=args.vllm_tokenizer_dir,
        vllm_sync_dir=args.vllm_sync_dir,
        vllm_container_sync_dir=args.vllm_container_sync_dir,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_port_base=args.vllm_port_base,
    )
    return run_vllm_grpo_training(
        config=vllm_config,
        rows=rows,
        examples=examples,
        mode=args.mode,
        reward_kwargs=reward_kwargs,
        tensorboard_dir=args.tensorboard_dir,
        base_report=report,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "office"), default="synthetic")
    parser.add_argument("--backend", choices=("auto", "trl", "vllm"), default="auto",
                        help="Execution backend: auto selects vllm when multi-GPU/vLLM flags are passed, else trl.")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MERGED_OUTPUT_DIR))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for metrics and the LoRA adapter")
    parser.add_argument("--office-data", type=Path, default=Path("runs/stage2-sft-dataset-v1"))
    parser.add_argument("--office-reward", choices=("binary", "official", "adapted"), default="binary",
                        help="Use binary matching, raw upstream scoring, or upstream scoring with Office adaptation.")
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--all-office-examples", action="store_true", help="Train over all admitted Office examples.")
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--max-completion-length", type=int)
    parser.add_argument("--num-generations", type=int, default=4,
                        help="Group size G per prompt (2..16; G=8 or G=16 recommended for Office GRPO).")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training passes over selected prompts.")
    parser.add_argument("--prompts-per-step", type=int, default=1,
                        help="Number of prompt prefixes accumulated per optimizer step.")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Optional cap on total optimizer steps (0 = full epochs).")
    parser.add_argument("--ppo-epochs", type=int, default=1,
                        help="Inner PPO/GRPO policy update epochs per rollout batch (vLLM backend).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.0, help="KL regularization weight.")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Lower GRPO clip epsilon.")
    parser.add_argument("--epsilon-high", type=float, default=0.2, help="Upper GRPO clip epsilon.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm for clipping.")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=0, help="Checkpoint interval in optimizer steps, or 0 to disable.")
    parser.add_argument("--tensorboard-dir", type=Path, help="Optional new directory for live TensorBoard scalar events.")
    # Parallel MaaS Actor scoring & actor filtering
    parser.add_argument("--actor-workers", type=int, default=1,
                        help="Concurrent ThreadPoolExecutor workers for MaaS Actor scoring (>=1).")
    parser.add_argument("--actor-temperature", type=float, default=None,
                        help="Optional frozen Actor sampling temperature override.")
    parser.add_argument("--require-actor-model", type=str, default=None,
                        help="Optional strict Stage 1 / replay Actor model name guard.")
    parser.add_argument("--min-source-reward", type=float, default=None,
                        help="Optional relaxed Stage 1 reward threshold (still requires normal_termination, strict_audit, cleanup, same Actor).")
    parser.add_argument("--max-examples-per-task", type=int, default=None,
                        help="Optional deterministic cap on training boundaries per task (prioritizes stop boundaries).")
    parser.add_argument("--office-max-requests", type=int, default=0,
                        help="Optional explicit MaaS Actor request cap (0 = auto from planned completions).")
    # Multi-GPU vLLM rollout + DDP training options
    parser.add_argument("--auto-gpus", action="store_true",
                        help="Auto-select 4 free GPUs (2 rollout + 2 train) or fallback to 2 free GPUs (1+1).")
    parser.add_argument("--allowed-gpus", type=str, default=None,
                        help="Comma-separated physical GPU allowlist (e.g. '0,4,5,6,7') to protect occupied GPUs.")
    parser.add_argument("--rollout-gpus", type=str, default=None,
                        help="Comma-separated physical GPU IDs for managed vLLM rollout containers (e.g. '4,5' or '6').")
    parser.add_argument("--train-gpus", type=str, default=None,
                        help="Comma-separated physical GPU IDs for PyTorch/DDP GRPO training (e.g. '6,7' or '7').")
    parser.add_argument("--vllm-urls", type=str, default=None,
                        help="Comma-separated external vLLM server base URLs (skips Docker container management).")
    parser.add_argument("--vllm-sync-dir", type=Path, default=None,
                        help="Host sync directory mounted into external vLLM containers for LoRA hot-reload.")
    parser.add_argument("--vllm-container-sync-dir", type=str, default="/lora_sync",
                        help="Container path where vLLM reads synced LoRA adapters.")
    parser.add_argument("--vllm-image", type=str, default=DEFAULT_VLLM_IMAGE,
                        help="Local Docker image ID/tag for managed vLLM rollout servers.")
    parser.add_argument("--vllm-tokenizer-dir", type=Path, default=None,
                        help="Optional vLLM-compatible tokenizer directory (auto-resolved for Qwen3.5 merged models).")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--vllm-max-model-len", type=int, default=None)
    parser.add_argument("--vllm-port-base", type=int, default=8140)
    parser.add_argument("--synthetic-prompt-tokens", type=int, default=0,
                        help="Optional synthetic prompt token target (e.g. 28000) for zero-API VRAM stress tests.")
    return parser


def _resolve_backend(args: argparse.Namespace) -> str:
    has_vllm_flags = bool(args.auto_gpus or args.rollout_gpus or args.vllm_urls)
    if args.backend == "trl" and has_vllm_flags:
        raise ValueError("--backend trl cannot be combined with --auto-gpus, --rollout-gpus, or --vllm-urls")
    if args.backend == "vllm":
        return "vllm"
    if args.backend == "trl":
        return "trl"
    return "vllm" if has_vllm_flags else "trl"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_prompt_tokens is None:
        if args.mode == "synthetic" and args.synthetic_prompt_tokens > 0:
            args.max_prompt_tokens = args.synthetic_prompt_tokens + 256
        else:
            args.max_prompt_tokens = 16_384 if args.mode == "office" else 512
    if args.max_completion_length is None:
        args.max_completion_length = 1024 if args.mode == "office" else 64
    if args.example_index < 0 or min(args.max_prompt_tokens, args.max_completion_length) < 1:
        parser.error("example index must be nonnegative and token limits must be positive")
    if not (2 <= args.num_generations <= 16):
        parser.error("--num-generations must be between 2 and 16")
    if min(args.epochs, args.prompts_per_step, args.ppo_epochs, args.actor_workers, args.lora_r, args.lora_alpha) < 1:
        parser.error("epochs, prompts-per-step, ppo-epochs, actor-workers, lora-r, and lora-alpha must be >= 1")
    if args.max_steps < 0 or args.office_max_requests < 0 or args.synthetic_prompt_tokens < 0:
        parser.error("max-steps, office-max-requests, and synthetic-prompt-tokens must be nonnegative")
    if any(not math.isfinite(value) or value <= 0 for value in (args.temperature, args.learning_rate, args.grad_clip)):
        parser.error("temperature, learning rate, and grad-clip must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in (args.beta, args.weight_decay, args.epsilon, args.epsilon_high)):
        parser.error("beta, weight-decay, epsilon, and epsilon-high must be finite and nonnegative")
    if args.actor_temperature is not None and (not math.isfinite(args.actor_temperature) or args.actor_temperature < 0):
        parser.error("--actor-temperature must be finite and nonnegative")
    if not (0.1 <= args.vllm_gpu_memory_utilization <= 0.98):
        parser.error("--vllm-gpu-memory-utilization must be between 0.1 and 0.98")
    if args.all_office_examples and (args.mode != "office" or args.example_index != 0):
        parser.error("--all-office-examples requires Office mode and cannot be combined with --example-index")
    if args.save_every < 0:
        parser.error("checkpoint interval must be nonnegative")
    if not (args.model_dir / "config.json").is_file():
        parser.error("--model-dir must point to an existing local model directory")
    if args.tensorboard_dir is not None:
        if args.tensorboard_dir.exists():
            parser.error("--tensorboard-dir must point to a new directory")
        if args.tensorboard_dir.resolve() == args.output_dir.resolve():
            parser.error("--tensorboard-dir must be distinct from --output-dir")

    try:
        backend = _resolve_backend(args)
        if backend == "vllm":
            # Pre-validate CLI GPU/URL syntax before creating output_dir.
            parse_gpu_id_list(args.rollout_gpus)
            parse_gpu_id_list(args.train_gpus)
            parse_gpu_id_list(args.allowed_gpus)
            parse_url_list(args.vllm_urls)
    except ValueError as exc:
        parser.error(str(exc))

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if backend == "vllm":
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "started",
        "backend": backend,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "groups": [],
    }
    report_path = args.output_dir / "metrics.json"
    started = time.monotonic()
    atomic_write_json(report_path, report)
    try:
        if backend == "vllm":
            report = _vllm_multi_gpu_update(args, report)
        else:
            with ExitStack() as resources:
                writer = resources.enter_context(open_writer(args.tensorboard_dir)) if args.tensorboard_dir else None
                _single_update(args, report, writer)
    except (Exception, KeyboardInterrupt) as exc:
        if backend == "vllm":
            # Rank zero can have recorded progress in a separate process.
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        report.update(status="error", error_type=type(exc).__name__, error_message=str(exc))
        raise
    finally:
        import torch

        report.update(elapsed_s=round(time.monotonic() - started, 3), peak_rss_mib=_peak_rss_mb())
        if "peak_allocated_mib" not in report and torch.cuda.is_initialized():
            report.update(
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
            )
        atomic_write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["status"] == "ok" else 2


def _interrupt_on_sigterm(signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt(f"Received {signal.Signals(signum).name}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    raise SystemExit(main())
