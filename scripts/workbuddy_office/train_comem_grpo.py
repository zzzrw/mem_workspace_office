"""Run an auditable single-GPU LoRA GRPO update or Office training pass."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import pvariance
import time
from typing import Any

from scripts.workbuddy_office.comem_grpo_tensorboard import add_rollout_scalars, add_scalars, open_writer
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


def _single_update(args: argparse.Namespace, report: dict[str, Any], writer: Any = None) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if os.environ.get("WORLD_SIZE", "1") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for this smoke test")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This smoke test requires CUDA bf16 support")
    report.update(
        packages={name: version(name) for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")},
        gpu=torch.cuda.get_device_name(),
    )
    torch.cuda.reset_peak_memory_stats()
    set_seed(args.seed)

    audit_rows: list[dict[str, Any]] = []
    if args.mode == "office":
        from scripts.workbuddy_office.comem_grpo_reward import build_office_reward, load_office_examples

        examples = load_office_examples(args.office_data)
        if not args.all_office_examples and args.example_index >= len(examples):
            raise ValueError(f"Requested example index {args.example_index} with only {len(examples)} usable examples")
        if not args.all_office_examples:
            examples = [examples[args.example_index]]
        score = build_office_reward(
            examples, args.output_dir, reward_scheme=args.office_reward,
            max_requests=max(16, len(examples) * args.num_generations),
            actor_retries=int(args.all_office_examples),
            on_audit=audit_rows.append if writer is not None else None,
        )
    else:
        examples, score = [SYNTHETIC_EXAMPLE], synthetic_reward

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    rows, prompt_lengths = [], {}
    for example in examples:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        # TRL tokenizes pre-rendered string prompts through tokenizer(text=...).
        if tokenizer(text=prompt)["input_ids"] != token_ids:
            raise RuntimeError("TRL plain-text tokenization changes the rendered CoMEM prompt")
        example_id = example["example_id"]
        if len(token_ids) > args.max_prompt_tokens:
            raise ValueError(f"Rendered prompt {example_id} has {len(token_ids)} tokens, above cap {args.max_prompt_tokens}")
        rows.append({"prompt": prompt, "example_id": example_id})
        prompt_lengths[example_id] = len(token_ids)
    if len(rows) == 1:
        report.update(example_id=rows[0]["example_id"], prompt_tokens=next(iter(prompt_lengths.values())))
    report["prompt_lengths"] = prompt_lengths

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
            add_rollout_scalars(writer, group, len(report["groups"]), audit_rows,
                                prompt_tokens=prompt_lengths[group["example_id"]])
            audit_rows.clear()
            writer.flush()
        return scores

    class TensorBoardScalars(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                add_scalars(writer, "train", logs, state.global_step)
                writer.flush()

    config = GRPOConfig(
        output_dir=str(args.output_dir),
        seed=args.seed,
        max_steps=len(rows),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        weight_decay=0.0,
        beta=args.beta,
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
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0, task_type="CAUSAL_LM", target_modules=target_modules),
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
    if result.global_step != len(rows) or not math.isfinite(result.training_loss):
        raise RuntimeError(f"Expected {len(rows)} optimizer steps with finite training loss")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "office"), default="synthetic")
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MERGED_OUTPUT_DIR))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for metrics and the LoRA adapter")
    parser.add_argument("--office-data", type=Path, default=Path("runs/stage2-sft-dataset-v1"))
    parser.add_argument("--office-reward", choices=("binary", "official", "adapted"), default="binary",
                        help="Use binary matching, raw upstream scoring, or upstream scoring with Office adaptation.")
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--all-office-examples", action="store_true", help="Train for one pass over the admitted Office examples.")
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--max-completion-length", type=int)
    parser.add_argument("--num-generations", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.0, help="KL regularization weight.")
    parser.add_argument("--save-every", type=int, default=0, help="Checkpoint interval in optimizer steps, or 0 to disable.")
    parser.add_argument("--tensorboard-dir", type=Path, help="Optional new directory for live TensorBoard scalar events.")
    args = parser.parse_args(argv)
    if args.max_prompt_tokens is None:
        args.max_prompt_tokens = 16_384 if args.mode == "office" else 512
    if args.max_completion_length is None:
        args.max_completion_length = 1024 if args.mode == "office" else 64
    if args.example_index < 0 or min(args.max_prompt_tokens, args.max_completion_length) < 1:
        parser.error("example index must be nonnegative and token limits must be positive")
    if any(not math.isfinite(value) or value <= 0 for value in (args.temperature, args.learning_rate)):
        parser.error("temperature and learning rate must be finite and positive")
    if args.all_office_examples and (args.mode != "office" or args.example_index != 0):
        parser.error("--all-office-examples requires Office mode and cannot be combined with --example-index")
    if not math.isfinite(args.beta) or args.beta < 0 or args.save_every < 0:
        parser.error("beta and checkpoint interval must be nonnegative")
    if not (args.model_dir / "config.json").is_file():
        parser.error("--model-dir must point to an existing local model directory")
    if args.tensorboard_dir is not None:
        if args.tensorboard_dir.exists():
            parser.error("--tensorboard-dir must point to a new directory")
        if args.tensorboard_dir.resolve() == args.output_dir.resolve():
            parser.error("--tensorboard-dir must be distinct from --output-dir")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch

    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "started",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "groups": [],
    }
    started = time.monotonic()
    try:
        with ExitStack() as resources:
            writer = resources.enter_context(open_writer(args.tensorboard_dir)) if args.tensorboard_dir else None
            _single_update(args, report, writer)
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__)
        raise
    finally:
        report.update(elapsed_s=round(time.monotonic() - started, 3), peak_rss_mib=_peak_rss_mb())
        if torch.cuda.is_initialized():
            report.update(
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2),
            )
        atomic_write_json(args.output_dir / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
