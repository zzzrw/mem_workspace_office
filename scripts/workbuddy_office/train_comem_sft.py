"""LoRA SFT trainer for CoMem Office on Qwen3.5-4B (v6 Stage 3).

Supports:
- Strict train-only allowlist & provenance SHA-256 verification before training.
- Exact Qwen3.5-4B ``enable_thinking=False`` chat-template tokenization.
- Mandatory pre-training token-level loss-mask assertion (prompt/system/user
  tokens == -100; ONLY assistant summary + EOS tokens supervised).
- ``--dry-run-steps 10`` peak VRAM/RAM benchmark on longest sequences.
- Full bf16 LoRA training (``r=16, alpha=32``, ``q/k/v/o/gate/up/down_proj``,
  gradient checkpointing, cosine LR, best-val checkpoint selection).
- LoRA merge to ``--merged-output-dir`` (e.g. ``/data4/zrw/comem_office_sft/qwen35-4b-merged-v2/``)
  with non-empty directory overwrite protection, tokenizer/template copy, and HF
  forward-pass sanity check.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time
from typing import Any

from scripts.workbuddy_office.build_comem_sft_dataset import (
    DEFAULT_MODEL_DIR,
    assert_allowed_train_task,
    atomic_write_json,
    iter_jsonl_lines,
    verify_provenance,
)


DEFAULT_MERGED_OUTPUT_DIR = "/data4/zrw/comem_office_sft/qwen35-4b-merged-v1"
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LANGUAGE_MODEL_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
)
AUX_MODEL_FILES: tuple[str, ...] = (
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
)


@dataclass(frozen=True)
class SftConfig:
    model_dir: str
    train_file: str
    val_file: str | None
    output_dir: str
    merged_output_dir: str
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 3
    grad_accum_steps: int = 8
    max_grad_norm: float = 1.0
    max_seq_len: int = 32768
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    dry_run_steps: int = 0
    skip_overlong: bool = False
    overwrite_merged: bool = False


def load_sft_jsonl_with_sha256(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read SFT JSONL once, hash exact bytes (no TOCTOU), split on LF only, and enforce allowlist."""
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset file not found: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corrupt non-UTF-8 SFT JSONL file: {path}") from exc
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(iter_jsonl_lines(text), start=1):
        row = json.loads(line)
        task_id = row.get("task_id")
        if not isinstance(task_id, str):
            raise ValueError(f"Record at {path}:{line_no} is missing string task_id")
        assert_allowed_train_task(task_id)
        messages = row.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) < 2
            or messages[-1].get("role") != "assistant"
            or not isinstance(messages[-1].get("content"), str)
            or not messages[-1]["content"].strip()
        ):
            raise ValueError(f"Record at {path}:{line_no} has invalid chat messages payload")
        records.append(row)
    return records, digest


def load_sft_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load SFT JSONL records and fail closed if any task_id is outside the training allowlist."""
    records, _ = load_sft_jsonl_with_sha256(path)
    return records


def assert_disjoint_splits(train_records: list[dict[str, Any]], val_records: list[dict[str, Any]]) -> None:
    train_tasks = {r["task_id"] for r in train_records}
    val_tasks = {r["task_id"] for r in val_records}
    overlap = sorted(train_tasks & val_tasks)
    if overlap:
        raise ValueError(f"Whole-task split violation: overlapping tasks in train & val: {overlap}")


def _resolve_eos_token_id(tokenizer: Any) -> int:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        return eos_id
    if isinstance(eos_id, list) and eos_id and isinstance(eos_id[0], int):
        return eos_id[0]
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        im_end = convert("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            return im_end
    raise ValueError("Tokenizer does not expose a valid integer eos_token_id")


def build_supervised_example(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 32768,
) -> dict[str, Any]:
    """Render Qwen3.5 ``enable_thinking=False`` chat template and build exact token-level loss mask."""
    messages = record["messages"]
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError(f"Record {record.get('id')} must end with an assistant message")
    prompt_messages = messages[:-1]
    assistant_text = messages[-1]["content"].strip()
    if not assistant_text:
        raise ValueError(f"Record {record.get('id')} has empty assistant summary")

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not full_text.startswith(prompt_text):
        raise AssertionError(
            f"Chat template mismatch on record {record.get('id')}: "
            "full_text does not start with enable_thinking=False prompt_text"
        )
    target_text = full_text[len(prompt_text):]
    eos_token = getattr(tokenizer, "eos_token", None) or "<|im_end|>"
    if isinstance(eos_token, str) and target_text.endswith(eos_token + "\n"):
        target_text = target_text[:-1]
    if not target_text.strip():
        raise AssertionError(f"Empty target_text after chat template rendering for {record.get('id')}")

    prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    target_ids = list(tokenizer.encode(target_text, add_special_tokens=False))
    eos_id = _resolve_eos_token_id(tokenizer)
    if not target_ids or target_ids[-1] != eos_id:
        target_ids.append(eos_id)

    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_seq_len:
        raise ValueError(
            f"Example {record.get('id')} length {len(input_ids)} exceeds max_seq_len={max_seq_len}; "
            "refusing to truncate assistant target/EOS"
        )

    labels = [-100] * len(prompt_ids) + list(target_ids)
    attention_mask = [1] * len(input_ids)
    return {
        "id": record.get("id", ""),
        "task_id": record["task_id"],
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "prompt_token_count": len(prompt_ids),
        "target_token_count": len(target_ids),
        "expected_assistant_text": assistant_text,
    }


def assert_loss_mask_invariants(
    example: dict[str, Any],
    *,
    eos_token_id: int | None = None,
    tokenizer: Any | None = None,
) -> None:
    """Mandatory pre-training token-level loss-mask verification (fail-fast)."""
    input_ids = example["input_ids"]
    labels = example["labels"]
    attention_mask = example["attention_mask"]
    prompt_len = example["prompt_token_count"]
    rec_id = example.get("id", "<unknown>")

    if not input_ids or len(input_ids) != len(labels) or len(input_ids) != len(attention_mask):
        raise AssertionError(f"Length mismatch in example {rec_id}")
    if type(prompt_len) is not int or prompt_len <= 0 or prompt_len >= len(input_ids):
        raise AssertionError(f"Invalid prompt_token_count={prompt_len} in example {rec_id}")
    if any(lbl != -100 for lbl in labels[:prompt_len]):
        raise AssertionError(f"Prompt/system/user token leaked into loss in example {rec_id}")

    supervised_labels = labels[prompt_len:]
    supervised_inputs = input_ids[prompt_len:]
    if not supervised_labels:
        raise AssertionError(f"No supervised assistant tokens in example {rec_id}")
    if any(lbl == -100 for lbl in supervised_labels):
        raise AssertionError(f"Found masked (-100) token inside assistant target in example {rec_id}")
    if supervised_labels != supervised_inputs:
        raise AssertionError(f"Supervised labels do not match assistant input_ids in example {rec_id}")
    if eos_token_id is not None:
        if supervised_labels[-1] != eos_token_id:
            raise AssertionError(
                f"EOS token {eos_token_id} missing at end of supervised target in example {rec_id}"
            )
        if eos_token_id in supervised_labels[:-1]:
            raise AssertionError(
                f"Embedded EOS token {eos_token_id} found before end of supervised target in example {rec_id}"
            )

    expected = example.get("expected_assistant_text")
    if isinstance(expected, str):
        for reserved in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
            if reserved in expected:
                raise AssertionError(
                    f"Reserved token {reserved!r} found in assistant text of {rec_id}"
                )

    if tokenizer is not None:
        decoded_target = tokenizer.decode(supervised_labels, skip_special_tokens=False)
        for forbidden_marker in ("<|im_start|>user", "<|im_start|>assistant", "<|im_start|>", "<think>", "</think>"):
            if forbidden_marker in decoded_target:
                raise AssertionError(
                    f"Prompt/reserved marker {forbidden_marker!r} leaked into supervised target of {rec_id}"
                )
        if isinstance(expected, str) and expected:
            decoded_clean = tokenizer.decode(supervised_labels, skip_special_tokens=True).strip()
            if expected.strip() not in decoded_clean:
                raise AssertionError(
                    f"Decoded supervised target does not contain expected summary text in {rec_id}"
                )


def verify_training_provenance(
    provenance_path: Path,
    *,
    train_file: Path,
    val_file: Path | None,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    train_sha256: str | None = None,
    val_sha256: str | None = None,
) -> None:
    """Fail-closed provenance check binding exact sft_train/val bytes and every row's source SHA-256."""
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f"Provenance manifest not found: {provenance_path} "
            "(pass --no-verify-provenance only for explicit debugging)"
        )
    verify_provenance(provenance_path)
    prov_doc = json.loads(provenance_path.read_text(encoding="utf-8"))
    outputs = prov_doc.get("outputs") or {}
    train_meta = outputs.get("sft_train.jsonl")
    if not isinstance(train_meta, dict) or Path(train_meta["path"]).resolve() != train_file.resolve():
        raise ValueError("train_file does not match provenance.json outputs['sft_train.jsonl']")
    if train_sha256 is not None and train_sha256 != train_meta.get("sha256"):
        raise ValueError("Loaded train_records bytes do not match provenance.json sha256")
    if val_file is not None:
        val_meta = outputs.get("sft_val.jsonl")
        if not isinstance(val_meta, dict) or Path(val_meta["path"]).resolve() != val_file.resolve():
            raise ValueError("val_file does not match provenance.json outputs['sft_val.jsonl']")
        if val_sha256 is not None and val_sha256 != val_meta.get("sha256"):
            raise ValueError("Loaded val_records bytes do not match provenance.json sha256")
    allowed_sources = {
        (src["task_id"], src["trajectory_sha256"])
        for src in (prov_doc.get("sources") or [])
        if isinstance(src, dict) and isinstance(src.get("task_id"), str) and isinstance(src.get("trajectory_sha256"), str)
    }
    for split_name, rows in (("train", train_records), ("val", val_records)):
        for row in rows:
            pair = (row["task_id"], row.get("source_trajectory_sha256"))
            if pair not in allowed_sources:
                raise ValueError(
                    f"Unbound {split_name} record {row.get('id')!r}: "
                    f"(task_id={pair[0]!r}, source_trajectory_sha256={pair[1]!r}) not in provenance.json sources"
                )


def assert_merged_output_safe(
    merged_dir: Path,
    *,
    overwrite_merged: bool = False,
) -> None:
    """Fail closed before training if merged_output_dir already contains files and overwrite is disabled."""
    if merged_dir.exists() and not merged_dir.is_dir():
        raise ValueError(f"merged_output_dir exists and is not a directory: {merged_dir}")
    if merged_dir.is_dir() and any(merged_dir.iterdir()) and not overwrite_merged:
        raise FileExistsError(
            f"Merged output directory {merged_dir} already exists and is non-empty; "
            "refusing to clobber existing checkpoint (pass a fresh --merged-output-dir "
            "such as /data4/zrw/comem_office_sft/qwen35-4b-merged-v2 or --overwrite-merged)."
        )


def resolve_provenance_path(
    train_file: Path,
    *,
    provenance_file: str | Path | None = None,
    no_verify_provenance: bool = False,
) -> Path | None:
    """Resolve provenance.json path and fail closed if required but missing."""
    if no_verify_provenance:
        return None
    candidate = Path(provenance_file) if provenance_file else train_file.resolve().parent / "provenance.json"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Required provenance.json not found at {candidate}; "
            "run build_comem_sft_dataset.py or pass --provenance-file"
        )
    return candidate


def shifted_supervised_window(seq_len: int, prompt_len: int) -> tuple[int, int, int]:
    """Return ``(logits_to_keep, full_logit_start, target_start)`` for shifted causal LM loss."""
    if prompt_len <= 0 or prompt_len >= seq_len:
        raise ValueError(f"Invalid prompt_len={prompt_len} for seq_len={seq_len}")
    n_sup = seq_len - prompt_len
    return n_sup + 1, prompt_len - 1, prompt_len


def _model_accepts_logits_to_keep(model: Any) -> bool:
    for candidate in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if candidate is None or not hasattr(candidate, "forward"):
            continue
        try:
            params = inspect.signature(candidate.forward).parameters
        except (TypeError, ValueError):
            continue
        if "logits_to_keep" in params:
            return True
    return False


def _resolve_backbone_and_lm_head(model: Any) -> tuple[Any | None, Any | None]:
    """Locate the transformer backbone and lm_head across raw HF and PEFT-wrapped models."""
    candidates = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            candidates.append(get_base())
        except Exception:
            pass
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        if hasattr(base_model, "model"):
            candidates.append(base_model.model)
    for cand in candidates:
        backbone = getattr(cand, "model", None)
        lm_head = None
        if hasattr(cand, "get_output_embeddings") and callable(cand.get_output_embeddings):
            lm_head = cand.get_output_embeddings()
        if lm_head is None:
            lm_head = getattr(cand, "lm_head", None)
        if backbone is not None and callable(backbone) and callable(lm_head):
            return backbone, lm_head
    return None, None


def compute_supervised_loss(
    model: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    prompt_len: int,
) -> tuple[Any, Any]:
    """Compute shifted causal-LM cross-entropy ONLY on supervised assistant+EOS tokens.

    NEVER allocates full-sequence ``[1, seq_len, vocab_size]`` logits: requires either
    ``logits_to_keep = n_sup + 1`` honored by ``model.forward`` or slicing backbone
    ``last_hidden_state[:, prompt_len - 1 : seq_len - 1, :]`` before ``lm_head``.
    Returns ``(loss, shift_logits)``.
    """
    import torch.nn.functional as F

    seq_len = int(input_ids.shape[1])
    logits_to_keep, full_logit_start, target_start = shifted_supervised_window(seq_len, prompt_len)
    n_sup = seq_len - target_start

    if _model_accepts_logits_to_keep(model):
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
        )
        logits = out.logits
        if int(logits.shape[1]) != logits_to_keep:
            raise RuntimeError(
                f"Model ignored logits_to_keep={logits_to_keep} and returned shape {tuple(logits.shape)}; "
                "refusing to materialize full-sequence vocab logits"
            )
        shift_logits = logits[:, :-1, :]
    else:
        backbone, lm_head = _resolve_backbone_and_lm_head(model)
        if backbone is None or lm_head is None:
            raise RuntimeError(
                "Model supports neither logits_to_keep nor (backbone, lm_head) slicing; "
                "refusing to materialize full-sequence vocab logits"
            )
        hidden_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden_states = hidden_out[0] if isinstance(hidden_out, tuple) else hidden_out.last_hidden_state
        shift_logits = lm_head(hidden_states[:, full_logit_start : seq_len - 1, :])

    shift_targets = labels[:, target_start:]
    if int(shift_logits.shape[1]) != n_sup or int(shift_targets.shape[1]) != n_sup:
        raise AssertionError(
            f"Shifted supervised shape mismatch: logits={tuple(shift_logits.shape)}, "
            f"targets={tuple(shift_targets.shape)}, expected n_sup={n_sup}"
        )
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        shift_targets.reshape(-1),
        reduction="mean",
    )
    return loss, shift_logits


def _set_use_cache(model: Any, enabled: bool) -> None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = enabled
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = enabled


def select_lora_target_modules(model: Any, default_modules: tuple[str, ...]) -> str | list[str]:
    """Scope LoRA strictly to language_model.layers.* when present (excluding visual & mtp)."""
    module_names = [name for name, _ in model.named_modules()]
    if any("language_model.layers." in name for name in module_names):
        return LANGUAGE_MODEL_LORA_REGEX
    return list(default_modules)


def prepare_tokenized_dataset(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 32768,
    skip_overlong: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Tokenize records and enforce mandatory token-level loss-mask invariants on every example."""
    eos_id = _resolve_eos_token_id(tokenizer)
    examples: list[dict[str, Any]] = []
    skipped_ids: list[str] = []
    for rec in records:
        try:
            ex = build_supervised_example(rec, tokenizer, max_seq_len=max_seq_len)
        except ValueError:
            if skip_overlong:
                skipped_ids.append(str(rec.get("id", rec.get("task_id"))))
                continue
            raise
        assert_loss_mask_invariants(ex, eos_token_id=eos_id, tokenizer=tokenizer)
        examples.append(ex)
    return examples, skipped_ids


def _set_seed(seed: int) -> None:
    random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_base_model(model_dir: str, *, bf16: bool):
    import torch
    import transformers
    from transformers import AutoConfig

    cfg_path = Path(model_dir) / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    model_type = raw_cfg.get("model_type")
    architectures = raw_cfg.get("architectures") or []

    try:
        AutoConfig.from_pretrained(model_dir)
    except (KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Installed transformers=={transformers.__version__} does not support "
            f"model_type={model_type!r} ({architectures}). Upgrade transformers in a "
            "dedicated personal SFT venv (e.g. transformers>=5.2) before running training."
        ) from exc

    dtype = torch.bfloat16 if bf16 else torch.float32
    is_vlm = (
        model_type == "qwen3_5"
        or any("ConditionalGeneration" in arch for arch in architectures)
    )
    if is_vlm and hasattr(transformers, "AutoModelForImageTextToText"):
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map=None,
        )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map=None,
        )
    _set_use_cache(model, False)
    return model


def _peak_rss_mb() -> float:
    # ru_maxrss is in KiB on Linux.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _evaluate_loss(model: Any, examples: list[dict[str, Any]], device: Any) -> float | None:
    if not examples:
        return None
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for ex in examples:
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            loss, _ = compute_supervised_loss(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                prompt_len=int(ex["prompt_token_count"]),
            )
            n_sup = int(ex["target_token_count"])
            total_loss += float(loss.detach().cpu().item()) * n_sup
            total_tokens += n_sup
    model.train()
    return round(total_loss / total_tokens, 6) if total_tokens > 0 else None


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _copy_aux_model_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for filename in AUX_MODEL_FILES:
        src = src_dir / filename
        if src.is_file():
            shutil.copy2(src, dst_dir / filename)
            copied.append(filename)
    return copied


def run_training(config: SftConfig, *, provenance_path: Path | None = None) -> dict[str, Any]:
    """Execute mandatory loss-mask verification, dry-run or full LoRA SFT, and merge."""
    train_records, train_sha256 = load_sft_jsonl_with_sha256(Path(config.train_file))
    if not train_records:
        raise ValueError("Training dataset is empty")
    if config.val_file:
        val_records, val_sha256 = load_sft_jsonl_with_sha256(Path(config.val_file))
    else:
        val_records, val_sha256 = [], None
    assert_disjoint_splits(train_records, val_records)
    if config.dry_run_steps == 0:
        assert_merged_output_safe(
            Path(config.merged_output_dir),
            overwrite_merged=config.overwrite_merged,
        )
    if provenance_path is not None:
        verify_training_provenance(
            provenance_path,
            train_file=Path(config.train_file),
            val_file=Path(config.val_file) if config.val_file else None,
            train_records=train_records,
            val_records=val_records,
            train_sha256=train_sha256,
            val_sha256=val_sha256,
        )

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen3.5-4B LoRA training")

    _set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_dir)
    train_examples, skipped_train = prepare_tokenized_dataset(
        train_records,
        tokenizer,
        max_seq_len=config.max_seq_len,
        skip_overlong=config.skip_overlong,
    )
    val_examples, skipped_val = prepare_tokenized_dataset(
        val_records,
        tokenizer,
        max_seq_len=config.max_seq_len,
        skip_overlong=config.skip_overlong,
    )
    if not train_examples:
        raise ValueError("Zero training examples remained after length filtering")

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "sft_config.json", {
        **asdict(config),
        "target_modules": list(config.target_modules),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "skipped_train": skipped_train,
        "skipped_val": skipped_val,
        "loss_mask_verified": True,
        "eos_token_id": _resolve_eos_token_id(tokenizer),
        "max_train_seq_len": max(len(e["input_ids"]) for e in train_examples),
        "max_val_seq_len": max((len(e["input_ids"]) for e in val_examples), default=0),
    })

    device = torch.device("cuda:0")
    model = _load_base_model(config.model_dir, bf16=config.bf16)
    for param in model.parameters():
        param.requires_grad = False

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    resolved_targets = select_lora_target_modules(model, config.target_modules)
    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=resolved_targets,
    )
    model = get_peft_model(model, lora_cfg)
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_names:
        raise RuntimeError("LoRA attached 0 trainable parameters")
    forbidden_lora = [name for name in trainable_names if "visual" in name or ".mtp." in name or name.startswith("mtp.")]
    if forbidden_lora:
        raise RuntimeError(f"Unexpected LoRA parameters attached outside language_model.layers: {forbidden_lora[:5]}")

    model.to(device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    if config.dry_run_steps > 0:
        # Sort longest sequences first to measure worst-case A100 VRAM & host RAM.
        longest_first = sorted(train_examples, key=lambda e: len(e["input_ids"]), reverse=True)
        step_times: list[float] = []
        step_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for step in range(config.dry_run_steps):
            ex = longest_first[step % len(longest_first)]
            t0 = time.monotonic()
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            loss, _ = compute_supervised_loss(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                prompt_len=int(ex["prompt_token_count"]),
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss during dry-run step {step + 1}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], config.max_grad_norm,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            step_times.append(time.monotonic() - t0)
            step_losses.append(float(loss.detach().cpu().item()))

        dry_metrics = {
            "mode": "dry_run",
            "dry_run_steps": config.dry_run_steps,
            "longest_seq_len": len(longest_first[0]["input_ids"]),
            "trainable_param_tensors": len(trainable_names),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_reserved_vram_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
            "peak_rss_mb": _peak_rss_mb(),
            "avg_step_sec": round(sum(step_times) / len(step_times), 4),
            "losses": [round(x, 6) for x in step_losses],
        }
        atomic_write_json(out_dir / "dry_run_metrics.json", dry_metrics)
        return dry_metrics

    # Full training loop.
    steps_per_epoch = math.ceil(len(train_examples) / config.grad_accum_steps)
    total_opt_steps = max(1, steps_per_epoch * config.epochs)
    warmup_steps = int(total_opt_steps * config.warmup_ratio)
    rng = random.Random(config.seed)
    metrics_log = out_dir / "train_metrics.jsonl"
    best_adapter_dir = out_dir / "best_adapter"
    best_val_loss: float | None = None
    best_epoch = 0
    opt_step = 0
    started = time.monotonic()

    init_val = _evaluate_loss(model, val_examples, device)
    with metrics_log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"epoch": 0, "opt_step": 0, "val_loss": init_val}) + "\n")

    for epoch in range(1, config.epochs + 1):
        order = list(range(len(train_examples)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_tokens = 0
        micro_count = 0

        for idx_in_epoch, ex_idx in enumerate(order, start=1):
            ex = train_examples[ex_idx]
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            raw_loss, _ = compute_supervised_loss(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                prompt_len=int(ex["prompt_token_count"]),
            )
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, sample {idx_in_epoch}")

            n_sup = int(ex["target_token_count"])
            epoch_loss_sum += float(raw_loss.detach().cpu().item()) * n_sup
            epoch_tokens += n_sup

            is_last_in_epoch = idx_in_epoch == len(order)
            window_start = ((idx_in_epoch - 1) // config.grad_accum_steps) * config.grad_accum_steps
            window_size = min(config.grad_accum_steps, len(order) - window_start)
            (raw_loss / window_size).backward()
            micro_count += 1

            if micro_count >= config.grad_accum_steps or is_last_in_epoch:
                lr = _cosine_lr(opt_step, total_opt_steps, warmup_steps, config.learning_rate)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], config.max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                micro_count = 0

        train_loss = round(epoch_loss_sum / max(1, epoch_tokens), 6)
        val_loss = _evaluate_loss(model, val_examples, device)
        row = {
            "epoch": epoch,
            "opt_step": opt_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_rss_mb": _peak_rss_mb(),
            "elapsed_sec": round(time.monotonic() - started, 2),
        }
        with metrics_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()

        # Select checkpoint by best validation loss (or last epoch if val set is empty).
        if val_loss is None or best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            model.save_pretrained(str(best_adapter_dir))

    # Reload best adapter onto a fresh base model (when best_epoch != final epoch) and merge.
    if best_epoch != config.epochs and best_adapter_dir.is_dir():
        from peft import PeftModel

        del model
        torch.cuda.empty_cache()
        base = _load_base_model(config.model_dir, bf16=config.bf16)
        model = PeftModel.from_pretrained(base, str(best_adapter_dir))

    merged_dir = Path(config.merged_output_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model = model.merge_and_unload()
    _set_use_cache(merged_model, True)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    copied_aux = _copy_aux_model_files(Path(config.model_dir), merged_dir)

    # Reload merged tokenizer + model for HF forward-pass & chat-template sanity check.
    del merged_model, model
    torch.cuda.empty_cache()
    merged_tok = AutoTokenizer.from_pretrained(str(merged_dir))
    rendered_probe = merged_tok.apply_chat_template(
        [{"role": "user", "content": "ping"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not rendered_probe.endswith("<think>\n\n</think>\n\n"):
        raise RuntimeError("Merged checkpoint tokenizer failed enable_thinking=False chat template check")

    reloaded = _load_base_model(str(merged_dir), bf16=config.bf16).to(device)
    reloaded.eval()
    sanity_ex = val_examples[0] if val_examples else train_examples[0]
    with torch.no_grad():
        s_ids = torch.tensor([sanity_ex["input_ids"]], dtype=torch.long, device=device)
        s_mask = torch.tensor([sanity_ex["attention_mask"]], dtype=torch.long, device=device)
        s_labels = torch.tensor([sanity_ex["labels"]], dtype=torch.long, device=device)
        s_loss, s_logits = compute_supervised_loss(
            reloaded,
            input_ids=s_ids,
            attention_mask=s_mask,
            labels=s_labels,
            prompt_len=int(sanity_ex["prompt_token_count"]),
        )
        sanity_loss = float(s_loss.detach().cpu().item())
        logits_finite = bool(torch.isfinite(s_logits).all().item())
    if not (math.isfinite(sanity_loss) and logits_finite):
        raise RuntimeError(
            f"Merged checkpoint failed HF forward-pass sanity check "
            f"(loss={sanity_loss}, logits_finite={logits_finite})"
        )

    merge_sanity = {
        "merged_output_dir": str(merged_dir),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "copied_aux_files": copied_aux,
        "chat_template_verified": True,
        "sanity_example_id": sanity_ex["id"],
        "sanity_loss": round(sanity_loss, 6),
        "logits_finite": logits_finite,
    }
    atomic_write_json(out_dir / "merge_sanity.json", merge_sanity)
    summary = {
        "status": "ok",
        "best_epoch": best_epoch,
        "init_val_loss": init_val,
        "best_val_loss": best_val_loss,
        "total_opt_steps": opt_step,
        "elapsed_sec": round(time.monotonic() - started, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "merge_sanity": merge_sanity,
    }
    atomic_write_json(out_dir / "train_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--provenance-file", default=None)
    parser.add_argument("--no-verify-provenance", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--merged-output-dir", default=DEFAULT_MERGED_OUTPUT_DIR)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-steps", type=int, default=0)
    parser.add_argument("--skip-overlong", action="store_true")
    parser.add_argument("--overwrite-merged", action="store_true",
                        help="Allow overwriting a non-empty --merged-output-dir")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args(argv)

    cfg = SftConfig(
        model_dir=args.model_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        merged_output_dir=args.merged_output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum_steps,
        max_grad_norm=args.max_grad_norm,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        dry_run_steps=args.dry_run_steps,
        skip_overlong=args.skip_overlong,
        overwrite_merged=args.overwrite_merged,
    )

    prov_path = resolve_provenance_path(
        Path(args.train_file),
        provenance_file=args.provenance_file,
        no_verify_provenance=args.no_verify_provenance,
    )

    result = run_training(cfg, provenance_path=prov_path)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
