"""Isolated CPU/local LoRA SFT trainer verifying base immutability and weight updates."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from shift.core.contracts import (
    CandidateArtifact,
    SelfEditProposal,
    TrainingConfig,
    TrainingExample,
    sha256_json,
)
from shift.inference.provider import (
    DEFAULT_SAFETENSORS_SHA256,
    ProviderError,
    compute_file_sha256,
    read_process_rss_bytes,
    resolve_torch_device_and_dtype,
)


class TrainingError(RuntimeError):
    """Raised when training violates budgets, fails verification, or is interrupted."""


def apply_validated_overrides(
    base_config: TrainingConfig,
    overrides: dict[str, Any],
) -> TrainingConfig:
    """Apply allowlisted proposal overrides onto a base TrainingConfig."""
    allowed = {"learning_rate", "max_steps", "lora_rank", "lora_alpha", "max_seq_length"}
    unknown = set(overrides.keys()) - allowed
    if unknown:
        raise TrainingError(f"Refusing non-allowlisted training overrides: {sorted(unknown)}")
    return TrainingConfig(
        base_model_id=base_config.base_model_id,
        base_revision=base_config.base_revision,
        device=base_config.device,
        precision=base_config.precision,
        lora_rank=int(overrides.get("lora_rank", base_config.lora_rank)),
        lora_alpha=int(overrides.get("lora_alpha", base_config.lora_alpha)),
        lora_dropout=base_config.lora_dropout,
        target_modules=base_config.target_modules,
        learning_rate=float(overrides.get("learning_rate", base_config.learning_rate)),
        max_steps=int(overrides.get("max_steps", base_config.max_steps)),
        batch_size=base_config.batch_size,
        gradient_accumulation_steps=base_config.gradient_accumulation_steps,
        max_seq_length=int(overrides.get("max_seq_length", base_config.max_seq_length)),
        max_grad_norm=base_config.max_grad_norm,
        cpu_threads=base_config.cpu_threads,
        seed=base_config.seed,
        wall_clock_seconds=base_config.wall_clock_seconds,
        use_qlora=base_config.use_qlora,
        gradient_checkpointing=base_config.gradient_checkpointing,
    )


def compute_adapter_dir_digest(adapter_dir: Path) -> tuple[str, int]:
    """Compute deterministic SHA-256 and total byte size of all saved adapter files."""
    if not adapter_dir.exists() or not adapter_dir.is_dir():
        raise TrainingError(f"Adapter directory does not exist: {adapter_dir}")
    files = sorted(p for p in adapter_dir.rglob("*") if p.is_file())
    if not files:
        raise TrainingError(f"Adapter directory is empty: {adapter_dir}")
    digest = hashlib.sha256()
    total_bytes = 0
    for f in files:
        rel = f.relative_to(adapter_dir).as_posix()
        file_sha = compute_file_sha256(f)
        digest.update(f"{rel}:{file_sha}\n".encode("utf-8"))
        total_bytes += f.stat().st_size
    return digest.hexdigest(), total_bytes


def _encode_example(
    tokenizer, example: TrainingExample, max_seq_length: int
) -> dict[str, list[int]]:
    """Tokenize one example with completion-only loss masking when requested."""
    eos_id = tokenizer.eos_token_id
    prompt_text = f"{example.prompt.rstrip()}\nAnswer:"
    completion_text = f" {example.completion.strip()}"
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
    if eos_id is not None:
        comp_ids = [*comp_ids, eos_id]

    input_ids = (prompt_ids + comp_ids)[:max_seq_length]
    attention_mask = [1] * len(input_ids)
    if example.loss_on_completion_only:
        masked_len = min(len(prompt_ids), len(input_ids))
        labels = ([-100] * masked_len) + input_ids[masked_len:]
    else:
        labels = list(input_ids)

    if not any(lbl != -100 for lbl in labels):
        raise TrainingError(
            f"Example for source {example.source_id!r} left zero unmasked target tokens "
            f"at max_seq_length={max_seq_length}"
        )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def collate_encoded_batch(
    items: list[dict[str, list[int]]],
    *,
    pad_token_id: int,
) -> dict[str, list[list[int]]]:
    """Right-pad variable-length encoded examples for batch_size > 1 training."""
    if not items:
        raise TrainingError("Cannot collate an empty batch")
    max_len = max(len(x["input_ids"]) for x in items)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for x in items:
        pad = max_len - len(x["input_ids"])
        input_ids.append(list(x["input_ids"]) + [pad_token_id] * pad)
        attention_mask.append(list(x["attention_mask"]) + [0] * pad)
        labels.append(list(x["labels"]) + [-100] * pad)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _snapshot_frozen_digest(model) -> str:
    """Hash a deterministic sample across all frozen base parameters to detect mutation."""
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            flat = param.detach().reshape(-1)
            step = max(1, flat.numel() // 16)
            sample = flat[::step][:16].cpu().float().numpy().tobytes()
            digest.update(name.encode("utf-8"))
            digest.update(sample)
    return digest.hexdigest()


def train_lora_candidate(
    snapshot_dir: Path,
    proposal: SelfEditProposal,
    config: TrainingConfig,
    output_dir: Path,
    *,
    expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
    parent_artifact_id: str | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, float], None] | None = None,
    checkpoint_every: int = 0,
    extra_examples: tuple[TrainingExample, ...] = (),
) -> CandidateArtifact:
    """Train an isolated LoRA adapter from a clean frozen base snapshot.

    Verifies:
    - frozen base parameters remain bit-for-bit identical on sampled tensor hashes
    - at least one real optimizer step executes with finite loss
    - trainable LoRA weights changed (param_l2_delta > 0)
    - saved adapter artifacts exist and are hashed on disk
    """
    try:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise TrainingError("Training dependencies missing. Run `uv sync --extra train`.") from exc

    try:
        resolved_device, torch_dtype, resolved_prec = resolve_torch_device_and_dtype(
            torch, config.device, config.precision
        )
    except ProviderError as exc:
        raise TrainingError(str(exc)) from exc
    if config.use_qlora and not resolved_device.startswith("cuda"):
        raise TrainingError("QLoRA (4-bit NF4) requires a verified CUDA device.")
    examples = tuple(proposal.examples) + tuple(extra_examples)
    if not examples:
        raise TrainingError("Cannot train on empty example list")
    if config.max_steps <= 0:
        raise TrainingError("max_steps must be positive")
    if config.batch_size <= 0:
        raise TrainingError("batch_size must be positive")

    snapshot = snapshot_dir.expanduser().resolve()
    weights_file = snapshot / "model.safetensors"
    if not weights_file.exists():
        raise TrainingError(f"Base snapshot missing model.safetensors: {snapshot}")
    base_sha_before = compute_file_sha256(weights_file)
    if expected_safetensors_sha256 and base_sha_before != expected_safetensors_sha256:
        raise TrainingError(
            f"Base snapshot SHA-256 mismatch: expected {expected_safetensors_sha256}, "
            f"got {base_sha_before}"
        )

    out_dir = output_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise TrainingError(f"Candidate output directory must be isolated and empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    t0 = time.perf_counter()
    if resolved_device == "cpu":
        torch.set_num_threads(max(1, config.cpu_threads))
    torch.manual_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = int(tokenizer.pad_token_id or 0)

    encoded_examples = [_encode_example(tokenizer, ex, config.max_seq_length) for ex in examples]

    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "local_files_only": True,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if config.use_qlora:
        try:
            from peft import prepare_model_for_kbit_training  # type: ignore[import-not-found]
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TrainingError("QLoRA requires bitsandbytes + peft k-bit support.") from exc
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        load_kwargs["device_map"] = {"": 0}
    try:
        base_model = AutoModelForCausalLM.from_pretrained(str(snapshot), **load_kwargs)
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        base_model = AutoModelForCausalLM.from_pretrained(str(snapshot), **load_kwargs)

    if config.use_qlora:
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    elif config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if not config.use_qlora:
        model.to(resolved_device)
    model.train()

    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(int(p.numel()) for p in trainable_params_list)
    if trainable_params <= 0:
        raise TrainingError("No trainable LoRA parameters found")

    frozen_before = _snapshot_frozen_digest(model)
    initial_weights = [p.detach().clone() for p in trainable_params_list]

    optimizer = torch.optim.AdamW(trainable_params_list, lr=config.learning_rate)
    loss_history: list[float] = []
    steps_done = 0
    cursor = 0

    for step in range(config.max_steps):
        if should_cancel is not None and should_cancel():
            raise TrainingError(f"Training cancelled at step {step}")
        if (time.perf_counter() - t0) > config.wall_clock_seconds:
            raise TrainingError(
                f"Training exceeded wall-clock budget of {config.wall_clock_seconds}s at step {step}"
            )

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(config.gradient_accumulation_steps):
            batch_items = [
                encoded_examples[(cursor + i) % len(encoded_examples)]
                for i in range(config.batch_size)
            ]
            cursor += config.batch_size
            collated = collate_encoded_batch(batch_items, pad_token_id=pad_token_id)
            input_ids = torch.tensor(
                collated["input_ids"], dtype=torch.long, device=resolved_device
            )
            attention_mask = torch.tensor(
                collated["attention_mask"], dtype=torch.long, device=resolved_device
            )
            labels = torch.tensor(collated["labels"], dtype=torch.long, device=resolved_device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / config.gradient_accumulation_steps
            if not math.isfinite(float(loss.item())):
                raise TrainingError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params_list, config.max_grad_norm)
        optimizer.step()
        steps_done += 1
        loss_val = round(accum_loss, 6)
        loss_history.append(loss_val)

        if progress_callback is not None:
            progress_callback(steps_done, loss_val)
        if (
            checkpoint_every > 0
            and steps_done % checkpoint_every == 0
            and steps_done < config.max_steps
        ):
            ckpt_dir = out_dir / "checkpoints" / f"step-{steps_done}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))

    frozen_after = _snapshot_frozen_digest(model)
    if frozen_before != frozen_after:
        raise TrainingError("Frozen base model parameters mutated during LoRA training")

    sq_sum = 0.0
    for init_t, curr_p in zip(initial_weights, trainable_params_list):
        diff = curr_p.detach() - init_t
        sq_sum += float(torch.sum(diff * diff).item())
    param_l2_delta = round(math.sqrt(sq_sum), 8)
    if param_l2_delta <= 0.0:
        raise TrainingError("LoRA weights did not change after optimizer steps (delta == 0)")

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    adapter_sha256, adapter_bytes = compute_adapter_dir_digest(adapter_dir)

    base_sha_after = compute_file_sha256(weights_file)
    if base_sha_before != base_sha_after:
        raise TrainingError("Base model safetensors file on disk changed during training")

    elapsed = round(time.perf_counter() - t0, 4)
    peak_rss = read_process_rss_bytes()
    candidate_id = (
        "cand-"
        + sha256_json(
            {
                "prop": proposal.proposal_id,
                "cfg": config.to_dict(),
                "adapter": adapter_sha256,
                "parent": parent_artifact_id,
            }
        )[:12]
    )

    artifact = CandidateArtifact(
        candidate_id=candidate_id,
        parent_model_id=config.base_model_id,
        parent_revision=config.base_revision,
        adapter_path=adapter_dir.as_posix(),
        adapter_sha256=adapter_sha256,
        adapter_bytes=adapter_bytes,
        proposal_id=proposal.proposal_id,
        context_id=proposal.context_id,
        source_id=proposal.source_id,
        training_config=config,
        trainable_params=trainable_params,
        total_params=total_params,
        optimizer_steps=steps_done,
        initial_loss=loss_history[0],
        final_loss=loss_history[-1],
        loss_history=tuple(loss_history),
        param_l2_delta=param_l2_delta,
        elapsed_seconds=elapsed,
        peak_rss_bytes=peak_rss,
        device=resolved_device,
        status="isolated",
        parent_artifact_id=parent_artifact_id,
        metadata={
            "base_safetensors_sha256": base_sha_after,
            "frozen_base_digest": frozen_after,
            "num_examples": len(examples),
            "replay_examples": len(extra_examples),
            "precision": resolved_prec,
            "use_qlora": config.use_qlora,
            "gradient_checkpointing": config.gradient_checkpointing,
        },
    )
    meta_path = out_dir / "candidate_metadata.json"
    meta_path.write_text(
        json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return artifact
