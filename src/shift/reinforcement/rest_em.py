"""ReST-EM-style outer editing-policy update (SEAL Section 3.1, Algorithm 1 step 8).

Distinct from inner task-model SFT:
- Inner loop trains isolated task adapters on candidate self-edit examples.
- Outer loop builds (self-edit prompt, selected JSON edit) trajectories from
  reward-ranked trials and updates a separate versioned policy adapter.

Known Shift small-profile deviations from SEAL paper:
- Uses SmolLM2-135M-Instruct on CPU FP32 with rank-4 LoRA (paper uses Qwen2.5-7B
  for knowledge and Llama-3.2-1B-Instruct for ARC with full adapter merges).
- Uses normalized exact-match downstream QA reward (paper uses GPT-4.1 judge for SQuAD).
- Records parent_policy_id lineage explicitly without mutating the base weights.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from shift.core.contracts import (
    PolicyVersion,
    TrainingConfig,
    sha256_json,
)
from shift.inference.provider import DEFAULT_SAFETENSORS_SHA256, compute_file_sha256
from shift.self_edit.proposals import build_self_edit_prompt
from shift.training.lora import compute_adapter_dir_digest

from .trials import CandidateTrial


class PolicyTrainingError(RuntimeError):
    """Raised when outer-loop editing-policy training fails or has no selected data."""


def _canonical_proposal_target(trial: CandidateTrial) -> str:
    payload = {
        "rationale": trial.proposal.rationale or "Factual summary from passage.",
        "examples": [
            {"kind": ex.kind, "prompt": ex.prompt, "completion": ex.completion}
            for ex in trial.proposal.examples
        ],
        "training_overrides": trial.proposal.training_overrides,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_rest_em_trajectories(
    selected_trials: tuple[CandidateTrial, ...] | list[CandidateTrial],
) -> list[dict[str, str]]:
    """Build (prompt, completion) SFT pairs for outer policy fitting."""
    trajectories: list[dict[str, str]] = []
    for trial in selected_trials:
        prompt = build_self_edit_prompt(
            trial.context,
            max_examples=max(1, len(trial.proposal.examples)),
        )
        completion = _canonical_proposal_target(trial)
        trajectories.append(
            {
                "proposal_id": trial.proposal.proposal_id,
                "context_id": trial.context.context_id,
                "source_id": trial.context.source_id,
                "reward": str(trial.reward.total_reward),
                "prompt": prompt,
                "completion": completion,
            }
        )
    return trajectories


def train_policy_version(
    *,
    snapshot_dir: Path,
    selected_trials: tuple[CandidateTrial, ...] | list[CandidateTrial],
    config: TrainingConfig,
    round_index: int,
    output_dir: Path,
    parent_policy: PolicyVersion | None = None,
    expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
) -> PolicyVersion:
    """Fit a new outer editing-policy LoRA adapter on selected reward-ranked edits."""
    try:
        import torch  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise PolicyTrainingError(
            "Training dependencies missing. Run `uv sync --extra train`."
        ) from exc

    if not selected_trials:
        raise PolicyTrainingError("Cannot train outer editing policy with zero selected trials")

    snapshot = snapshot_dir.expanduser().resolve()
    weights_file = snapshot / "model.safetensors"
    if not weights_file.exists():
        raise PolicyTrainingError(f"Base snapshot missing: {snapshot}")
    base_sha = compute_file_sha256(weights_file)
    if expected_safetensors_sha256 and base_sha != expected_safetensors_sha256:
        raise PolicyTrainingError(
            f"Base SHA-256 mismatch: expected {expected_safetensors_sha256}, got {base_sha}"
        )

    out_dir = output_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PolicyTrainingError(f"Policy output dir must be isolated and empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "policy_adapter"

    trajectories = build_rest_em_trajectories(selected_trials)
    t0 = time.perf_counter()
    torch.set_num_threads(max(1, config.cpu_threads))
    torch.manual_seed(config.seed + round_index * 97)

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded: list[tuple[list[int], list[int], list[int]]] = []
    for traj in trajectories:
        p_ids = tokenizer.encode(traj["prompt"], add_special_tokens=True)
        c_ids = tokenizer.encode(traj["completion"], add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            c_ids = [*c_ids, tokenizer.eos_token_id]
        max_len = config.max_seq_length
        # Keep the completion tokens visible even when prompt is long.
        if len(p_ids) + len(c_ids) > max_len:
            keep_prompt = max(16, max_len - len(c_ids))
            p_ids = p_ids[-keep_prompt:]
        input_ids = (p_ids + c_ids)[:max_len]
        mask = [1] * len(input_ids)
        masked_len = min(len(p_ids), len(input_ids))
        labels = ([-100] * masked_len) + input_ids[masked_len:]
        if not any(lbl != -100 for lbl in labels):
            raise PolicyTrainingError("Trajectory left zero unmasked completion tokens")
        encoded.append((input_ids, mask, labels))

    base_model = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        torch_dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    lora_cfg = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(config.device)
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(int(p.numel()) for p in trainable)
    init_weights = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

    losses: list[float] = []
    for step in range(config.max_steps):
        input_ids, mask, labels = encoded[step % len(encoded)]
        optimizer.zero_grad(set_to_none=True)
        out = model(
            input_ids=torch.tensor([input_ids], dtype=torch.long, device=config.device),
            attention_mask=torch.tensor([mask], dtype=torch.long, device=config.device),
            labels=torch.tensor([labels], dtype=torch.long, device=config.device),
        )
        loss = out.loss
        if not math.isfinite(float(loss.item())):
            raise PolicyTrainingError(f"Non-finite policy loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
        optimizer.step()
        losses.append(round(float(loss.item()), 6))

    sq_sum = 0.0
    for init_t, curr_p in zip(init_weights, trainable):
        diff = curr_p.detach() - init_t
        sq_sum += float(torch.sum(diff * diff).item())
    l2_delta = round(math.sqrt(sq_sum), 8)
    if l2_delta <= 0.0:
        raise PolicyTrainingError("Outer policy weights did not change after optimizer steps")

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    adapter_sha, adapter_bytes = compute_adapter_dir_digest(adapter_dir)

    selected_ids = tuple(t.proposal.proposal_id for t in selected_trials)
    mean_reward = round(
        sum(t.reward.total_reward for t in selected_trials) / len(selected_trials),
        6,
    )
    policy_id = (
        f"policy-r{round_index}-"
        + sha256_json({"r": round_index, "sel": list(selected_ids), "sha": adapter_sha})[:10]
    )

    policy = PolicyVersion(
        policy_id=policy_id,
        round_index=round_index,
        base_model_id=config.base_model_id,
        base_revision=config.base_revision,
        parent_policy_id=parent_policy.policy_id if parent_policy else "base-policy-v0",
        adapter_path=adapter_dir.as_posix(),
        adapter_sha256=adapter_sha,
        selected_proposal_ids=selected_ids,
        mean_reward=mean_reward,
        status="active",
        metadata={
            "algorithm": "rest_em_selective_sft_v1",
            "paper_ref": "arXiv:2506.10943v2 Section 3.1 Algorithm 1 step 8",
            "trainable_params": trainable_count,
            "optimizer_steps": config.max_steps,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "loss_history": losses,
            "param_l2_delta": l2_delta,
            "adapter_bytes": adapter_bytes,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "trajectories_count": len(trajectories),
        },
    )
    (out_dir / "policy_metadata.json").write_text(
        json.dumps(policy.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "trajectories.jsonl").write_text(
        "\n".join(json.dumps(t, sort_keys=True) for t in trajectories) + "\n",
        encoding="utf-8",
    )
    return policy
