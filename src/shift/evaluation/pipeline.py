"""Isolated inner-loop adaptation + held-out closed-book evaluation runner."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shift.core.contracts import (
    CandidateArtifact,
    EvaluationResult,
    PolicyVersion,
    RewardResult,
    SelfEditProposal,
    TaskContext,
    TrainingConfig,
)
from shift.datasets import (
    build_manifest_from_split_dirs,
    load_context_split,
    load_qa_split,
)
from shift.inference import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETENSORS_SHA256,
    LocalCausalLMProvider,
    evaluate_closed_book,
    probe_hardware,
)
from shift.rewards import RewardPolicy, compute_reward
from shift.self_edit import FailedAttempt, ProposalBudget, propose_self_edits
from shift.training import apply_validated_overrides, train_lora_candidate


@dataclass(frozen=True)
class AdaptationRunReport:
    """Machine-readable record of one inner adaptation + evaluation episode."""

    run_id: str
    dataset_version: str
    split: str
    source_id: str
    model_id: str
    model_revision: str
    hardware: dict[str, Any]
    baseline_eval: EvaluationResult
    proposals: tuple[SelfEditProposal, ...]
    failed_attempts: tuple[FailedAttempt, ...]
    candidates: tuple[CandidateArtifact, ...]
    candidate_evals: tuple[EvaluationResult, ...]
    rewards: tuple[RewardResult, ...]
    elapsed_seconds: float
    policy_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_version": self.dataset_version,
            "split": self.split,
            "source_id": self.source_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hardware": self.hardware,
            "baseline_eval": self.baseline_eval.to_dict(),
            "proposals": [p.to_dict() for p in self.proposals],
            "failed_attempts": [asdict(f) for f in self.failed_attempts],
            "candidates": [c.to_dict() for c in self.candidates],
            "candidate_evals": [e.to_dict() for e in self.candidate_evals],
            "rewards": [r.to_dict() for r in self.rewards],
            "elapsed_seconds": self.elapsed_seconds,
            "policy_version": self.policy_version,
        }


def write_run_report(report: AdaptationRunReport, path: Path) -> Path:
    """Persist machine-readable JSON evaluation report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_inner_adaptation_episode(
    *,
    dataset_root: Path,
    dataset_name: str,
    split: str,
    source_id: str,
    snapshot_dir: Path,
    work_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = DEFAULT_MODEL_COMMIT,
    expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
    base_training_config: TrainingConfig | None = None,
    proposal_budget: ProposalBudget | None = None,
    reward_policy: RewardPolicy | None = None,
    policy_version: PolicyVersion | None = None,
    max_new_tokens: int = 24,
    seed: int = 42,
    override_proposals: tuple[SelfEditProposal, ...] | None = None,
) -> AdaptationRunReport:
    """Run baseline -> self-edit proposal -> isolated LoRA training -> reloaded eval -> reward.

    Strictly isolates context loading from QA loading:
    - proposal and training receive only TaskContext (never QA items)
    - evaluation runs closed-book with zero source context and zero retrieval
    """
    t0 = time.perf_counter()
    if split not in {"train", "reward", "final"}:
        raise ValueError(f"Unsupported split: {split!r}")

    manifest = build_manifest_from_split_dirs(dataset_root, name=dataset_name)
    contexts = load_context_split(manifest, split)
    target_ctx: TaskContext | None = next((c for c in contexts if c.source_id == source_id), None)
    if target_ctx is None:
        raise ValueError(f"source_id {source_id!r} not found in split {split!r}")

    purpose = "reward" if split == "reward" else "evaluation"
    all_qa = load_qa_split(manifest, split, purpose=purpose)
    target_qa = tuple(item for item in all_qa if item.source_id == source_id)
    if not target_qa:
        raise ValueError(f"No QA items for source_id {source_id!r} in split {split!r}")

    train_cfg = base_training_config or TrainingConfig(
        base_model_id=model_id,
        base_revision=model_revision,
        device="cpu",
        precision="fp32",
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=("q_proj", "v_proj"),
        learning_rate=3e-4,
        max_steps=4,
        batch_size=1,
        max_seq_length=128,
        cpu_threads=4,
        seed=seed,
        wall_clock_seconds=600,
    )
    pv_name = policy_version.policy_id if policy_version else "base-policy-v0"
    policy_adapter = (
        Path(policy_version.adapter_path)
        if policy_version and policy_version.adapter_path
        else None
    )

    hw = probe_hardware().to_dict()
    base_provider = LocalCausalLMProvider(
        snapshot_dir,
        model_id=model_id,
        revision=model_revision,
        expected_safetensors_sha256=expected_safetensors_sha256,
        cpu_threads=train_cfg.cpu_threads,
    )
    baseline_eval = evaluate_closed_book(
        base_provider,
        target_qa,
        subject_id=f"{model_id}@{model_revision[:8]}",
        split=split,
        dataset_version=manifest.dataset_version,
        max_new_tokens=max_new_tokens,
        seed=seed,
        metadata={"params": base_provider.count_parameters()},
    )
    del base_provider
    gc.collect()

    if override_proposals is not None:
        proposals = override_proposals
        failed_attempts: tuple[FailedAttempt, ...] = ()
    else:
        gen_provider = LocalCausalLMProvider(
            snapshot_dir,
            model_id=model_id,
            revision=model_revision,
            expected_safetensors_sha256=expected_safetensors_sha256,
            adapter_path=policy_adapter,
            cpu_threads=train_cfg.cpu_threads,
        )
        prop_result = propose_self_edits(
            gen_provider,
            target_ctx,
            policy_version=pv_name,
            budget=proposal_budget or ProposalBudget(),
            seed=seed,
        )
        del gen_provider
        gc.collect()
        proposals = prop_result.proposals
        failed_attempts = prop_result.failed_attempts

    work_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[CandidateArtifact] = []
    cand_evals: list[EvaluationResult] = []
    rewards: list[RewardResult] = []

    for idx, prop in enumerate(proposals):
        eff_cfg = apply_validated_overrides(train_cfg, prop.training_overrides)
        cand_dir = work_dir / f"candidate-{idx}-{prop.proposal_id}"
        artifact = train_lora_candidate(
            snapshot_dir,
            prop,
            eff_cfg,
            cand_dir,
            expected_safetensors_sha256=expected_safetensors_sha256,
        )
        candidates.append(artifact)

        reloaded = LocalCausalLMProvider(
            snapshot_dir,
            model_id=model_id,
            revision=model_revision,
            expected_safetensors_sha256=expected_safetensors_sha256,
            adapter_path=Path(artifact.adapter_path),
            cpu_threads=eff_cfg.cpu_threads,
        )
        c_eval = evaluate_closed_book(
            reloaded,
            target_qa,
            subject_id=artifact.candidate_id,
            split=split,
            dataset_version=manifest.dataset_version,
            max_new_tokens=max_new_tokens,
            seed=seed,
            metadata={"adapter_sha256": artifact.adapter_sha256},
        )
        del reloaded
        gc.collect()
        cand_evals.append(c_eval)

        reward = compute_reward(
            artifact,
            baseline_eval,
            c_eval,
            policy=reward_policy,
            authorized=target_ctx.provenance.authorized,
            security_passed=True,
        )
        rewards.append(reward)

    elapsed = round(time.perf_counter() - t0, 4)
    report = AdaptationRunReport(
        run_id=f"run-{split}-{source_id}-s{seed}",
        dataset_version=manifest.dataset_version,
        split=split,
        source_id=source_id,
        model_id=model_id,
        model_revision=model_revision,
        hardware=hw,
        baseline_eval=baseline_eval,
        proposals=proposals,
        failed_attempts=failed_attempts,
        candidates=tuple(candidates),
        candidate_evals=tuple(cand_evals),
        rewards=tuple(rewards),
        elapsed_seconds=elapsed,
        policy_version=pv_name,
    )
    write_run_report(report, work_dir / "run_report.json")
    return report
