"""Multi-candidate isolated trial runner and deterministic top-k trajectory selection."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shift.core.contracts import (
    CandidateArtifact,
    EvaluationResult,
    PolicyVersion,
    QAItem,
    RewardResult,
    SelfEditProposal,
    TaskContext,
    TrainingConfig,
)
from shift.inference import (
    DEFAULT_SAFETENSORS_SHA256,
    LocalCausalLMProvider,
    evaluate_closed_book,
)
from shift.rewards import RewardPolicy, compute_reward
from shift.self_edit import FailedAttempt, ProposalBudget, propose_self_edits
from shift.training import apply_validated_overrides, train_lora_candidate


@dataclass(frozen=True)
class CandidateTrial:
    """One isolated candidate evaluation tied to its exact proposal and parent."""

    context: TaskContext
    proposal: SelfEditProposal
    artifact: CandidateArtifact
    baseline_eval: EvaluationResult
    candidate_eval: EvaluationResult
    reward: RewardResult
    selected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context.context_id,
            "source_id": self.context.source_id,
            "proposal": self.proposal.to_dict(),
            "artifact": self.artifact.to_dict(),
            "baseline_eval": self.baseline_eval.to_dict(),
            "candidate_eval": self.candidate_eval.to_dict(),
            "reward": self.reward.to_dict(),
            "selected": self.selected,
        }


@dataclass(frozen=True)
class TrialBatchResult:
    """Outcome of running comparable candidate trials across one context."""

    context_id: str
    policy_version: str
    trials: tuple[CandidateTrial, ...]
    failed_attempts: tuple[FailedAttempt, ...]
    duplicates_dropped: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "policy_version": self.policy_version,
            "trials": [t.to_dict() for t in self.trials],
            "failed_attempts": [asdict(f) for f in self.failed_attempts],
            "duplicates_dropped": self.duplicates_dropped,
        }


def select_top_k_trajectories(
    trials: tuple[CandidateTrial, ...] | list[CandidateTrial],
    *,
    k: int = 1,
    require_gates: bool = True,
    allow_best_unimproved: bool = False,
) -> tuple[CandidateTrial, ...]:
    """Deterministically rank trials per source_id and select top-k.

    Mirrors SEAL `general-knowledge/src/EM/build_SFT_dataset.py:_top_k` while adding
    non-overridable gate enforcement and deterministic tie-breaking.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    by_source: dict[str, list[CandidateTrial]] = {}
    for trial in trials:
        if require_gates and not trial.reward.gates_passed:
            continue
        if not allow_best_unimproved and trial.reward.components.get("acquisition_gain", 0.0) <= 0:
            continue
        by_source.setdefault(trial.context.source_id, []).append(trial)

    selected: list[CandidateTrial] = []
    for source_id in sorted(by_source):
        ranked = sorted(
            by_source[source_id],
            key=lambda t: (
                -t.reward.total_reward,
                -t.reward.components.get("acquisition_gain", 0.0),
                t.artifact.elapsed_seconds,
                t.proposal.proposal_id,
            ),
        )
        for trial in ranked[:k]:
            selected.append(
                CandidateTrial(
                    context=trial.context,
                    proposal=trial.proposal,
                    artifact=trial.artifact,
                    baseline_eval=trial.baseline_eval,
                    candidate_eval=trial.candidate_eval,
                    reward=trial.reward,
                    selected=True,
                )
            )
    return tuple(selected)


def run_candidate_trials(
    *,
    context: TaskContext,
    reward_qa: tuple[QAItem, ...],
    snapshot_dir: Path,
    work_dir: Path,
    base_config: TrainingConfig,
    policy_version: PolicyVersion | None = None,
    proposal_budget: ProposalBudget | None = None,
    reward_policy: RewardPolicy | None = None,
    expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
    max_new_tokens: int = 24,
    seed: int = 42,
    temperature: float = 0.25,
    extra_proposals: tuple[SelfEditProposal, ...] = (),
) -> TrialBatchResult:
    """Generate, isolate, train, score, and record multiple candidate edits for one context.

    Refuses to run against the `final` held-out split to prevent reward leakage.
    """
    if context.split == "final":
        raise ValueError("Candidate trials cannot run reward selection on the final held-out split")
    scoped_qa = tuple(q for q in reward_qa if q.source_id == context.source_id)
    if not scoped_qa:
        raise ValueError(f"No reward QA items found for source_id={context.source_id!r}")

    pv_id = policy_version.policy_id if policy_version else "base-policy-v0"
    policy_adapter = (
        Path(policy_version.adapter_path)
        if policy_version and policy_version.adapter_path
        else None
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    base_provider = LocalCausalLMProvider(
        snapshot_dir,
        model_id=base_config.base_model_id,
        revision=base_config.base_revision,
        expected_safetensors_sha256=expected_safetensors_sha256,
        cpu_threads=base_config.cpu_threads,
    )
    baseline_eval = evaluate_closed_book(
        base_provider,
        scoped_qa,
        subject_id=f"{base_config.base_model_id}@{base_config.base_revision[:8]}",
        split=context.split,
        dataset_version=context.dataset_version,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    del base_provider
    gc.collect()

    gen_provider = LocalCausalLMProvider(
        snapshot_dir,
        model_id=base_config.base_model_id,
        revision=base_config.base_revision,
        expected_safetensors_sha256=expected_safetensors_sha256,
        adapter_path=policy_adapter,
        cpu_threads=base_config.cpu_threads,
    )
    prop_result = propose_self_edits(
        gen_provider,
        context,
        policy_version=pv_id,
        budget=proposal_budget or ProposalBudget(),
        seed=seed,
        temperature=temperature,
    )
    del gen_provider
    gc.collect()

    proposals = list(prop_result.proposals)
    seen_ids = {p.proposal_id for p in proposals}
    for extra in extra_proposals:
        if extra.proposal_id not in seen_ids:
            proposals.append(extra)
            seen_ids.add(extra.proposal_id)

    trials: list[CandidateTrial] = []
    for idx, prop in enumerate(proposals):
        eff_cfg = apply_validated_overrides(base_config, prop.training_overrides)
        cand_dir = work_dir / f"trial-{idx}-{prop.proposal_id}"
        artifact = train_lora_candidate(
            snapshot_dir,
            prop,
            eff_cfg,
            cand_dir,
            expected_safetensors_sha256=expected_safetensors_sha256,
        )
        reloaded = LocalCausalLMProvider(
            snapshot_dir,
            model_id=base_config.base_model_id,
            revision=base_config.base_revision,
            expected_safetensors_sha256=expected_safetensors_sha256,
            adapter_path=Path(artifact.adapter_path),
            cpu_threads=eff_cfg.cpu_threads,
        )
        cand_eval = evaluate_closed_book(
            reloaded,
            scoped_qa,
            subject_id=artifact.candidate_id,
            split=context.split,
            dataset_version=context.dataset_version,
            max_new_tokens=max_new_tokens,
            seed=seed,
            metadata={"adapter_sha256": artifact.adapter_sha256},
        )
        del reloaded
        gc.collect()

        reward = compute_reward(
            artifact,
            baseline_eval,
            cand_eval,
            policy=reward_policy,
            authorized=context.provenance.authorized,
            security_passed=True,
        )
        trials.append(
            CandidateTrial(
                context=context,
                proposal=prop,
                artifact=artifact,
                baseline_eval=baseline_eval,
                candidate_eval=cand_eval,
                reward=reward,
                selected=False,
            )
        )

    batch = TrialBatchResult(
        context_id=context.context_id,
        policy_version=pv_id,
        trials=tuple(trials),
        failed_attempts=prop_result.failed_attempts,
        duplicates_dropped=prop_result.duplicates_dropped,
    )
    (work_dir / "trials.json").write_text(
        json.dumps(batch.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return batch
