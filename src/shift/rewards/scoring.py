"""Normalized reward calculation with mandatory non-overridable gates."""

from __future__ import annotations

from dataclasses import dataclass

from shift.core.contracts import (
    CandidateArtifact,
    EvaluationResult,
    RewardResult,
    sha256_json,
)


@dataclass(frozen=True)
class RewardPolicy:
    """Versioned scoring weights and hard promotion gates."""

    acquisition_weight: float = 0.7
    retention_weight: float = 0.2
    efficiency_weight: float = 0.1
    min_accuracy: float = 0.0
    min_gain: float = 0.0
    max_retention_drop: float = 0.2
    max_elapsed_seconds: float = 600.0
    max_adapter_bytes: int = 50_000_000
    require_no_retrieval: bool = True
    require_no_source_context: bool = True
    target_elapsed_seconds: float = 60.0


def compute_reward(
    candidate: CandidateArtifact,
    baseline_eval: EvaluationResult,
    candidate_eval: EvaluationResult,
    policy: RewardPolicy | None = None,
    *,
    prior_retention_score: float | None = None,
    prior_retention_drop: float = 0.0,
    authorized: bool = True,
    security_passed: bool = True,
) -> RewardResult:
    """Compute a normalized reward. A high score can never override a failed gate."""
    cfg = policy or RewardPolicy()
    failures: list[str] = []

    if not authorized:
        failures.append("unauthorized_input")
    if not security_passed:
        failures.append("security_check_failed")
    if cfg.require_no_retrieval and candidate_eval.retrieval_enabled:
        failures.append("retrieval_enabled_in_closed_book_eval")
    if cfg.require_no_source_context and candidate_eval.source_context_provided:
        failures.append("source_context_leaked_in_eval")
    if candidate_eval.dataset_version != baseline_eval.dataset_version:
        failures.append("dataset_version_mismatch")
    if candidate_eval.split != baseline_eval.split:
        failures.append("split_mismatch")
    if candidate_eval.num_total <= 0 or baseline_eval.num_total <= 0:
        failures.append("missing_evaluation_samples")
    if candidate.optimizer_steps <= 0 or candidate.param_l2_delta <= 0.0:
        failures.append("no_verified_parameter_update")
    if candidate.elapsed_seconds > cfg.max_elapsed_seconds:
        failures.append(
            f"elapsed_budget_exceeded:{candidate.elapsed_seconds}>{cfg.max_elapsed_seconds}"
        )
    if candidate.adapter_bytes > cfg.max_adapter_bytes:
        failures.append(f"adapter_size_exceeded:{candidate.adapter_bytes}>{cfg.max_adapter_bytes}")

    gain = round(candidate_eval.accuracy - baseline_eval.accuracy, 6)
    if candidate_eval.accuracy < cfg.min_accuracy:
        failures.append(f"below_min_accuracy:{candidate_eval.accuracy}<{cfg.min_accuracy}")
    if gain < cfg.min_gain:
        failures.append(f"below_min_gain:{gain}<{cfg.min_gain}")
    if prior_retention_drop > cfg.max_retention_drop:
        failures.append(f"retention_drop_exceeded:{prior_retention_drop}>{cfg.max_retention_drop}")

    # Components bounded in [-1, 1] for transparent weighting.
    retention_component = (
        round(min(max(prior_retention_score, 0.0), 1.0), 6)
        if prior_retention_score is not None
        else 1.0
    )
    efficiency_component = round(
        max(0.0, 1.0 - (candidate.elapsed_seconds / max(cfg.target_elapsed_seconds, 1.0))),
        6,
    )
    acquisition_component = gain

    components = {
        "acquisition_gain": acquisition_component,
        "retention": retention_component,
        "efficiency": efficiency_component,
        "baseline_accuracy": baseline_eval.accuracy,
        "candidate_accuracy": candidate_eval.accuracy,
    }
    weights = {
        "acquisition_gain": cfg.acquisition_weight,
        "retention": cfg.retention_weight,
        "efficiency": cfg.efficiency_weight,
    }
    total_reward = round(
        cfg.acquisition_weight * acquisition_component
        + cfg.retention_weight * retention_component
        + cfg.efficiency_weight * efficiency_component,
        6,
    )

    reward_id = (
        "rew-"
        + sha256_json(
            {
                "cand": candidate.candidate_id,
                "base": baseline_eval.eval_id,
                "eval": candidate_eval.eval_id,
                "total": total_reward,
                "gates": failures,
            }
        )[:12]
    )
    return RewardResult(
        reward_id=reward_id,
        candidate_id=candidate.candidate_id,
        baseline_eval_id=baseline_eval.eval_id,
        candidate_eval_id=candidate_eval.eval_id,
        total_reward=total_reward,
        components=components,
        weights=weights,
        gates_passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )
