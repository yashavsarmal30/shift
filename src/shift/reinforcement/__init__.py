"""SEAL-inspired candidate trials and ReST-EM-style outer editing-policy training."""

from .rest_em import PolicyTrainingError, build_rest_em_trajectories, train_policy_version
from .trials import (
    CandidateTrial,
    TrialBatchResult,
    run_candidate_trials,
    select_top_k_trajectories,
)

__all__ = [
    "CandidateTrial",
    "PolicyTrainingError",
    "TrialBatchResult",
    "build_rest_em_trajectories",
    "run_candidate_trials",
    "select_top_k_trajectories",
    "train_policy_version",
]
