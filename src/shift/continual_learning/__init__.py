"""Continual learning metrics, bounded replay buffer, and adaptation decision engine."""

from .decision import (
    AdaptationDecision,
    AdaptationDecisionPolicy,
    DecisionAction,
    TriggerMode,
    decide_adaptation,
)
from .metrics import ContinualMetrics, compute_continual_metrics
from .replay import ReplayBuffer, ReplayManifest, check_stability_gate

__all__ = [
    "AdaptationDecision",
    "AdaptationDecisionPolicy",
    "ContinualMetrics",
    "DecisionAction",
    "ReplayBuffer",
    "ReplayManifest",
    "TriggerMode",
    "check_stability_gate",
    "compute_continual_metrics",
    "decide_adaptation",
]
