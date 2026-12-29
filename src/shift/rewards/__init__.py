"""Gate-aware reward computation for candidate evaluation."""

from .scoring import RewardPolicy, compute_reward

__all__ = ["RewardPolicy", "compute_reward"]
