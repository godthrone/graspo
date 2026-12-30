"""GRASPO — Gated Rollout Annotation Structured Policy Optimization.

Reinforcement learning with token-level annotation for structured-output tasks.
"""

from graspo.core.schema import GraspoConfig, Sample
from graspo.ripple.reward.reward import GraspoReward, RewardConfig, RewardResult

__all__ = [
    "GraspoConfig",
    "GraspoReward",
    "RewardConfig",
    "RewardResult",
    "Sample",
]
