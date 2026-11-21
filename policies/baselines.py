"""Non-learned reference controllers, for comparison with trained policies."""
import numpy as np

# Observation layout (envs/swarm_core.py observe): [pos 0:3, vel 3:6, rel_target 6:9, target_vel 9:12, ...]
REL_TARGET = slice(6, 9)
TARGET_VEL = slice(9, 12)


def greedy_tracking(obs: np.ndarray, gain: float = 3.0) -> np.ndarray:
    """P-controller towards the target plus target-velocity feed-forward. No collision avoidance."""
    return np.clip(gain * obs[:, REL_TARGET] + obs[:, TARGET_VEL], -1.0, 1.0)
