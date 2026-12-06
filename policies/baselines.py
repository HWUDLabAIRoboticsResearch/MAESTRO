"""Hand-written greedy controller used as the baseline."""
import numpy as np

REL_TARGET = slice(6, 9)
TARGET_VEL = slice(9, 12)


def greedy_tracking(obs: np.ndarray, gain: float = 3.0) -> np.ndarray:
    return np.clip(gain * obs[:, REL_TARGET] + obs[:, TARGET_VEL], -1.0, 1.0)
