"""Lighthouse arena bounds and distance thresholds shared by the simulators."""
import numpy as np

ARENA_LO = np.array([-1.05, -1.20, 0.30])
ARENA_HI = np.array([1.05, 1.20, 1.15])
ARENA_CENTER = (ARENA_LO + ARENA_HI) / 2
ARENA_HALF = (ARENA_HI - ARENA_LO) / 2

COLLISION_DIST = 0.15
NEAR_MISS_DIST = 0.20

V_REF = 1.0
