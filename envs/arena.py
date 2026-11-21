"""Lab flight arena (Lighthouse volume) shared by simulation and hardware."""
import numpy as np

ARENA_LO = np.array([-1.05, -1.20, 0.30])
ARENA_HI = np.array([1.05, 1.20, 1.15])
ARENA_CENTER = (ARENA_LO + ARENA_HI) / 2
ARENA_HALF = (ARENA_HI - ARENA_LO) / 2

# Crazyflie 2.1 is ~0.13 m across including props. Below COLLISION_DIST we count
# a collision; below NEAR_MISS_DIST a near miss (INSTRUCTIONS.md section 5).
COLLISION_DIST = 0.15
NEAR_MISS_DIST = 0.20

# Speed used to normalise velocities in observations (m/s).
V_REF = 1.0
