"""Action -> setpoint conversion, shared by the simulator and the Crazyflie fleet.

The policy outputs a normalised action a in [-1, 1]^3 per drone. This module:

1. scales it to a velocity command using the drone's own speed cap,
2. runs a safety filter that keeps the next predicted position inside the
   drone's allowed box (arena bounds, height band, region),
3. optionally turns the safe velocity into a position setpoint (look-ahead),
   which is what the hardware adapter sends with `cmdPosition` if we prefer
   position control over `cmdVelocityWorld` on the real fleet.

Everything is vectorised over arbitrary leading dimensions (..., N, 3), so the
same code filters one drone, a fleet of 10, or a batch of simulated worlds.
"""
from __future__ import annotations

import numpy as np


def scale_action(action: np.ndarray, max_speed: np.ndarray) -> np.ndarray:
    """Map a in [-1,1]^3 to a velocity whose norm is at most max_speed.

    action: (..., N, 3); max_speed: broadcastable to (..., N).
    """
    a = np.clip(action, -1.0, 1.0)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    a = np.where(norm > 1.0, a / np.maximum(norm, 1e-9), a)  # unit-ball, not cube
    return a * np.asarray(max_speed)[..., None]


def safety_filter(
    pos: np.ndarray,
    vel_cmd: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    max_speed: np.ndarray,
    dt: float,
    margin: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a velocity command so the drone stays inside its box.

    Returns (vel_safe, violation) where violation = |vel_cmd - vel_safe| per
    drone (m/s), used as a penalty in training and as a warning on hardware.
    """
    lo = box_lo + margin
    hi = box_hi - margin
    target = np.clip(pos + vel_cmd * dt, lo, hi)
    vel = (target - pos) / dt
    # If the drone is already outside its box the recovery velocity could exceed
    # the cap; re-limit it.
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    cap = np.asarray(max_speed)[..., None]
    vel = np.where(speed > cap, vel * cap / np.maximum(speed, 1e-9), vel)
    violation = np.linalg.norm(vel_cmd - vel, axis=-1)
    return vel, violation


def velocity_to_position_setpoint(pos: np.ndarray, vel: np.ndarray, lookahead: float) -> np.ndarray:
    """Position setpoint for controllers that track positions (cmdPosition / goTo)."""
    return pos + vel * lookahead


class VelocityController:
    """Stateless helper bundling a fleet's constraints with the filter."""

    def __init__(self, max_speed, box_lo, box_hi, dt: float, margin: float = 0.05):
        self.max_speed = np.asarray(max_speed, dtype=np.float64)
        self.box_lo = np.asarray(box_lo, dtype=np.float64)
        self.box_hi = np.asarray(box_hi, dtype=np.float64)
        self.dt = dt
        self.margin = margin

    def __call__(self, pos: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = scale_action(action, self.max_speed)
        return safety_filter(pos, v, self.box_lo, self.box_hi, self.max_speed, self.dt, self.margin)
