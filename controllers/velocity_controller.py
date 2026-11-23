"""Action -> setpoint conversion, shared by the simulator and the Crazyflie fleet.

The policy outputs a normalised action a in [-1, 1]^3 per drone. This module:

1. scales it to a velocity command using the drone's own speed cap,
2. runs a safety filter that keeps the next predicted position inside the
   drone's allowed box (arena bounds, height band, region),
3. optionally runs a pairwise collision filter (control barrier functions,
   see `collision_filter`) so drones keep a minimum, downwash-aware separation
   whatever the policy outputs,
4. optionally turns the safe velocity into a position setpoint (look-ahead),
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


COLLISION_FILTER_DEFAULTS = {
    "enabled": False,
    "d_safe": 0.25,        # m, horizontal separation kept (Crazyflie contact is < 0.15 m)
    "z_scale": 2.0,        # vertical separation = z_scale * d_safe (downwash), 0.5 m
    "gamma": 3.0,          # 1/s, how fast drones may approach the safety boundary
    "lookahead": 0.25,     # s, use positions predicted this far ahead (covers velocity lag)
    "deadlock_bias": 0.1,  # fraction of max speed added as a "keep right" sidestep
    "iters": 8,            # Dykstra iterations
}


def collision_filter(
    pos: np.ndarray,
    vel_ref: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    max_speed: np.ndarray,
    dt: float,
    vel: np.ndarray | None = None,
    d_safe: float = 0.25,
    z_scale: float = 2.0,
    gamma: float = 3.0,
    lookahead: float = 0.25,
    deadlock_bias: float = 0.1,
    iters: int = 8,
    margin: float = 0.05,
    **_,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimally change velocity commands so no pair of drones gets too close.

    Control barrier function per pair (Ames et al. 2019), with an ellipsoidal
    safety region stretched in z because of downwash (Preiss et al. 2017):

        h_ij = |E (p_i - p_j)|^2 - d_safe^2,   E = diag(1, 1, 1 / z_scale)
        require dh_ij/dt >= -gamma * h_ij

    Treating each drone as a velocity-controlled point, the pair constraint is
    split evenly between the two drones (Wang, Ames & Egerstedt 2017):

        2 (p_i - p_j)^T E^2 v_i >= -gamma * h_ij / 2

    so each drone's constraint involves only its own velocity and the relative
    position, which a drone can compute from its local observation. Every
    constraint contains v_i = 0 while the pair is safe, so the problem stays
    feasible. Each drone's command is projected onto the intersection of its
    pair half-spaces, its velocity box and its speed ball with Dykstra's
    algorithm, which converges to the solution of the per-drone QP
    min |v - v_ref|^2. Positions are predicted `lookahead` seconds ahead with
    the measured velocity, which accounts for the onboard velocity lag.

    A small "keep right" sidestep is added to the reference when two drones
    approach each other. It breaks the symmetric deadlocks a pure CBF filter
    produces in head-on swaps (a perturbation of the kind suggested by
    Wang, Ames & Egerstedt 2017).

    pos, vel_ref, vel: (..., N, 3). Returns (vel_safe, intervention) where
    intervention = |v_ref - v_safe| per drone (m/s).
    """
    pos = np.asarray(pos, dtype=np.float64)
    vel_ref = np.asarray(vel_ref, dtype=np.float64)
    n = pos.shape[-2]
    if n < 2:
        return safety_filter(pos, vel_ref, box_lo, box_hi, max_speed, dt, margin)
    p = pos if vel is None else pos + lookahead * np.asarray(vel)
    w = np.array([1.0, 1.0, 1.0 / z_scale ** 2])
    diff = p[..., :, None, :] - p[..., None, :, :]           # [i, j] = p_i - p_j
    h = np.sum(diff ** 2 * w, -1) - d_safe ** 2               # (..., N, N)
    a = 2.0 * diff * w                                        # constraint a . v_i >= b
    b = -0.5 * gamma * h
    eye = np.eye(n, dtype=bool)
    # Pairs far apart cannot become unsafe within a few steps: drop them.
    vmax = np.broadcast_to(np.asarray(max_speed, dtype=np.float64), pos.shape[:-1])
    reach = 2.0 * (vmax[..., :, None] + vmax[..., None, :]) * (dt + lookahead)
    active = ~eye & (np.sqrt(np.maximum(h + d_safe ** 2, 0.0)) < d_safe + reach)
    a = np.where(active[..., None], a, 0.0)
    b = np.where(active, b, 0.0)
    a_sq = np.maximum(np.sum(a ** 2, -1), 1e-12)

    ref = vel_ref.copy()
    if deadlock_bias > 0:
        # Sidestep to the right of each close neighbour we are heading towards.
        to_j = -diff[..., :2]                                  # p_j - p_i (xy)
        dist = np.linalg.norm(to_j, axis=-1)
        u = to_j / np.maximum(dist, 1e-9)[..., None]
        closing = np.sum(vel_ref[..., :, None, :2] * u, -1) > 0
        wgt = np.clip(1.0 - dist / (3.0 * d_safe), 0.0, 1.0) * (active & closing)
        right = np.stack([u[..., 1], -u[..., 0]], -1)
        ref[..., :2] += deadlock_bias * vmax[..., None] * np.sum(wgt[..., None] * right, -2)

    # Velocity box that keeps the next position inside the drone's allowed box.
    v_lo = (np.asarray(box_lo) + margin - pos) / dt
    v_hi = (np.asarray(box_hi) - margin - pos) / dt
    v_lo, v_hi = np.minimum(v_lo, v_hi), np.maximum(v_lo, v_hi)
    cap = vmax[..., None]

    x = ref
    y = np.zeros(ref.shape[:-1] + (n + 2, 3))  # Dykstra correction term per set
    for _ in range(iters):
        for j in range(n):
            z = x + y[..., j, :]
            aj = a[..., :, j, :]
            slack = np.maximum(0.0, b[..., :, j] - np.sum(aj * z, -1)) / a_sq[..., :, j]
            x = z + slack[..., None] * aj
            y[..., j, :] = z - x
        z = x + y[..., n, :]
        x = np.clip(z, v_lo, v_hi)
        y[..., n, :] = z - x
        z = x + y[..., n + 1, :]
        sp = np.linalg.norm(z, axis=-1, keepdims=True)
        x = np.where(sp > cap, z * cap / np.maximum(sp, 1e-9), z)
        y[..., n + 1, :] = z - x
    # The arena box and speed cap are hard limits; apply them exactly last.
    out, _ = safety_filter(pos, x, box_lo, box_hi, max_speed, dt, margin)
    return out, np.linalg.norm(vel_ref - out, axis=-1)


def velocity_to_position_setpoint(pos: np.ndarray, vel: np.ndarray, lookahead: float) -> np.ndarray:
    """Position setpoint for controllers that track positions (cmdPosition / goTo)."""
    return pos + vel * lookahead


class VelocityController:
    """Bundles a fleet's constraints with the filters; the hardware runner calls this.

    collision: settings for `collision_filter` (see COLLISION_FILTER_DEFAULTS),
    normally the `env.collision_filter` block of the policy's training config,
    so the hardware applies exactly the filter the policy was trained with.
    """

    def __init__(self, max_speed, box_lo, box_hi, dt: float, margin: float = 0.05,
                 collision: dict | None = None):
        self.max_speed = np.asarray(max_speed, dtype=np.float64)
        self.box_lo = np.asarray(box_lo, dtype=np.float64)
        self.box_hi = np.asarray(box_hi, dtype=np.float64)
        self.dt = dt
        self.margin = margin
        self.collision = {**COLLISION_FILTER_DEFAULTS, **(collision or {})}

    def __call__(self, pos: np.ndarray, action: np.ndarray,
                 vel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """pos, vel: (N, 3) measured state of the whole fleet; action: (N, 3) policy output."""
        v = scale_action(action, self.max_speed)
        if self.collision["enabled"]:
            cf = {k: val for k, val in self.collision.items() if k != "enabled"}
            return collision_filter(pos, v, self.box_lo, self.box_hi, self.max_speed, self.dt,
                                    vel=vel, margin=self.margin, **cf)
        return safety_filter(pos, v, self.box_lo, self.box_hi, self.max_speed, self.dt, self.margin)
