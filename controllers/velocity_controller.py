"""Turns policy actions into safe velocity setpoints (speed cap, box limits, pairwise collision filter); shared by sim and hardware."""
from __future__ import annotations

import numpy as np


def scale_action(action: np.ndarray, max_speed: np.ndarray) -> np.ndarray:
    a = np.clip(action, -1.0, 1.0)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    a = np.where(norm > 1.0, a / np.maximum(norm, 1e-9), a)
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
    lo = box_lo + margin
    hi = box_hi - margin
    target = np.clip(pos + vel_cmd * dt, lo, hi)
    vel = (target - pos) / dt
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    cap = np.asarray(max_speed)[..., None]
    vel = np.where(speed > cap, vel * cap / np.maximum(speed, 1e-9), vel)
    violation = np.linalg.norm(vel_cmd - vel, axis=-1)
    return vel, violation


COLLISION_FILTER_DEFAULTS = {
    "enabled": False,
    "d_safe": 0.25,
    "z_scale": 2.0,
    "gamma": 3.0,
    "lookahead": 0.25,
    "deadlock_bias": 0.1,
    "iters": 8,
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
    pos = np.asarray(pos, dtype=np.float64)
    vel_ref = np.asarray(vel_ref, dtype=np.float64)
    n = pos.shape[-2]
    if n < 2:
        return safety_filter(pos, vel_ref, box_lo, box_hi, max_speed, dt, margin)
    p = pos if vel is None else pos + lookahead * np.asarray(vel)
    w = np.array([1.0, 1.0, 1.0 / z_scale ** 2])
    diff = p[..., :, None, :] - p[..., None, :, :]
    h = np.sum(diff ** 2 * w, -1) - d_safe ** 2
    a = 2.0 * diff * w
    b = -0.5 * gamma * h
    eye = np.eye(n, dtype=bool)
    vmax = np.broadcast_to(np.asarray(max_speed, dtype=np.float64), pos.shape[:-1])
    reach = 2.0 * (vmax[..., :, None] + vmax[..., None, :]) * (dt + lookahead)
    active = ~eye & (np.sqrt(np.maximum(h + d_safe ** 2, 0.0)) < d_safe + reach)
    a = np.where(active[..., None], a, 0.0)
    b = np.where(active, b, 0.0)
    a_sq = np.maximum(np.sum(a ** 2, -1), 1e-12)

    ref = vel_ref.copy()
    if deadlock_bias > 0:
        to_j = -diff[..., :2]
        dist = np.linalg.norm(to_j, axis=-1)
        u = to_j / np.maximum(dist, 1e-9)[..., None]
        closing = np.sum(vel_ref[..., :, None, :2] * u, -1) > 0
        wgt = np.clip(1.0 - dist / (3.0 * d_safe), 0.0, 1.0) * (active & closing)
        right = np.stack([u[..., 1], -u[..., 0]], -1)
        ref[..., :2] += deadlock_bias * vmax[..., None] * np.sum(wgt[..., None] * right, -2)

    v_lo = (np.asarray(box_lo) + margin - pos) / dt
    v_hi = (np.asarray(box_hi) - margin - pos) / dt
    v_lo, v_hi = np.minimum(v_lo, v_hi), np.maximum(v_lo, v_hi)
    cap = vmax[..., None]

    x = ref
    y = np.zeros(ref.shape[:-1] + (n + 2, 3))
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
    out, _ = safety_filter(pos, x, box_lo, box_hi, max_speed, dt, margin)
    return out, np.linalg.norm(vel_ref - out, axis=-1)


def velocity_to_position_setpoint(pos: np.ndarray, vel: np.ndarray, lookahead: float) -> np.ndarray:
    return pos + vel * lookahead


class VelocityController:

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
        v = scale_action(action, self.max_speed)
        if self.collision["enabled"]:
            cf = {k: val for k, val in self.collision.items() if k != "enabled"}
            return collision_filter(pos, v, self.box_lo, self.box_hi, self.max_speed, self.dt,
                                    vel=vel, margin=self.margin, **cf)
        return safety_filter(pos, v, self.box_lo, self.box_hi, self.max_speed, self.dt, self.margin)
