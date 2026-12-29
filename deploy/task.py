from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from envs.arena import ARENA_HI, ARENA_LO
from tasks.targets import TARGET_MARGIN, evaluate_targets, figure8_min_spacing

KINDS = ("hover", "formation", "goto", "figure8")
MIN_SPACING = 0.35
MIN_XY_SPACING = 0.25
FIG8_SPACING = 0.30
FIG8_WIDTH = (0.7, 1.8)
FIG8_LENGTH = (0.6, 2.1)
FIG8_SPEED = (0.15, 0.6)
SUCCESS_TOL = {"hover": 0.10, "formation": 0.10, "goto": 0.10, "figure8": 0.15}


@dataclass
class Targets:

    kind: str
    base: np.ndarray
    amp: np.ndarray
    omega: float
    phase: np.ndarray
    rot: float
    tol: float
    warnings: list[str] = field(default_factory=list)

    def at(self, t: float, box_lo: np.ndarray, box_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return evaluate_targets(self.base, self.amp, self.omega, self.phase, np.float64(self.rot), t, box_lo, box_hi)

    @property
    def moving(self) -> bool:
        return self.kind == "figure8"


class TaskError(ValueError):
    pass


def inner_box():
    return ARENA_LO + TARGET_MARGIN, ARENA_HI - TARGET_MARGIN


def _check_points(pts: np.ndarray, box_lo: np.ndarray, box_hi: np.ndarray, names: list[str]) -> list[str]:
    errs = []
    lo, hi = box_lo + TARGET_MARGIN, box_hi - TARGET_MARGIN
    for i, p in enumerate(pts):
        if np.any(p < lo[i] - 1e-9) or np.any(p > hi[i] + 1e-9):
            errs.append(f"{names[i]}'s target {np.round(p, 2).tolist()} is outside its allowed space "
                        f"x {lo[i, 0]:.2f}..{hi[i, 0]:.2f}, y {lo[i, 1]:.2f}..{hi[i, 1]:.2f}, z {lo[i, 2]:.2f}..{hi[i, 2]:.2f}")
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            dxy = float(np.linalg.norm(pts[i, :2] - pts[j, :2]))
            if d < MIN_SPACING - 1e-9:
                errs.append(f"{names[i]} and {names[j]} would be {d:.2f} m apart; keep targets at least {MIN_SPACING:.2f} m apart")
            elif dxy < MIN_XY_SPACING - 1e-9:
                errs.append(f"{names[i]} and {names[j]} would be stacked ({dxy:.2f} m apart horizontally); "
                            f"keep at least {MIN_XY_SPACING:.2f} m horizontally because of downwash")
    return errs


def resolve(task: dict, names: list[str], pos: np.ndarray, max_speed: np.ndarray,
            box_lo: np.ndarray, box_hi: np.ndarray) -> Targets:
    n = len(names)
    pos = np.asarray(pos, dtype=np.float64)
    kind = task.get("kind")
    if kind not in KINDS:
        raise TaskError(f"unknown task kind {kind!r}; use one of {', '.join(KINDS)}")
    zero_amp, zero_phase = np.zeros((n, 2)), np.zeros(n)
    speed = task.get("speed")
    warnings = []
    if speed is not None and not 0.05 <= float(speed) <= 1.0:
        raise TaskError("speed must be a fraction of each drone's top speed between 0.05 and 1")

    if kind == "hover":
        lo, hi = box_lo + TARGET_MARGIN, box_hi - TARGET_MARGIN
        base = np.clip(pos, lo, hi)
        return Targets(kind, base, zero_amp, 0.0, zero_phase, 0.0, SUCCESS_TOL[kind])

    if kind == "formation":
        pts = np.asarray(task.get("points") or [], dtype=np.float64).reshape(-1, 3)
        if len(pts) != n:
            raise TaskError(f"formation needs exactly {n} points, one per drone; got {len(pts)}")
        d = np.linalg.norm(pos[:, None] - pts[None], axis=-1)
        outside = np.any((pts[None] < box_lo[:, None] + TARGET_MARGIN) | (pts[None] > box_hi[:, None] - TARGET_MARGIN), axis=-1)
        _, col = linear_sum_assignment(d + 100.0 * outside)
        base = pts[col]
        errs = _check_points(base, box_lo, box_hi, names)
        if errs:
            raise TaskError("; ".join(errs))
        return Targets(kind, base, zero_amp, 0.0, zero_phase, 0.0, SUCCESS_TOL[kind], warnings)

    if kind == "goto":
        goals = task.get("goals") or {}
        missing = [m for m in names if m not in goals]
        if missing:
            raise TaskError(f"goto needs a goal for every drone; missing {', '.join(missing)}")
        base = np.array([goals[m] for m in names], dtype=np.float64).reshape(n, 3)
        errs = _check_points(base, box_lo, box_hi, names)
        if errs:
            raise TaskError("; ".join(errs))
        return Targets(kind, base, zero_amp, 0.0, zero_phase, 0.0, SUCCESS_TOL[kind], warnings)

    f8 = task.get("figure8") or {}
    try:
        cx, cy = (float(v) for v in f8["center"])
        z, ax, ay = float(f8["z"]), float(f8["width"]) / 2, float(f8["length"]) / 2
        rot = float(f8.get("rotation", 0.0))
        v_des = float(f8.get("speed", 0.3))
    except (KeyError, TypeError, ValueError) as e:
        raise TaskError(f"figure8 needs center [x, y], z, width, length and speed ({e})") from None
    if not FIG8_WIDTH[0] - 1e-9 <= 2 * ax <= FIG8_WIDTH[1] + 1e-9 or not FIG8_LENGTH[0] - 1e-9 <= 2 * ay <= FIG8_LENGTH[1] + 1e-9:
        raise TaskError(f"the policy was trained on figure 8s {FIG8_WIDTH[0]}-{FIG8_WIDTH[1]} m wide and "
                        f"{FIG8_LENGTH[0]}-{FIG8_LENGTH[1]} m long; got {2 * ax:.2f} by {2 * ay:.2f} m")
    if not FIG8_SPEED[0] - 1e-9 <= v_des <= FIG8_SPEED[1] + 1e-9:
        raise TaskError(f"figure8 speed must be {FIG8_SPEED[0]}-{FIG8_SPEED[1]} m/s, the range the policy was trained on")
    lo, hi = inner_box()
    th = np.linspace(0, 2 * np.pi, 128)
    c, s = np.cos(rot), np.sin(rot)
    x = cx + c * ax * np.sin(th) - s * ay * np.sin(2 * th)
    y = cy + s * ax * np.sin(th) + c * ay * np.sin(2 * th)
    if x.min() < lo[0] - 1e-9 or x.max() > hi[0] + 1e-9 or y.min() < lo[1] - 1e-9 or y.max() > hi[1] + 1e-9:
        raise TaskError(f"the figure 8 spans x {x.min():.2f}..{x.max():.2f} and y {y.min():.2f}..{y.max():.2f}, "
                        f"outside x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}")
    z_lo = max(lo[2], float(box_lo[:, 2].max()) + TARGET_MARGIN)
    z_hi = min(hi[2], float(box_hi[:, 2].min()) - TARGET_MARGIN)
    if not z_lo - 1e-9 <= z <= z_hi + 1e-9:
        raise TaskError(f"figure8 height must be between {z_lo:.2f} and {z_hi:.2f} m for this fleet")
    cap = 0.8 * float(np.min(max_speed)) * (float(speed) if speed is not None else 1.0)
    if v_des > cap:
        warnings.append(f"figure8 speed lowered from {v_des:.2f} to {cap:.2f} m/s to suit the slowest drone")
        v_des = cap
    slots = n if n % 2 else n + 1
    phase = 2 * np.pi * np.arange(n) / slots
    zz = np.full(n, z)
    sep = figure8_min_spacing(np.array([cx, cy]), ax, ay, rot, phase, zz, box_lo, box_hi)
    if sep < FIG8_SPACING:
        raise TaskError(f"drones on this figure 8 would come {sep:.2f} m apart; make it larger or use fewer drones "
                        f"(needs {FIG8_SPACING:.2f} m)")
    omega = v_des / np.sqrt(ax ** 2 + 4 * ay ** 2)
    base = np.column_stack([np.tile([cx, cy], (n, 1)), zz])
    amp = np.tile([ax, ay], (n, 1))
    slot_pos, _ = evaluate_targets(base, amp, 0.0, phase, np.float64(rot), 0.0, np.tile(ARENA_LO, (n, 1)), np.tile(ARENA_HI, (n, 1)))
    d = np.linalg.norm(pos[:, None] - slot_pos[None], axis=-1)
    outside = np.any((slot_pos[None] < box_lo[:, None]) | (slot_pos[None] > box_hi[:, None]), axis=-1)
    _, col = linear_sum_assignment(d + 10.0 * outside)
    return Targets(kind, base, amp, float(omega), phase[col], rot, SUCCESS_TOL[kind], warnings)
