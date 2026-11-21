"""Task target generators.

Every task in this first task set is expressed in one parametric form, so the
simulator can evaluate all worlds and drones in a single vectorised call:

    theta_i(t) = omega * t + phase_i
    offset_i   = R(rot) @ [ax_i * sin(theta_i), ay_i * sin(2 * theta_i)]
    target_i   = base_i + [offset_i, 0]

* static formations (line, circle, grid, triangle, scatter): ax = ay = 0
* figure 8 (lemniscate of Gerono / Lissajous 1:2): ax, ay > 0, drones phase-shifted

Targets are clipped into each drone's allowed box, so a drone that cannot
reach part of the task does the closest feasible thing instead (the "do as
much of the task as possible" rule from INSTRUCTIONS.md 1.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from envs.arena import ARENA_HI, ARENA_LO

TASK_KINDS = ("formation", "figure8")
SHAPES = ("circle", "line", "grid", "triangle", "scatter")
TARGET_MARGIN = 0.12  # keep targets this far inside each drone's box


@dataclass
class TaskParams:
    """Parameters of one task instance for one world with N drones."""

    kind: str
    shape: str
    base: np.ndarray  # (N, 3)
    amp: np.ndarray  # (N, 2)
    omega: float
    phase: np.ndarray  # (N,)
    rot: float


def evaluate_targets(base, amp, omega, phase, rot, t, box_lo, box_hi):
    """Vectorised target position and velocity.

    Shapes: base (..., N, 3), amp (..., N, 2), omega (...), phase (..., N),
    rot (...), t (...), boxes (..., N, 3). Returns pos, vel of shape (..., N, 3).
    """
    omega = np.asarray(omega)[..., None]
    theta = omega * np.asarray(t)[..., None] + phase
    ox = amp[..., 0] * np.sin(theta)
    oy = amp[..., 1] * np.sin(2 * theta)
    vx = amp[..., 0] * omega * np.cos(theta)
    vy = 2 * amp[..., 1] * omega * np.cos(2 * theta)
    c, s = np.cos(rot)[..., None], np.sin(rot)[..., None]
    pos = base.copy()
    pos[..., 0] += c * ox - s * oy
    pos[..., 1] += s * ox + c * oy
    vel = np.zeros_like(pos)
    vel[..., 0] = c * vx - s * vy
    vel[..., 1] = s * vx + c * vy
    lo, hi = box_lo + TARGET_MARGIN, box_hi - TARGET_MARGIN
    clipped = (pos < lo) | (pos > hi)
    pos = np.clip(pos, lo, hi)
    vel = np.where(clipped, 0.0, vel)
    return pos, vel


# ---------------------------------------------------------------------------
# Formation shapes
# ---------------------------------------------------------------------------

def _unit_shape(rng: np.random.Generator, shape: str, n: int) -> np.ndarray:
    """Shape points (n, 2) with unit nearest-neighbour spacing (approximately)."""
    if shape == "circle":
        ang = 2 * np.pi * np.arange(n) / n
        r = 1.0 / (2 * np.sin(np.pi / n)) if n > 1 else 0.0
        return np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    if shape == "line":
        x = np.arange(n) - (n - 1) / 2
        return np.stack([x, np.zeros(n)], 1)
    if shape == "grid":
        rows = int(rng.integers(2, 4)) if n >= 4 else 1
        cols = int(np.ceil(n / rows))
        pts = [(c - (cols - 1) / 2, r - (rows - 1) / 2) for r in range(rows) for c in range(cols)]
        return np.array(pts[:n], dtype=float)
    if shape == "triangle":
        side = max(int(np.ceil(n / 3)), 1)
        corners = np.array([[0, 0], [side, 0], [side / 2, side * np.sqrt(3) / 2]])
        pts = []
        for k in range(3):
            a, b = corners[k], corners[(k + 1) % 3]
            for j in range(side):
                pts.append(a + (b - a) * j / side)
        pts = np.array(pts[:n])
        return pts - pts.mean(0)
    raise ValueError(shape)


def _min_spacing(p: np.ndarray) -> float:
    if len(p) < 2:
        return np.inf
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    d[np.diag_indices(len(p))] = np.inf
    return float(d.min())


def _scatter(rng, n, lo, hi, spacing, tries=2000):
    pts = []
    for _ in range(tries):
        q = rng.uniform(lo, hi)
        if all(np.linalg.norm(q - p) >= spacing for p in pts):
            pts.append(q)
            if len(pts) == n:
                return np.array(pts)
    raise RuntimeError("could not place scatter points")


def sample_formation_slots(rng, n, shape, min_spacing=0.35, tries=100) -> np.ndarray:
    """Formation slots (n, 3) inside the arena with at least `min_spacing` between them."""
    lo, hi = ARENA_LO + TARGET_MARGIN, ARENA_HI - TARGET_MARGIN
    if shape == "scatter":
        return _scatter(rng, n, lo, hi, min_spacing)
    unit = _unit_shape(rng, shape, n)
    for _ in range(tries):
        scale = rng.uniform(min_spacing, min_spacing * 1.8)
        ang = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(ang), np.sin(ang)
        xy = unit * scale @ np.array([[c, s], [-s, c]])
        z = np.full(n, rng.uniform(lo[2] + 0.1, hi[2] - 0.1))
        if shape == "line" and rng.random() < 0.5:  # tilted line uses height too
            z = z + np.linspace(-1, 1, n) * rng.uniform(0, (hi[2] - lo[2]) / 2)
        pts = np.column_stack([xy, z])
        span_lo, span_hi = pts.min(0), pts.max(0)
        room_lo, room_hi = lo - span_lo, hi - span_hi
        if np.any(room_lo > room_hi):
            continue
        pts = pts + rng.uniform(room_lo, room_hi)
        if _min_spacing(pts) >= min_spacing * 0.99:
            return pts
    return _scatter(rng, n, lo, hi, min_spacing)


def assign_slots(start: np.ndarray, slots: np.ndarray, box_lo, box_hi) -> np.ndarray:
    """Hungarian assignment of drones to slots. Infeasible slots are penalised.

    This is the non-learned baseline allocator (INSTRUCTIONS.md 4.6) in its
    simplest form: cost = travel distance + penalty for leaving the drone's box.
    """
    d = np.linalg.norm(start[:, None] - slots[None], axis=-1)
    outside = np.any((slots[None] < box_lo[:, None]) | (slots[None] > box_hi[:, None]), axis=-1)
    _, col = linear_sum_assignment(d + 10.0 * outside)
    return slots[col]


def sample_task(
    rng: np.random.Generator,
    start: np.ndarray,
    max_speed: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    task_probs: dict[str, float],
    shape_probs: dict[str, float] | None = None,
    min_spacing: float = 0.35,
    fig8_speed: tuple[float, float] = (0.15, 0.6),
    fig8_spacing: float = 0.30,
) -> TaskParams:
    n = len(start)
    kinds = list(task_probs)
    kind = kinds[rng.choice(len(kinds), p=_norm(task_probs.values()))]
    if kind == "formation":
        shape_probs = shape_probs or {s: 1.0 for s in SHAPES}
        shapes = list(shape_probs)
        shape = shapes[rng.choice(len(shapes), p=_norm(shape_probs.values()))]
        slots = sample_formation_slots(rng, n, shape, min_spacing)
        base = assign_slots(start, slots, box_lo, box_hi)
        return TaskParams(kind, shape, base, np.zeros((n, 2)), 0.0, np.zeros(n), 0.0)
    if kind == "figure8":
        return _sample_figure8(rng, start, max_speed, box_lo, box_hi, fig8_speed, fig8_spacing)
    raise ValueError(f"unknown task kind {kind}")



def figure8_min_spacing(center, ax, ay, rot, phase, z, box_lo, box_hi, samples: int = 90) -> float:
    """Smallest distance between any two drones' targets over one full lap (m).

    Evaluated on the targets after clipping into each drone's box, i.e. on what
    the drones will actually be asked to fly.
    """
    n = len(phase)
    th = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    base = np.broadcast_to(np.column_stack([np.tile(center, (n, 1)), z]), (samples, n, 3)).copy()
    amp = np.broadcast_to([ax, ay], (samples, n, 2))
    pos, _ = evaluate_targets(base, amp, np.ones(samples), np.broadcast_to(phase, (samples, n)),
                              np.full(samples, rot), th, np.broadcast_to(box_lo, (samples, n, 3)),
                              np.broadcast_to(box_hi, (samples, n, 3)))
    if n < 2:
        return np.inf
    d = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    d[:, np.arange(n), np.arange(n)] = np.inf
    return float(d.min())


def _sample_figure8(rng, start, max_speed, box_lo, box_hi, speed_range, min_spacing, tries: int = 200) -> TaskParams:
    """All drones on one figure 8 at one altitude, phase-shifted along the path.

    One layer, so no drone ever flies over another (Crazyflie downwash). The
    loop size, orientation and centre are re-sampled until every pair of
    targets stays at least `min_spacing` apart over a full lap; if that is
    impossible (e.g. many drones, or region-limited drones), the most spread
    out candidate found is used.

    Slots on the loop are then assigned to drones by distance from their start
    positions (Hungarian), so join paths do not cross.
    """
    n = len(start)
    lo, hi = ARENA_LO + TARGET_MARGIN, ARENA_HI - TARGET_MARGIN
    # With an even count, drones k and k + n/2 are half a lap apart and would hit
    # the crossing point together, so spread the phases over n + 1 slots instead.
    slots = n if n % 2 else n + 1
    phase = 2 * np.pi * np.arange(n) / slots
    # Altitude inside every drone's height band when the fleet allows it.
    z_lo = max(lo[2], float(box_lo[:, 2].max()) + TARGET_MARGIN)
    z_hi = min(hi[2], float(box_hi[:, 2].min()) - TARGET_MARGIN)
    if z_lo > z_hi:
        z_lo, z_hi = lo[2] + 0.15, hi[2] - 0.15
    th = np.linspace(0, 2 * np.pi, 64)

    best, best_d = None, -np.inf
    for _ in range(tries):
        ax, ay = rng.uniform(0.35, 0.9), rng.uniform(0.3, 1.05)
        rot = rng.uniform(-0.35, 0.35) + (np.pi / 2 if rng.random() < 0.3 else 0.0)
        c, s = np.cos(rot), np.sin(rot)
        x = c * ax * np.sin(th) - s * ay * np.sin(2 * th)
        y = s * ax * np.sin(th) + c * ay * np.sin(2 * th)
        room_lo = lo[:2] - [x.min(), y.min()]
        room_hi = hi[:2] - [x.max(), y.max()]
        if np.any(room_lo > room_hi):
            continue
        center = rng.uniform(room_lo, room_hi)
        z = np.full(n, rng.uniform(z_lo, z_hi))
        d = figure8_min_spacing(center, ax, ay, rot, phase, z, box_lo, box_hi)
        if d > best_d:
            best, best_d = (center, ax, ay, rot, z), d
        if d >= min_spacing:
            break
    center, ax, ay, rot, z = best
    # Path speed: a task parameter. Capped by the slowest drone so the formation
    # stays phase-locked (parameter optimisation will own this choice later).
    v_des = min(rng.uniform(*speed_range), 0.8 * float(np.min(max_speed)))
    omega = v_des / np.sqrt(ax**2 + 4 * ay**2)
    base = np.column_stack([np.tile(center, (n, 1)), z])
    amp = np.tile([ax, ay], (n, 1))
    # Where each slot is at t = 0, then the same assignment as for formations.
    slot_pos, _ = evaluate_targets(base, amp, 0.0, phase, np.float64(rot), 0.0,
                                   np.tile(ARENA_LO, (n, 1)), np.tile(ARENA_HI, (n, 1)))
    d = np.linalg.norm(start[:, None] - slot_pos[None], axis=-1)
    outside = np.any((slot_pos[None] < box_lo[:, None]) | (slot_pos[None] > box_hi[:, None]), axis=-1)
    _, col = linear_sum_assignment(d + 10.0 * outside)
    return TaskParams("figure8", "figure8", base, amp, float(omega), phase[col], float(rot))


def _norm(vals):
    v = np.asarray(list(vals), dtype=float)
    return v / v.sum()
