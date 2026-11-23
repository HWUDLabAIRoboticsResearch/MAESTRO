"""Batched point-mass simulator for a heterogeneous Crazyflie swarm.

State is held as arrays of shape (M, N, ...) for M independent worlds with N
drones each, so stepping 16 worlds x 10 drones is a handful of numpy calls.

Dynamics (per drone, dt = control period):
    v_cmd  = filter(scale(action))                 # controllers/velocity_controller.py
    v     <- v + alpha * (v_cmd - v), |dv| <= a_max * dt,   alpha = 1 - exp(-dt / tau)
    v     <- v + downwash(p) * dt                  # optional, drones flying below others
    p     <- p + v * dt
This first-order lag stands in for the Crazyflie onboard velocity controller;
tau is randomised per world and should later be fitted to real flight logs
(sim-to-real tuning). `filter` is the box safety filter, plus the pairwise
collision filter when `collision_filter.enabled` is set, the same code the
hardware runner uses.

Training aids (see README, "Collision avoidance" for sources):
* `replay`: failed episodes (a collision, or targets not reached) are stored and
  re-run from the same initial state with some probability (adapted from the
  collision-episode replay of Huang et al. 2023).
* `swap_active` + `curriculum`: the number of drones that actually swap grows
  during training, the rest hold position (curriculum, after Long et al. 2018).

Each drone gets a *local* observation (own state, its target, its own
constraints, k nearest neighbours). A single policy is shared by all drones,
which is what lets the same checkpoint run on 1, 5 or 10 Crazyflies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from controllers.velocity_controller import (
    COLLISION_FILTER_DEFAULTS, collision_filter, safety_filter, scale_action,
)
from envs.arena import (
    ARENA_CENTER, ARENA_HALF, ARENA_HI, ARENA_LO, COLLISION_DIST, NEAR_MISS_DIST, V_REF,
)
from robots.capabilities import FleetConstraints, sample_random_constraints
from tasks.targets import evaluate_targets, sample_task

DEFAULT_REWARD = {
    "progress": 1.0,     # potential-based: reduction in distance to target
    "distance": 0.5,     # -distance (m)
    "precision": 0.5,    # bonus exp(-(d / precision_sigma)^2)
    "precision_sigma": 0.08,
    "collision": 2.0,    # per step while closer than COLLISION_DIST
    "proximity": 0.5,    # ramps from 0 at safe_dist to 1 at COLLISION_DIST
    "safe_dist": 0.35,
    "smooth": 0.05,      # -|a_t - a_{t-1}|^2
    "boundary": 0.5,     # -(m/s removed by the safety filter)
    "intervention": 0.5, # -(m/s changed by the collision filter), so the policy avoids
                         # needing it instead of leaning on it
    "downwash": 0.0,     # per step while flying inside another drone's downwash
}

DOWNWASH_DEFAULTS = {
    "enabled": False,
    "radius": 0.15,      # m, horizontal radius of the downwash column
    "height": 0.50,      # m, how far below a drone the downwash reaches
    "accel": 2.0,        # m/s^2, peak downward push, directly under the other drone
    "noise": 0.05,       # m/s, extra velocity noise at peak
}

# trigger "failure": collided or missed the target (with the collision filter on, collisions
# are rare and the hard cases are deadlocks); "collision": collided, as in Huang et al. 2023.
REPLAY_DEFAULTS = {"prob": 0.0, "size": 256, "trigger": "failure"}

DEFAULT_ENV = {
    "n_drones": 10,
    "dt": 0.1,                 # 10 Hz control, matches the ROS 2 setpoint rate we stream
    "episode_seconds": 20.0,
    "k_neighbours": 4,
    "tau_range": [0.15, 0.35],
    "accel_max": 3.0,          # m/s^2
    "vel_noise": 0.02,         # m/s process noise per step
    "obs_pos_noise": 0.005,    # m, Lighthouse-level position noise
    "start_min_spacing": 0.35,
    "constraint_randomization": True,
    "p_heterogeneous": 0.6,
    "tasks": {"formation": 0.4, "figure8": 0.3, "swap": 0.3},
    "shapes": None,            # None = all shapes equally likely
    "swap_variants": None,     # None = antipodal, rows, pairs, shuffle equally likely
    "formation_spacing": 0.35,
    "figure8_speed": [0.15, 0.6],
    "figure8_spacing": 0.30,   # min target separation on the loop; 10 drones max out near 0.35 m
    "success_tol": {"formation": 0.10, "figure8": 0.15, "swap": 0.10},
    "swap_active": None,       # drones that swap (the rest hold position); None = all
    "collision_filter": COLLISION_FILTER_DEFAULTS,
    "downwash": DOWNWASH_DEFAULTS,
    "replay": REPLAY_DEFAULTS,
    # Piecewise-linear schedules over training progress (0..1), e.g.
    # {"swap_active": [[0.0, 4], [0.5, 10]]}. Keys may be dotted ("replay.prob").
    "curriculum": None,
    "reward": DEFAULT_REWARD,
}

_NESTED = {"reward": DEFAULT_REWARD, "collision_filter": COLLISION_FILTER_DEFAULTS,
           "downwash": DOWNWASH_DEFAULTS, "replay": REPLAY_DEFAULTS}


def merge_env_config(cfg: dict | None) -> dict:
    cfg = cfg or {}
    out = {**DEFAULT_ENV, **cfg}
    for key, defaults in _NESTED.items():
        out[key] = {**defaults, **(cfg.get(key) or {})}
    return out


def schedule_value(points, progress: float):
    """Piecewise-linear value at `progress` from [[x0, v0], [x1, v1], ...]."""
    xs = [float(p[0]) for p in points]
    vs = [p[1] for p in points]
    if not all(isinstance(v, (int, float)) for v in vs):  # non-numeric: step function
        return vs[max(i for i, x in enumerate(xs) if x <= progress)] if progress >= xs[0] else vs[0]
    v = float(np.interp(progress, xs, [float(v) for v in vs]))
    return int(round(v)) if all(isinstance(v, int) for v in vs) else v


@dataclass
class WorldStats:
    """Per-world episode accumulators."""

    ret: np.ndarray
    err_sum: np.ndarray
    err_tail_sum: np.ndarray
    tail_steps: np.ndarray
    collisions: np.ndarray
    near_misses: np.ndarray
    violation: np.ndarray
    partial: np.ndarray = field(default=None)
    intervention: np.ndarray = field(default=None)  # (M, N) m/s changed by the collision filter
    downwash: np.ndarray = field(default=None)      # (M, N) steps spent in another drone's downwash


class SwarmCore:
    def __init__(self, cfg: dict | None, n_worlds: int, seed: int | None = None,
                 fleet: FleetConstraints | None = None, desync: bool = True):
        self.cfg = merge_env_config(cfg)
        c = self.cfg
        self.M, self.N = n_worlds, int(c["n_drones"])
        if fleet is not None and fleet.n != self.N:
            raise ValueError(f"fleet has {fleet.n} drones but env.n_drones = {self.N}")
        self.fleet = fleet
        self.dt = float(c["dt"])
        self.max_steps = int(round(c["episode_seconds"] / self.dt))
        self.k = int(c["k_neighbours"])
        self.rw = c["reward"]
        self.rng = np.random.default_rng(seed)
        self.desync = desync
        self.obs_dim = 22 + 7 * self.k

        M, N = self.M, self.N
        self.pos = np.zeros((M, N, 3))
        self.vel = np.zeros((M, N, 3))
        self.prev_action = np.zeros((M, N, 3))
        self.prev_dist = np.zeros((M, N))
        self.t = np.zeros(M)
        self.steps = np.zeros(M, dtype=int)
        self.ep_limit = np.full(M, self.max_steps)
        self.tau = np.zeros(M)
        self.max_speed = np.ones((M, N))
        self.box_lo = np.zeros((M, N, 3))
        self.box_hi = np.zeros((M, N, 3))
        self.base = np.zeros((M, N, 3))
        self.amp = np.zeros((M, N, 2))
        self.omega = np.zeros(M)
        self.phase = np.zeros((M, N))
        self.rot = np.zeros(M)
        self.kind = np.array([""] * M, dtype=object)
        self.shape = np.array([""] * M, dtype=object)
        self.contact = np.zeros((M, N, N), dtype=bool)
        self.near = np.zeros((M, N, N), dtype=bool)
        self.stats = WorldStats(*(np.zeros((M, N)) for _ in range(2)), np.zeros((M, N)),
                                np.zeros(M), np.zeros(M), np.zeros(M), np.zeros((M, N)),
                                np.zeros(M, dtype=bool), np.zeros((M, N)), np.zeros((M, N)))
        # Collision replay: initial states of episodes that ended with a collision.
        self.replay_buf: list[dict] = []
        self.replayed = np.zeros(M, dtype=bool)
        self.ep_init: list[dict | None] = [None] * M
        self.progress = 0.0
        self._min_sep = np.full(M, np.inf)

    # -------------------------------------------------------------- curriculum
    def set_curriculum(self, progress: float) -> dict:
        """Apply the config's curriculum schedules at training progress 0..1."""
        self.progress = float(progress)
        applied = {}
        for key, points in (self.cfg.get("curriculum") or {}).items():
            node, *path = key.split(".")
            val = schedule_value(points, self.progress)
            if path:
                self.cfg[node][path[0]] = val
            else:
                self.cfg[node] = val
            applied[key] = val
        self.rw = self.cfg["reward"]
        return applied

    # ------------------------------------------------------------------ reset
    def reset(self) -> np.ndarray:
        self.reset_worlds(np.arange(self.M), first=True)
        return self.observe()

    def reset_worlds(self, worlds, first: bool = False, task_kind: str | None = None,
                     shape: str | None = None):
        c = self.cfg
        for m in np.atleast_1d(worlds):
            rp = c["replay"]
            if (self.replay_buf and task_kind is None and self.fleet is None
                    and self.rng.random() < rp["prob"]):
                self._restore(m, self.replay_buf[self.rng.integers(len(self.replay_buf))])
                self.replayed[m] = True
                self._reset_episode(m, first)
                continue
            self.replayed[m] = False
            if self.fleet is not None:
                ms, lo, hi = self.fleet.max_speed, self.fleet.box_lo, self.fleet.box_hi
            elif c["constraint_randomization"]:
                ms, lo, hi = sample_random_constraints(self.rng, self.N, c["p_heterogeneous"])
            else:
                ms = np.ones(self.N)
                lo, hi = np.tile(ARENA_LO, (self.N, 1)), np.tile(ARENA_HI, (self.N, 1))
            self.max_speed[m], self.box_lo[m], self.box_hi[m] = ms, lo, hi
            self.pos[m] = self._sample_starts(lo, hi)
            self.vel[m] = 0.0
            self.prev_action[m] = 0.0
            self.tau[m] = self.rng.uniform(*c["tau_range"])
            task_probs = {task_kind: 1.0} if task_kind else c["tasks"]
            shape_probs = {shape: 1.0} if shape else c["shapes"]
            swap_probs = {shape: 1.0} if shape else c["swap_variants"]
            tp = sample_task(self.rng, self.pos[m], ms, lo, hi, task_probs, shape_probs,
                             c["formation_spacing"], tuple(c["figure8_speed"]), c["figure8_spacing"],
                             swap_probs, c["swap_active"])
            if tp.start is not None:  # the task fixes where drones begin (swap tasks)
                self.pos[m] = tp.start
            self.base[m], self.amp[m], self.omega[m] = tp.base, tp.amp, tp.omega
            self.phase[m], self.rot[m], self.kind[m], self.shape[m] = tp.phase, tp.rot, tp.kind, tp.shape
            self.ep_init[m] = self._snapshot(m)
            self._reset_episode(m, first)
        tgt, _ = self.targets()
        self.prev_dist[worlds] = np.linalg.norm(tgt[worlds] - self.pos[worlds], axis=-1)

    _SNAP = ("max_speed", "box_lo", "box_hi", "pos", "tau", "base", "amp", "omega", "phase",
             "rot", "kind", "shape")

    def _snapshot(self, m: int) -> dict:
        snap = {}
        for k in self._SNAP:
            v = getattr(self, k)[m]
            snap[k] = v.copy() if isinstance(v, np.ndarray) else v  # kind/shape are plain str
        return snap

    def _restore(self, m: int, snap: dict):
        for k in self._SNAP:
            getattr(self, k)[m] = snap[k]
        self.ep_init[m] = snap
        self.vel[m] = 0.0
        self.prev_action[m] = 0.0

    def _reset_episode(self, m: int, first: bool):
        self.t[m] = 0.0
        self.steps[m] = 0
        # Desynchronise episode ends across worlds on the very first episode
        # so rollouts don't contain every world resetting at the same step.
        partial = first and self.desync and self.M > 1
        self.ep_limit[m] = self.rng.integers(self.max_steps // 4, self.max_steps) if partial else self.max_steps
        s = self.stats
        s.ret[m] = s.err_sum[m] = s.err_tail_sum[m] = s.violation[m] = 0.0
        s.intervention[m] = s.downwash[m] = 0.0
        s.tail_steps[m] = s.collisions[m] = s.near_misses[m] = 0
        s.partial[m] = partial
        self.contact[m] = self.near[m] = False
        self._min_sep[m] = np.inf

    def _sample_starts(self, lo, hi, tries: int = 4000) -> np.ndarray:
        """Random hover positions (as if just after take-off), spaced apart."""
        spacing = self.cfg["start_min_spacing"]
        pts = np.zeros((self.N, 3))
        for i in range(self.N):
            for _ in range(tries):
                q = self.rng.uniform(lo[i] + 0.1, hi[i] - 0.1)
                if i == 0 or np.min(np.linalg.norm(pts[:i] - q, axis=-1)) >= spacing:
                    break
            pts[i] = q
        return pts

    # ------------------------------------------------------------------ step
    def targets(self):
        return evaluate_targets(self.base, self.amp, self.omega, self.phase, self.rot,
                                self.t, self.box_lo, self.box_hi)

    def step(self, action: np.ndarray):
        """Advance all worlds. action: (M, N, 3) in [-1, 1].

        Returns (obs, reward (M,N), done (M,), terminal_obs (M,N,D) or None,
        world_infos: list of dicts for worlds that finished this step).
        """
        c, rw, dt = self.cfg, self.rw, self.dt
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.M, self.N, 3), -1, 1)

        v_cmd = scale_action(action, self.max_speed)
        v_safe, violation = safety_filter(self.pos, v_cmd, self.box_lo, self.box_hi, self.max_speed, dt)
        cf = c["collision_filter"]
        if cf["enabled"]:
            v_col, _ = collision_filter(self.pos, v_cmd, self.box_lo, self.box_hi, self.max_speed,
                                        dt, vel=self.vel, **{k: v for k, v in cf.items() if k != "enabled"})
            intervention = np.linalg.norm(v_col - v_safe, axis=-1)  # beyond what the box filter did
            v_safe = v_col
        else:
            intervention = np.zeros((self.M, self.N))

        alpha = (1.0 - np.exp(-dt / self.tau))[:, None, None]
        dv = alpha * (v_safe - self.vel)
        dv_norm = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv_max = c["accel_max"] * dt
        dv = np.where(dv_norm > dv_max, dv * dv_max / np.maximum(dv_norm, 1e-9), dv)
        self.vel = self.vel + dv + self.rng.normal(0, c["vel_noise"], self.vel.shape)
        in_downwash = self._apply_downwash()
        self.pos = self.pos + self.vel * dt
        self.t = self.t + dt
        self.steps += 1

        # --- reward
        tgt, _ = self.targets()
        dist = np.linalg.norm(tgt - self.pos, axis=-1)
        progress = (self.prev_dist - dist) / (V_REF * dt)
        self.prev_dist = dist

        diff = self.pos[:, None, :, :] - self.pos[:, :, None, :]
        pd = np.linalg.norm(diff, axis=-1)
        pd[:, np.arange(self.N), np.arange(self.N)] = np.inf
        min_nd = pd.min(-1)
        contact = pd < COLLISION_DIST
        near = pd < NEAR_MISS_DIST
        prox = np.clip((rw["safe_dist"] - min_nd) / (rw["safe_dist"] - COLLISION_DIST), 0, 1)

        reward = (
            rw["progress"] * progress
            - rw["distance"] * dist
            + rw["precision"] * np.exp(-((dist / rw["precision_sigma"]) ** 2))
            - rw["collision"] * contact.any(-1)
            - rw["proximity"] * prox
            - rw["smooth"] * np.sum((action - self.prev_action) ** 2, -1)
            - rw["boundary"] * violation
            - rw["intervention"] * intervention
            - rw["downwash"] * in_downwash
        )
        self.prev_action = action

        # --- episode statistics (events counted on onset, each pair once)
        s = self.stats
        s.ret += reward
        s.err_sum += dist
        in_tail = (self.steps >= 0.8 * self.ep_limit)[:, None]
        s.err_tail_sum += dist * in_tail
        s.tail_steps += in_tail[:, 0]
        s.collisions += np.triu(contact & ~self.contact, 1).sum((1, 2))
        s.near_misses += np.triu(near & ~self.near, 1).sum((1, 2))
        s.violation += violation
        s.intervention += intervention
        s.downwash += in_downwash
        self._min_sep = np.minimum(self._min_sep, min_nd.min(-1))
        self.contact, self.near = contact, near

        done = self.steps >= self.ep_limit
        infos, terminal_obs = [], None
        if done.any():
            terminal_obs = self.observe()
            for m in np.flatnonzero(done):
                infos.append(self._world_info(m, dist[m]))
                self._maybe_store_replay(m, infos[-1])
            self.reset_worlds(np.flatnonzero(done))
        return self.observe(), reward, done, terminal_obs, infos

    def _apply_downwash(self) -> np.ndarray:
        """Push drones down (and shake them) when they fly below another drone.

        A simple, uncalibrated stand-in for Crazyflie downwash; Preiss et al.
        (2017) handle the same effect by keeping drones inside z-elongated
        ellipsoids. Strength falls off linearly with horizontal offset and with
        vertical distance. Returns a (M, N) 0..1 exposure.
        """
        dw = self.cfg["downwash"]
        if not dw["enabled"]:
            return np.zeros((self.M, self.N))
        rel = self.pos[:, None, :, :] - self.pos[:, :, None, :]  # [m, i, j] = p_j - p_i
        dxy = np.linalg.norm(rel[..., :2], axis=-1)
        dz = rel[..., 2]  # > 0: j is above i
        k = (np.clip(1 - dxy / dw["radius"], 0, 1) * np.clip(1 - dz / dw["height"], 0, 1) * (dz > 0))
        k[:, np.arange(self.N), np.arange(self.N)] = 0.0
        exposure = np.clip(k.sum(-1), 0, 1)
        self.vel[..., 2] -= dw["accel"] * exposure * self.dt
        self.vel += self.rng.normal(0, 1, self.vel.shape) * (dw["noise"] * exposure)[..., None]
        return exposure

    def _maybe_store_replay(self, m: int, info: dict):
        rp = self.cfg["replay"]
        hard = info["collisions"] > 0 if rp["trigger"] == "collision" else info["safe_success"] < 1
        if (rp["prob"] <= 0 or self.fleet is not None or info["partial"]
                or info["replayed"] or not hard or self.ep_init[m] is None):
            return
        self.replay_buf.append(self.ep_init[m])
        if len(self.replay_buf) > int(rp["size"]):
            self.replay_buf.pop(0)

    def _world_info(self, m: int, final_dist: np.ndarray) -> dict:
        s, steps = self.stats, self.steps[m]
        kind = self.kind[m]
        tail = s.err_tail_sum[m] / max(s.tail_steps[m], 1)
        tol = self.cfg["success_tol"].get(kind, 0.1)
        return {
            "world": int(m),
            "kind": kind,
            "shape": self.shape[m],
            "partial": bool(s.partial[m]),
            "length": int(steps),
            "return_per_drone": s.ret[m].copy(),
            "episode_return": float(s.ret[m].mean()),
            "track_err": float((s.err_sum[m] / steps).mean()),
            "tail_err": float(tail.mean()),
            "final_err": float(final_dist.mean()),
            "success": float(tail.mean() < tol),
            # Point masses pass through each other, so arriving is not enough:
            # this is the headline metric (on target AND no collision all episode).
            "safe_success": float(tail.mean() < tol and s.collisions[m] == 0),
            "drone_success": float((tail < tol).mean()),
            "collisions": int(s.collisions[m]),
            "near_misses": int(s.near_misses[m]),
            "boundary_violation": float(s.violation[m].sum() * self.dt),
            "filter_intervention": float(s.intervention[m].mean() / steps),  # m/s per drone-step
            "downwash_exposure": float(s.downwash[m].mean() / steps),
            "min_separation": float(self._min_sep[m]),
            "replayed": bool(self.replayed[m]),
        }

    # ------------------------------------------------------------- observation
    def observe(self) -> np.ndarray:
        M, N, k = self.M, self.N, self.k
        pos_obs = self.pos + self.rng.normal(0, self.cfg["obs_pos_noise"], self.pos.shape)
        tgt, tgt_vel = self.targets()
        rel_t = np.clip(tgt - pos_obs, -2.5, 2.5)

        cons = np.concatenate([
            (self.max_speed / V_REF)[..., None],
            (self.box_lo - ARENA_CENTER) / ARENA_HALF,
            (self.box_hi - ARENA_CENTER) / ARENA_HALF,
        ], -1)

        # k nearest neighbours: relative position, relative velocity, valid flag
        rel_p = pos_obs[:, None, :, :] - pos_obs[:, :, None, :]  # [m, i, j] = p_j - p_i
        rel_v = self.vel[:, None, :, :] - self.vel[:, :, None, :]
        d = np.linalg.norm(rel_p, axis=-1)
        d[:, np.arange(N), np.arange(N)] = np.inf
        kk = min(k, N - 1)
        nb = np.zeros((M, N, k, 7))
        if kk > 0:
            idx = np.argsort(d, axis=-1)[..., :kk]
            nb[..., :kk, 0:3] = np.take_along_axis(rel_p, idx[..., None], axis=2)
            nb[..., :kk, 3:6] = np.take_along_axis(rel_v, idx[..., None], axis=2) / V_REF
            nb[..., :kk, 6] = 1.0

        obs = np.concatenate([
            (pos_obs - ARENA_CENTER) / ARENA_HALF,
            self.vel / V_REF,
            rel_t,
            tgt_vel / V_REF,
            cons,
            self.prev_action,
            nb.reshape(M, N, 7 * k),
        ], -1)
        return obs.astype(np.float32)
