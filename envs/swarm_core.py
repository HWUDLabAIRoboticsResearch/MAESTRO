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
    "progress": 1.0,
    "distance": 0.5,
    "precision": 0.5,
    "precision_sigma": 0.08,
    "collision": 2.0,
    "proximity": 0.5,
    "safe_dist": 0.35,
    "smooth": 0.05,
    "boundary": 0.5,
    "intervention": 0.5,
    "downwash": 0.0,
}

DOWNWASH_DEFAULTS = {
    "enabled": False,
    "radius": 0.15,
    "height": 0.50,
    "accel": 2.0,
    "noise": 0.05,
}

REPLAY_DEFAULTS = {"prob": 0.0, "size": 256, "trigger": "failure"}

DEFAULT_ENV = {
    "n_drones": 10,
    "dt": 0.1,
    "episode_seconds": 20.0,
    "k_neighbours": 4,
    "tau_range": [0.15, 0.35],
    "accel_max": 3.0,
    "vel_noise": 0.02,
    "obs_pos_noise": 0.005,
    "start_min_spacing": 0.35,
    "constraint_randomization": True,
    "p_heterogeneous": 0.6,
    "tasks": {"formation": 0.4, "figure8": 0.3, "swap": 0.3},
    "shapes": None,
    "swap_variants": None,
    "formation_spacing": 0.35,
    "figure8_speed": [0.15, 0.6],
    "figure8_spacing": 0.30,
    "success_tol": {"formation": 0.10, "figure8": 0.15, "swap": 0.10},
    "swap_active": None,
    "collision_filter": COLLISION_FILTER_DEFAULTS,
    "downwash": DOWNWASH_DEFAULTS,
    "replay": REPLAY_DEFAULTS,
    "curriculum": None,
    "reward": DEFAULT_REWARD,
}

_NESTED = {"reward": DEFAULT_REWARD, "collision_filter": COLLISION_FILTER_DEFAULTS,
           "downwash": DOWNWASH_DEFAULTS, "replay": REPLAY_DEFAULTS}


def build_observation(pos, vel, tgt, tgt_vel, max_speed, box_lo, box_hi, prev_action, k: int) -> np.ndarray:
    pos, vel = np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64)
    M, N = pos.shape[0], pos.shape[1]
    rel_t = np.clip(tgt - pos, -2.5, 2.5)
    cons = np.concatenate([
        (max_speed / V_REF)[..., None],
        (box_lo - ARENA_CENTER) / ARENA_HALF,
        (box_hi - ARENA_CENTER) / ARENA_HALF,
    ], -1)
    rel_p = pos[:, None, :, :] - pos[:, :, None, :]
    rel_v = vel[:, None, :, :] - vel[:, :, None, :]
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
        (pos - ARENA_CENTER) / ARENA_HALF,
        vel / V_REF,
        rel_t,
        tgt_vel / V_REF,
        cons,
        prev_action,
        nb.reshape(M, N, 7 * k),
    ], -1)
    return obs.astype(np.float32)


def merge_env_config(cfg: dict | None) -> dict:
    cfg = cfg or {}
    out = {**DEFAULT_ENV, **cfg}
    for key, defaults in _NESTED.items():
        out[key] = {**defaults, **(cfg.get(key) or {})}
    return out


def predicted_conflict(pos: np.ndarray, vel: np.ndarray, horizon: float, d_safe: float, z_scale: float) -> np.ndarray:
    w = np.array([1.0, 1.0, 1.0 / z_scale ** 2])
    dp = pos[..., :, None, :] - pos[..., None, :, :]
    dv = vel[..., :, None, :] - vel[..., None, :, :]
    t = np.clip(-np.sum(dp * dv * w, -1) / np.maximum(np.sum(dv ** 2 * w, -1), 1e-9), 0.0, horizon)
    d2 = np.sum((dp + dv * t[..., None]) ** 2 * w, -1)
    n = pos.shape[-2]
    d2[..., np.arange(n), np.arange(n)] = np.inf
    return (d2 < d_safe ** 2).any(-1)


def schedule_value(points, progress: float):
    xs = [float(p[0]) for p in points]
    vs = [p[1] for p in points]
    if not all(isinstance(v, (int, float)) for v in vs):
        return vs[max(i for i, x in enumerate(xs) if x <= progress)] if progress >= xs[0] else vs[0]
    v = float(np.interp(progress, xs, [float(v) for v in vs]))
    return int(round(v)) if all(isinstance(v, int) for v in vs) else v


@dataclass
class WorldStats:

    ret: np.ndarray
    err_sum: np.ndarray
    err_tail_sum: np.ndarray
    tail_steps: np.ndarray
    collisions: np.ndarray
    near_misses: np.ndarray
    violation: np.ndarray
    partial: np.ndarray = field(default=None)
    intervention: np.ndarray = field(default=None)
    downwash: np.ndarray = field(default=None)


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
        self.tau_scale = np.ones((M, N))
        self.accel_scale = np.ones((M, N))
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
        self.replay_buf: list[dict] = []
        self.replayed = np.zeros(M, dtype=bool)
        self.filter_off = np.zeros(M, dtype=bool)
        self.pre_step = None
        self.pre_filter_off = self.filter_off.copy()
        self.ep_init: list[dict | None] = [None] * M
        self.progress = 0.0
        self._min_sep = np.full(M, np.inf)
        self._unsettled = np.zeros(M)

    def set_curriculum(self, progress: float) -> dict:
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

    def reset(self) -> np.ndarray:
        self.reset_worlds(np.arange(self.M), first=True)
        return self.observe()

    def reset_worlds(self, worlds, first: bool = False, task_kind: str | None = None,
                     shape: str | None = None):
        c = self.cfg
        off_prob = float(c["collision_filter"].get("off_prob", 0.0))
        for m in np.atleast_1d(worlds):
            self.filter_off[m] = self.fleet is None and off_prob > 0 and self.rng.random() < off_prob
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
            if self.fleet is not None:
                self.tau_scale[m], self.accel_scale[m] = self.fleet.tau_scale, self.fleet.accel_scale
            else:
                self.tau_scale[m], self.accel_scale[m] = 1.0, 1.0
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
            if tp.start is not None:
                self.pos[m] = tp.start
            self.base[m], self.amp[m], self.omega[m] = tp.base, tp.amp, tp.omega
            self.phase[m], self.rot[m], self.kind[m], self.shape[m] = tp.phase, tp.rot, tp.kind, tp.shape
            self.ep_init[m] = self._snapshot(m)
            self._reset_episode(m, first)
        tgt, _ = self.targets()
        self.prev_dist[worlds] = np.linalg.norm(tgt[worlds] - self.pos[worlds], axis=-1)

    _SNAP = ("max_speed", "box_lo", "box_hi", "pos", "tau", "tau_scale", "accel_scale", "base", "amp", "omega", "phase",
             "rot", "kind", "shape")

    def _snapshot(self, m: int) -> dict:
        snap = {}
        for k in self._SNAP:
            v = getattr(self, k)[m]
            snap[k] = v.copy() if isinstance(v, np.ndarray) else v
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
        partial = first and self.desync and self.M > 1
        self.ep_limit[m] = self.rng.integers(self.max_steps // 4, self.max_steps) if partial else self.max_steps
        s = self.stats
        s.ret[m] = s.err_sum[m] = s.err_tail_sum[m] = s.violation[m] = 0.0
        s.intervention[m] = s.downwash[m] = 0.0
        s.tail_steps[m] = s.collisions[m] = s.near_misses[m] = 0
        s.partial[m] = partial
        self.contact[m] = self.near[m] = False
        self._min_sep[m] = np.inf
        self._unsettled[m] = 0.0

    def _sample_starts(self, lo, hi, tries: int = 4000) -> np.ndarray:
        spacing = self.cfg["start_min_spacing"]
        pts = np.zeros((self.N, 3))
        for i in range(self.N):
            for _ in range(tries):
                q = self.rng.uniform(lo[i] + 0.1, hi[i] - 0.1)
                if i == 0 or np.min(np.linalg.norm(pts[:i] - q, axis=-1)) >= spacing:
                    break
            pts[i] = q
        return pts

    def targets(self):
        return evaluate_targets(self.base, self.amp, self.omega, self.phase, self.rot,
                                self.t, self.box_lo, self.box_hi)

    def step(self, action: np.ndarray):
        c, rw, dt = self.cfg, self.rw, self.dt
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.M, self.N, 3), -1, 1)
        self.pre_step = (self.pos.copy(), self.vel.copy(), self.max_speed.copy(),
                         self.box_lo.copy(), self.box_hi.copy())
        self.pre_filter_off = self.filter_off.copy()

        v_cmd = scale_action(action, self.max_speed)
        v_safe, violation = safety_filter(self.pos, v_cmd, self.box_lo, self.box_hi, self.max_speed, dt)
        cf = c["collision_filter"]
        if cf["enabled"]:
            v_col, _ = collision_filter(self.pos, v_cmd, self.box_lo, self.box_hi, self.max_speed,
                                        dt, vel=self.vel, **{k: v for k, v in cf.items() if k not in ("enabled", "off_prob", "shield_eps", "shield_horizon")})
            if self.filter_off.any():
                v_col = np.where(self.filter_off[:, None, None], v_safe, v_col)
            intervention = np.linalg.norm(v_col - v_safe, axis=-1)
            v_safe = v_col
        else:
            intervention = np.zeros((self.M, self.N))

        in_downwash = self._integrate(v_safe)
        self.t = self.t + dt
        self.steps += 1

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
        tol = np.array([self.cfg["success_tol"].get(k, 0.1) for k in self.kind])
        self._unsettled = np.where(dist.max(-1) >= tol, self.steps * self.dt, self._unsettled)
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

    def shield_label(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.shield_label_at(action, *self.pre_step)

    def near_collision_states(self, rng: np.random.Generator, d_range=(0.15, 0.4)) -> tuple:
        pos, vel = self.pos.copy(), self.vel.copy()
        M, N = self.M, self.N
        w = np.arange(M)
        i = rng.integers(0, N, M)
        d = np.linalg.norm(pos - pos[w, i][:, None], axis=-1)
        d[w, i] = np.inf
        j = np.argmin(d, axis=1)
        u = rng.normal(size=(M, 3))
        u[:, 2] *= 0.3
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9)
        pos[w, i] = pos[w, j] + u * rng.uniform(*d_range, M)[:, None]
        pos = np.clip(pos, self.box_lo, self.box_hi)
        speed_i = self.max_speed[w, i] * rng.uniform(0.3, 1.0, M)
        speed_j = self.max_speed[w, j] * rng.uniform(0.0, 1.0, M)
        vel[w, i] = -u * speed_i[:, None]
        vel[w, j] = u * speed_j[:, None]
        tgt, tgt_vel = self.targets()
        obs = build_observation(pos, vel, tgt, tgt_vel, self.max_speed, self.box_lo, self.box_hi, self.prev_action, self.k)
        return obs, (pos, vel, self.max_speed.copy(), self.box_lo.copy(), self.box_hi.copy())

    def shield_label_at(self, action, pos, vel, max_speed, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        cf = self.cfg["collision_filter"]
        raw = np.asarray(action, dtype=np.float64).reshape(self.M, self.N, 3)
        v = scale_action(raw, max_speed)
        v_box, _ = safety_filter(pos, v, lo, hi, max_speed, self.dt)
        v_col, _ = collision_filter(pos, v, lo, hi, max_speed, self.dt, vel=vel,
                                    **{**{k: x for k, x in cf.items() if k not in ("enabled", "off_prob", "shield_eps", "shield_horizon")},
                                       "deadlock_bias": 0.0})
        correction = v_col - v_box
        mask = np.linalg.norm(correction, axis=-1) > float(cf.get("shield_eps", 0.01))
        horizon = float(cf.get("shield_horizon", 0.0))
        if horizon > 0:
            geo = {**COLLISION_FILTER_DEFAULTS, **cf}
            mask &= predicted_conflict(pos, v, horizon, float(geo["d_safe"]), float(geo["z_scale"]))
        label = np.where(mask[..., None], v_col / np.maximum(max_speed, 1e-6)[..., None], raw)
        return label, mask

    def _integrate(self, v_safe: np.ndarray) -> np.ndarray:
        c, dt = self.cfg, self.dt
        alpha = (1.0 - np.exp(-dt / (self.tau[:, None] * self.tau_scale)))[..., None]
        dv = alpha * (v_safe - self.vel)
        dv_norm = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv_max = c["accel_max"] * dt * self.accel_scale[..., None]
        dv = np.where(dv_norm > dv_max, dv * dv_max / np.maximum(dv_norm, 1e-9), dv)
        self.vel = self.vel + dv + self.rng.normal(0, c["vel_noise"], self.vel.shape)
        in_downwash = self._apply_downwash()
        self.pos = self.pos + self.vel * dt
        return in_downwash

    def _apply_downwash(self) -> np.ndarray:
        dw = self.cfg["downwash"]
        if not dw["enabled"]:
            return np.zeros((self.M, self.N))
        rel = self.pos[:, None, :, :] - self.pos[:, :, None, :]
        dxy = np.linalg.norm(rel[..., :2], axis=-1)
        dz = rel[..., 2]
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
            "safe_success": float(tail.mean() < tol and s.collisions[m] == 0),
            "drone_success": float((tail < tol).mean()),
            "collisions": int(s.collisions[m]),
            "near_misses": int(s.near_misses[m]),
            "boundary_violation": float(s.violation[m].sum() * self.dt),
            "filter_intervention": float(s.intervention[m].mean() / steps),
            "downwash_exposure": float(s.downwash[m].mean() / steps),
            "min_separation": float(self._min_sep[m]),
            "settle_time": float(self._unsettled[m]),
            "replayed": bool(self.replayed[m]),
            "filter_off": bool(self.filter_off[m]),
        }

    def observe(self) -> np.ndarray:
        pos_obs = self.pos + self.rng.normal(0, self.cfg["obs_pos_noise"], self.pos.shape)
        tgt, tgt_vel = self.targets()
        return build_observation(pos_obs, self.vel, tgt, tgt_vel, self.max_speed,
                                 self.box_lo, self.box_hi, self.prev_action, self.k)
