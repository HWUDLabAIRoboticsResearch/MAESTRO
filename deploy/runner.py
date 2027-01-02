from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from controllers.velocity_controller import COLLISION_FILTER_DEFAULTS, collision_filter, safety_filter, scale_action
from deploy.policy import load_policy
from deploy.task import Targets, resolve
from envs.arena import ARENA_CENTER, ARENA_HALF, ARENA_HI, ARENA_LO
from envs.swarm_core import build_observation
from policies.adapter import CommandAdapter, FILTER_KEYS, load_settings, per_capability
from robots.capabilities import load_profiles

RUNTIME_FILTER_KEYS = tuple(k for k in COLLISION_FILTER_DEFAULTS if k != "enabled")


@dataclass
class Fleet:

    names: list[str]
    profiles: list[str]
    max_speed: np.ndarray
    box_lo: np.ndarray
    box_hi: np.ndarray

    @classmethod
    def from_profiles(cls, assignment: dict[str, str], speed_limit: float | None = None) -> "Fleet":
        profiles = load_profiles()
        unknown = sorted(set(assignment.values()) - set(profiles))
        if unknown:
            raise ValueError(f"unknown robot profiles {unknown}; known: {sorted(profiles)}")
        names = list(assignment)
        boxes = [profiles[assignment[n]].box() for n in names]
        ms = np.array([profiles[assignment[n]].max_speed for n in names], dtype=np.float64)
        if speed_limit is not None:
            ms = np.minimum(ms, float(speed_limit))
        return cls(names, [assignment[n] for n in names], ms,
                   np.stack([b[0] for b in boxes]), np.stack([b[1] for b in boxes]))

    def subset(self, names: list[str]) -> "Fleet":
        idx = [self.names.index(n) for n in names]
        return Fleet(list(names), [self.profiles[i] for i in idx], self.max_speed[idx], self.box_lo[idx], self.box_hi[idx])

    def describe(self) -> list[dict]:
        return [{"name": n, "profile": p, "max_speed": round(float(s), 2),
                 "box_lo": np.round(lo, 2).tolist(), "box_hi": np.round(hi, 2).tolist()}
                for n, p, s, lo, hi in zip(self.names, self.profiles, self.max_speed, self.box_lo, self.box_hi)]


class SwarmRunner:

    def __init__(self, policy_dir: str | Path, fleet: Fleet, adapter: str | Path | dict | None = None,
                 filter_enabled: bool | None = None, window: bool = False, mass=None, thrust=None):
        self.policy = load_policy(policy_dir)
        self.window = window
        self.fleet = fleet
        self.dt = self.policy.dt
        self.k = self.policy.k
        settings = {"adapter": {}, "filter": {}}
        if isinstance(adapter, dict):
            settings = {"adapter": dict(adapter.get("adapter") or {}), "filter": dict(adapter.get("filter") or {})}
        elif adapter is not None:
            settings = load_settings(Path(adapter))
        bad = set(settings["filter"]) - set(FILTER_KEYS)
        if bad:
            raise ValueError(f"unknown filter settings {sorted(bad)}")
        cf = {**COLLISION_FILTER_DEFAULTS, **self.policy.collision_filter, **settings["filter"]}
        if filter_enabled is not None:
            cf["enabled"] = bool(filter_enabled)
        self.filter = cf
        self.adapter_settings = settings
        ones = np.ones(len(fleet.names))
        adapter_values = per_capability(settings["adapter"], ones if mass is None else mass, ones if thrust is None else thrust)
        self.act = CommandAdapter(self.policy, **adapter_values) if adapter_values else self.policy
        if isinstance(self.act, CommandAdapter):
            self.act.dt = self.dt
        self.targets: Targets | None = None
        self.t0 = 0.0
        self.prev_action = np.zeros((len(fleet.names), 3))
        self.speed_scale = 1.0

    @property
    def n(self) -> int:
        return len(self.fleet.names)

    def set_task(self, task: dict, pos: np.ndarray, t: float) -> Targets:
        f = self.fleet
        self.targets = resolve(task, f.names, pos, f.max_speed, f.box_lo, f.box_hi)
        self.speed_scale = float(task.get("speed") or 1.0)
        self.t0 = float(t)
        if isinstance(self.act, CommandAdapter):
            self.act.reset()
        return self.targets

    def max_speed(self) -> np.ndarray:
        return self.fleet.max_speed * self.speed_scale

    def windowed(self, obs: np.ndarray, pos: np.ndarray) -> np.ndarray:
        f = self.fleet
        off = np.zeros_like(pos)
        lo = np.minimum(f.box_lo[:, :2] - ARENA_LO[:2], 0.0)
        hi = np.maximum(f.box_hi[:, :2] - ARENA_HI[:2], 0.0)
        off[:, :2] = np.clip(pos[:, :2] - ARENA_CENTER[:2], lo, hi)
        obs = obs.copy()
        obs[:, 0:3] = (pos - off - ARENA_CENTER) / ARENA_HALF
        obs[:, 13:16] = (np.clip(f.box_lo - off, ARENA_LO, ARENA_HI) - ARENA_CENTER) / ARENA_HALF
        obs[:, 16:19] = (np.clip(f.box_hi - off, ARENA_LO, ARENA_HI) - ARENA_CENTER) / ARENA_HALF
        return obs

    def step(self, pos: np.ndarray, vel: np.ndarray, t: float) -> tuple[np.ndarray, dict]:
        if self.targets is None:
            raise RuntimeError("set a task first")
        f = self.fleet
        pos = np.asarray(pos, dtype=np.float64).reshape(self.n, 3)
        vel = np.asarray(vel, dtype=np.float64).reshape(self.n, 3)
        ms = self.max_speed()
        tgt, tgt_vel = self.targets.at(t - self.t0, f.box_lo, f.box_hi)
        obs = build_observation(pos[None], vel[None], tgt[None], tgt_vel[None], ms[None],
                                f.box_lo[None], f.box_hi[None], self.prev_action[None], self.k)[0]
        if self.window:
            obs = self.windowed(obs, pos)
        action = np.clip(np.asarray(self.act(obs), dtype=np.float64).reshape(self.n, 3), -1.0, 1.0)
        self.prev_action = action
        v_cmd = scale_action(action, ms)
        v_safe, _ = safety_filter(pos, v_cmd, f.box_lo, f.box_hi, ms, self.dt)
        intervention = np.zeros(self.n)
        if self.filter["enabled"]:
            v_col, _ = collision_filter(pos, v_cmd, f.box_lo, f.box_hi, ms, self.dt, vel=vel,
                                        **{k: self.filter[k] for k in RUNTIME_FILTER_KEYS})
            intervention = np.linalg.norm(v_col - v_safe, axis=-1)
            v_safe = v_col
        dist = np.linalg.norm(tgt - pos, axis=-1)
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        d[np.arange(self.n), np.arange(self.n)] = np.inf
        info = {"obs": obs, "action": action, "target": tgt, "dist": dist, "intervention": intervention,
                "min_separation": float(d.min()) if self.n > 1 else float("inf"),
                "reached": bool(np.all(dist < self.targets.tol))}
        return v_safe, info


def load_fleet_file(path: str | Path) -> dict[str, str]:
    raw = yaml.safe_load(Path(path).read_text())
    drones = raw.get("drones", raw)
    if isinstance(drones, dict):
        return {k: (v["profile"] if isinstance(v, dict) else v) for k, v in drones.items()}
    return {d["id"]: d["profile"] for d in drones}
