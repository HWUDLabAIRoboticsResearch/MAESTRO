from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from envs.arena import V_REF

ADAPTER_DEFAULTS = {"lead": 0.0, "track": 0.0, "speed": 1.0, "sep": 0.0, "sep_radius": 0.4, "gate": 0.0, "integral": 0.0}
ADAPTER_BOUNDS = {"lead": (0.0, 2.0), "track": (0.0, 2.0), "speed": (0.2, 1.5), "sep": (0.0, 6.0), "sep_radius": (0.2, 1.0), "gate": (0.0, 1.0),
                  "integral": (0.0, 3.0)}
CAPABILITY_TERMS = ("base", "b_speed", "b_lag")
FILTER_KEYS = ("gamma", "lookahead", "d_safe", "deadlock_bias")
INTEGRAL_RADIUS, INTEGRAL_LIMIT = 0.3, 0.2
REL_TARGET, TARGET_VEL, MAX_SPEED, NEIGHBOURS = slice(6, 9), slice(9, 12), 12, slice(22, None)


class CommandAdapter:

    def __init__(self, policy_fn, **params):
        unknown = set(params) - set(ADAPTER_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown adapter settings: {sorted(unknown)}")
        self.policy_fn = policy_fn
        self.p = {k: np.asarray(v, dtype=np.float64) for k, v in {**ADAPTER_DEFAULTS, **params}.items()}
        self.dt = 0.05
        self.acc = None

    def reset(self):
        self.acc = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        p = {k: v[:, None] if v.ndim == 1 else v for k, v in self.p.items()}
        ms = np.maximum(obs[:, MAX_SPEED] * V_REF, 1e-6)[:, None]
        a = p["speed"] * np.asarray(self.policy_fn(obs), dtype=np.float64)
        a = a + p["lead"] * obs[:, TARGET_VEL] * V_REF / ms + p["track"] * obs[:, REL_TARGET] / ms
        if np.any(p["integral"] > 0):
            rel = obs[:, REL_TARGET]
            if self.acc is None or self.acc.shape != rel.shape:
                self.acc = np.zeros_like(rel)
            near = np.linalg.norm(rel, axis=-1, keepdims=True) < INTEGRAL_RADIUS
            self.acc = np.clip(self.acc + np.where(near, rel * self.dt, 0.0), -INTEGRAL_LIMIT, INTEGRAL_LIMIT)
            a = a + p["integral"] * self.acc / ms
        if np.any(p["sep"] > 0):
            nb = obs[:, NEIGHBOURS].reshape(len(obs), -1, 7)
            rel, rel_v, valid = nb[..., :3], nb[..., 3:6], nb[..., 6] > 0
            d = np.linalg.norm(rel, axis=-1)
            w = np.where(valid & (d < p["sep_radius"]), (p["sep_radius"] - d) / p["sep_radius"], 0.0)
            closing = np.clip(-np.sum(rel * rel_v, -1) / np.maximum(d, 1e-6) * V_REF / ms, 0.0, 1.0)
            w = w * ((1.0 - p["gate"]) + p["gate"] * closing)
            a = a - p["sep"] * np.sum(w[..., None] * rel / np.maximum(d, 1e-6)[..., None], axis=1)
        return a.astype(np.float32)


LOAD_TYPES = ("normal", "heavy", "weak")
LOAD_SLOPE = 1.0 / 0.3


def drone_types(mass: np.ndarray, thrust: np.ndarray) -> np.ndarray:
    mass, thrust = np.asarray(mass, dtype=np.float64), np.asarray(thrust, dtype=np.float64)
    load = mass / thrust - 1.0
    return np.where(load < 0.05, "normal", np.where(mass - 1.0 >= 1.0 - thrust, "heavy", "weak"))


def per_capability(adapter: dict, mass: np.ndarray, thrust: np.ndarray) -> dict:
    if not any("." in k for k in adapter):
        return dict(adapter)
    mass, thrust = np.asarray(mass, dtype=np.float64), np.asarray(thrust, dtype=np.float64)
    n, load, types = len(mass), mass / thrust - 1.0, drone_types(mass, thrust)
    out = {k: np.full(n, float(adapter.get(k, v))) for k, v in ADAPTER_DEFAULTS.items()}
    for key, v in adapter.items():
        if "." not in key:
            continue
        a, b = key.split(".", 1)
        if a in LOAD_TYPES:
            out[b][types == a] = float(v)
        elif b == "base":
            out[a] = np.clip(float(v) + float(adapter.get(f"{a}.b_load", 0.0)) * load, *ADAPTER_BOUNDS[a])
        elif b != "b_load":
            raise ValueError(f"unknown adapter setting {key}")
    return out


def capability_features(fleet) -> dict:
    return {"b_speed": np.asarray(fleet.max_speed, dtype=np.float64) - 1.0,
            "b_lag": np.log(np.asarray(fleet.tau_scale) / np.asarray(fleet.accel_scale)) / np.log(20.0)}


def nearest_types(fleet, types: list[str]) -> list[str]:
    from robots.capabilities import load_profiles
    profiles = load_profiles()
    if fleet.profiles is not None and all(p in types for p in fleet.profiles):
        return list(fleet.profiles)
    f = capability_features(fleet)
    here = np.stack([f["b_speed"], f["b_lag"]], -1)
    ref = np.array([[profiles[t].max_speed - 1.0, np.log(profiles[t].tau_scale / profiles[t].accel_scale) / np.log(20.0)]
                    for t in types])
    return [types[i] for i in np.argmin(np.linalg.norm(here[:, None] - ref[None], axis=-1), axis=1)]


def per_drone(adapter: dict, fleet) -> dict:
    if not any("." in k for k in adapter):
        return dict(adapter)
    n = len(fleet.ids)
    out = {k: np.full(n, v) for k, v in ADAPTER_DEFAULTS.items()}
    split = [k.split(".", 1) for k in adapter]
    if all(b in CAPABILITY_TERMS for _, b in split):
        f = capability_features(fleet)
        for key in {a for a, _ in split}:
            v = np.full(n, float(adapter.get(f"{key}.base", ADAPTER_DEFAULTS[key])))
            for term in CAPABILITY_TERMS[1:]:
                v = v + float(adapter.get(f"{key}.{term}", 0.0)) * f[term]
            out[key] = np.clip(v, *ADAPTER_BOUNDS[key])
        return out
    types = sorted({a for a, _ in split})
    for i, t in enumerate(nearest_types(fleet, types)):
        for a, b in split:
            if a == t:
                out[b][i] = float(adapter[f"{a}.{b}"])
    return out


def load_settings(path: Path) -> dict:
    s = yaml.safe_load(Path(path).read_text()) or {}
    return {"adapter": dict(s.get("adapter") or {}), "filter": dict(s.get("filter") or {})}


def with_filter(env_cfg: dict, filter_settings: dict, enabled: bool | None = None) -> dict:
    unknown = set(filter_settings) - set(FILTER_KEYS)
    if unknown:
        raise ValueError(f"unknown filter settings: {sorted(unknown)}")
    cf = {**(env_cfg.get("collision_filter") or {}), **{k: float(v) for k, v in filter_settings.items()}}
    if enabled is not None:
        cf["enabled"] = enabled
    return {**env_cfg, "collision_filter": cf}
