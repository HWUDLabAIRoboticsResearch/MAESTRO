from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from envs.arena import V_REF

ADAPTER_DEFAULTS = {"lead": 0.0, "track": 0.0, "speed": 1.0, "sep": 0.0, "sep_radius": 0.4}
FILTER_KEYS = ("gamma", "lookahead", "d_safe", "deadlock_bias")
REL_TARGET, TARGET_VEL, MAX_SPEED, NEIGHBOURS = slice(6, 9), slice(9, 12), 12, slice(22, None)


class CommandAdapter:

    def __init__(self, policy_fn, **params):
        unknown = set(params) - set(ADAPTER_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown adapter settings: {sorted(unknown)}")
        self.policy_fn = policy_fn
        self.p = {k: float(v) for k, v in {**ADAPTER_DEFAULTS, **params}.items()}

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        p = self.p
        ms = np.maximum(obs[:, MAX_SPEED] * V_REF, 1e-6)[:, None]
        a = p["speed"] * np.asarray(self.policy_fn(obs), dtype=np.float64)
        a = a + p["lead"] * obs[:, TARGET_VEL] * V_REF / ms + p["track"] * obs[:, REL_TARGET] / ms
        if p["sep"] > 0:
            nb = obs[:, NEIGHBOURS].reshape(len(obs), -1, 7)
            rel, valid = nb[..., :3], nb[..., 6] > 0
            d = np.linalg.norm(rel, axis=-1)
            w = np.where(valid & (d < p["sep_radius"]), (p["sep_radius"] - d) / p["sep_radius"], 0.0)
            a = a - p["sep"] * np.sum(w[..., None] * rel / np.maximum(d, 1e-6)[..., None], axis=1)
        return a.astype(np.float32)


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
