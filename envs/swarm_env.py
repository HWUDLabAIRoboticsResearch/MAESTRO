"""Single-world multi-agent environment (Gymnasium conventions, per-agent spaces).

Used for evaluation, trajectory recording and, later, as the reference for the
hardware runner: `obs` is (N, obs_dim), `action` is (N, 3), rewards are (N,).
"""
from __future__ import annotations

import numpy as np

from envs.swarm_core import SwarmCore
from envs.swarm_vec_env import agent_spaces
from robots.capabilities import FleetConstraints


class SwarmEnv:
    metadata = {"render_modes": []}

    def __init__(self, env_cfg: dict | None = None, fleet: FleetConstraints | None = None,
                 seed: int | None = None):
        self.core = SwarmCore(env_cfg, n_worlds=1, seed=seed, fleet=fleet, desync=False)
        self.n_drones = self.core.N
        self.observation_space, self.action_space = agent_spaces(self.core.obs_dim)
        self.ids = fleet.ids if fleet is not None else [f"cf{i + 1:02d}" for i in range(self.n_drones)]

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
        options = options or {}
        self.core.reset_worlds([0], task_kind=options.get("task"), shape=options.get("shape"))
        return self.core.observe()[0], self._info()

    def step(self, action: np.ndarray):
        # Snapshot before stepping: the core auto-resets a finished world.
        obs, rew, done, term_obs, infos = self.core.step(np.asarray(action)[None])
        if done[0]:
            # The world has already been re-sampled, so only episode stats are valid here.
            return term_obs[0], rew[0], False, True, {"episode": infos[0]}
        return obs[0], rew[0], False, False, self._info()

    def _info(self) -> dict:
        c = self.core
        tgt, _ = c.targets()
        return {"pos": c.pos[0].copy(), "vel": c.vel[0].copy(), "target": tgt[0].copy(),
                "t": float(c.t[0]), "kind": c.kind[0], "shape": c.shape[0]}

    def constraints(self) -> dict:
        c = self.core
        return {"max_speed": c.max_speed[0].copy(), "box_lo": c.box_lo[0].copy(),
                "box_hi": c.box_hi[0].copy()}


def rollout(env: SwarmEnv, policy_fn, task: str | None = None, shape: str | None = None,
            seed: int | None = None) -> dict:
    """Run one episode and return the full trajectory plus episode metrics.

    policy_fn: obs (N, D) -> action (N, 3).
    """
    obs, info = env.reset(seed=seed, options={"task": task, "shape": shape})
    cons = env.constraints()
    pos, tgt, t = [info["pos"]], [info["target"]], [info["t"]]
    kind, shp = info["kind"], info["shape"]
    while True:
        obs, _, _, truncated, info = env.step(policy_fn(obs))
        if truncated:
            ep = info["episode"]
            break
        pos.append(info["pos"]); tgt.append(info["target"]); t.append(info["t"])
    return {
        "pos": np.array(pos), "target": np.array(tgt), "t": np.array(t),
        "kind": kind, "shape": shp, "ids": env.ids, **cons,
        "metrics": {k: v for k, v in ep.items() if k not in ("return_per_drone", "world")},
    }
