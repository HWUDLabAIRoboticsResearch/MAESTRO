"""Stable-Baselines3 adapter: every drone in every world is one "env" slot.

This is parameter sharing: SB3 sees M*N independent agents with the same
observation/action space and trains one policy for all of them. Each agent's
observation is local, so at deployment the same policy runs per Crazyflie.
"""
from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from envs.swarm_core import SwarmCore


def agent_spaces(obs_dim: int) -> tuple[gym.spaces.Box, gym.spaces.Box]:
    obs = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
    act = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    return obs, act


class SwarmVecEnv(VecEnv):
    def __init__(self, env_cfg: dict, n_worlds: int, seed: int | None = None, fleet=None):
        self.core = SwarmCore(env_cfg, n_worlds, seed=seed, fleet=fleet)
        self.M, self.N = self.core.M, self.core.N
        obs_space, act_space = agent_spaces(self.core.obs_dim)
        super().__init__(self.M * self.N, obs_space, act_space)
        self._actions = None
        self._t0 = time.time()

    # SB3 API ---------------------------------------------------------------
    def reset(self):
        return self.core.reset().reshape(self.num_envs, -1)

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        M, N = self.M, self.N
        obs, rew, done, term_obs, world_infos = self.core.step(self._actions.reshape(M, N, 3))
        infos = [{} for _ in range(self.num_envs)]
        for wi in world_infos:
            m = wi["world"]
            for i in range(N):
                j = m * N + i
                infos[j] = {
                    "terminal_observation": term_obs[m, i],
                    "TimeLimit.truncated": True,  # time limit, so PPO bootstraps the value
                    "episode": {"r": float(wi["return_per_drone"][i]), "l": wi["length"],
                                "t": round(time.time() - self._t0, 6)},
                }
            # Replayed (collision) episodes are harder than average; keep them out of the curves.
            if not wi["partial"] and not wi["replayed"]:
                infos[m * N]["swarm"] = {k: v for k, v in wi.items() if k != "return_per_drone"}
        dones = np.repeat(done, N)
        return obs.reshape(self.num_envs, -1), rew.reshape(-1).astype(np.float32), dones, infos

    def close(self):
        pass

    def seed(self, seed=None):
        self.core.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.core, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.core, method_name)(*args, **kwargs)] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def _get_indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return indices
