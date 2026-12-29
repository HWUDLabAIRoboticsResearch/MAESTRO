from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from envs.swarm_vec_env import agent_spaces


def _worker(conn, env_cfg, seed, pybullet):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from envs.pybullet_swarm import PyBulletSwarmCore
    core = PyBulletSwarmCore(env_cfg, seed=seed, pybullet=pybullet)
    conn.send((core.N, core.obs_dim))
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(core.reset())
        elif cmd == "step":
            conn.send(core.step(arg))
        elif cmd == "curriculum":
            conn.send((core.set_curriculum(arg), len(core.replay_buf)))
        elif cmd == "set_cfg":
            node, key, val = arg
            core.cfg[node][key] = val
            conn.send(True)
        elif cmd == "close":
            core.close()
            conn.close()
            break


class _CoreProxy:

    def __init__(self, env):
        self.env = env
        self.replay_buf = []

    def set_curriculum(self, progress: float) -> dict:
        for c in self.env.conns:
            c.send(("curriculum", progress))
        out = [c.recv() for c in self.env.conns]
        self.replay_buf = [None] * int(sum(n for _, n in out))
        return out[0][0]


class PyBulletVecEnv(VecEnv):

    def __init__(self, env_cfg: dict, n_workers: int, seed: int | None = None, pybullet: dict | None = None):
        ctx = mp.get_context("forkserver")
        self.conns, self.procs = [], []
        base = 0 if seed is None else int(seed) * 1000
        for k in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, env_cfg, base + k, pybullet), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        dims = [c.recv() for c in self.conns]
        self.N, obs_dim = dims[0]
        self.M = n_workers
        self.core = _CoreProxy(self)
        obs_space, act_space = agent_spaces(obs_dim)
        super().__init__(self.M * self.N, obs_space, act_space)
        self._actions = None
        self._t0 = time.time()

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv().reshape(self.N, -1) for c in self.conns])

    def step_async(self, actions):
        self._actions = np.asarray(actions).reshape(self.M, 1, self.N, 3)
        for c, a in zip(self.conns, self._actions):
            c.send(("step", a))

    def step_wait(self):
        N = self.N
        obs, rew, done = [], [], []
        infos = [{} for _ in range(self.num_envs)]
        for m, c in enumerate(self.conns):
            o, r, d, term_obs, world_infos = c.recv()
            obs.append(o.reshape(N, -1))
            rew.append(np.asarray(r).reshape(N))
            done.append(np.repeat(np.asarray(d).reshape(-1)[:1], N))
            for wi in world_infos:
                for i in range(N):
                    infos[m * N + i] = {
                        "terminal_observation": term_obs[0, i],
                        "TimeLimit.truncated": True,
                        "episode": {"r": float(wi["return_per_drone"][i]), "l": wi["length"],
                                    "t": round(time.time() - self._t0, 6)},
                    }
                if not wi["partial"] and not wi["replayed"]:
                    infos[m * N]["swarm"] = {k: v for k, v in {**wi, "world": m}.items() if k != "return_per_drone"}
        return (np.concatenate(obs).astype(np.float32), np.concatenate(rew).astype(np.float32),
                np.concatenate(done), infos)

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs
