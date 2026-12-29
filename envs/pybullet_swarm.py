from __future__ import annotations

import os

import numpy as np

from envs.swarm_core import SwarmCore
from envs.swarm_env import SwarmEnv
from envs.swarm_vec_env import agent_spaces
from robots.capabilities import FleetConstraints

PYBULLET_DEFAULTS = {
    "physics": "pyb_drag",
    "pyb_freq": 500,
    "ctrl_freq": 100,
    "gui": False,
    "crash_tilt_deg": 80.0,
    "cmd_delay_steps": [0, 0],
}


class PyBulletSwarmCore(SwarmCore):
    def __init__(self, cfg: dict | None, seed: int | None = None, fleet: FleetConstraints | None = None,
                 pybullet: dict | None = None):
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
        import pybullet as p
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        super().__init__(cfg, n_worlds=1, seed=seed, fleet=fleet, desync=False)
        self.pb = {**PYBULLET_DEFAULTS, **(pybullet or {})}
        self.p = p
        ctrl_per_step = self.pb["ctrl_freq"] * self.dt
        if abs(ctrl_per_step - round(ctrl_per_step)) > 1e-9:
            raise ValueError(f"ctrl_freq {self.pb['ctrl_freq']} must be a multiple of 1/dt = {1 / self.dt:g}")
        self.ticks = int(round(ctrl_per_step))
        init = np.column_stack([np.linspace(-0.8, 0.8, self.N), np.zeros(self.N), np.full(self.N, 0.6)])
        self.aviary = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=self.N, initial_xyzs=init,
                                 physics=Physics(self.pb["physics"]), pyb_freq=self.pb["pyb_freq"],
                                 ctrl_freq=self.pb["ctrl_freq"], gui=self.pb["gui"], user_debug_gui=False)
        self.aviary.reset()
        self.pid = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(self.N)]
        self.crashed = np.zeros(self.N, dtype=bool)
        self.cmd_queue = []
        self._place_drones()

    def _place_drones(self):
        a, p = self.aviary, self.p
        q0 = p.getQuaternionFromEuler([0, 0, 0])
        for i, body in enumerate(a.DRONE_IDS):
            p.resetBasePositionAndOrientation(int(body), self.pos[0, i].tolist(), q0, physicsClientId=a.CLIENT)
            p.resetBaseVelocity(int(body), [0, 0, 0], [0, 0, 0], physicsClientId=a.CLIENT)
            self.pid[i].reset()
        a.last_clipped_action = np.tile(a.HOVER_RPM, (self.N, 4)).astype(float)
        a._updateAndStoreKinematicInformation()
        self.crashed[:] = False
        lo, hi = self.pb["cmd_delay_steps"]
        self.cmd_queue = [np.zeros((1, self.N, 3))] * int(self.rng.integers(lo, hi + 1))

    def _reset_episode(self, m: int, first: bool):
        super()._reset_episode(m, first)
        if hasattr(self, "aviary"):
            self._place_drones()

    def _integrate(self, v_safe: np.ndarray) -> np.ndarray:
        a = self.aviary
        if self.cmd_queue:
            self.cmd_queue.append(np.array(v_safe, dtype=np.float64))
            v_safe = self.cmd_queue.pop(0)
        exposure = self._downwash_exposure()
        tilt_max = np.deg2rad(self.pb["crash_tilt_deg"])
        for _ in range(self.ticks):
            rpm = np.zeros((self.N, 4))
            for i in range(self.N):
                rpm[i], _, _ = self.pid[i].computeControl(
                    control_timestep=a.CTRL_TIMESTEP, cur_pos=a.pos[i], cur_quat=a.quat[i],
                    cur_vel=a.vel[i], cur_ang_vel=a.ang_v[i], target_pos=a.pos[i],
                    target_rpy=np.array([0.0, 0.0, a.rpy[i, 2]]), target_vel=v_safe[0, i])
            a.step(rpm)
            self.crashed |= (np.abs(a.rpy[:, :2]) > tilt_max).any(-1) | (a.pos[:, 2] < 0.05)
        self.pos[0], self.vel[0] = a.pos, a.vel
        return exposure

    def _downwash_exposure(self) -> np.ndarray:
        vel = self.vel.copy()
        state = self.rng.bit_generator.state
        on = self.cfg["downwash"]["enabled"]
        self.cfg["downwash"]["enabled"] = True
        exposure = self._apply_downwash()
        self.cfg["downwash"]["enabled"] = on
        self.vel, self.rng.bit_generator.state = vel, state
        return exposure

    def _world_info(self, m: int, final_dist: np.ndarray) -> dict:
        info = super()._world_info(m, final_dist)
        info["crashed"] = int(self.crashed.sum())
        return info

    def close(self):
        self.aviary.close()


class PyBulletSwarmEnv(SwarmEnv):

    def __init__(self, env_cfg: dict | None = None, fleet: FleetConstraints | None = None,
                 seed: int | None = None, pybullet: dict | None = None):
        self.core = PyBulletSwarmCore(env_cfg, seed=seed, fleet=fleet, pybullet=pybullet)
        self.n_drones = self.core.N
        self.observation_space, self.action_space = agent_spaces(self.core.obs_dim)
        self.ids = fleet.ids if fleet is not None else [f"cf{i + 1:02d}" for i in range(self.n_drones)]

    def close(self):
        self.core.close()
