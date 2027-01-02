from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deploy.runner import Fleet, SwarmRunner, load_fleet_file
from envs.arena import COLLISION_DIST

DEFAULT_POLICY = "policies/checkpoints/2026-12-24_183858_ppo_swarm_safe_s0"


class Plant:

    def __init__(self, pos: np.ndarray, dt: float, seed: int = 0, tau: float = 0.25, accel_max: float = 3.0,
                 vel_noise: float = 0.02, pose_noise: float = 0.005, delay_steps: int = 1, vel_smoothing: float = 0.5):
        self.rng = np.random.default_rng(seed)
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros_like(self.pos)
        self.dt, self.tau, self.accel_max = dt, tau, accel_max
        self.vel_noise, self.pose_noise = vel_noise, pose_noise
        self.queue = [np.zeros_like(self.pos)] * delay_steps
        self.vel_est = np.zeros_like(self.pos)
        self.last_meas = self.measure_pos()
        self.vel_smoothing = vel_smoothing

    def measure_pos(self) -> np.ndarray:
        return self.pos + self.rng.normal(0, self.pose_noise, self.pos.shape)

    def sense(self) -> tuple[np.ndarray, np.ndarray]:
        meas = self.measure_pos()
        raw = (meas - self.last_meas) / self.dt
        self.vel_est = self.vel_smoothing * self.vel_est + (1 - self.vel_smoothing) * raw
        self.last_meas = meas
        return meas, self.vel_est

    def apply(self, v_cmd: np.ndarray):
        self.queue.append(np.asarray(v_cmd, dtype=np.float64))
        v = self.queue.pop(0)
        dv = (1.0 - np.exp(-self.dt / self.tau)) * (v - self.vel)
        n = np.linalg.norm(dv, axis=-1, keepdims=True)
        cap = self.accel_max * self.dt
        dv = np.where(n > cap, dv * cap / np.maximum(n, 1e-9), dv)
        self.vel = self.vel + dv + self.rng.normal(0, self.vel_noise, self.vel.shape)
        self.pos = self.pos + self.vel * self.dt


class CrazyfliePlant:

    def __init__(self, pos: np.ndarray, dt: float, seed: int = 0, pose_noise: float = 0.005, delay_steps: int = 1,
                 vel_smoothing: float = 0.5, wind: float = 0.0, ctrl_freq: int = 100, pyb_freq: int = 500,
                 crash_tilt_deg: float = 80.0, mass_scale: float = 1.0, thrust_scale: float = 1.0):
        import os
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
        import pybullet as p
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics
        self.p = p
        self.rng = np.random.default_rng(seed)
        pos = np.asarray(pos, dtype=np.float64)
        self.n = len(pos)
        self.dt, self.pose_noise, self.vel_smoothing = dt, pose_noise, vel_smoothing
        self.ticks = int(round(ctrl_freq * dt))
        self.aviary = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=self.n, initial_xyzs=pos,
                                 physics=Physics.PYB_DRAG, pyb_freq=pyb_freq, ctrl_freq=ctrl_freq, gui=False,
                                 user_debug_gui=False)
        self.aviary.reset()
        thrust_scale = np.broadcast_to(np.asarray(thrust_scale, dtype=np.float64), (self.n,))
        uniform = bool(np.all(thrust_scale == thrust_scale[0]))
        if uniform:
            self.aviary.KF = self.aviary.KF * thrust_scale[0]
            self.aviary.KM = self.aviary.KM * thrust_scale[0]
        self.rpm_scale = None if uniform else np.sqrt(thrust_scale)[:, None]
        mass_scale = np.broadcast_to(np.asarray(mass_scale, dtype=np.float64), (self.n,))
        for i, body in enumerate(self.aviary.DRONE_IDS):
            if mass_scale[i] != 1.0:
                p.changeDynamics(int(body), -1, mass=float(self.aviary.M * mass_scale[i]), physicsClientId=self.aviary.CLIENT)
        q0 = p.getQuaternionFromEuler([0, 0, 0])
        for i, body in enumerate(self.aviary.DRONE_IDS):
            p.resetBasePositionAndOrientation(int(body), pos[i].tolist(), q0, physicsClientId=self.aviary.CLIENT)
            p.resetBaseVelocity(int(body), [0, 0, 0], [0, 0, 0], physicsClientId=self.aviary.CLIENT)
        self.aviary.last_clipped_action = np.tile(self.aviary.HOVER_RPM, (self.n, 4)).astype(float)
        self.aviary._updateAndStoreKinematicInformation()
        self.pid = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(self.n)]
        self.tilt_max = np.deg2rad(crash_tilt_deg)
        self.crashed = np.zeros(self.n, dtype=bool)
        self.wind = wind
        self.gust = np.zeros((self.n, 3))
        self.queue = [np.zeros((self.n, 3))] * delay_steps
        self.vel_est = np.zeros((self.n, 3))
        self.last_meas = self.measure_pos()

    @property
    def pos(self) -> np.ndarray:
        return self.aviary.pos.copy()

    @property
    def vel(self) -> np.ndarray:
        return self.aviary.vel.copy()

    def measure_pos(self) -> np.ndarray:
        return self.aviary.pos + self.rng.normal(0, self.pose_noise, (self.n, 3))

    def sense(self) -> tuple[np.ndarray, np.ndarray]:
        meas = self.measure_pos()
        raw = (meas - self.last_meas) / self.dt
        self.vel_est = self.vel_smoothing * self.vel_est + (1 - self.vel_smoothing) * raw
        self.last_meas = meas
        return meas, self.vel_est

    def apply(self, v_cmd: np.ndarray):
        a, p = self.aviary, self.p
        self.queue.append(np.asarray(v_cmd, dtype=np.float64))
        v = self.queue.pop(0)
        for _ in range(self.ticks):
            if self.wind > 0:
                self.gust += -self.gust * a.CTRL_TIMESTEP / 2.0 + self.wind * np.sqrt(a.CTRL_TIMESTEP) * self.rng.normal(0, 1, (self.n, 3)) * np.array([1, 1, 0.3])
            rpm = np.zeros((self.n, 4))
            for i in range(self.n):
                if self.crashed[i]:
                    continue
                rpm[i], _, _ = self.pid[i].computeControl(
                    control_timestep=a.CTRL_TIMESTEP, cur_pos=a.pos[i], cur_quat=a.quat[i], cur_vel=a.vel[i],
                    cur_ang_vel=a.ang_v[i], target_pos=a.pos[i], target_rpy=np.array([0.0, 0.0, a.rpy[i, 2]]),
                    target_vel=v[i])
            for i, body in enumerate(a.DRONE_IDS):
                if self.wind > 0 and not self.crashed[i]:
                    p.applyExternalForce(int(body), -1, self.gust[i].tolist(), a.pos[i].tolist(), p.WORLD_FRAME,
                                         physicsClientId=a.CLIENT)
            a.step(rpm if self.rpm_scale is None else np.clip(rpm, 0.0, a.MAX_RPM) * self.rpm_scale)
            self.crashed |= (np.abs(a.rpy[:, :2]) > self.tilt_max).any(-1) | (a.pos[:, 2] < 0.05)

    def close(self):
        self.aviary.close()


def parking_grid(n: int, z: float = 1.0, spacing: float = 0.6) -> np.ndarray:
    xs = np.arange(-0.9, 0.91, spacing)
    ys = np.arange(1.0, -0.1, -spacing)
    pts = [(x, y, z) for y in ys for x in xs]
    if n > len(pts):
        raise ValueError(f"the parking grid has {len(pts)} slots")
    return np.array(pts[:n])


def fly(runner: SwarmRunner, plant: Plant, task: dict, seconds: float, settle: float = 1.0) -> dict:
    pos, vel = plant.sense()
    targets = runner.set_task(task, pos, 0.0)
    steps = int(round(seconds / runner.dt))
    min_sep, collisions, reached_at, inside = np.inf, 0, None, 0
    contact = np.zeros((runner.n, runner.n), dtype=bool)
    errs, interventions = [], []
    for i in range(steps):
        t = i * runner.dt
        pos, vel = plant.sense()
        v, info = runner.step(pos, vel, t)
        plant.apply(v)
        d = np.linalg.norm(plant.pos[:, None] - plant.pos[None], axis=-1)
        d[np.arange(runner.n), np.arange(runner.n)] = np.inf
        min_sep = min(min_sep, float(d.min()) if runner.n > 1 else np.inf)
        now = d < COLLISION_DIST
        collisions += int(np.triu(now & ~contact, 1).sum())
        contact = now
        dist = np.linalg.norm(info["target"] - plant.pos, axis=-1)
        errs.append(dist)
        interventions.append(info["intervention"])
        if np.all(dist < targets.tol):
            inside += 1
            if reached_at is None and inside * runner.dt >= settle:
                reached_at = t
                if not targets.moving:
                    break
        else:
            inside = 0
    errs = np.array(errs)
    tail = errs[int(len(errs) * 0.8):] if targets.moving else errs[-1:]
    crashed = getattr(plant, "crashed", None)
    return {"kind": targets.kind, "reached_s": None if reached_at is None else round(reached_at, 1),
            "final_error_cm": round(float(tail.mean()) * 100, 1), "min_separation_m": round(min_sep, 3),
            "collisions": collisions, "crashed": 0 if crashed is None else int(crashed.sum()),
            "filter_correction": round(float(np.mean(interventions)), 3), "warnings": targets.warnings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--fleet", help="fleet yaml (robots/fleets/<name>.yaml or a path); default 3 standard drones")
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--adapter", help="best_settings.yaml from an adapter search")
    ap.add_argument("--filter", choices=["on", "off"], default="on")
    ap.add_argument("--speed-limit", type=float)
    ap.add_argument("--task", help="task json, or a file holding one")
    ap.add_argument("--instruction", help="plain-language instruction, turned into a task by deploy.nl_task")
    ap.add_argument("--llm", default="ollama/gpt-oss:20b")
    ap.add_argument("--start", choices=["parking", "takeoff"], default="parking")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant", choices=["point", "crazyflie"], default="point",
                    help="point-mass plant, or Crazyflie 2.x rigid-body dynamics with its PID controller")
    ap.add_argument("--delay-steps", type=int, default=1, help="command delay in 0.1 s steps")
    ap.add_argument("--pose-noise", type=float, default=0.005, help="pose noise standard deviation, m")
    ap.add_argument("--wind", type=float, default=0.0, help="gust strength for the Crazyflie plant, N")
    args = ap.parse_args()

    if args.fleet:
        p = Path(args.fleet)
        assignment = load_fleet_file(p if p.exists() else Path("robots/fleets") / f"{args.fleet}.yaml")
    else:
        assignment = {f"cf{i}": "standard" for i in range(args.drones)}
    fleet = Fleet.from_profiles(assignment, args.speed_limit)
    n = len(fleet.names)
    start = parking_grid(n) if args.start == "parking" else np.column_stack([np.linspace(-0.8, 0.8, n), np.full(n, -0.9), np.full(n, 0.5)])
    start = np.clip(start, fleet.box_lo + 0.15, fleet.box_hi - 0.15)
    runner = SwarmRunner(args.policy, fleet, args.adapter, filter_enabled=args.filter == "on")
    if args.plant == "crazyflie":
        plant = CrazyfliePlant(start, runner.dt, seed=args.seed, pose_noise=args.pose_noise,
                               delay_steps=args.delay_steps, wind=args.wind)
    else:
        plant = Plant(start, runner.dt, seed=args.seed, pose_noise=args.pose_noise, delay_steps=args.delay_steps)

    if args.instruction:
        from deploy.nl_task import plan_task
        task, log = plan_task(args.instruction, fleet, start, llm=args.llm)
        print(json.dumps({"task": task, "llm": log}, indent=1))
    elif args.task:
        p = Path(args.task)
        task = json.loads(p.read_text() if p.exists() else args.task)
    else:
        raise SystemExit("give --task or --instruction")
    print(json.dumps(fly(runner, plant, task, args.seconds), indent=1))


if __name__ == "__main__":
    main()
