from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CONDITIONS = {
    "nominal": {"delay_steps": 1, "pose_noise": 0.005, "wind": 0.0},
    "harsh": {"delay_steps": 2, "pose_noise": 0.01, "wind": 0.01},
    "windy": {"delay_steps": 2, "pose_noise": 0.01, "wind": 0.03},
    "payload": {"delay_steps": 2, "pose_noise": 0.01, "wind": 0.01, "mass_scale": 1.3},
    "weak_motors": {"delay_steps": 3, "pose_noise": 0.01, "wind": 0.01, "thrust_scale": 0.85},
    "degraded": {"delay_steps": 3, "pose_noise": 0.015, "wind": 0.02, "mass_scale": 1.15, "thrust_scale": 0.9},
    "mixed": {"delay_steps": 2, "pose_noise": 0.01, "wind": 0.01, "mix": [[1.0, 1.0], [1.3, 1.0], [1.0, 0.85]]},
    "mixed_unseen": {"delay_steps": 2, "pose_noise": 0.01, "wind": 0.01,
                     "mix": [[1.0, 1.0], [1.15, 1.0], [1.45, 1.0], [1.0, 0.92], [1.2, 0.9]]},
}


def fleet_physics(cond: dict, n: int, seed: int) -> tuple[dict, np.ndarray, np.ndarray]:
    cond = dict(cond)
    mix = cond.pop("mix", None)
    if mix is None:
        mass = np.full(n, float(cond.get("mass_scale", 1.0)))
        thrust = np.full(n, float(cond.get("thrust_scale", 1.0)))
        return cond, mass, thrust
    kinds = np.random.default_rng(1000 + seed).permutation(n) % len(mix)
    mass = np.array([mix[k][0] for k in kinds], dtype=np.float64)
    thrust = np.array([mix[k][1] for k in kinds], dtype=np.float64)
    cond.update({"mass_scale": mass, "thrust_scale": thrust})
    return cond, mass, thrust
SHAPES = {"line": 1.8, "circle": 0.5, "grid": 0.5, "triangle": 0.6, "v": 1.8}
STATIC_SECONDS = 40.0
FIG8_SECONDS = 30.0
FIG8_TOL = 0.15


def takeoff_line(n: int, z: float = 0.5) -> np.ndarray:
    if n > 6:
        cols = int(np.ceil(n / int(np.ceil(n / 5))))
        rows = int(np.ceil(n / cols))
        idx = np.arange(n)
        x = (idx % cols - (cols - 1) / 2) * 0.4
        y = -0.9 + (idx // cols) * 0.4
        return np.column_stack([x, y, np.full(n, z)])
    half = 0.9 if n > 5 else 0.8
    return np.column_stack([np.linspace(-half, half, n), np.full(n, -0.9), np.full(n, z)])


def scale_task(task: dict, s: float) -> dict:
    t = json.loads(json.dumps(task))
    if "points" in t:
        t["points"] = [[p[0] * s, p[1] * s, p[2]] for p in t["points"]]
    if "goals" in t:
        t["goals"] = {k: [g[0] * s, g[1] * s, g[2]] for k, g in t["goals"].items()}
    if "figure8" in t:
        f = t["figure8"]
        f.update({"center": [c * s for c in f["center"]], "width": f["width"] * s, "length": f["length"] * s})
    return t


def tasks_for(n: int) -> dict:
    from deploy.nl_task import shape_points
    out = {"hover": {"kind": "hover"}}
    for name, size in SHAPES.items():
        if name == "triangle" and n != 3:
            continue
        out[f"formation_{name}"] = {"kind": "formation", "points": shape_points(name, n, 0.0, 0.0, 1.0, size).tolist()}
    start = takeoff_line(n)
    out["swap_all"] = {"kind": "goto", "goals": {f"cf{i}": [float(start[n - 1 - i, 0]), -0.9, 0.5] for i in range(n)}}
    for label, speed in (("slow", 0.2), ("normal", 0.35)):
        out[f"figure8_{label}"] = {"kind": "figure8", "figure8": {"center": [0.0, 0.0], "z": 0.75, "width": 1.0,
                                                                   "length": 1.6, "rotation": 0.0, "speed": speed}}
    return out


def run_one(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from deploy.runner import Fleet, SwarmRunner
    from deploy.sim_check import CrazyfliePlant, Plant, fly
    from deploy.task import TaskError
    n, task = job["drones"], job["task"]
    cond, mass, thrust = fleet_physics(CONDITIONS[job["condition"]], n, job["seed"])
    fleet = Fleet.from_profiles({f"cf{i}": "standard" for i in range(n)}, job["speed_limit"])
    s = float(job.get("arena_scale", 1.0))
    start = np.array(task["start"], dtype=np.float64) if "start" in task else takeoff_line(n)
    if s != 1.0:
        fleet.box_lo[:, :2] *= s
        fleet.box_hi[:, :2] *= s
        start[:, :2] *= s
        task = scale_task(task, s)
    runner = SwarmRunner(job["policy"], fleet, job.get("adapter"), filter_enabled=job.get("filter", True), window=s != 1.0,
                         mass=mass, thrust=thrust)
    if job["plant"] == "crazyflie":
        plant = CrazyfliePlant(start, runner.dt, seed=job["seed"], **cond)
    else:
        plant = Plant(start, runner.dt, seed=job["seed"], pose_noise=cond["pose_noise"], delay_steps=cond["delay_steps"])
    row = {k: v for k, v in job.items() if k not in ("task", "policy", "adapter")}
    try:
        res = fly(runner, plant, task, FIG8_SECONDS if task["kind"] == "figure8" else STATIC_SECONDS)
    except TaskError as e:
        row.update({"status": "rejected", "reason": str(e)})
        return row
    finally:
        if hasattr(plant, "close"):
            plant.close()
    safe = res["collisions"] == 0 and res["crashed"] == 0
    done = res["final_error_cm"] < FIG8_TOL * 100 if task["kind"] == "figure8" else res["reached_s"] is not None
    row.update(res)
    row["status"] = "ok" if safe and done else ("unsafe" if not safe else "not_reached")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policies/checkpoints/2026-12-24_183858_ppo_swarm_safe_s0")
    ap.add_argument("--adapter")
    ap.add_argument("--drones", default="3,4,6")
    ap.add_argument("--speed-limits", default="0.3,none")
    ap.add_argument("--plants", default="point,crazyflie")
    ap.add_argument("--conditions", default="nominal,harsh,windy")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="experiments/readiness/readiness.jsonl")
    args = ap.parse_args()
    jobs = []
    for n in [int(x) for x in args.drones.split(",")]:
        for (tname, task), sl, plant, cond, seed in itertools.product(
                tasks_for(n).items(), args.speed_limits.split(","), args.plants.split(","),
                args.conditions.split(","), range(args.seeds)):
            jobs.append({"drones": n, "task_name": tname, "task": task, "speed_limit": None if sl == "none" else float(sl),
                         "plant": plant, "condition": cond, "seed": seed, "policy": args.policy, "adapter": args.adapter})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} flights", flush=True)
    with Pool(args.workers) as pool, out.open("w") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
