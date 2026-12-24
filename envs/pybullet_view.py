"""Opens a PyBullet 3D window and flies a run's policy, following its newest checkpoint while it trains."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml

from envs.arena import ARENA_HI, ARENA_LO
from envs.pybullet_swarm import PyBulletSwarmEnv
from policies.baselines import greedy_tracking
from policies.loader import find_policy_file, load_policy_file
from robots.capabilities import fleet_constraints

RUNS = Path("experiments/runs")
CASES = {"formation": ("formation", None), "figure8": ("figure8", None), "rows": ("swap", "rows"),
         "pairs": ("swap", "pairs"), "shuffle": ("swap", "shuffle"), "antipodal": ("swap", "antipodal")}
COLORS = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
                   [140, 86, 75], [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207]]) / 255


def newest_run() -> Path | None:
    runs = [r for r in RUNS.glob("*_*") if r.is_dir() and (r / "config.yaml").exists()]
    return max(runs, key=lambda r: r.stat().st_mtime) if runs else None


def newest_model(run: Path, which: str) -> Path | None:
    if which == "follow" and run_state(run) == "finished" and find_policy_file(run, "best_model"):
        which = "best_model"
    if which != "follow":
        return find_policy_file(run, which)
    cands = list((run / "checkpoints").glob("*.zip")) + [find_policy_file(run, n) for n in ("latest_model", "best_model", "model_final")]
    cands = [c for c in cands if c is not None]
    return max(cands, key=lambda c: c.stat().st_mtime) if cands else None


def model_steps(run: Path, f: Path) -> str:
    m = re.search(r"_(\d+)_steps", f.name)
    if m:
        n = int(m.group(1))
    else:
        try:
            st = json.loads((run / "status.json").read_text())
            n = st.get("best_at") if f.stem == "best_model" else st.get("timesteps")
        except (OSError, ValueError):
            n = None
    return f"{n / 1e6:.1f}M steps" if n else "?"


def run_algo(run: Path) -> str:
    try:
        algo = str(yaml.safe_load((run / "config.yaml").read_text()).get("algo", "ppo"))
        return {"ppo_residual": "PPO+R2PO"}.get(algo, algo.upper())
    except (OSError, ValueError):
        return "PPO"


def run_state(run: Path) -> str:
    try:
        return json.loads((run / "status.json").read_text()).get("state", "?")
    except (OSError, ValueError):
        return "?"


class Scene:

    def __init__(self, p, client, n):
        self.p, self.c, self.n = p, client, n
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=client)
        mid = (ARENA_LO + ARENA_HI) / 2
        p.resetDebugVisualizerCamera(cameraDistance=3.4, cameraYaw=35, cameraPitch=-32,
                                     cameraTargetPosition=mid.tolist(), physicsClientId=client)
        lo, hi = ARENA_LO, ARENA_HI
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        for a in range(8):
            for b in range(a + 1, 8):
                if np.sum(corners[a] != corners[b]) == 1:
                    p.addUserDebugLine(corners[a], corners[b], [0.55, 0.55, 0.6], 1.0, physicsClientId=client)
        vis = [p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[*COLORS[i % 10], 0.45],
                                   physicsClientId=client) for i in range(n)]
        self.targets = [p.createMultiBody(baseMass=0, baseVisualShapeIndex=v, basePosition=[0, 0, -1],
                                          physicsClientId=client) for v in vis]
        self.text = [-1, -1]

    def color_drones(self, bodies):
        for i, b in enumerate(bodies):
            for link in range(-1, self.p.getNumJoints(int(b), physicsClientId=self.c)):
                self.p.changeVisualShape(int(b), link, rgbaColor=[*COLORS[i % 10], 1], physicsClientId=self.c)

    def update(self, prev, pos, tgt, trail_s):
        p, c = self.p, self.c
        for i in range(self.n):
            p.resetBasePositionAndOrientation(self.targets[i], tgt[i].tolist(), [0, 0, 0, 1], physicsClientId=c)
            if prev is not None:
                p.addUserDebugLine(prev[i], pos[i], COLORS[i % 10], 2.0, lifeTime=trail_s, physicsClientId=c)

    def overlay(self, line1, line2=""):
        top = [(ARENA_LO[0] + ARENA_HI[0]) / 2, ARENA_LO[1], ARENA_HI[2] + 0.35]
        for k, (txt, dz, size) in enumerate([(line1, 0.0, 1.4), (line2, -0.13, 1.1)]):
            self.text[k] = self.p.addUserDebugText(txt, [top[0], top[1], top[2] + dz], [0.1, 0.1, 0.12], size,
                                                   replaceItemUniqueId=self.text[k], physicsClientId=self.c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="run folder (default: the most recently updated run)")
    ap.add_argument("--model", default="follow", help="follow | best_model | model_final")
    ap.add_argument("--controller", choices=["policy", "ppo", "greedy"], default="policy",
                    help="the run's trained policy (PPO or R2PO) or the greedy baseline; ppo is an alias of policy")
    ap.add_argument("--tasks", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--fleet", default="homogeneous_10")
    ap.add_argument("--filter", choices=["as-trained", "on", "off"], default="as-trained")
    ap.add_argument("--physics", default="pyb_drag",
                    help="gym-pybullet-drones physics: pyb, pyb_gnd, pyb_drag, pyb_dw, pyb_gnd_drag_dw")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--trail", type=float, default=2.5, help="trail length in seconds")
    ap.add_argument("--seed", type=int, default=20_000)
    args = ap.parse_args()

    run = args.run or newest_run()
    if args.controller != "greedy" and run is None:
        raise SystemExit("no runs found in experiments/runs; pass --run or use --controller greedy")
    env_cfg = yaml.safe_load((run / "config.yaml").read_text())["env"] if run else {}
    cf = dict(env_cfg.get("collision_filter") or {})
    if args.filter != "as-trained":
        cf["enabled"] = args.filter == "on"
    env_cfg = {**env_cfg, "collision_filter": cf}

    env = PyBulletSwarmEnv(env_cfg, fleet=fleet_constraints(args.fleet), seed=0,
                           pybullet={"gui": True, "physics": args.physics})
    core = env.core
    p, client = core.p, core.aviary.CLIENT
    scene = Scene(p, client, env.n_drones)
    scene.color_drones(core.aviary.DRONE_IDS)

    model, model_file, model_mtime = None, None, None
    ep = 0
    try:
        while p.isConnected(client):
            who = "greedy (hand-written)"
            if args.controller != "greedy":
                f = newest_model(run, args.model)
                if f is not None and (f != model_file or f.stat().st_mtime != model_mtime):
                    try:
                        model = load_policy_file(f)
                        model_file, model_mtime = f, f.stat().st_mtime
                    except Exception as e:
                        print("could not load", f.name, e)
                if model is None:
                    scene.overlay(f"waiting for a checkpoint in {run.name} ...")
                    time.sleep(3)
                    continue
                who = f"{run_algo(run)} {run.name[18:]} | {model_file.stem} | {model_steps(run, model_file)} | {run_state(run)}"
            policy = model if args.controller != "greedy" else greedy_tracking

            name = args.tasks[ep % len(args.tasks)]
            task, variant = CASES[name]
            obs, info = env.reset(seed=args.seed + ep, options={"task": task, "shape": variant})
            prev = None
            filt = "filter on" if cf.get("enabled") else "filter off"
            while p.isConnected(client):
                t0 = time.perf_counter()
                obs, _, _, done, info = env.step(policy(obs))
                if done:
                    m = info["episode"]
                    verdict = "SUCCESS" if m["safe_success"] >= 1 else "not completed"
                    scene.overlay(who, f"{name}: {verdict} | collisions {m['collisions']} | final error "
                                       f"{m['final_err']:.2f} m | closest {m['min_separation']:.2f} m | crashed {m['crashed']}")
                    print(f"ep {ep} {name:9s} {verdict:13s} coll {m['collisions']} err {m['final_err']:.3f} "
                          f"crashed {m['crashed']} | {who}", flush=True)
                    time.sleep(1.5 / args.speed)
                    break
                pos = info["pos"]
                scene.update(prev, pos, info["target"], args.trail)
                prev = pos
                sep = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(pos)) * 9
                scene.overlay(who, f"{name} | t = {info['t']:4.1f} s | {filt} | {args.physics} | "
                                   f"closest {sep.min():.2f} m")
                time.sleep(max(0.0, core.dt / args.speed - (time.perf_counter() - t0)))
            ep += 1
    except p.error:
        pass
    finally:
        if p.isConnected(client):
            env.close()


if __name__ == "__main__":
    main()
