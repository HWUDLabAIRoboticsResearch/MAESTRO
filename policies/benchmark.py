from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from envs.swarm_env import SwarmEnv, rollout
from policies.adapter import CommandAdapter, load_settings, per_drone, with_filter
from policies.baselines import greedy_tracking
from policies.loader import load_policy
from robots.capabilities import fleet_constraints
from tasks.targets import SWAP_VARIANTS

CASES = [("formation", None), ("figure8", None)] + [("swap", v) for v in SWAP_VARIANTS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path, help="run folders (env config is taken from the first)")
    ap.add_argument("--model", default="best_model")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--fleets", nargs="*", default=["homogeneous_10", "mixed_10"])
    ap.add_argument("--filter", choices=["as-trained", "on", "off", "both"], default="as-trained",
                    help="collision filter setting; 'both' evaluates every controller with and without it")
    ap.add_argument("--seed", type=int, default=20_000, help="first episode seed")
    ap.add_argument("--out", type=Path, help="write all rows to this CSV")
    ap.add_argument("--sim", choices=["pointmass", "pybullet"], default="pointmass")
    ap.add_argument("--tasks", nargs="*", help="subset of tasks, e.g. formation figure8 antipodal")
    ap.add_argument("--physics", default="pyb_drag", help="gym-pybullet-drones physics (with --sim pybullet)")
    ap.add_argument("--adapter", type=Path, help="settings file of a run-time adapter (policies/adapter.py) applied "
                                                 "to every trained policy, and its collision filter settings")
    args = ap.parse_args()

    env_cfg = yaml.safe_load((args.runs[0] / "config.yaml").read_text())["env"] if args.runs else {}
    trained = bool((env_cfg.get("collision_filter") or {}).get("enabled"))
    filters = {"as-trained": [trained], "on": [True], "off": [False], "both": [False, True]}[args.filter]

    settings = load_settings(args.adapter) if args.adapter else {"adapter": {}, "filter": {}}
    policies = {r.name: load_policy(r, args.model) for r in args.runs}

    cases = [(t, v) for t, v in CASES if not args.tasks or (v or t) in args.tasks]
    if args.sim == "pybullet":
        from envs.pybullet_swarm import PyBulletSwarmEnv as Env
    else:
        Env = SwarmEnv

    rows = []
    for fleet in args.fleets:
        fc = fleet_constraints(fleet)
        ctrls = {"greedy": greedy_tracking}
        for name, pol in policies.items():
            ctrls[name] = CommandAdapter(pol, **per_drone(settings["adapter"], fc)) if args.adapter else pol
        for on in filters:
            cfg = with_filter(env_cfg, settings["filter"], enabled=on)
            kw = {"pybullet": {"physics": args.physics}} if args.sim == "pybullet" else {}
            env = Env(cfg, fleet=fc, seed=0, **kw)
            for task, variant in cases:
                for name, fn in ctrls.items():
                    ms = [rollout(env, fn, task, variant, seed=args.seed + e)["metrics"]
                          for e in range(args.episodes)]
                    rows.append({
                        "sim": args.sim, "fleet": fleet, "task": variant or task, "filter": on, "controller": name,
                        "safe_success": np.mean([m["safe_success"] for m in ms]),
                        "success": np.mean([m["success"] for m in ms]),
                        "collisions": np.mean([m["collisions"] for m in ms]),
                        "min_separation": np.min([m["min_separation"] for m in ms]),
                        "tail_err": np.mean([m["tail_err"] for m in ms]),
                        "filter_intervention": np.mean([m["filter_intervention"] for m in ms]),
                        "crashed": np.mean([m.get("crashed", 0) for m in ms]),
                        "settle_time": np.mean([m.get("settle_time", np.nan) for m in ms]),
                    })
                    r = rows[-1]
                    print(f"{fleet:15s} {r['task']:10s} filter {'on ' if on else 'off'} {name[-28:]:28s} "
                          f"safe {r['safe_success']:4.0%}  coll {r['collisions']:5.2f}  "
                          f"closest {r['min_separation']:.3f} m  err {r['tail_err']:.3f} m  crashed {r['crashed']:.2f}", flush=True)
            if hasattr(env, "close"):
                env.close()
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
