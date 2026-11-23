"""Compare trained policies with the greedy baseline on fixed task instances.

    python -m policies.benchmark experiments/runs/*_ppo_swarm_safe_s* --filter both
    python -m policies.benchmark <run> [<run> ...] --episodes 20 --out results.csv

Every controller sees the same episodes (same seeds), on each fleet and on
formation, figure 8 and every swap variant. Prints collision-free success /
collisions per episode / closest approach, and optionally writes a CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import PPO

from envs.swarm_env import SwarmEnv, rollout
from policies.baselines import greedy_tracking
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
    args = ap.parse_args()

    env_cfg = yaml.safe_load((args.runs[0] / "config.yaml").read_text())["env"] if args.runs else {}
    trained = bool((env_cfg.get("collision_filter") or {}).get("enabled"))
    filters = {"as-trained": [trained], "on": [True], "off": [False], "both": [False, True]}[args.filter]

    ctrls = {"greedy": greedy_tracking}
    for r in args.runs:
        model = PPO.load(r / f"{args.model}.zip", device="cpu")
        ctrls[r.name] = (lambda m: lambda o: m.predict(o, deterministic=True)[0])(model)

    rows = []
    for fleet in args.fleets:
        for on in filters:
            cfg = {**env_cfg, "collision_filter": {**(env_cfg.get("collision_filter") or {}), "enabled": on}}
            env = SwarmEnv(cfg, fleet=fleet_constraints(fleet), seed=0)
            for task, variant in CASES:
                for name, fn in ctrls.items():
                    ms = [rollout(env, fn, task, variant, seed=args.seed + e)["metrics"]
                          for e in range(args.episodes)]
                    rows.append({
                        "fleet": fleet, "task": variant or task, "filter": on, "controller": name,
                        "safe_success": np.mean([m["safe_success"] for m in ms]),
                        "success": np.mean([m["success"] for m in ms]),
                        "collisions": np.mean([m["collisions"] for m in ms]),
                        "min_separation": np.min([m["min_separation"] for m in ms]),
                        "tail_err": np.mean([m["tail_err"] for m in ms]),
                        "filter_intervention": np.mean([m["filter_intervention"] for m in ms]),
                    })
                    r = rows[-1]
                    print(f"{fleet:15s} {r['task']:10s} filter {'on ' if on else 'off'} {name[-28:]:28s} "
                          f"safe {r['safe_success']:4.0%}  coll {r['collisions']:5.2f}  "
                          f"closest {r['min_separation']:.3f} m  err {r['tail_err']:.3f} m", flush=True)
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
