from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

from deploy.cf_tune import ROOT, flat_settings, jobs_for


def main():
    from deploy.readiness import run_one
    ap = argparse.ArgumentParser()
    ap.add_argument("entries", nargs="+", help="method|policy_seed|budget|policy_dir|settings_yaml_or_none|on_or_off")
    ap.add_argument("--drones", default="3,6")
    ap.add_argument("--speeds", default="0.3,0.5,0.8,1.0")
    ap.add_argument("--conditions", default="nominal,harsh,windy")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--task-seed", type=int, default=700)
    ap.add_argument("--arena-scale", type=float, default=1.0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    split = lambda s, f: [f(x) for x in s.split(",")]
    jobs = []
    for entry in args.entries:
        method, seed, budget, policy, settings, filt = entry.split("|")
        flat = flat_settings(settings) if settings != "none" else {}
        for j in jobs_for(flat, str(ROOT / policy), filt == "on", split(args.drones, int), split(args.speeds, float),
                          args.conditions.split(","), split(args.seeds, int), args.task_seed, args.arena_scale):
            j.update({"skill": method, "policy_seed": seed, "budget": int(budget)})
            if not args.tasks or j["task_name"] in args.tasks.split(","):
                jobs.append(j)
    random.Random(0).shuffle(jobs)
    jobs.sort(key=lambda j: -j["drones"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} flights", flush=True)
    with Pool(args.workers) as pool, out.open("w") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            row.pop("policy", None)
            row.pop("adapter", None)
            f.write(json.dumps(row) + "\n")
            if i % 1000 == 0:
                f.flush()
                print(f"{i}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
