from __future__ import annotations

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

SPACES = {
    "adapter": {"adapter.speed": (0.2, 1.5), "adapter.lead": (0.0, 2.0), "adapter.track": (0.0, 2.0),
                "adapter.sep": (0.0, 6.0), "adapter.sep_radius": (0.2, 1.0), "adapter.gate": (0.0, 1.0),
                "adapter.integral": (0.0, 3.0)},
    "filter": {"filter.gamma": (0.5, 20.0), "filter.lookahead": (0.0, 1.0), "filter.d_safe": (0.15, 0.5),
               "filter.deadlock_bias": (0.0, 0.5)},
}
START = {"adapter.speed": 1.0, "adapter.lead": 0.0, "adapter.track": 0.0, "adapter.sep": 0.0, "adapter.sep_radius": 0.4,
         "adapter.gate": 0.0, "adapter.integral": 0.0, "filter.gamma": 3.0, "filter.lookahead": 0.25, "filter.d_safe": 0.25, "filter.deadlock_bias": 0.1}


def per_space(space: dict, mode: str, keys: list[str]):
    from policies.adapter import LOAD_SLOPE, LOAD_TYPES
    if mode == "none":
        return space, dict
    shared = lambda d: {k: v for k, v in d.items() if not (k.startswith("adapter.") and k[8:] in keys)}
    out = shared(space)
    for k in keys:
        lo, hi = space[f"adapter.{k}"]
        if mode == "type":
            out.update({f"adapter.{t}.{k}": (lo, hi) for t in LOAD_TYPES})
        else:
            out[f"adapter.{k}.base"] = (lo, hi)
            out[f"adapter.{k}.b_load"] = (-(hi - lo) * LOAD_SLOPE, (hi - lo) * LOAD_SLOPE)

    def expand(flat: dict) -> dict:
        d = shared(flat)
        for k in keys:
            v = flat.get(f"adapter.{k}", START[f"adapter.{k}"])
            if mode == "type":
                d.update({f"adapter.{t}.{k}": v for t in LOAD_TYPES})
            else:
                d.update({f"adapter.{k}.base": v, f"adapter.{k}.b_load": 0.0})
        return d
    return out, expand


def jobs_for(settings: dict, policy: str, filt: bool, drones, speeds, conditions, seeds, task_seed: int,
             arena_scale: float = 1.0) -> list[dict]:
    from deploy.skills import task_set
    nested = {"adapter": {}, "filter": {}}
    for k, v in settings.items():
        g, key = k.split(".", 1)
        nested[g][key] = float(v)
    out = []
    for n in drones:
        tasks = task_set(n, np.random.default_rng(task_seed + n))
        for (tn, t), cond, seed, sp in itertools.product(tasks.items(), conditions, seeds, speeds):
            out.append({"drones": n, "task_name": tn, "task": t, "speed_limit": sp, "plant": "crazyflie", "condition": cond,
                        "seed": seed, "policy": policy, "adapter": nested, "filter": filt, "skill": "search",
                        "arena_scale": arena_scale})
    return out


def flat_settings(path: str | Path) -> dict:
    s = yaml.safe_load(Path(path).read_text()) or {}
    out = {f"adapter.{k}": float(v) for k, v in (s.get("adapter") or {}).items()}
    out.update({f"filter.{k}": float(v) for k, v in (s.get("filter") or {}).items()})
    return out


def nest(settings: dict) -> dict:
    nested = {"adapter": {}, "filter": {}}
    for k, v in settings.items():
        g, key = k.split(".", 1)
        nested[g][key] = round(float(v), 5)
    return nested


def write_picks(out: Path, budgets=(10, 25, 40, 50, 100)):
    trials = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines() if line.strip()]
    for b in budgets:
        pool = [t for t in trials if t["trial"] <= b]
        if not pool or trials[-1]["trial"] < b:
            continue
        best = max(pool, key=lambda t: t["score"])
        (out / f"best_at_{b}.yaml").write_text(yaml.safe_dump(
            {"trial": best["trial"], "score": best["score"], "drone_steps": sum(t.get("drone_steps", 0) for t in pool),
             **nest(best["settings"])}, sort_keys=False))


def score(rows: list[dict], time_weight: float, weights: dict | None = None) -> dict:
    rows = [r for r in rows if r["status"] != "rejected"]
    w = [float((weights or {}).get(f"{r['drones']}:{r['task_name']}", 1.0)) for r in rows]
    ok = np.average([r["status"] == "ok" for r in rows], weights=w)
    times = [r["reached_s"] for r in rows if r["status"] == "ok" and r.get("reached_s") is not None]
    t = float(np.mean(times)) if times else 40.0
    steps = sum(r["drones"] * (300 if r["kind"] == "figure8" else 400 if r.get("reached_s") is None else int(round(r["reached_s"] * 10)) + 1)
                for r in rows)
    return {"score": float(ok - time_weight * t / 40.0), "success": float(ok), "time": t, "flights": len(rows),
            "drone_steps": int(steps),
            "collisions": float(np.mean([r["collisions"] for r in rows]))}


def main():
    from deploy.readiness import run_one
    import optuna
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=["adapter", "filter", "both"], required=True)
    ap.add_argument("--policy", default=str(ROOT / "deploy/models/crazyflie"))
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--drones", default="3,6")
    ap.add_argument("--speeds", default="0.5,0.8")
    ap.add_argument("--conditions", default="nominal,windy")
    ap.add_argument("--seeds", default="5")
    ap.add_argument("--task-seed", type=int, default=900)
    ap.add_argument("--time-weight", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init")
    ap.add_argument("--arena-scale", type=float, default=1.0)
    ap.add_argument("--weight", action="append", default=[])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--per", choices=["none", "type", "capability"], default="none")
    ap.add_argument("--per-keys", default="speed,track,integral")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    space = {**SPACES["adapter"], **SPACES["filter"]} if args.space == "both" else SPACES[args.space]
    space, expand = per_space(space, args.per, args.per_keys.split(","))
    start = expand(START)
    filt = args.space != "adapter"
    split = lambda s, f: [f(x) for x in s.split(",")]
    cfg = (split(args.drones, int), split(args.speeds, float), args.conditions.split(","), split(args.seeds, int), args.task_seed,
           args.arena_scale)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {k: optuna.distributions.FloatDistribution(*v) for k, v in space.items()}
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.GPSampler(seed=args.seed))
    init = None
    if args.init:
        init = {k: float(np.clip(v, *space[k])) for k, v in expand({**START, **flat_settings(args.init)}).items() if k in space}
    best, log = None, (out / "trials.jsonl").open("w")
    with Pool(args.workers) as pool:
        for i in range(args.trials + 1):
            if i == 0:
                params = {k: start[k] for k in space}
                trial = None
            elif i == 1 and init is not None:
                params = dict(init)
                trial = None
            else:
                trial = study.ask(dists)
                params = dict(trial.params)
            t0 = time.time()
            jobs = [j for j in jobs_for(params, args.policy, filt, *cfg) if not args.tasks or j["task_name"] in args.tasks.split(",")]
            rows = pool.map(run_one, jobs, chunksize=2)
            res = score(rows, args.time_weight, dict((k, float(v)) for k, v in (x.split("=") for x in args.weight)))
            if trial is None:
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=res["score"]))
            else:
                study.tell(trial, res["score"])
            rec = {"trial": i, "settings": params, **res, "seconds": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if best is None or res["score"] > best["score"]:
                best = rec
            print(f"[cf-tune] trial {i}: score {res['score']:.3f} success {res['success']:.3f} time {res['time']:.1f} s "
                  f"best {best['score']:.3f} (trial {best['trial']})", flush=True)
    (out / "best_settings.yaml").write_text(yaml.safe_dump({"trial": best["trial"], "score": best["score"],
                                                            "success": best["success"], **nest(best["settings"])}, sort_keys=False))
    write_picks(out)


if __name__ == "__main__":
    main()
