from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def near(a, b, tol: float) -> bool:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))) <= tol


def within(v, lo_hi) -> bool:
    return lo_hi[0] - 1e-6 <= float(v) <= lo_hi[1] + 1e-6


def intent_checks(task: dict, expect: dict, start: np.ndarray) -> dict:
    c = {"kind": task.get("kind") == expect["kind"]}
    if not c["kind"]:
        return c
    names = [f"cf{i}" for i in range(len(start))]
    shape = task.get("shape") or {}
    pts = np.asarray(task.get("points") or [], dtype=float)
    f8 = task.get("figure8") or {}
    if "shape" in expect:
        c["shape"] = shape.get("name") == expect["shape"]
    if "radius" in expect:
        c["radius"] = "size" in shape and within(shape["size"], expect["radius"])
    if "z" in expect:
        zs = [f8.get("z")] if task["kind"] == "figure8" else list(pts[:, 2]) if len(pts) else []
        c["z"] = bool(zs) and all(z is not None and within(z, expect["z"]) for z in zs)
    if "center" in expect:
        ctr = f8.get("center") if task["kind"] == "figure8" else pts[:, :2].mean(0) if len(pts) else None
        c["center"] = ctr is not None and None not in list(ctr) and near(ctr, expect["center"], 0.2)
    if "x_max" in expect:
        c["x_max"] = len(pts) > 0 and bool(np.all(pts[:, 0] <= expect["x_max"] + 0.05))
    if "y_min" in expect:
        c["y_min"] = len(pts) > 0 and bool(np.all(pts[:, 1] >= expect["y_min"] - 0.05))
    if "speed_max" in expect:
        c["speed"] = task.get("speed") is not None and float(task["speed"]) <= expect["speed_max"]
    if "fig8_speed_max" in expect:
        c["fig8_speed"] = f8.get("speed") is not None and float(f8["speed"]) <= expect["fig8_speed_max"]
    if "fig8_speed_min" in expect:
        c["fig8_speed"] = f8.get("speed") is not None and float(f8["speed"]) >= expect["fig8_speed_min"]
    if "rotation_deg" in expect:
        d = abs((np.rad2deg(float(f8.get("rotation") or 0.0)) - expect["rotation_deg"] + 90) % 180 - 90)
        c["rotation"] = bool(d <= 15)
    for key in ("length", "width"):
        if key in expect:
            c[key] = f8.get(key) is not None and within(f8[key], expect[key])
    goals = task.get("goals") or {}
    if any(k in expect for k in ("swap", "move", "shift")):
        want = {n: start[i].copy() for i, n in enumerate(names)}
        for i, j in expect.get("swap", []):
            want[names[i]], want[names[j]] = start[j].copy(), start[i].copy()
        for i, p in expect.get("move", {}).items():
            want[names[int(i)]] = np.asarray(p, dtype=float)
        if "shift" in expect:
            want = {n: start[i] + np.asarray(expect["shift"]) for i, n in enumerate(names)}
        moved = {n for n in names if not near(want[n], start[names.index(n)], 1e-6)}
        c["goals"] = all(n in goals and near(np.asarray(goals[n])[:2], want[n][:2], 0.15)
                         and (n not in moved or "move" not in expect or abs(goals[n][2] - want[n][2]) <= 0.15)
                         for n in names)
    return c


def plan_one(job: dict) -> dict:
    from deploy.nl_task import plan_task
    from deploy.readiness import takeoff_line
    from deploy.runner import Fleet
    from deploy.task import TaskError
    n = job["drones"]
    fleet = Fleet.from_profiles({f"cf{i}": "standard" for i in range(n)}, job["speed_limit"])
    start = takeoff_line(n)
    row = {k: job[k] for k in ("id", "text", "llm", "sample", "drones", "prompt")}
    row["infeasible"] = bool(job["expect"].get("infeasible"))
    t0 = time.time()
    try:
        task, log = plan_task(job["text"], fleet, start, llm=job["llm"], attempts=3, prompt_version=job["prompt"])
        row.update({"valid": True, "task": task, "attempts": len(log)})
    except TaskError as e:
        row.update({"valid": False, "error": str(e)[:400], "attempts": 3})
    row["seconds"] = round(time.time() - t0, 1)
    if row["valid"] and not row["infeasible"]:
        row["checks"] = intent_checks(row["task"], job["expect"], start)
        row["intent"] = all(row["checks"].values())
    return row


def plan(args):
    items = json.loads(Path(args.instructions).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["llm"], r["sample"], r.get("prompt", 1)) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as f:
        for llm in args.llm.split(","):
            for sample in range(args.samples):
                for it in items:
                    if (it["id"], llm, sample, args.prompt) in done:
                        continue
                    row = plan_one({**it, "llm": llm, "sample": sample, "drones": args.drones, "prompt": args.prompt,
                                    "speed_limit": args.speed_limit})
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"[plan] {llm} {sample} {it['id']}: valid {row['valid']} intent {row.get('intent')} "
                          f"{row['seconds']} s", flush=True)


def method_job(method: dict, task: dict, drones: int, cap: float) -> dict:
    if method["select"]:
        from deploy.skills import load_cards, select, skill_paths
        pick = select(load_cards(Path(method["cards"])) if method.get("cards") else load_cards(), task["kind"], drones, cap, task=task)
        policy, adapter = skill_paths(pick["skill"])
        return {"policy": policy, "adapter": adapter, "speed_limit": pick["speed"], "picked": pick["skill"]}
    return {"policy": method["policy"], "adapter": method["settings"], "speed_limit": cap}


def fly(args):
    from deploy.readiness import run_one
    plans = [r for r in map(json.loads, Path(args.plans).read_text().splitlines()) if r["valid"]]
    methods = []
    for entry in args.methods:
        name, policy, settings = entry.split("|")
        methods.append({"name": name, "policy": str(ROOT / policy) if policy not in ("select", "greedy") else policy,
                        "settings": None if settings == "none" or policy == "select" else str(ROOT / settings),
                        "select": policy == "select", "cards": str(ROOT / settings) if policy == "select" and settings != "none" else None})
    jobs = []
    for p in plans:
        task = {k: v for k, v in p["task"].items() if k != "explanation"}
        for m in methods:
            for seed in map(int, args.seeds.split(",")):
                mj = method_job(m, task, p["drones"], args.cap)
                jobs.append({"drones": p["drones"], "task_name": p["id"], "task": task, "plant": "crazyflie",
                             "condition": args.condition, "seed": seed, "filter": True, "skill": m["name"],
                             "llm": p["llm"], "sample": p["sample"], "intent": p.get("intent"),
                             "infeasible": p["infeasible"], **mj})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} flights", flush=True)
    with Pool(args.workers) as pool, out.open("w") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done", flush=True)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--instructions", default=str(ROOT / "experiments/e2e/instructions.json"))
    p.add_argument("--llm", default="ollama/gpt-oss:20b")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--prompt", type=int, default=2)
    p.add_argument("--drones", type=int, default=6)
    p.add_argument("--speed-limit", type=float, default=0.8)
    p.add_argument("--out", required=True)
    f = sub.add_parser("fly")
    f.add_argument("--plans", required=True)
    f.add_argument("methods", nargs="+", help="name|policy_dir_or_select|settings_yaml_or_none")
    f.add_argument("--cap", type=float, default=0.8)
    f.add_argument("--condition", default="mixed")
    f.add_argument("--seeds", default="0,1")
    f.add_argument("--workers", type=int, default=30)
    f.add_argument("--out", required=True)
    args = ap.parse_args()
    plan(args) if args.cmd == "plan" else fly(args)


if __name__ == "__main__":
    main()
