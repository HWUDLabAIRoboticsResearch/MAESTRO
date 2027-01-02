from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "deploy" / "models"
CARDS = MODELS / "skill_cards.json"

SKILLS = {
    "ppo_crazyflie": {"policy": "deploy/models/crazyflie", "adapter": None,
                      "label": "PPO fine-tuned on Crazyflie physics"},
    "ppo_crazyflie_tuned": {"policy": "deploy/models/crazyflie", "adapter": "deploy/models/adapters/llm_filter_on.yaml",
                            "label": "Crazyflie PPO with the LLM-tuned adapter"},
    "ppo_crazyflie_spaced": {"policy": "deploy/models/crazyflie", "adapter": "deploy/models/adapters/r2po_filter_off.yaml",
                             "label": "Crazyflie PPO with the R2PO adapter (slower, keeps further apart)"},
    "ppo_pointmass": {"policy": "deploy/models/pointmass", "adapter": None,
                      "label": "PPO trained on the point-mass simulator"},
    "ppo_pointmass_tuned": {"policy": "deploy/models/pointmass", "adapter": "deploy/models/adapters/llm_filter_on.yaml",
                            "label": "Point-mass PPO with the LLM-tuned adapter"},
    "straight_line": {"policy": "greedy", "adapter": None,
                      "label": "Straight to the target, with the collision filter"},
    "finetune_integral": {"policy": "policies/checkpoints/budget/ft_s0_10000000",
                          "adapter": "experiments/crazyflie_adapter/shift/integral/settings/integral_only_1.0.yaml",
                          "label": "PPO fine-tuned for 10M steps, with the integral correction"},
    "cotune_shared": {"policy": "policies/checkpoints/budget/pm_s0",
                      "adapter": "experiments/crazyflie_adapter/mixed/search_none_s0/best_at_40.yaml",
                      "label": "Point-mass PPO with one set of settings co-tuned on mixed fleets"},
    "cotune_capability": {"policy": "policies/checkpoints/budget/pm_s0",
                          "adapter": "experiments/crazyflie_adapter/mixed/search_capability_s0/best_at_40.yaml",
                          "label": "Point-mass PPO with capability-based settings co-tuned on mixed fleets"},
}
MIXED_SKILLS = ("ppo_crazyflie", "straight_line", "finetune_integral", "cotune_shared", "cotune_capability")
SPEEDS = (0.3, 0.5, 0.8)
DEFAULT = ("ppo_crazyflie", 0.3)
KINDS = ("hover", "formation", "goto", "figure8")


def skill_paths(name: str) -> tuple[str, str | None]:
    s = SKILLS[name]
    policy = s["policy"] if s["policy"] == "greedy" else str(ROOT / s["policy"])
    return policy, None if s["adapter"] is None else str(ROOT / s["adapter"])


def task_set(n: int, rng: np.random.Generator) -> dict:
    from deploy.nl_task import shape_points
    from deploy.readiness import SHAPES, takeoff_line
    if n > 6:
        return large_task_set(n, rng)
    out = {"hover": {"kind": "hover"}}
    for name, size in SHAPES.items():
        if name == "triangle" and n != 3:
            continue
        cx, cy = rng.uniform(-0.15, 0.15, 2)
        rot = float(rng.uniform(0, 360)) if name in ("circle", "grid", "triangle") else float(rng.choice([0.0, 90.0]))
        out[f"formation_{name}"] = {"kind": "formation",
                                    "points": shape_points(name, n, float(cx), float(cy), 1.0, size, rot).tolist()}
    start = takeoff_line(n)
    perms = [list(range(n - 1, -1, -1))]
    for _ in range(200):
        if len(perms) == 4:
            break
        p = [int(x) for x in rng.permutation(n)]
        if all(p[i] != i for i in range(n)) and p not in perms:
            perms.append(p)
    for j, p in enumerate(perms):
        out[f"swap_{j}"] = {"kind": "goto", "goals": {f"cf{i}": [float(start[p[i], 0]), -0.9, 0.5] for i in range(n)}}
    for speed in (0.2, 0.3, 0.4):
        cx, cy = rng.uniform(-0.1, 0.1, 2)
        out[f"figure8_{speed}"] = {"kind": "figure8", "figure8": {"center": [float(cx), float(cy)], "z": 0.75, "width": 1.0,
                                                                  "length": 1.6, "rotation": 0.0, "speed": speed}}
    return out


def _shape_2d(name: str, n: int, sp: float, rng: np.random.Generator) -> np.ndarray | None:
    if name in ("grid", "hex"):
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        idx = np.arange(n)
        x = idx % cols - (cols - 1) / 2 + (0.5 * ((idx // cols) % 2) if name == "hex" else 0.0)
        y = (idx // cols - (rows - 1) / 2) * (np.sqrt(3) / 2 if name == "hex" else 1.0)
        return sp * np.column_stack([x, y])
    if name == "rings":
        pts, r = [np.zeros(2)], sp
        while len(pts) < n:
            k = min(int(2 * np.pi * r / sp), n - len(pts))
            a = 2 * np.pi * np.arange(k) / k + rng.uniform(0, 2 * np.pi)
            pts += list(r * np.column_stack([np.cos(a), np.sin(a)]))
            r += sp
        return np.array(pts[:n])
    if name == "jitter":
        return _shape_2d("grid", n, sp, rng) + rng.uniform(-0.05, 0.05, (n, 2))
    if name == "scatter":
        pts = []
        for _ in range(4000):
            q = rng.uniform([-0.93, -1.08], [0.93, 1.08])
            if all(np.linalg.norm(q - p) >= sp for p in pts):
                pts.append(q)
                if len(pts) == n:
                    return np.array(pts)
        return None
    raise ValueError(name)


def large_task_set(n: int, rng: np.random.Generator) -> dict:
    from deploy.readiness import takeoff_line
    from deploy.task import _check_points
    from tasks.targets import assign_slots
    from envs.arena import ARENA_HI, ARENA_LO
    lo, hi = np.tile(ARENA_LO, (n, 1)), np.tile(ARENA_HI, (n, 1))
    names = [f"cf{i}" for i in range(n)]
    start = takeoff_line(n)
    out = {"hover": {"kind": "hover"}}
    for shape in ("grid", "hex", "rings", "jitter", "scatter"):
        for _ in range(200):
            xy = _shape_2d(shape, n, float(rng.uniform(0.4, 0.5)), rng)
            if xy is None:
                continue
            a = rng.uniform(0, 2 * np.pi)
            xy = xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            xy = xy - xy.mean(0) + rng.uniform(-0.15, 0.15, 2)
            pts = np.column_stack([xy, np.full(n, rng.uniform(0.6, 0.9))])
            pts = assign_slots(start, pts, lo, hi)
            if not _check_points(pts, lo, hi, names):
                out[f"formation_{shape}"] = {"kind": "formation", "points": pts.tolist()}
                break
    perms = [list(range(n - 1, -1, -1))]
    for _ in range(200):
        if len(perms) == 4:
            break
        q = [int(x) for x in rng.permutation(n)]
        if all(q[i] != i for i in range(n)) and q not in perms:
            perms.append(q)
    for j, q in enumerate(perms):
        out[f"swap_{j}"] = {"kind": "goto", "goals": {f"cf{i}": start[q[i]].tolist() for i in range(n)}}
    r = max(0.75, n * 0.45 / (2 * np.pi))
    if r <= min(-ARENA_LO[0], ARENA_HI[0]) - 0.15:
        a0 = rng.uniform(0, 2 * np.pi)
        ring = np.array([[r * np.cos(a0 + 2 * np.pi * i / n), r * np.sin(a0 + 2 * np.pi * i / n), 0.7] for i in range(n)])
        out["cross"] = {"kind": "goto", "start": ring.tolist(),
                        "goals": {f"cf{i}": [-ring[i, 0], -ring[i, 1], 0.7] for i in range(n)}}
    for speed in (0.2, 0.3, 0.4):
        out[f"figure8_{speed}"] = {"kind": "figure8", "figure8": {"center": [0.0, 0.0], "z": 0.75, "width": 1.6,
                                                                  "length": 2.0, "rotation": 0.0, "speed": speed}}
    return out


def sweep_jobs(drones, seeds, task_seed, conditions, skills=None, speeds=SPEEDS):
    jobs = []
    for n in drones:
        tasks = task_set(n, np.random.default_rng(task_seed * 100 + n))
        for (tname, task), cond, seed in itertools.product(tasks.items(), conditions, seeds):
            for name in skills or SKILLS:
                policy, adapter = skill_paths(name)
                for sp in speeds:
                    jobs.append({"drones": n, "task_name": tname, "task": task, "speed_limit": sp, "plant": "crazyflie",
                                 "condition": cond, "seed": seed, "policy": policy, "adapter": adapter, "skill": name})
    return jobs


def run_sweep(jobs, out: Path, workers: int):
    from deploy.readiness import run_one
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} flights", flush=True)
    with Pool(workers) as pool, out.open("w") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4), 1):
            f.write(json.dumps(row) + "\n")
            if i % 200 == 0 or i == len(jobs):
                f.flush()
                print(f"{i}/{len(jobs)} done", flush=True)


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if r["status"] != "rejected"]


def build_cards(rows: list[dict]) -> dict:
    acc = defaultdict(lambda: {"flights": 0, "ok": 0, "times": [], "errors": [], "closest": math.inf})
    for r in rows:
        c = acc[(r["skill"], r["speed_limit"], r["kind"], r["drones"])]
        c["flights"] += 1
        c["closest"] = min(c["closest"], r["min_separation_m"])
        if r["status"] == "ok":
            c["ok"] += 1
            if r["kind"] == "figure8":
                c["errors"].append(r["final_error_cm"])
            else:
                c["times"].append(r["reached_s"])
    cards = []
    for (skill, speed, kind, n), c in sorted(acc.items()):
        cards.append({"skill": skill, "speed": speed, "kind": kind, "drones": n, "flights": c["flights"], "ok": c["ok"],
                      "mean_time_s": round(float(np.mean(c["times"])), 2) if c["times"] else None,
                      "mean_error_cm": round(float(np.mean(c["errors"])), 2) if c["errors"] else None,
                      "closest_m": round(c["closest"], 3)})
    return {"speeds": list(SPEEDS), "skills": {k: v["label"] for k, v in SKILLS.items()}, "cards": cards}


def lower_bound(ok: int, n: int, z: float = 1.64) -> float:
    if n == 0:
        return 0.0
    p = ok / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d


def load_cards(path: Path = CARDS) -> dict:
    return json.loads(Path(path).read_text())


def select(cards: dict, kind: str, drones: int, cap: float, min_confidence: float = 0.9, task: dict | None = None) -> dict:
    entries = [c for c in cards["cards"] if c["kind"] == kind and c["speed"] <= cap + 1e-9]
    if kind == "figure8" and task and entries:
        need = float((task.get("figure8") or {}).get("speed", 0.0)) / (0.8 * float(task.get("speed") or 1.0))
        fast = [c for c in entries if c["speed"] >= need - 1e-9]
        entries = fast or [c for c in entries if c["speed"] == max(e["speed"] for e in entries)]
    if not entries:
        return {"skill": DEFAULT[0], "speed": min(DEFAULT[1], cap), "reason": f"no skill card for {kind}; using the default"}
    sizes = sorted({c["drones"] for c in entries})
    n = min(sizes, key=lambda s: (abs(s - drones), -s))
    entries = [c for c in entries if c["drones"] == n]
    for c in entries:
        c["confidence"] = lower_bound(c["ok"], c["flights"])
        c["cost"] = c["mean_error_cm"] if kind == "figure8" else c["mean_time_s"]
        if c["cost"] is None:
            c["cost"] = math.inf
    reliable = [c for c in entries if c["confidence"] >= min_confidence]
    if reliable:
        best = min(reliable, key=lambda c: (c["cost"], -c["confidence"], c["speed"]))
        why = "fastest" if kind != "figure8" else "most accurate"
        reason = (f"{why} skill that succeeded in at least {min_confidence:.0%} of {kind} flights with {n} drones "
                  f"(lower bound; {best['ok']}/{best['flights']} succeeded)")
    else:
        best = max(entries, key=lambda c: (c["confidence"], -c["cost"], -c["speed"]))
        reason = (f"no skill reached {min_confidence:.0%} on {kind} with {n} drones; most reliable one "
                  f"({best['ok']}/{best['flights']} succeeded)")
    return {"skill": best["skill"], "speed": best["speed"], "reason": reason,
            "success": round(best["ok"] / best["flights"], 3), "card_drones": n}


def evaluate(cards: dict, rows: list[dict], caps, min_confidence: float) -> dict:
    groups = defaultdict(dict)
    for r in rows:
        key = (r["drones"], r["task_name"], r["condition"], r["seed"])
        groups[key][(r["skill"], r["speed_limit"])] = r
    names = sorted({r["skill"] for r in rows})
    complete = {k: v for k, v in groups.items() if len(v) == len(names) * len(SPEEDS)}

    def score(picked):
        ok = [r["status"] == "ok" for r in picked]
        times = [r["reached_s"] for r in picked if r["status"] == "ok" and r["kind"] != "figure8"]
        errs = [r["final_error_cm"] for r in picked if r["status"] == "ok" and r["kind"] == "figure8"]
        by_kind = defaultdict(list)
        for r in picked:
            by_kind[r["kind"]].append(r["status"] == "ok")
        return {"flights": len(picked), "success": round(100 * float(np.mean(ok)), 1),
                "mean_time_s": round(float(np.mean(times)), 2) if times else None,
                "figure8_error_cm": round(float(np.mean(errs)), 1) if errs else None,
                "crashes": int(sum(r["crashed"] for r in picked)),
                "by_kind": {k: round(100 * float(np.mean(v)), 1) for k, v in by_kind.items()}}

    report = {"groups": len(complete), "caps": {}}
    for cap in caps:
        res = {}
        picks = defaultdict(int)
        chosen = []
        for (n, _, _, _), runs in complete.items():
            first = next(iter(runs.values()))
            f8 = {"figure8": {"speed": float(first["task_name"].split("_")[1])}} if first["kind"] == "figure8" else None
            s = select(cards, first["kind"], n, cap, min_confidence, f8)
            picks[f"{s['skill']}@{s['speed']}"] += 1
            chosen.append(runs[(s["skill"], s["speed"])])
        res["selector"] = score(chosen)
        res["selector_picks"] = dict(sorted(picks.items(), key=lambda kv: -kv[1]))
        for name in names:
            for sp in SPEEDS:
                if sp <= cap + 1e-9:
                    res[f"{name}@{sp}"] = score([runs[(name, sp)] for runs in complete.values()])
        report["caps"][str(cap)] = res
    return report


def main():
    ap = argparse.ArgumentParser(description="Skill library: build skill cards on Crazyflie physics, select, evaluate.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--drones", default="3,4,6")
    s.add_argument("--seeds", default="0,1,2")
    s.add_argument("--task-seed", type=int, default=0)
    s.add_argument("--conditions", default="nominal,harsh,windy")
    s.add_argument("--workers", type=int, default=28)
    s.add_argument("--skills", default="all")
    s.add_argument("--out", required=True)
    c = sub.add_parser("cards")
    c.add_argument("--sweep", required=True)
    c.add_argument("--out", default=str(CARDS))
    e = sub.add_parser("evaluate")
    e.add_argument("--sweep", required=True)
    e.add_argument("--cards", default=str(CARDS))
    e.add_argument("--caps", default="0.5,0.8")
    e.add_argument("--min-confidence", type=float, default=0.9)
    e.add_argument("--out")
    q = sub.add_parser("select")
    q.add_argument("--kind", required=True, choices=KINDS)
    q.add_argument("--drones", type=int, required=True)
    q.add_argument("--cap", type=float, default=0.8)
    q.add_argument("--cards", default=str(CARDS))
    args = ap.parse_args()
    if args.cmd == "sweep":
        jobs = sweep_jobs([int(x) for x in args.drones.split(",")], [int(x) for x in args.seeds.split(",")],
                          args.task_seed, args.conditions.split(","),
                          None if args.skills == "all" else (MIXED_SKILLS if args.skills == "mixed" else args.skills.split(",")))
        run_sweep(jobs, Path(args.out), args.workers)
    elif args.cmd == "cards":
        cards = build_cards(load_rows(Path(args.sweep)))
        Path(args.out).write_text(json.dumps(cards, indent=1))
        print(f"{len(cards['cards'])} cards written to {args.out}")
    elif args.cmd == "evaluate":
        rep = evaluate(load_cards(Path(args.cards)), load_rows(Path(args.sweep)),
                       [float(x) for x in args.caps.split(",")], args.min_confidence)
        text = json.dumps(rep, indent=1)
        if args.out:
            Path(args.out).write_text(text)
        print(text)
    else:
        print(json.dumps(select(load_cards(Path(args.cards)), args.kind, args.drones, args.cap), indent=1))


if __name__ == "__main__":
    main()


def path_conflict(start, goals, radius: float = 0.3, steps: int = 41) -> float:
    start = np.asarray(start, dtype=np.float64)
    goals = np.asarray(goals, dtype=np.float64)
    n = len(start)
    if n < 2:
        return 0.0
    t = np.linspace(0.0, 1.0, steps)[:, None, None]
    path = start[None] + t * (goals - start)[None]
    d = np.linalg.norm(path[:, :, None, :2] - path[:, None, :, :2], axis=-1).min(0)
    iu = np.triu_indices(n, 1)
    return float(np.mean(d[iu] < radius))
