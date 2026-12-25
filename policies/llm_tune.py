from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from envs.swarm_core import DEFAULT_REWARD, merge_env_config
from envs.swarm_env import SwarmEnv, rollout
from policies.benchmark import CASES
from policies.loader import load_policy
from policies.train_ppo import RUNS_DIR, train_one
from robots.capabilities import fleet_constraints

ROOT = Path(__file__).resolve().parents[1]
TASKS = [v or t for t, v in CASES]

ENV_TEXT = """A swarm of 10 Crazyflie drones is trained with PPO in a point-mass simulator. One shared policy runs on
every drone and outputs a velocity command, which passes through a collision filter before it reaches the drone.
Training episodes are a random mix of three task kinds:
- formation: fly to the slots of a static shape (circle, line, grid, triangle, scatter),
- figure8: follow slots that move along a figure-8 path, at a random speed,
- swap: drones exchange places (variants antipodal, rows, pairs, shuffle), so their paths cross.
Each drone has its own speed limit and allowed box; some fleets are mixed.

Per-drone reward at every step:
  progress * (reduction in distance to target)  - distance * (distance to target)
  + precision * exp(-(distance / precision_sigma)^2)  - collision * (in contact with another drone)
  - proximity * (how far inside safe_dist the nearest drone is)  - smooth * (change in command)^2
  - boundary * (box violation)  - intervention * (how much the collision filter changed the command)

Each trial trains a new PPO policy from scratch for {steps} steps with the settings given, then is scored on
held-out validation episodes with the collision filter on: {episodes} episodes for each of 2 fleets x 6 tasks
({tasks}). The score is the fraction of episodes in which every drone reaches its target with no collision.
Reward values do not change the score directly: only the behaviour they teach does."""

SCHEMA_NOTE = """Propose {k} new settings that you expect to score higher than every trial so far. Make them
differ from each other and from past trials, so each trial teaches something. Base every choice on the results:
say which result led to it. Every value must lie inside its range."""


def get_path(d: dict, path: str):
    for k in path.split("."):
        d = (d or {}).get(k)
    return d


def set_path(d: dict, path: str, value):
    *head, last = path.split(".")
    for k in head:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[last] = value


def base_config(spec: dict) -> dict:
    cfg = yaml.safe_load((ROOT / spec["base_config"]).read_text())
    cfg["env"] = merge_env_config(cfg.get("env"))
    return cfg


def space_with_defaults(spec: dict, base: dict) -> dict:
    out = {}
    for name, s in spec["space"].items():
        default = s.get("default", get_path(base, name))
        if default is None and name.startswith("env.reward."):
            default = DEFAULT_REWARD[name.rsplit(".", 1)[1]]
        if default is None:
            raise SystemExit(f"no default for {name}: give one in the config")
        out[name] = {**s, "default": float(default)}
    return out


def clamp(space: dict, settings: dict) -> dict:
    out = {}
    for name, s in space.items():
        v = settings.get(name, s["default"])
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = s["default"]
        if not math.isfinite(v):
            v = s["default"]
        out[name] = min(max(v, float(s["low"])), float(s["high"]))
    return out


def random_settings(space: dict, rng: random.Random) -> dict:
    out = {}
    for name, s in space.items():
        lo, hi = float(s["low"]), float(s["high"])
        out[name] = math.exp(rng.uniform(math.log(lo), math.log(hi))) if s.get("log") else rng.uniform(lo, hi)
    return out


def trial_config(spec: dict, base: dict, settings: dict, name: str) -> dict:
    cfg = copy.deepcopy(base)
    cfg["name"] = name
    cfg["total_timesteps"] = int(spec["trial_timesteps"])
    cfg.pop("seeds", None)
    for path, v in settings.items():
        set_path(cfg, path, v)
    return cfg


def evaluate(run_dir: Path, env_cfg: dict, ev: dict) -> dict:
    policy = load_policy(run_dir, ev.get("model", "model_final"))
    cfg = {**env_cfg, "collision_filter": {**env_cfg["collision_filter"], "enabled": True}}
    rows = []
    for fleet in ev.get("fleets", ["homogeneous_10", "mixed_10"]):
        env = SwarmEnv(cfg, fleet=fleet_constraints(fleet), seed=0)
        for task, variant in CASES:
            ms = [rollout(env, policy, task, variant, seed=int(ev["seed"]) + e)["metrics"]
                  for e in range(int(ev["episodes"]))]
            rows.append({"fleet": fleet, "task": variant or task,
                         "safe_success": np.mean([m["safe_success"] for m in ms]),
                         "collisions": np.mean([m["collisions"] for m in ms]),
                         "tail_err": np.mean([m["tail_err"] for m in ms])})
    df = pd.DataFrame(rows)
    by_task = df.groupby("task").mean(numeric_only=True)
    return {"score": float(df.safe_success.mean()),
            "per_task": {t: round(float(by_task.loc[t, "safe_success"]), 3) for t in TASKS},
            "collisions": round(float(df.collisions.mean()), 3),
            "tail_err": round(float(df.tail_err.mean()), 4)}


def training_summary(run_dir: Path) -> dict:
    try:
        d = pd.read_csv(run_dir / "progress.csv")
    except (OSError, pd.errors.EmptyDataError):
        return {}
    tail = d.tail(max(1, len(d) // 10))
    out = {"final_train_safe_success": tail.get("swarm/safe_success"), "final_train_return": tail.get("rollout/ep_rew_mean")}
    return {k: round(float(v.mean()), 3) for k, v in out.items() if v is not None and v.notna().any()}


def history_text(space: dict, trials: list[dict]) -> str:
    lines = []
    for t in trials:
        changed = {k: round(v, 5) for k, v in t["settings"].items() if not math.isclose(v, space[k]["default"])}
        lines.append(f"trial {t['trial']} ({t['source']}, seed {t['seed']}): score {t['score']:.3f}; per task {t['per_task']}; "
                     f"collisions/episode {t['collisions']}; final tracking error {t['tail_err']} m; "
                     f"training {t.get('train', {})}; settings changed from default: {changed or 'none'}")
    return "\n".join(lines)


def build_prompt(spec: dict, space: dict, trials: list[dict], k: int) -> str:
    ev = spec["eval"]
    params = "\n".join(f"- {n}: range [{s['low']}, {s['high']}]{' (log scale)' if s.get('log') else ''}, "
                       f"default {s['default']}. {s.get('desc', '')}" for n, s in space.items())
    base = [t for t in trials if t["source"] == "baseline"]
    noise = ""
    if len(base) > 1:
        sc = [t["score"] for t in base]
        noise = (f"\nThe default settings scored {', '.join(f'{s:.3f}' for s in sc)} on different seeds, so "
                 f"differences smaller than about {max(sc) - min(sc):.3f} may be noise.")
    return (ENV_TEXT.format(steps=f"{int(spec['trial_timesteps']):,}", episodes=ev["episodes"], tasks=", ".join(TASKS))
            + "\n\nSettings you can change:\n" + params
            + "\n\nTrials so far:\n" + history_text(space, trials) + noise
            + "\n\n" + SCHEMA_NOTE.format(k=k))


def answer_schema(space: dict) -> dict:
    settings = {"type": "object", "properties": {n: {"type": "number"} for n in space}, "required": list(space)}
    return {"type": "object", "required": ["analysis", "candidates"], "properties": {
        "analysis": {"type": "string"},
        "candidates": {"type": "array", "items": {"type": "object", "required": ["reason", "settings"],
                                                  "properties": {"reason": {"type": "string"}, "settings": settings}}}}}


def ask_llm(llm: dict, prompt: str, schema: dict, temperature: float) -> tuple[dict, dict]:
    payload = {"model": llm["model"], "stream": False, "format": schema,
               "messages": [{"role": "user", "content": prompt}],
               "options": {"temperature": temperature, "num_ctx": int(llm.get("num_ctx", 32768)),
                           "num_predict": int(llm.get("num_predict", 16000))}}
    if llm.get("think") is not None:
        payload["think"] = llm["think"]
    req = urllib.request.Request(f"{llm.get('url', 'http://localhost:11434')}/api/chat",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=int(llm.get("timeout", 1800))) as r:
        out = json.loads(r.read().decode())
    if "error" in out:
        raise RuntimeError(out["error"])
    if out.get("done_reason") == "length":
        raise RuntimeError(f"answer cut off at {out.get('eval_count')} tokens")
    return json.loads(out["message"]["content"]), out


def propose(spec: dict, space: dict, trials: list[dict], k: int, rng: random.Random, log_dir: Path, rnd: int) -> list[dict]:
    if spec["mode"] == "random":
        return [{"source": "random", "reason": "", "settings": random_settings(space, rng)} for _ in range(k)]
    llm, prompt, schema = spec["llm"], build_prompt(spec, space, trials, k), answer_schema(space)
    (log_dir / f"round_{rnd:02d}_prompt.txt").write_text(prompt)
    temp = float(llm.get("temperature", 0.4))
    for attempt in range(int(llm.get("attempts", 3))):
        t0 = time.time()
        try:
            ans, raw = ask_llm(llm, prompt, schema, min(1.0, temp + 0.3 * attempt))
        except Exception as e:
            print(f"[tune] round {rnd} LLM attempt {attempt + 1} failed: {e}", flush=True)
            continue
        (log_dir / f"round_{rnd:02d}_answer.json").write_text(json.dumps(
            {"answer": ans, "thinking": raw["message"].get("thinking"), "tokens": raw.get("eval_count"),
             "seconds": round(time.time() - t0, 1)}, indent=1))
        cands = [c for c in ans.get("candidates", []) if isinstance(c, dict) and isinstance(c.get("settings"), dict)]
        print(f"[tune] round {rnd}: LLM gave {len(cands)} candidates in {time.time() - t0:.0f} s, "
              f"{raw.get('eval_count')} tokens", flush=True)
        if cands:
            out = [{"source": "llm", "reason": str(c.get("reason", "")), "settings": clamp(space, c["settings"])}
                   for c in cands[:k]]
            return out + [{"source": "random_fallback", "reason": "", "settings": random_settings(space, rng)}
                          for _ in range(k - len(out))]
    print(f"[tune] round {rnd}: no usable LLM answer, falling back to random settings", flush=True)
    return [{"source": "random_fallback", "reason": "", "settings": random_settings(space, rng)} for _ in range(k)]


def write_status(out: Path, **kw):
    (out / "status.json").write_text(json.dumps({**kw, "updated_at": datetime.now().isoformat(timespec="seconds")}, indent=1))


def run_trial(spec, base, space, out, trials, idx, cand, seed):
    name = f"{spec['name']}_t{idx:02d}"
    run_dir = train_one(trial_config(spec, base, cand["settings"], name), seed)
    t = {"trial": idx, "seed": seed, **cand, "run": run_dir.name, "train": training_summary(run_dir),
         **evaluate(run_dir, base["env"], spec["eval"])}
    trials.append(t)
    with open(out / "trials.jsonl", "a") as f:
        f.write(json.dumps(t) + "\n")
    best = max(trials, key=lambda x: x["score"])
    print(f"[tune] trial {idx} ({cand['source']}): score {t['score']:.3f}  per task {t['per_task']}  "
          f"best {best['score']:.3f} (trial {best['trial']})", flush=True)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/llm_tune.yaml")
    ap.add_argument("--mode", choices=["llm", "random"], help="override the mode in the config")
    ap.add_argument("--name", help="override the search name")
    ap.add_argument("--resume", type=Path, help="search folder to continue")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--trial-timesteps", type=int)
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    for key, val in (("mode", args.mode), ("name", args.name), ("rounds", args.rounds),
                     ("trial_timesteps", args.trial_timesteps)):
        if val is not None:
            spec[key] = val
    if args.resume:
        out = args.resume
        spec = yaml.safe_load((out / "search.yaml").read_text())
        f = out / "trials.jsonl"
        trials = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    else:
        out = RUNS_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{spec['name']}_search"
        out.mkdir(parents=True)
        (out / "search.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        trials = []
    base = base_config(spec)
    space = space_with_defaults(spec, base)
    (out / "llm").mkdir(exist_ok=True)
    rng = random.Random(int(spec.get("seed", 0)) + len(trials))
    seed, k, rounds = int(spec.get("seed", 0)), int(spec["candidates"]), int(spec["rounds"])
    defaults = {n: s["default"] for n, s in space.items()}
    print(f"[tune] {spec['mode']} search, folder {out}", flush=True)

    for s in spec.get("baseline_seeds", [seed]):
        if not any(t["source"] == "baseline" and t["seed"] == s for t in trials):
            write_status(out, state="running", phase=f"baseline seed {s}", trials=len(trials))
            run_trial(spec, base, space, out, trials, len(trials), {"source": "baseline", "reason": "", "settings": defaults}, s)

    done_rounds = len({t["round"] for t in trials if "round" in t})
    for rnd in range(done_rounds, rounds):
        write_status(out, state="running", phase=f"round {rnd + 1}/{rounds}: proposing", trials=len(trials))
        for cand in propose(spec, space, trials, k, rng, out / "llm", rnd):
            write_status(out, state="running", phase=f"round {rnd + 1}/{rounds}: training", trials=len(trials))
            run_trial(spec, base, space, out, trials, len(trials), {**cand, "round": rnd}, seed)

    best = max(trials, key=lambda x: x["score"])
    write_status(out, state="finished", trials=len(trials), best_trial=best["trial"], best_score=best["score"])
    (out / "best_settings.yaml").write_text(yaml.safe_dump({"trial": best["trial"], "score": best["score"],
                                                            "settings": best["settings"]}, sort_keys=False))
    print(f"[tune] finished: best trial {best['trial']} score {best['score']:.3f}, {out}", flush=True)


if __name__ == "__main__":
    main()
