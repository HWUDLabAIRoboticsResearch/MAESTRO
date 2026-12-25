from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from envs.swarm_env import SwarmEnv, rollout
from policies.adapter import ADAPTER_DEFAULTS, CommandAdapter, with_filter
from policies.benchmark import CASES
from policies.llm_tune import ask_llm, clamp, random_settings, write_status
from policies.loader import load_policy_file
from policies.train_ppo import RUNS_DIR
from robots.capabilities import fleet_constraints

ROOT = Path(__file__).resolve().parents[1]
TASKS = [v or t for t, v in CASES]

ENV_TEXT = """A swarm of 10 Crazyflie drones is flown in a point-mass simulator by one trained PPO policy, shared by every
drone. The policy is frozen. Each step (0.1 s) it outputs a velocity command per drone, in units of that drone's speed
limit; the command then passes through a collision filter (a control barrier function) that changes it only as much
as needed to keep drones apart, and goes to the drone. Drones have different speed limits and allowed boxes.
Tasks (each episode is one of them):
- formation: fly to the slots of a static shape,
- figure8: follow slots that move along a figure-8 path at a random speed,
- swap variants antipodal, rows, pairs, shuffle: drones exchange places, so their paths cross.
An episode succeeds if every drone ends close to its target and no two drones ever touch (contact is 0.15 m).

You tune settings applied around the frozen policy, without retraining it.
Command adapter, applied to the policy's command before the filter (in units of the drone's speed limit):
  command = speed * policy command + lead * target velocity + track * position error to the target
            - sep * (push away from each neighbour closer than sep_radius, growing linearly as it gets closer)
Collision filter: it keeps each pair's scaled distance above d_safe (vertical distance counts half); gamma sets how
fast drones may close in on each other near that boundary (higher = brakes later and harder); lookahead predicts
positions that many seconds ahead from the current velocity before checking distances (higher = reacts earlier);
deadlock_bias adds a small sideways nudge that helps drones slide past each other instead of stopping head-on.

Each trial is scored on {episodes} validation episodes for each of 2 fleets x 6 tasks ({tasks}), with the filter on.
The score is the share of episodes that succeed. The episodes are identical for every trial, and the same settings
always give the same score."""

ASK = """Propose {k} new settings that you expect to score higher than every trial so far. Make them differ from each
other and from past trials, so each trial teaches something. Base every choice on the results: say which result led
to it. Every value must lie inside its range."""


def defaults(spec: dict, env_cfg: dict) -> dict:
    cf = env_cfg.get("collision_filter") or {}
    out = {}
    for name, s in spec["space"].items():
        group, key = name.split(".", 1)
        d = s.get("default", ADAPTER_DEFAULTS.get(key) if group == "adapter" else cf.get(key))
        if d is None:
            raise SystemExit(f"no default for {name}: give one in the config")
        out[name] = float(d)
    return out


def nested(settings: dict) -> dict:
    out = {"adapter": {}, "filter": {}}
    for name, v in settings.items():
        group, key = name.split(".", 1)
        out[group][key] = round(float(v), 5)
    return out


_W: dict = {}


def _init(model_path: str):
    torch.set_num_threads(1)
    _W["policy"] = load_policy_file(Path(model_path))


def _job(args):
    env_cfg, fleet, task, variant, seeds, adapter = args
    env = SwarmEnv(env_cfg, fleet=fleet_constraints(fleet), seed=0)
    fn = CommandAdapter(_W["policy"], **adapter)
    return fleet, variant or task, [rollout(env, fn, task, variant, seed=s)["metrics"] for s in seeds]


def evaluate(pool, env_cfg: dict, settings: dict, ev: dict, enabled: bool = True) -> dict:
    s = nested(settings)
    cfg = with_filter(env_cfg, s["filter"], enabled=enabled)
    seeds = [int(ev["seed"]) + e for e in range(int(ev["episodes"]))]
    chunk = int(ev.get("chunk", 10))
    jobs = [(cfg, fleet, task, variant, seeds[i:i + chunk], s["adapter"])
            for fleet in ev["fleets"] for task, variant in CASES for i in range(0, len(seeds), chunk)]
    rows = [{"fleet": f, "task": t, **{k: m[k] for k in ("safe_success", "collisions", "tail_err", "min_separation",
                                                        "filter_intervention")}}
            for f, t, ms in pool.map(_job, jobs) for m in ms]
    df = pd.DataFrame(rows)
    g = df.groupby("task")
    per = lambda col, fn="mean": {t: round(float(getattr(g[col], fn)().loc[t]), 3) for t in TASKS}
    return {"score": round(float(df.safe_success.mean()), 4), "per_task": per("safe_success"),
            "tail_err": per("tail_err"), "collisions": round(float(df.collisions.mean()), 3),
            "min_separation": round(float(df.min_separation.min()), 3),
            "filter_intervention": round(float(df.filter_intervention.mean()), 3)}


def history_text(base: dict, trials: list[dict]) -> str:
    lines = []
    for t in trials:
        changed = {k: round(v, 4) for k, v in t["settings"].items() if not math.isclose(v, base[k])}
        lines.append(f"trial {t['trial']} ({t['source']}): score {t['score']:.3f}; success per task {t['per_task']}; "
                     f"final tracking error per task (m) {t['tail_err']}; collisions/episode {t['collisions']}; "
                     f"closest approach {t['min_separation']} m; mean filter correction {t['filter_intervention']}; "
                     f"settings changed from default: {changed or 'none'}")
    return "\n".join(lines)


def build_prompt(spec: dict, base: dict, trials: list[dict], reference: dict, k: int) -> str:
    params = "\n".join(f"- {n}: range [{s['low']}, {s['high']}]{' (log scale)' if s.get('log') else ''}, "
                       f"default {base[n]}. {s.get('desc', '')}" for n, s in spec["space"].items())
    ref = (f"\nFor reference, the default settings with the filter switched off: success per task {reference['per_task']}; "
           f"final tracking error per task (m) {reference['tail_err']}; collisions/episode {reference['collisions']}.")
    return (ENV_TEXT.format(episodes=spec["eval"]["episodes"], tasks=", ".join(TASKS))
            + "\n\nSettings you can change:\n" + params + ref
            + "\n\nTrials so far (filter on):\n" + history_text(base, trials) + "\n\n" + ASK.format(k=k))


def answer_schema(space: dict) -> dict:
    settings = {"type": "object", "properties": {n: {"type": "number"} for n in space}, "required": list(space)}
    return {"type": "object", "required": ["analysis", "candidates"], "properties": {
        "analysis": {"type": "string"},
        "candidates": {"type": "array", "items": {"type": "object", "required": ["reason", "settings"],
                                                  "properties": {"reason": {"type": "string"}, "settings": settings}}}}}


def propose(spec, space, base, trials, reference, k, rng, log_dir, rnd):
    if spec["mode"] == "random":
        return [{"source": "random", "reason": "", "settings": random_settings(space, rng)} for _ in range(k)]
    llm, prompt = spec["llm"], build_prompt(spec, base, trials, reference, k)
    (log_dir / f"round_{rnd:02d}_prompt.txt").write_text(prompt)
    temp = float(llm.get("temperature", 0.4))
    for attempt in range(int(llm.get("attempts", 3))):
        t0 = time.time()
        try:
            ans, raw = ask_llm(llm, prompt, answer_schema(space), min(1.0, temp + 0.3 * attempt))
        except Exception as e:
            print(f"[adapt] round {rnd} LLM attempt {attempt + 1} failed: {e}", flush=True)
            continue
        (log_dir / f"round_{rnd:02d}_answer.json").write_text(json.dumps(
            {"answer": ans, "thinking": raw["message"].get("thinking"), "tokens": raw.get("eval_count"),
             "seconds": round(time.time() - t0, 1)}, indent=1))
        cands = [c for c in ans.get("candidates", []) if isinstance(c, dict) and isinstance(c.get("settings"), dict)]
        print(f"[adapt] round {rnd}: LLM gave {len(cands)} candidates in {time.time() - t0:.0f} s, "
              f"{raw.get('eval_count')} tokens", flush=True)
        if cands:
            out = [{"source": "llm", "reason": str(c.get("reason", "")),
                    "settings": clamp(space, {**base, **c["settings"]})} for c in cands[:k]]
            return out + [{"source": "random_fallback", "reason": "", "settings": random_settings(space, rng)}
                          for _ in range(k - len(out))]
    print(f"[adapt] round {rnd}: no usable LLM answer, falling back to random settings", flush=True)
    return [{"source": "random_fallback", "reason": "", "settings": random_settings(space, rng)} for _ in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/adapter_tune.yaml")
    ap.add_argument("--mode", choices=["llm", "random"], help="override the mode in the config")
    ap.add_argument("--name", help="override the search name")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--candidates", type=int)
    ap.add_argument("--episodes", type=int, help="override validation episodes per fleet and task")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    for key, val in (("mode", args.mode), ("name", args.name), ("rounds", args.rounds),
                     ("candidates", args.candidates), ("workers", args.workers)):
        if val is not None:
            spec[key] = val
    if args.episodes is not None:
        spec["eval"]["episodes"] = args.episodes
    model = ROOT / spec["policy"]
    env_cfg = yaml.safe_load((model.parent / "config.yaml").read_text())["env"]
    space = {n: {**s} for n, s in spec["space"].items()}
    base = defaults(spec, env_cfg)
    for n in space:
        space[n]["default"] = base[n]

    out = RUNS_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{spec['name']}_{spec['mode']}_search"
    (out / "llm").mkdir(parents=True)
    (out / "search.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    rng = random.Random(int(spec.get("seed", 0)))
    k, rounds, trials = int(spec["candidates"]), int(spec["rounds"]), []
    print(f"[adapt] {spec['mode']} search around {spec['policy']}, folder {out}", flush=True)

    def record(t):
        trials.append(t)
        with open(out / "trials.jsonl", "a") as f:
            f.write(json.dumps(t) + "\n")
        best = max(trials, key=lambda x: x["score"])
        print(f"[adapt] trial {t['trial']} ({t['source']}): score {t['score']:.3f}  per task {t['per_task']}  "
              f"best {best['score']:.3f} (trial {best['trial']})", flush=True)

    with get_context("fork").Pool(int(spec.get("workers", 16)), initializer=_init, initargs=(str(model),)) as pool:
        write_status(out, state="running", phase="baseline", trials=0)
        reference = evaluate(pool, env_cfg, base, spec["eval"], enabled=False)
        (out / "reference_filter_off.json").write_text(json.dumps(reference, indent=1))
        record({"trial": 0, "round": -1, "source": "baseline", "reason": "", "settings": base,
                **evaluate(pool, env_cfg, base, spec["eval"])})
        for rnd in range(rounds):
            write_status(out, state="running", phase=f"round {rnd + 1}/{rounds}", trials=len(trials))
            for cand in propose(spec, space, base, trials, reference, k, rng, out / "llm", rnd):
                record({"trial": len(trials), "round": rnd, **cand, **evaluate(pool, env_cfg, cand["settings"], spec["eval"])})

    best = max(trials, key=lambda x: x["score"])
    write_status(out, state="finished", trials=len(trials), best_trial=best["trial"], best_score=best["score"])
    (out / "best_settings.yaml").write_text(yaml.safe_dump(
        {"trial": best["trial"], "score": best["score"], **nested(best["settings"])}, sort_keys=False))
    print(f"[adapt] finished: best trial {best['trial']} score {best['score']:.3f}, {out}", flush=True)


if __name__ == "__main__":
    main()
