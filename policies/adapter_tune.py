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
from policies.adapter import ADAPTER_DEFAULTS, CommandAdapter, per_drone, with_filter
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

ENV_TEXT_OFF = """A swarm of 10 Crazyflie drones is flown in a point-mass simulator by one trained PPO policy, shared by every
drone. The policy is frozen. Each step (0.1 s) it outputs a velocity command per drone, in units of that drone's speed
limit. The collision filter is switched off, so the command goes straight to the drone and nothing else keeps drones
apart. Drones have different speed limits and allowed boxes.
Tasks (each episode is one of them):
- formation: fly to the slots of a static shape,
- figure8: follow slots that move along a figure-8 path at a random speed,
- swap variants antipodal, rows, pairs, shuffle: drones exchange places, so their paths cross.
An episode succeeds if every drone ends close to its target and no two drones ever touch (contact is 0.15 m).

You tune settings applied around the frozen policy, without retraining it.
Command adapter, applied to the policy's command before it is sent (in units of the drone's speed limit):
  command = speed * policy command + lead * target velocity + track * position error to the target
            - sep * (push away from each neighbour closer than sep_radius, growing linearly as it gets closer)

Each trial is scored on {episodes} validation episodes for each of 2 fleets x 6 tasks ({tasks}), with the filter off.
The score is the share of episodes that succeed. The episodes are identical for every trial, and the same settings
always give the same score."""

STATS = ["mean distance of the drones to their targets (m)", "closest distance between any two drones so far (m)",
         "collision count so far", "largest distance of a drone to its target (m)",
         "mean collision-filter correction over the last second, as a share of the speed limit",
         "mean drone speed, as a share of its speed limit", "share of drones within 0.1 m of their target",
         "share of drones commanded at or above their speed limit"]

TRACE_TEXT = """
For each trial of the last round, and for the best trial so far, you also see what happened in its episodes: a summary
and one representative episode, the one whose score is closest to the median score. The episode is written as entries
state->action->next state, separated by |. Each entry covers {stride_s:.0f} s. The state holds {k} swarm-wide numbers
measured at the start of that second:
{stats}
The action is the mean command size over the drones, as a share of their speed limit, before the speed cap."""

ASK = """Propose {k} new settings that you expect to score higher than every trial so far. Make them differ from each
other and from past trials, so each trial teaches something. Base every choice on the results: say which result led
to it. Every value must lie inside its range."""


def defaults(spec: dict, env_cfg: dict) -> dict:
    cf = env_cfg.get("collision_filter") or {}
    out = {}
    for name, s in spec["space"].items():
        group, key = name.split(".", 1)
        d = s.get("default", ADAPTER_DEFAULTS.get(key.split(".")[-1] if key.endswith(tuple(ADAPTER_DEFAULTS)) else key)
                  if group == "adapter" else cf.get(key))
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
    fc = fleet_constraints(fleet)
    env = SwarmEnv(env_cfg, fleet=fc, seed=0)
    fn = CommandAdapter(_W["policy"], **per_drone(adapter, fc))
    return fleet, variant or task, [rollout(env, fn, task, variant, seed=s)["metrics"] for s in seeds]


def _episodes(args):
    env_cfg, fleet, task, variant, seeds, adapter, k, stride = args
    fc = fleet_constraints(fleet)
    env = SwarmEnv(env_cfg, fleet=fc, seed=0)
    fn = CommandAdapter(_W["policy"], **per_drone(adapter, fc))
    out = []
    for seed in seeds:
        obs, info = env.reset(seed=seed, options={"task": task, "shape": variant})
        core, steps, last_int, windows = env.core, 0, 0.0, []
        while True:
            act = fn(obs)
            if steps % stride == 0:
                d = np.linalg.norm(core.pos[0] - core.targets()[0][0], axis=-1)
                cmd = np.linalg.norm(act, axis=-1)
                total_int = float(core.stats.intervention[0].sum())
                stats = [d.mean(), float(core._min_sep[0]), float(core.stats.collisions[0].sum()), d.max(),
                         (total_int - last_int) / (len(d) * stride) if steps else 0.0,
                         float(np.mean(np.linalg.norm(core.vel[0], axis=-1) / np.maximum(core.max_speed[0], 1e-6))),
                         float(np.mean(d < 0.1)), float(np.mean(cmd >= 1.0))]
                last_int = total_int
                windows.append(([round(float(x), 3) for x in stats[:k]], [round(float(cmd.mean()), 2)]))
            obs, _, _, truncated, info = env.step(act)
            steps += 1
            if truncated:
                break
        m = info["episode"]
        out.append({"score": 100.0 * float(m["safe_success"]), "windows": windows, "steps": steps,
                    "n_drones": env.n_drones, **{x: float(m[x]) for x in ("safe_success", "collisions", "tail_err",
                                                                         "min_separation", "filter_intervention")}})
    return out


def _num(v: float) -> str:
    return "inf" if math.isinf(v) else f"{v:.4g}"


def trace_text(eps: list[dict]) -> str:
    sc = np.array([e["score"] for e in eps])
    i = int(np.argmin(np.abs(sc - np.median(sc))))
    w, ok = eps[i]["windows"], int(np.sum(sc >= 100.0))
    fmt = lambda v: "[" + ", ".join(_num(x) for x in v) + "]"
    steps = [f"{fmt(st)}->{fmt(ac)}->{fmt(w[j + 1][0]) if j + 1 < len(w) else '[END]'}" for j, (st, ac) in enumerate(w)]
    return (f"Success rate: {ok}/{len(sc)} episodes. Representative episode ({eps[i]['task']}, score {sc[i]:.0f}, "
            f"collisions {eps[i]['collisions']:.0f}, closest approach {eps[i]['min_separation']:.3f} m): " + " | ".join(steps))


def evaluate(pool, env_cfg: dict, settings: dict, ev: dict, enabled: bool = True, trace: tuple | None = None) -> dict:
    s = nested(settings)
    cfg = with_filter(env_cfg, s["filter"], enabled=enabled)
    seeds = [int(ev["seed"]) + e for e in range(int(ev["episodes"]))]
    chunk = int(ev.get("chunk", 10))
    groups = [(fleet, task, variant, seeds[i:i + chunk])
              for fleet in ev["fleets"] for task, variant in CASES for i in range(0, len(seeds), chunk)]
    if trace is None:
        res = pool.map(_job, [(cfg, f, t, v, sd, s["adapter"]) for f, t, v, sd in groups])
        eps = [{"fleet": f, "task": t, **m} for f, t, ms in res for m in ms]
    else:
        res = pool.map(_episodes, [(cfg, f, t, v, sd, s["adapter"], *trace) for f, t, v, sd in groups])
        eps = [{"fleet": f, "task": v or t, **m} for (f, t, v, _), ms in zip(groups, res) for m in ms]
    df = pd.DataFrame([{k: e.get(k, np.nan) for k in ("fleet", "task", "safe_success", "collisions", "tail_err", "min_separation",
                                                     "filter_intervention", "settle_time")} for e in eps])
    g = df.groupby("task")
    per = lambda col, fn="mean": {t: round(float(getattr(g[col], fn)().loc[t]), 3) for t in TASKS}
    settle = float(df[df.task != "figure8"].settle_time.mean())
    success = float(df.safe_success.mean())
    score = success - float(ev.get("time_weight", 0.0)) * settle / 20.0
    out = {"score": round(score, 4), "success": round(success, 4), "settle_time": round(settle, 3), "per_task": per("safe_success"),
           "tail_err": per("tail_err"), "collisions": round(float(df.collisions.mean()), 3),
           "min_separation": round(float(df.min_separation.min()), 3),
           "filter_intervention": round(float(df.filter_intervention.mean()), 3)}
    if trace is not None:
        out["trace"] = trace_text(eps)
    return out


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
    on = bool(spec["eval"].get("filter_on", True))
    params = "\n".join(f"- {n}: range [{s['low']}, {s['high']}]{' (log scale)' if s.get('log') else ''}, "
                       f"default {base[n]}. {s.get('desc', '')}" for n, s in spec["space"].items())
    ref = (f"\nFor reference, the default settings with the filter switched {'off' if on else 'on'}: success per task {reference['per_task']}; "
           f"final tracking error per task (m) {reference['tail_err']}; collisions/episode {reference['collisions']}.")
    text = ((ENV_TEXT if on else ENV_TEXT_OFF).format(episodes=spec["eval"]["episodes"], tasks=", ".join(TASKS))
            + "\n\nSettings you can change:\n" + params + ref)
    tr = trace_spec(spec)
    if tr is not None:
        text += "\n" + TRACE_TEXT.format(stride_s=tr[1] * 0.1, k=tr[0], stats="\n".join(f"- state[{i}]: {STATS[i]}" for i in range(tr[0])))
    text += f"\n\nTrials so far (filter {'on' if on else 'off'}):\n" + history_text(base, trials)
    if tr is not None:
        last = max(t["round"] for t in trials)
        best = max(trials, key=lambda t: t["score"])
        shown = [t for t in trials if t["round"] == last] + ([best] if best["round"] != last else [])
        text += "\n\nWhat happened in the episodes:\n" + "\n".join(f"trial {t['trial']}: {t['trace']}" for t in shown)
    return text + "\n\n" + ASK.format(k=k)


def trace_spec(spec: dict) -> tuple | None:
    if spec["mode"] != "llm_traces":
        return None
    return min(len(spec["space"]), len(STATS)), int(spec.get("trace_stride", 10))


def answer_schema(space: dict) -> dict:
    settings = {"type": "object", "properties": {n: {"type": "number"} for n in space}, "required": list(space)}
    return {"type": "object", "required": ["analysis", "candidates"], "properties": {
        "analysis": {"type": "string"},
        "candidates": {"type": "array", "items": {"type": "object", "required": ["reason", "settings"],
                                                  "properties": {"reason": {"type": "string"}, "settings": settings}}}}}


def _unit(space: dict, settings: dict) -> list[float]:
    return [(float(settings[n]) - float(s["low"])) / (float(s["high"]) - float(s["low"])) for n, s in space.items()]


def _from_unit(space: dict, x) -> dict:
    return clamp(space, {n: float(s["low"]) + float(np.clip(v, 0.0, 1.0)) * (float(s["high"]) - float(s["low"]))
                         for (n, s), v in zip(space.items(), x)})


def model_based(spec: dict, space: dict, base: dict, trials: list[dict], k: int) -> list[dict]:
    st = spec.setdefault("_state", {})
    seed = int(spec.get("seed", 0))
    if spec["mode"] == "cmaes":
        import cma
        if "es" not in st:
            st["es"] = cma.CMAEvolutionStrategy(_unit(space, base), 0.3, {"bounds": [0, 1], "popsize": k,
                                                                          "seed": seed + 1, "verbose": -9})
            st["asked"] = []
        es = st["es"]
        if st["asked"]:
            es.tell(st["asked"], [-t["score"] for t in trials[-len(st["asked"]):]])
        st["asked"] = es.ask()
        return [{"source": "cmaes", "reason": "", "settings": _from_unit(space, x)} for x in st["asked"]]
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {n: optuna.distributions.FloatDistribution(float(s["low"]), float(s["high"])) for n, s in space.items()}
    if "study" not in st:
        st["study"] = optuna.create_study(direction="maximize", sampler=optuna.samplers.GPSampler(seed=seed))
        st["pending"] = []
        if trials:
            st["study"].add_trial(optuna.trial.create_trial(
                params={n: float(trials[0]["settings"][n]) for n in space}, distributions=dists, value=trials[0]["score"]))
    study = st["study"]
    for tr, t in zip(st["pending"], trials[len(trials) - len(st["pending"]):]):
        study.tell(tr, t["score"])
    st["pending"] = [study.ask(dists) for _ in range(k)]
    return [{"source": "bo", "reason": "", "settings": clamp(space, dict(tr.params))} for tr in st["pending"]]


def propose(spec, space, base, trials, reference, k, rng, log_dir, rnd):
    if spec["mode"] in ("cmaes", "bo"):
        return model_based(spec, space, base, trials, k)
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
    ap.add_argument("--mode", choices=["llm", "llm_traces", "random", "cmaes", "bo"], help="override the mode in the config")
    ap.add_argument("--name", help="override the search name")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--candidates", type=int)
    ap.add_argument("--episodes", type=int, help="override validation episodes per fleet and task")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int, help="override the random seed of the search")
    ap.add_argument("--policy", help="override the policy the settings are tuned around")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    for key, val in (("mode", args.mode), ("name", args.name), ("rounds", args.rounds),
                     ("candidates", args.candidates), ("workers", args.workers), ("seed", args.seed), ("policy", args.policy)):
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

    on = bool(spec["eval"].get("filter_on", True))
    per_trial = len(spec["eval"]["fleets"]) * len(CASES) * int(spec["eval"]["episodes"]) * 200 * 10
    total, t0 = (rounds * k + 2) * per_trial, time.time()

    def progress(phase):
        done = (len(trials) + 1) * per_trial
        rate = done / max(time.time() - t0, 1e-9)
        best = max((t["score"] for t in trials), default=None)
        write_status(out, state="running", phase=phase, trials=len(trials), timesteps=done, total_timesteps=total,
                     fps=int(rate), elapsed_s=round(time.time() - t0, 1), eta_s=round((total - done) / rate, 1),
                     **({"best_eval_return": round(100 * best, 1), "best_at": done} if best is not None else {}))

    with get_context("fork").Pool(int(spec.get("workers", 16)), initializer=_init, initargs=(str(model),)) as pool:
        write_status(out, state="running", phase="baseline", trials=0)
        tr = trace_spec(spec)
        reference = evaluate(pool, env_cfg, base, spec["eval"], enabled=not on)
        (out / f"reference_filter_{'off' if on else 'on'}.json").write_text(json.dumps(reference, indent=1))
        record({"trial": 0, "round": -1, "source": "baseline", "reason": "", "settings": base,
                **evaluate(pool, env_cfg, base, spec["eval"], enabled=on, trace=tr)})
        for rnd in range(rounds):
            progress(f"round {rnd + 1}/{rounds}")
            for cand in propose(spec, space, base, trials, reference, k, rng, out / "llm", rnd):
                record({"trial": len(trials), "round": rnd, **cand,
                        **evaluate(pool, env_cfg, cand["settings"], spec["eval"], enabled=on, trace=tr)})

    best = max(trials, key=lambda x: x["score"])
    write_status(out, state="finished", trials=len(trials), best_trial=best["trial"], best_score=best["score"])
    (out / "best_settings.yaml").write_text(yaml.safe_dump(
        {"trial": best["trial"], "score": best["score"], **nested(best["settings"])}, sort_keys=False))
    print(f"[adapt] finished: best trial {best['trial']} score {best['score']:.3f}, {out}", flush=True)


if __name__ == "__main__":
    main()
