from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from controllers.r2po.train import (CRITIC_TEMPLATE, R2PO_DEFAULTS, R2PO_DIR, RUNS_DIR, SEARCH_TEMPLATE, SwarmWorld,
                                    check_llm, git_commit, import_r2po, patch_ollama, relaunch_utf8)
from envs.arena import COLLISION_DIST
from envs.swarm_env import SwarmEnv
from policies.adapter import CommandAdapter, with_filter
from policies import adapter_tune as AT
from policies.adapter_tune import STATS, _episodes, _init, defaults, evaluate, nested
from policies.benchmark import CASES
from policies.callbacks import write_status
from robots.capabilities import fleet_constraints

ROOT = Path(__file__).resolve().parents[2]
P_MIN, P_MAX = -6.0, 6.0
def to_value(p: float, s: dict) -> float:
    u = (min(max(float(p), P_MIN), P_MAX) - P_MIN) / (P_MAX - P_MIN)
    lo, hi = float(s["low"]), float(s["high"])
    return lo * (hi / lo) ** u if s.get("log") else lo + u * (hi - lo)


def to_param(v: float, s: dict) -> float:
    lo, hi = float(s["low"]), float(s["high"])
    u = math.log(v / lo) / math.log(hi / lo) if s.get("log") else (v - lo) / (hi - lo)
    return round(P_MIN + min(max(u, 0.0), 1.0) * (P_MAX - P_MIN), 1)


def to_settings(params, space: dict) -> dict:
    return {n: to_value(p, s) for p, (n, s) in zip(np.asarray(params).reshape(-1), space.items())}


def env_description(space: dict, base: dict, filter_on: bool, cs: dict, n_eval: int, stride_s: float) -> str:
    rows = []
    for i, (n, s) in enumerate(space.items()):
        scale = "geometric (log) map" if s.get("log") else "straight-line map"
        rows.append(f"- params[{i}] sets {n}: {scale} from [-6, 6] onto [{s['low']}, {s['high']}], so -6 gives "
                    f"{s['low']}, 6 gives {s['high']}. Default {round(base[n], 4)} (params[{i}] = {to_param(base[n], s)}). "
                    f"{s.get('desc', '')}.")
    pipeline = ("The command then passes through a collision filter (a control barrier function) that changes it only "
                "as much as needed to keep drones apart, and goes to the drone." if filter_on else
                "The collision filter is switched off, so the command goes straight to the drone and nothing else "
                "keeps drones apart.")
    filt = ("\nCollision filter settings: d_safe is the distance it keeps between drones (vertical distance counts half); "
            "gamma sets how fast drones may close in on each other near that distance (higher = brakes later and harder); "
            "lookahead predicts positions that many seconds ahead before checking distances (higher = reacts earlier); "
            "deadlock_bias adds a small sideways nudge that helps drones slide past each other.\n"
            if any(n.startswith("filter.") for n in space) else "\n")
    k = len(space) - 1
    return f"""A swarm of 10 Crazyflie drones is flown in a point-mass simulator by one trained PPO policy, shared by every drone. The policy is frozen. Each step (0.1 s) it outputs a velocity command per drone, in units of that drone's speed limit. {pipeline} Drones have different speed limits and allowed boxes. Each episode lasts 20 s and is one of: holding a formation, following slots that move along a figure 8, or swapping places (antipodal, rows, pairs, shuffle), where paths cross.

In this task the params are NOT the weights of a linear policy. Each params[i] sets one setting applied around the frozen PPO policy at run time:
{chr(10).join(rows)}

The command adapter changes the policy's command before it is sent:
command = speed * policy command + lead * target velocity + track * position error to the target - sep * (push away from each neighbour closer than sep_radius, growing linearly as it gets closer)
{filt}
Reward: an episode scores 100 if every drone ends close to its target and no two drones ever come closer than {COLLISION_DIST} m, and 0 otherwise. The reward of a parameter set is its average over the same {n_eval} evaluation episodes every time ({len(cs['fleets']) * len(CASES)} fleet and task combinations, {cs['episodes']} episodes each), with the collision filter {'on' if filter_on else 'off'}, so it is the percentage of episodes that succeed and 100 is the best possible.

Each trajectory entry covers {stride_s:.0f} s of one episode. Its state holds {k} swarm-wide numbers measured at the start of that second:
{chr(10).join(f'- state[{i}]: {STATS[i]}' for i in range(k))}
Its action is the mean command size over the drones, as a share of their speed limit, before the speed cap. Its reward is 0 except in the last entry, which holds the episode's score.
"""


def make_agent_class(Base):
    class AdapterR2POAgent(Base):
        def setup_adapter(self, pool, env_cfg: dict, space: dict, filter_on: bool, cases: list, stride: int,
                          chunk: int):
            self.pool, self.env_cfg, self.space, self.filter_on = pool, env_cfg, space, filter_on
            self.cases, self.stride, self.chunk, self.rollout_count = cases, stride, chunk, 0
            self.rollout_metrics: list[dict] = []
            self.agent_steps = 0
            self.cache: dict = {}
            self.warming = False

        def _results(self, params) -> dict:
            key = tuple(np.round(np.asarray(params, dtype=float), 4))
            if key in self.cache:
                return self.cache[key]
            s = nested(to_settings(params, self.space))
            cfg = with_filter(self.env_cfg, s["filter"], enabled=self.filter_on)
            groups: dict = {}
            for i, (fleet, task, variant, seed) in enumerate(self.cases):
                groups.setdefault((fleet, task, variant), []).append((i, seed))
            jobs, index = [], []
            for (fleet, task, variant), items in groups.items():
                for j in range(0, len(items), self.chunk):
                    part = items[j:j + self.chunk]
                    jobs.append((cfg, fleet, task, variant, [sd for _, sd in part], s["adapter"], self.dim_state,
                                 self.stride))
                    index.append([i for i, _ in part])
            res = {}
            for idx, out in zip(index, self.pool.map(_episodes, jobs)):
                res.update(zip(idx, out))
            while len(self.cache) >= 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = res
            return res

        def rollout_episode(self, world, logging_file, record=True):
            return self._adapter_rollout(world, logging_file, self.traj_buffer if record else None, True)

        def _rollout_episode_to_buffer(self, world, logging_file, traj_buffer):
            return self._adapter_rollout(world, logging_file, traj_buffer, False)

        def evaluate_params(self, world, params, logging_file) -> float:
            self.policy.update_policy(np.asarray(params, dtype=float))
            return float(np.mean([self._adapter_rollout(world, logging_file, None, False)
                                  for _ in range(len(self.cases))]))

        def random_warmup(self, world, logdir, num_episodes):
            base = np.array([to_param(v, s) for v, s in zip(self.default_settings.values(), self.space.values())])
            with open(f"{logdir}/default_settings_rollout.txt", "w") as f:
                score = self.evaluate_params(world, base, f)
            self.replay_buffer.add(base, score)
            self.default_score = score
            print(f"[r2po-adapter] default settings score {score:.1f}", flush=True)
            self.warming = True
            super().random_warmup(world, logdir, num_episodes)
            self.warming = False

        def _adapter_rollout(self, world, logging_file, traj_buffer, start_new):
            params = np.asarray(self.policy.get_parameters()).reshape(-1)
            i = self.rollout_count % len(self.cases)
            self.rollout_count += 1
            res = self._results(params)
            r = res[i]
            score = float(np.mean([x["score"] for x in res.values()])) if self.warming else r["score"]
            fleet, task, variant, seed = self.cases[i]
            if traj_buffer is not None:
                if start_new:
                    traj_buffer.start_new_trajectory()
                last = len(r["windows"]) - 1
                for j, (st, ac) in enumerate(r["windows"]):
                    traj_buffer.add_step(np.array(st), np.array(ac), r["score"] if j == last else 0.0)
            self.rollout_metrics.append({**{x: r[x] for x in ("safe_success", "collisions", "tail_err",
                                                              "min_separation", "filter_intervention")},
                                         "params": [round(float(p), 1) for p in params], "score": r["score"],
                                         "case": f"{fleet}/{variant or task}/{seed}"})
            self.agent_steps += r["steps"] * r["n_drones"]
            self.total_steps += r["steps"]
            self.total_episodes += 1
            world.accu_reward = score
            logging_file.write(f"params: {', '.join(f'{p:.1f}' for p in params)}\n"
                               f"{fleet} {variant or task} seed {seed} | score {r['score']:.0f} | collisions "
                               f"{r['collisions']:.0f} | closest {r['min_separation']:.3f} m | final error "
                               f"{r['tail_err']:.3f} m\n")
            return score

    return AdapterR2POAgent


def run(spec: dict, seed: int) -> Path:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    Agent, Environment, FileSystemLoader = import_r2po()
    rc = {**R2PO_DEFAULTS, **(spec.get("r2po") or {})}
    check_llm(rc["llm_model_name"])
    model = ROOT / spec["policy"]
    env_cfg = yaml.safe_load((model.parent / "config.yaml").read_text())["env"]
    filter_on = bool(spec.get("filter_on", True))
    space = {n: {**s} for n, s in spec["space"].items()}
    base = defaults(spec, env_cfg)
    cs = spec["cases"]
    cases = [(fleet, task, variant, int(cs["seed"]) + e) for e in range(int(cs["episodes"]))
             for fleet in cs["fleets"] for task, variant in CASES]
    n_eval, stride = len(cases), int(rc["traj_stride"])

    run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{spec['name']}_s{seed}"
    work = run_dir / "r2po"
    (work / "warmup").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**spec, "algo": "r2po_adapter", "seed": seed, "r2po": rc},
                                                        sort_keys=False))
    (run_dir / "meta.json").write_text(json.dumps({"git_commit": git_commit(), "numpy": np.__version__}, indent=2))
    write_status(run_dir, state="starting", name=spec["name"], seed=seed, algo="r2po_adapter")
    random.seed(seed)
    np.random.seed(seed)

    pool = get_context("fork").Pool(int(spec.get("workers", 16)), initializer=_init, initargs=(str(model),))
    env_cfg_dt = float(env_cfg.get("dt", 0.1))
    (work / "swarm_env.j2").write_text(env_description(space, base, filter_on, cs, n_eval, stride * env_cfg_dt))
    jenv = Environment(loader=FileSystemLoader([str(R2PO_DIR / "agent" / "policy" / "templates"),
                                                str(R2PO_DIR / "ablations"), str(work)]))
    rank = len(space)
    max_steps = int(round(float(env_cfg.get("episode_seconds", 20.0)) / env_cfg_dt))
    agent = make_agent_class(Agent)(
        str(work), 1, rank - 1, int(rc["history_size"]), math.ceil(max_steps / stride) + 1,
        jenv.get_template(SEARCH_TEMPLATE), jenv.get_template("num_optim.j2"), rc["llm_model_name"], n_eval, True,
        float(rc["optimum"]), float(rc["search_step_size"]),
        jinja2_env=jenv, critic_llm_template_name=CRITIC_TEMPLATE, critic_llm_env_desc_file="swarm_env.j2",
    )
    assert agent.rank == rank, (agent.rank, rank)
    agent.critic_llm_conservative_threshold = rc["conservative_threshold"]
    agent.max_iterations = int(rc["iterations"])
    agent.default_settings = base
    agent.setup_adapter(pool, env_cfg, space, filter_on, cases, stride, int(cs.get("chunk", 5)))
    if getattr(agent.llm_brain, "model_group", None) == "ollama":
        patch_ollama(agent.llm_brain, int(rc["ollama_num_ctx"]), int(rc["ollama_num_predict"]),
                     float(rc["retry_temperature_step"]), rc["ollama_think"])

    n_iter = int(rc["iterations"])
    print(f"[r2po-adapter] {run_dir}: {rank} settings, filter {'on' if filter_on else 'off'}, {n_eval} episodes "
          f"per evaluation, LLM {rc['llm_model_name']}", flush=True)
    t0 = time.time()
    write_status(run_dir, state="running", phase="warmup", iteration=0)
    world = SwarmWorld()
    agent.random_warmup(world, str(work / "warmup"), int(rc["warmup_episodes"]))
    agent.warmup_replay_count = len(agent.replay_buffer.buffer)
    best_params, best_reward = max(agent.replay_buffer.buffer, key=lambda b: b[1])
    best_params, best_reward, best_iter = np.asarray(best_params).reshape(-1), float(best_reward), -1

    total = (n_eval + int(rc["warmup_episodes"]) + 2 * n_eval * n_iter) * max_steps * 10
    keys = (["time/iterations", "time/total_timesteps", "time/time_elapsed", "time/fps", "rollout/ep_rew_mean",
             "r2po/proposal_reward", "r2po/revised_reward", "r2po/best_reward", "r2po/revision_won",
             "r2po/llm_seconds"] + [f"swarm/{x}" for x in ("safe_success", "collisions", "tail_err", "min_separation",
                                                           "filter_intervention")])
    with open(run_dir / "progress.csv", "w", newline="") as f:
        csv.DictWriter(f, fieldnames=keys).writeheader()
    cand_file = run_dir / "candidates.jsonl"
    state = "finished"
    for it in range(n_iter):
        if (run_dir / "STOP").exists():
            state = "stopped"
            break
        it_dir = work / f"iteration_{it}"
        it_dir.mkdir(exist_ok=True)
        api_before = agent.api_call_time
        for attempt in range(int(rc["attempts"])):
            agent.rollout_metrics = []
            agent.llm_brain.base_temperature = agent.llm_brain.retry_temperature = \
                min(1.0, float(rc["ollama_temperature"]) + float(rc["retry_temperature_step"]) * attempt)
            try:
                agent.train_policy(world, str(it_dir))
                break
            except Exception as e:
                print(f"[r2po-adapter] iteration {it} attempt {attempt + 1} failed: {e}", flush=True)
        else:
            state = "failed"
            break
        ms = agent.rollout_metrics
        groups = [("proposal", ms[:n_eval]), ("revision", ms[n_eval:2 * n_eval])]
        scores = []
        with open(cand_file, "a") as f:
            for role, g in groups:
                sc = float(np.mean([m["score"] for m in g]))
                scores.append(sc)
                f.write(json.dumps({"iteration": it, "role": role, "params": g[0]["params"],
                                    "settings": to_settings(g[0]["params"], space), "r2po_score": sc,
                                    "collisions": float(np.mean([m["collisions"] for m in g])),
                                    "min_separation": float(min(m["min_separation"] for m in g))}) + "\n")
        params = np.asarray(agent.policy.get_parameters()).reshape(-1)
        it_reward = max(scores)
        if it_reward > best_reward:
            best_params, best_reward, best_iter = params, it_reward, it
        elapsed = time.time() - t0
        rate = agent.agent_steps / max(elapsed, 1e-9)
        win = groups[1][1] if scores[1] >= scores[0] else groups[0][1]
        row = {"time/iterations": it + 1, "time/total_timesteps": agent.agent_steps, "time/time_elapsed": round(elapsed, 1),
               "time/fps": int(rate), "rollout/ep_rew_mean": it_reward, "r2po/proposal_reward": scores[0],
               "r2po/revised_reward": scores[1], "r2po/best_reward": best_reward,
               "r2po/revision_won": float(scores[1] >= scores[0]),
               "r2po/llm_seconds": round(agent.api_call_time - api_before, 1),
               **{f"swarm/{x}": float(np.mean([m[x] for m in win])) for x in ("safe_success", "collisions", "tail_err",
                                                                             "min_separation", "filter_intervention")}}
        with open(run_dir / "progress.csv", "a", newline="") as f:
            csv.DictWriter(f, fieldnames=keys).writerow(row)
        write_status(run_dir, state="running", phase=f"iteration {it + 1}/{n_iter}", iteration=it + 1,
                     timesteps=agent.agent_steps, total_timesteps=total, fps=int(rate), elapsed_s=round(elapsed, 1),
                     eta_s=round((total - agent.agent_steps) / max(rate, 1e-9), 1), best_eval_return=best_reward,
                     best_at=agent.agent_steps)
        print(f"[r2po-adapter] iteration {it + 1}/{n_iter}: proposal {scores[0]:5.1f}  revised {scores[1]:5.1f}  "
              f"best {best_reward:5.1f}  ({row['r2po/llm_seconds']:.0f} s LLM)", flush=True)

    write_status(run_dir, state="validating", phase="validation")
    ev = spec["eval"]
    best_settings = to_settings(best_params, space)
    final = evaluate(pool, env_cfg, best_settings, ev, enabled=filter_on)
    out = {"trial": best_iter, "r2po_score": best_reward, **final, **nested(best_settings)}
    (run_dir / "best_settings.yaml").write_text(yaml.safe_dump(
        {"trial": best_iter, "score": final["score"], "r2po_score": best_reward, **nested(best_settings)}, sort_keys=False))
    print(f"[r2po-adapter] R2PO's pick (iteration {best_iter}, R2PO score {best_reward:.1f}): validation score "
          f"{final['score']:.3f}", flush=True)
    if spec.get("rescore", True):
        seen, trials = set(), []
        base_eval = evaluate(pool, env_cfg, base, ev, enabled=filter_on)
        trials.append({"trial": 0, "iteration": -1, "role": "default", "settings": base, **base_eval})
        for c in map(json.loads, cand_file.read_text().splitlines() if cand_file.exists() else []):
            key = tuple(c["params"])
            if key in seen:
                continue
            seen.add(key)
            trials.append({"trial": len(trials), "iteration": c["iteration"], "role": c["role"],
                           "r2po_score": c["r2po_score"], "settings": c["settings"],
                           **evaluate(pool, env_cfg, c["settings"], ev, enabled=filter_on)})
            print(f"[r2po-adapter] rescored candidate {len(trials) - 1}: validation {trials[-1]['score']:.3f}", flush=True)
        with open(run_dir / "trials.jsonl", "w") as f:
            f.write("".join(json.dumps(t) + "\n" for t in trials))
    pool.close()
    write_status(run_dir, state=state, best_score=final["score"], r2po_best=best_reward)
    (run_dir / "result.json").write_text(json.dumps({**out, "state": state,
                                                     "default_r2po_score": getattr(agent, "default_score", None),
                                                     "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return run_dir


def main():
    relaunch_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, nargs="*")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--name")
    ap.add_argument("--llm", help="override r2po.llm_model_name, e.g. ollama/gpt-oss:20b or mock")
    ap.add_argument("--no-rescore", action="store_true")
    ap.add_argument("--policy", help="override the policy the settings are tuned around")
    args = ap.parse_args()
    spec = yaml.safe_load(args.config.read_text())
    spec["r2po"] = dict(spec.get("r2po") or {})
    if args.iterations:
        spec["r2po"]["iterations"] = args.iterations
    if args.llm:
        spec["r2po"]["llm_model_name"] = args.llm
    if args.name:
        spec["name"] = args.name
    if args.no_rescore:
        spec["rescore"] = False
    if args.policy:
        spec["policy"] = args.policy
    for seed in args.seed or [int(spec.get("seed", 0))]:
        run(spec, seed)


if __name__ == "__main__":
    main()
