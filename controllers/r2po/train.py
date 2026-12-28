from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import types
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from controllers.r2po.policy import OBS_NAMES, LinearSwarmPolicy, feature_indices
from envs.swarm_core import merge_env_config
from envs.swarm_env import SwarmEnv
from policies.callbacks import SWARM_KEYS, write_status

ROOT = Path(__file__).resolve().parents[2]
R2PO_DIR = Path(__file__).resolve().parent / "R2PO"
RUNS_DIR = ROOT / "experiments" / "runs"
SEARCH_TEMPLATE = "reflective_prompted_policy_optimization/templates/search_llm_optimizer_cont.j2"
CRITIC_TEMPLATE = "reflective_prompted_policy_optimization/templates/critic_llm_reflector_cont.j2"

R2PO_DEFAULTS = {
    "llm_model_name": "ollama/gpt-oss:20b",
    "features": "compact",
    "iterations": 60,
    "warmup_episodes": 20,
    "eval_episodes": 8,
    "eval_seed": 100_000,
    "history_size": 200,
    "optimum": 70.0,
    "conservative_threshold": 55.0,
    "search_step_size": 0.5,
    "traj_stride": 10,
    "attempts": 3,
    "ollama_num_ctx": 32768,
    "ollama_num_predict": 12288,
    "ollama_think": None,
    "ollama_temperature": 0.0,
    "retry_temperature_step": 0.4,
}


def import_r2po():
    if not (R2PO_DIR / "ablations").exists():
        raise SystemExit("R2PO is missing: run `git submodule update --init` in the repo root")
    if str(R2PO_DIR) not in sys.path:
        sys.path.append(str(R2PO_DIR))
    try:
        importlib.import_module("google.generativeai")
    except ImportError:
        def missing(*_, **__):
            raise ImportError("Gemini models need `pip install google-generativeai`")
        stub = types.ModuleType("google.generativeai")
        stub.configure, stub.GenerativeModel = missing, missing
        sys.modules["google.generativeai"] = stub
    from jinja2 import Environment, FileSystemLoader
    from ablations.reflective_prompted_policy_optimization.linear_semantics_agent import (
        ReflectivePromptedPolicyOptimizationLinearSemanticsAgent as Agent,
    )
    return Agent, Environment, FileSystemLoader


def check_llm(model: str):
    m = model.lower()
    if m == "mock":
        return
    need = ("GEMINI_API_KEY" if "gemini" in m else None if m.startswith("ollama")
            else "ANTHROPIC_API_KEY" if m.startswith("claude") else "OPENAI_API_KEY")
    if need and not os.environ.get(need):
        raise SystemExit(f"r2po.llm_model_name is {model!r} but {need} is not set (add it to .env)")
    if m.startswith("ollama"):
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        key = os.environ.get("OLLAMA_API_KEY")
        if "ollama.com" in base and not key:
            raise SystemExit("OLLAMA_BASE_URL points to Ollama cloud but OLLAMA_API_KEY is not set (add it to .env)")
        name = model.split("/", 1)[1] if "/" in model else model.split(":", 1)[1]
        body = json.dumps({"model": name, "messages": [{"role": "user", "content": "Reply OK"}],
                           "stream": False, "options": {"num_predict": 4}}).encode()
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        req = urllib.request.Request(f"{base}/api/chat", data=body, headers=headers)
        try:
            urllib.request.urlopen(req, timeout=120).close()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Ollama at {base} refused model {name!r}: HTTP {e.code} {e.read().decode()[:300]}")
        except Exception as e:
            raise SystemExit(f"cannot reach Ollama at {base} ({e}); start Ollama or set OLLAMA_BASE_URL/OLLAMA_API_KEY")


class LLMCapError(RuntimeError):
    pass


def patch_ollama(brain, num_ctx: int, num_predict: int, temp_step: float, think=None):
    brain.base_temperature = brain.retry_temperature = 0.0
    is_rate_limit, retry_delay = brain._is_rate_limit_error, brain._extract_retry_delay_seconds
    brain._is_rate_limit_error = lambda e: isinstance(e, LLMCapError) or is_rate_limit(e)
    brain._extract_retry_delay_seconds = lambda e: 1 if isinstance(e, LLMCapError) else retry_delay(e)

    def query(temperature=0):
        temperature = max(temperature, brain.retry_temperature)
        payload = {"model": brain.ollama_model_name, "messages": brain.llm_conversation, "stream": False,
                   "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict}}
        if think is not None:
            payload["think"] = think
        headers = {"Content-Type": "application/json"}
        if brain.ollama_api_key:
            headers["Authorization"] = f"Bearer {brain.ollama_api_key}"
        req = urllib.request.Request(f"{brain.ollama_base_url}/api/chat", data=json.dumps(payload).encode(),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read().decode())
        if "error" in out:
            raise RuntimeError(out["error"])
        used = int(out.get("prompt_eval_count") or 0)
        print(f"[r2po] LLM call: {used} prompt tokens, {out.get('eval_count')} output tokens, "
              f"{out.get('total_duration', 0) / 1e9:.0f} s", flush=True)
        if used >= 0.95 * num_ctx:
            print(f"[r2po] warning: prompt fills the {num_ctx}-token context, raise r2po.ollama_num_ctx", flush=True)
        if out.get("done_reason") == "length":
            brain.retry_temperature = min(1.0, max(temperature, brain.retry_temperature) + temp_step)
            raise LLMCapError(f"LLM answer was cut off by r2po.ollama_num_predict ({num_predict}) or ollama_num_ctx ({num_ctx}), "
                              f"retrying at temperature {brain.retry_temperature:.1f}")
        brain.retry_temperature = brain.base_temperature
        return out["message"]["content"]
    brain._query_ollama = query


class SwarmWorld:
    discretize = False

    def __init__(self):
        self.accu_reward = 0.0

    def get_accu_reward(self):
        return self.accu_reward


def make_agent_class(Base):
    class SwarmR2POAgent(Base):
        def setup_swarm(self, env: SwarmEnv, features, stride: int, eval_seed: int, n_eval: int):
            self.env, self.features, self.stride = env, features, stride
            self.eval_seed, self.n_eval = eval_seed, n_eval
            self.rollout_count = 0
            self.rollout_metrics: list[dict] = []
            self.agent_steps = 0

        def rollout_episode(self, world, logging_file, record=True):
            return self._swarm_rollout(world, logging_file, self.traj_buffer if record else None, True)

        def _rollout_episode_to_buffer(self, world, logging_file, traj_buffer):
            return self._swarm_rollout(world, logging_file, traj_buffer, False)

        def _swarm_rollout(self, world, logging_file, traj_buffer, start_new):
            params = np.asarray(self.policy.get_parameters()).reshape(-1)
            policy = LinearSwarmPolicy.from_params(params, self.features)
            seed = self.eval_seed + self.rollout_count % self.n_eval
            self.rollout_count += 1
            obs, _ = self.env.reset(seed=seed)
            if traj_buffer is not None and start_new:
                traj_buffer.start_new_trajectory()
            ret, steps, window = 0.0, 0, None
            while True:
                act = policy(obs)
                obs_next, rew, _, done, info = self.env.step(act)
                r = float(np.mean(rew))
                ret += r
                if steps % self.stride == 0:
                    window = [np.round(obs[0, self.features], 2), np.round(act[0], 2), 0.0]
                window[2] += r
                steps += 1
                if traj_buffer is not None and (steps % self.stride == 0 or done):
                    traj_buffer.add_step(window[0], window[1], round(window[2], 2))
                obs = obs_next
                if done:
                    break
            m = info["episode"]
            self.rollout_metrics.append(m)
            self.agent_steps += steps * self.env.n_drones
            self.total_steps += steps
            self.total_episodes += 1
            world.accu_reward = ret
            logging_file.write(f"params: {', '.join(f'{p:.1f}' for p in params)}\n"
                               f"seed {seed} | return {ret:.2f} | " +
                               " | ".join(f"{k} {m[k]:.3f}" for k in ("safe_success", "collisions", "tail_err")) + "\n")
            return ret

    return SwarmR2POAgent


def env_description(cfg: dict, features: list[int], stride: int) -> str:
    env = cfg["env"]
    names = [OBS_NAMES[i] for i in features]
    rows = "\n".join(f"    [params[{3 * i}], params[{3 * i + 1}], params[{3 * i + 2}]],   <- state[{i}] = {n}"
                     for i, n in enumerate(names))
    nb = len(features)
    return f"""A swarm of {env['n_drones']} Crazyflie quadrotors flies in a 2.1 m x 2.4 m x 0.85 m indoor arena. Every drone runs the same policy on its own state, and the policy outputs a velocity command. Each episode lasts {env['episode_seconds']:.0f} s at {1 / env['dt']:.0f} Hz and is one of: holding a formation, following a moving figure 8, or swapping positions with other drones (the hardest variant sends all drones through the centre at once). Some drones are slower or restricted to a height band or region.

The state of one drone is a vector of {nb} numbers:
""" + "\n".join(f"- state[{i}] {n}: " + _describe(n) for i, n in enumerate(names)) + f"""

The action is a vector of 3 numbers (vx, vy, vz) in [-1, 1], scaled by the drone's speed cap. A safety layer then clips the command so the drone stays in its allowed box and minimally changes it to keep at least 0.25 m from other drones (0.5 m vertically).

The policy is linear and works as follows:
action = clip(state @ W + b, -1, 1), where
W = [
{rows}
]
b = [params[{3 * nb}], params[{3 * nb + 1}], params[{3 * nb + 2}]]
So params[3*i + j] is how strongly state[i] drives action[j], and positive weights on target_offset push the drone towards its target.

The per-step reward of a drone rewards progress towards its target, a bonus near the target, and penalties for distance to target, collisions, flying close to other drones, jerky commands, leaving its box and needing the safety layer to intervene. The episode reward is the per-drone return averaged over all drones; the evaluation episodes are always the same {cfg['r2po']['eval_episodes']} scenarios. A good policy reaches all targets with no collisions.

The trajectory shows drone 1 only: each entry is its state and action at the start of a {stride * env['dt']:.0f} s window, and the reward summed over that window.
"""


def _describe(name: str) -> str:
    if name.startswith("target_offset"):
        return "target position minus own position (m)"
    if name.startswith("target_vel"):
        return "velocity of the moving target, divided by 0.5 m/s"
    if name.startswith("vel"):
        return "own velocity divided by 0.5 m/s"
    if name.startswith("pos"):
        return "own position, scaled to [-1, 1] across the arena"
    if name.startswith("nb0_offset"):
        return "position of the nearest drone minus own position (m), 0 if none"
    if name.startswith("nb"):
        return "neighbour feature (nearest drones first)"
    if name.startswith("prev_action"):
        return "previous action"
    return "own constraint (speed cap or allowed box, scaled)"


def mock_llm(agent, rank: int, rng: np.random.Generator):
    def query(*_, **__):
        buf = list(agent.replay_buffer.buffer)
        base = max(buf, key=lambda b: b[1])[0].reshape(-1) if buf else np.zeros(rank)
        p = np.clip(np.round(base + rng.normal(0, 0.5, rank), 1), -6, 6)
        return ", ".join(f"params[{i}]: {v:.1f}" for i, v in enumerate(p)) + "\nmock proposal"
    return query


def git_commit() -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def train_one(cfg: dict, seed: int, run_name: str | None = None) -> Path:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    Agent, Environment, FileSystemLoader = import_r2po()

    rc = {**R2PO_DEFAULTS, **(cfg.get("r2po") or {})}
    check_llm(rc["llm_model_name"])
    cfg = {**cfg, "algo": "r2po", "seed": seed, "r2po": rc, "env": merge_env_config(cfg.get("env"))}
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_{run_name or cfg['name']}_s{seed}"
    work = run_dir / "r2po"
    (work / "warmup").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "meta.json").write_text(json.dumps({
        "git_commit": git_commit(), "python": sys.version.split()[0], "platform": platform.platform(),
        "r2po_commit": _submodule_commit(), "numpy": np.__version__, "command": " ".join(sys.argv),
    }, indent=2))
    write_status(run_dir, state="starting", name=cfg["name"], seed=seed, algo="r2po")

    random.seed(seed)
    np.random.seed(seed)
    features = feature_indices(rc["features"])
    env = SwarmEnv(cfg["env"], seed=seed)
    stride = int(rc["traj_stride"])
    (work / "swarm_env.j2").write_text(env_description(cfg, features, stride))
    jenv = Environment(loader=FileSystemLoader([str(R2PO_DIR / "agent" / "policy" / "templates"),
                                                str(R2PO_DIR / "ablations"), str(work)]))
    mock = rc["llm_model_name"] == "mock"
    agent = make_agent_class(Agent)(
        str(work), 3, len(features), int(rc["history_size"]), math.ceil(env.core.max_steps / stride),
        jenv.get_template(SEARCH_TEMPLATE), jenv.get_template("num_optim.j2"),
        "ollama/mock" if mock else rc["llm_model_name"], int(rc["eval_episodes"]), True,
        float(rc["optimum"]), float(rc["search_step_size"]),
        jinja2_env=jenv, critic_llm_template_name=CRITIC_TEMPLATE, critic_llm_env_desc_file="swarm_env.j2",
    )
    agent.critic_llm_conservative_threshold = rc["conservative_threshold"]
    agent.max_iterations = int(rc["iterations"])
    agent.setup_swarm(env, features, stride, int(rc["eval_seed"]), int(rc["eval_episodes"]))
    if getattr(agent.llm_brain, "model_group", None) == "ollama" and not mock:
        patch_ollama(agent.llm_brain, int(rc["ollama_num_ctx"]), int(rc["ollama_num_predict"]),
                     float(rc["retry_temperature_step"]), rc["ollama_think"])
    if mock:
        agent.llm_brain.query_llm = mock_llm(agent, agent.rank, np.random.default_rng(seed))

    n_iter, n_eval, n_warm = int(rc["iterations"]), int(rc["eval_episodes"]), int(rc["warmup_episodes"])
    total = (n_warm + 2 * n_eval * n_iter) * env.core.max_steps * env.n_drones
    t0 = time.time()
    write_status(run_dir, state="running", total_timesteps=total, timesteps=0,
                 started_at=datetime.now().isoformat(timespec="seconds"))
    print(f"[r2po] run dir: {run_dir}")
    print(f"[r2po] {agent.rank} parameters, {len(features)} features, LLM {rc['llm_model_name']}")

    world = SwarmWorld()
    agent.random_warmup(world, str(work / "warmup"), n_warm)
    agent.warmup_replay_count = len(agent.replay_buffer.buffer)
    best_params, best_reward = max(agent.replay_buffer.buffer, key=lambda b: b[1])
    best_params, best_reward, best_at = np.asarray(best_params).reshape(-1), float(best_reward), agent.agent_steps
    LinearSwarmPolicy.from_params(best_params, features).save(run_dir / "best_model.json", reward=best_reward)

    keys = (["time/iterations", "time/total_timesteps", "time/time_elapsed", "time/fps", "rollout/ep_rew_mean",
             "r2po/proposal_reward", "r2po/revised_reward", "r2po/best_reward", "r2po/revision_won",
             "r2po/llm_seconds"] + [f"swarm/{k}" for k in SWARM_KEYS])
    with open(run_dir / "progress.csv", "w", newline="") as f:
        csv.DictWriter(f, fieldnames=keys).writeheader()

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
                print(f"[r2po] iteration {it} attempt {attempt + 1} failed: {e}", flush=True)
        else:
            state = "failed"
            break

        ms = agent.rollout_metrics
        ret_p = float(np.mean([m["episode_return"] for m in ms[:n_eval]]))
        ret_r = float(np.mean([m["episode_return"] for m in ms[n_eval:2 * n_eval]]))
        won = ret_r >= ret_p
        win = ms[n_eval:2 * n_eval] if won else ms[:n_eval]
        params = np.asarray(agent.policy.get_parameters()).reshape(-1)
        it_reward = max(ret_p, ret_r)
        LinearSwarmPolicy.from_params(params, features).save(run_dir / "latest_model.json", reward=it_reward,
                                                            iteration=it)
        if it_reward > best_reward:
            best_params, best_reward, best_at = params, it_reward, agent.agent_steps
            LinearSwarmPolicy.from_params(params, features).save(run_dir / "best_model.json", reward=best_reward,
                                                                iteration=it)
        elapsed = time.time() - t0
        row = {"time/iterations": it + 1, "time/total_timesteps": agent.agent_steps,
               "time/time_elapsed": round(elapsed, 1), "time/fps": int(agent.agent_steps / max(elapsed, 1e-9)),
               "rollout/ep_rew_mean": it_reward, "r2po/proposal_reward": ret_p, "r2po/revised_reward": ret_r,
               "r2po/best_reward": best_reward, "r2po/revision_won": float(won),
               "r2po/llm_seconds": round(agent.api_call_time - api_before, 2)}
        row.update({f"swarm/{k}": float(np.mean([m[k] for m in win])) for k in SWARM_KEYS})
        with open(run_dir / "progress.csv", "a", newline="") as f:
            csv.DictWriter(f, fieldnames=keys).writerow(row)
        rate = agent.agent_steps / max(elapsed, 1e-9)
        write_status(run_dir, timesteps=agent.agent_steps, fps=int(rate), elapsed_s=round(elapsed, 1),
                     eta_s=round((total - agent.agent_steps) / max(rate, 1e-9), 1),
                     best_eval_return=round(best_reward, 3), best_at=best_at, iteration=it + 1)
        print(f"[r2po] iteration {it + 1}/{n_iter}: proposal {ret_p:7.2f}  revised {ret_r:7.2f}  "
              f"best {best_reward:7.2f}  safe {row['swarm/safe_success']:.0%}", flush=True)

    LinearSwarmPolicy.from_params(np.asarray(agent.policy.get_parameters()).reshape(-1), features).save(
        run_dir / "model_final.json")
    write_status(run_dir, state=state)
    print(f"[r2po] {state}: {run_dir}")
    return run_dir


def _submodule_commit() -> str | None:
    head = R2PO_DIR / ".git"
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=R2PO_DIR, text=True,
                                       stderr=subprocess.DEVNULL).strip() if head.exists() else None
    except Exception:
        return None


def relaunch_utf8():
    if not sys.flags.utf8_mode:
        raise SystemExit(subprocess.call([sys.executable, "-X", "utf8", *sys.orig_argv[1:]]))


def main():
    relaunch_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, nargs="*")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--llm", help="override r2po.llm_model_name, e.g. claude-sonnet-5-5, ollama/gpt-oss:20b, mock")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    cfg["r2po"] = dict(cfg.get("r2po") or {})
    if args.iterations:
        cfg["r2po"]["iterations"] = args.iterations
    if args.llm:
        cfg["r2po"]["llm_model_name"] = args.llm
    for seed in args.seed or cfg.get("seeds", [0]):
        train_one(cfg, seed)


if __name__ == "__main__":
    main()
