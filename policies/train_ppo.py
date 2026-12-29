from __future__ import annotations

import argparse
import copy
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import stable_baselines3
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

from envs.swarm_core import merge_env_config
from envs.swarm_vec_env import SwarmVecEnv
from policies.callbacks import (
    CurriculumCallback, LatestModelCallback, EvalTrajectoryCallback, SwarmMetricsCallback, write_status,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "runs"
ACTIVATIONS = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "elu": torch.nn.ELU}


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def build_model(cfg: dict, env, seed: int, run_dir: Path) -> PPO:
    p = copy.deepcopy(cfg.get("ppo") or {})
    lr = float(p.pop("learning_rate", 3e-4))
    if p.pop("lr_schedule", "constant") == "linear":
        learning_rate = lambda progress_remaining: lr * progress_remaining
    else:
        learning_rate = lr
    pk = p.pop("policy_kwargs", {}) or {}
    if isinstance(pk.get("activation_fn"), str):
        pk["activation_fn"] = ACTIVATIONS[pk["activation_fn"]]
    device = p.pop("device", "cpu")
    policy = "MlpPolicy"
    if cfg.get("algo") == "ppo_residual":
        from policies.residual import ResidualPolicy, base_policy_kwargs
        policy, pk = ResidualPolicy, {**pk, **base_policy_kwargs(ROOT / cfg["residual"]["base"])}
    algo = PPO
    if cfg.get("algo") == "ppo_shield":
        from policies.shield import ShieldPPO
        algo = ShieldPPO
    model = algo(policy, env, learning_rate=learning_rate, policy_kwargs=pk, seed=seed,
                 device=device, verbose=0, **p)
    if cfg.get("algo") == "ppo_shield":
        model.configure_shield(cfg.get("shield"))
    if cfg.get("init_from_resolved"):
        from policies.shield import load_init_weights
        load_init_weights(model, ROOT / cfg["init_from_resolved"])
    return model


def residual_callbacks(cfg: dict) -> list:
    if cfg.get("algo") == "ppo_shield":
        from policies.shield import AutonomyCallback, ShieldLabelCallback
        return [ShieldLabelCallback(), AutonomyCallback(cfg.get("autonomy"))]
    if cfg.get("algo") != "ppo_residual":
        return []
    from policies.residual import CriticWarmupCallback
    return [CriticWarmupCallback(cfg["residual"].get("critic_warmup_rollouts", 10))]


def train_one(cfg: dict, seed: int, run_name: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_{run_name or cfg['name']}_s{seed}"
    run_dir.mkdir(parents=True)
    if cfg.get("algo") == "ppo_residual":
        base = ROOT / cfg["residual"]["base"]
        shutil.copy(base / "best_model.json" if base.is_dir() else base, run_dir / "base_policy.json")
    cfg = {**cfg, "seed": seed, "env": merge_env_config(cfg.get("env"))}
    if cfg.get("init_from"):
        from policies.shield import resolve_init
        cfg["init_from_resolved"] = str(resolve_init(cfg["init_from"], seed, ROOT).relative_to(ROOT))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "meta.json").write_text(json.dumps({
        "git_commit": git_commit(), "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
        "numpy": np.__version__, "command": " ".join(sys.argv),
    }, indent=2))
    write_status(run_dir, state="starting", name=cfg["name"], seed=seed)

    set_random_seed(seed)
    if cfg.get("sim") == "pybullet":
        from envs.pybullet_vec_env import PyBulletVecEnv
        env = PyBulletVecEnv(cfg["env"], n_workers=int(cfg["n_worlds"]), seed=seed, pybullet=cfg.get("pybullet"))
    else:
        env = SwarmVecEnv(cfg["env"], n_worlds=int(cfg["n_worlds"]), seed=seed)
    model = build_model(cfg, env, seed, run_dir)
    model.set_logger(configure(str(run_dir), ["csv", "tensorboard"]))

    total = int(cfg["total_timesteps"])
    n_steps = model.n_steps
    ev = cfg.get("eval") or {}
    callbacks = CallbackList([
        SwarmMetricsCallback(run_dir, total),
        CurriculumCallback(total),
        LatestModelCallback(run_dir, cfg.get("latest_every_rollouts", 5)),
        *residual_callbacks(cfg),
        EvalTrajectoryCallback(run_dir, cfg["env"], ev.get("every_rollouts", 10),
                               ev.get("fleets", ["homogeneous_10"]),
                               ev.get("tasks", ["formation", "figure8", "swap"]), ev.get("episodes", 2)),
        CheckpointCallback(save_freq=n_steps * int(cfg.get("checkpoint_every_rollouts", 50)),
                           save_path=str(run_dir / "checkpoints"), name_prefix="ppo"),
    ])
    print(f"[train] run dir: {run_dir}")
    print(f"[train] {env.M} worlds x {env.N} drones = {env.num_envs} agents, obs dim {env.observation_space.shape[0]}")
    state = "finished"
    try:
        model.learn(total_timesteps=total, callback=callbacks, log_interval=1, progress_bar=False)
    except KeyboardInterrupt:
        state = "stopped"
        print("[train] interrupted, saving model")
    except Exception as e:
        write_status(run_dir, state="crashed", error=repr(e))
        raise
    if (run_dir / "STOP").exists():
        state = "stopped"
    model.save(run_dir / "model_final")
    env.close()
    write_status(run_dir, state=state, timesteps=int(model.num_timesteps))
    print(f"[train] {state}: {run_dir}")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/ppo_swarm.yaml")
    ap.add_argument("--seed", type=int, nargs="*", help="override the seeds in the config")
    ap.add_argument("--name", help="override the run name")
    ap.add_argument("--total-timesteps", type=int)
    ap.add_argument("--device", help="cpu | cuda | auto")
    ap.add_argument("--base", help="R2PO run folder or best_model.json for algo: ppo_residual")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.total_timesteps:
        cfg["total_timesteps"] = args.total_timesteps
    if args.device:
        cfg.setdefault("ppo", {})["device"] = args.device
    if args.name:
        cfg["name"] = args.name
    if args.base:
        cfg.setdefault("residual", {})["base"] = args.base
    train = train_one
    if cfg.get("algo", "ppo") == "r2po":
        from controllers.r2po.train import relaunch_utf8, train_one as train
        relaunch_utf8()
    for seed in args.seed if args.seed else cfg.get("seeds", [0]):
        train(cfg, seed)


if __name__ == "__main__":
    main()
