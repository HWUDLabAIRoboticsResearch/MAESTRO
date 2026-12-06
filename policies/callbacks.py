"""Training callbacks: swarm metrics, curriculum, eval trajectories, status file and live checkpoints."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from envs.swarm_env import SwarmEnv, rollout
from robots.capabilities import fleet_constraints

SWARM_KEYS = ("episode_return", "track_err", "tail_err", "final_err", "success", "safe_success",
              "drone_success", "collisions", "near_misses", "boundary_violation",
              "filter_intervention", "downwash_exposure", "min_separation")


def write_status(run_dir: Path, **fields):
    path = run_dir / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(fields, updated_at=datetime.now().isoformat(timespec="seconds"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2))
    tmp.replace(path)


class SwarmMetricsCallback(BaseCallback):

    def __init__(self, run_dir: Path, total_timesteps: int):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.total = total_timesteps
        self.buf: list[dict] = []
        self.episodes = 0
        self.t0 = time.time()

    def _on_training_start(self):
        self.t0 = time.time()
        write_status(self.run_dir, state="running", total_timesteps=self.total, timesteps=0,
                     started_at=datetime.now().isoformat(timespec="seconds"))

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "swarm" in info:
                self.buf.append(info["swarm"])
        if self.n_calls % 32 == 0 and (self.run_dir / "STOP").exists():
            print("[train] STOP file found, stopping after this step", flush=True)
            return False
        return True

    def _on_rollout_end(self):
        if self.buf:
            self.episodes += len(self.buf)
            for k in SWARM_KEYS:
                self.logger.record(f"swarm/{k}", float(np.mean([b[k] for b in self.buf])))
            by_kind = defaultdict(list)
            for b in self.buf:
                by_kind[b["kind"]].append(b)
            for kind, items in by_kind.items():
                for k in ("success", "safe_success", "track_err", "collisions", "filter_intervention"):
                    self.logger.record(f"swarm_{kind}/{k}", float(np.mean([b[k] for b in items])))
            self.logger.record("swarm/world_episodes", self.episodes)
            self.buf.clear()
        elapsed = time.time() - self.t0
        fps = self.num_timesteps / max(elapsed, 1e-6)
        vals = self.logger.name_to_value
        print(f"[{self.num_timesteps:>11,d}/{self.total:,d}] {fps:>6.0f} steps/s | "
              f"safe success {vals.get('swarm/safe_success', float('nan')):.2f} | "
              f"track err {vals.get('swarm/track_err', float('nan')):.3f} m | "
              f"collisions/ep {vals.get('swarm/collisions', float('nan')):.1f}", flush=True)
        write_status(self.run_dir, state="running", timesteps=int(self.num_timesteps),
                     fps=round(fps), elapsed_s=round(elapsed, 1),
                     eta_s=round((self.total - self.num_timesteps) / max(fps, 1e-6), 1))


class CurriculumCallback(BaseCallback):

    def __init__(self, total_timesteps: int):
        super().__init__()
        self.total = total_timesteps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self):
        core = self.training_env.core
        for key, val in core.set_curriculum(self.num_timesteps / self.total).items():
            if isinstance(val, (int, float)):
                self.logger.record(f"curriculum/{key}", float(val))
        self.logger.record("curriculum/replay_buffer", len(core.replay_buf))


class LatestModelCallback(BaseCallback):

    def __init__(self, run_dir, every_rollouts: int = 5):
        super().__init__()
        self.run_dir, self.every, self.n = Path(run_dir), max(1, int(every_rollouts)), 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        self.n += 1
        if self.n % self.every == 0:
            tmp = self.run_dir / "latest_model.tmp.zip"
            self.model.save(tmp)
            for _ in range(10):
                try:
                    os.replace(tmp, self.run_dir / "latest_model.zip")
                    return
                except PermissionError:
                    time.sleep(0.2)


class EvalTrajectoryCallback(BaseCallback):

    def __init__(self, run_dir: Path, env_cfg: dict, every_rollouts: int, fleets: list[str],
                 tasks: list[str], episodes: int = 2, seed: int = 10_000):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.traj_dir = self.run_dir / "eval"
        self.traj_dir.mkdir(parents=True, exist_ok=True)
        self.every = max(1, every_rollouts)
        self.envs = {f: SwarmEnv(env_cfg, fleet=fleet_constraints(f)) for f in fleets}
        self.tasks = tasks
        self.episodes = episodes
        self.seed = seed
        self.n_rollouts = 0
        self.best = -np.inf

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        self.n_rollouts += 1
        if self.n_rollouts % self.every == 0:
            self.evaluate()

    def _on_training_end(self):
        self.evaluate()
        self.logger.dump(self.num_timesteps)

    def _policy(self, obs):
        return self.model.predict(obs, deterministic=True)[0]

    def evaluate(self):
        step = int(self.num_timesteps)
        all_metrics = []
        rows = []
        for fleet, env in self.envs.items():
            for task in self.tasks:
                ms = []
                for ep in range(self.episodes):
                    tr = rollout(env, self._policy, task=task, seed=self.seed + ep)
                    ms.append(tr["metrics"])
                    if ep == 0:
                        np.savez_compressed(
                            self.traj_dir / f"traj_{step:010d}_{fleet}_{task}.npz",
                            pos=tr["pos"].astype(np.float32), target=tr["target"].astype(np.float32),
                            t=tr["t"].astype(np.float32), max_speed=tr["max_speed"],
                            box_lo=tr["box_lo"], box_hi=tr["box_hi"], ids=np.array(tr["ids"]),
                            kind=tr["kind"], shape=tr["shape"], fleet=fleet, timesteps=step,
                            metrics=json.dumps(tr["metrics"]))
                for k in ("success", "safe_success", "track_err", "collisions"):
                    self.logger.record(f"eval_{fleet}/{task}_{k}", float(np.mean([m[k] for m in ms])))
                all_metrics += ms
                rows.append({"fleet": fleet, "task": task,
                             **{k: float(np.mean([m[k] for m in ms])) for k in SWARM_KEYS}})
        mean_ret = float(np.mean([m["episode_return"] for m in all_metrics]))
        for k in SWARM_KEYS:
            self.logger.record(f"eval/{k}", float(np.mean([m[k] for m in all_metrics])))
        with open(self.run_dir / "eval.jsonl", "a") as f:
            f.write(json.dumps({"timesteps": step, "rows": rows}) + "\n")
        if mean_ret > self.best:
            self.best = mean_ret
            self.model.save(self.run_dir / "best_model")
            write_status(self.run_dir, best_eval_return=round(mean_ret, 3), best_at=step)
