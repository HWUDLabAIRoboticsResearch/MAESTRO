"""Loads a trained swarm policy from a run folder, whether it was trained with PPO or R2PO."""
from __future__ import annotations

from pathlib import Path

POLICY_SUFFIXES = (".zip", ".json")


def find_policy_file(run: Path, name: str) -> Path | None:
    for suffix in POLICY_SUFFIXES:
        f = Path(run) / f"{name}{suffix}"
        if f.exists():
            return f
    return None


def load_policy_file(path: Path):
    path = Path(path)
    if path.suffix == ".json":
        from controllers.r2po.policy import LinearSwarmPolicy
        return LinearSwarmPolicy.load(path)
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def load_policy(run: Path, name: str = "best_model"):
    f = find_policy_file(run, name)
    if f is None:
        raise FileNotFoundError(f"no {name}.zip or {name}.json in {run}")
    return load_policy_file(f)
