"""Export a trained PPO actor for deployment on the Crazyflie fleet.

    python -m policies.export_policy experiments/runs/<run> [--model best_model] [--to policies/checkpoints/<name>]

Writes a TorchScript module (deterministic mean action, obs (B, D) -> action (B, 3)),
the env config it was trained with, and a short spec. The hardware runner only
needs torch + this folder: it builds the same observation per drone from
Lighthouse poses, runs the actor, and sends the result through
controllers/velocity_controller.py, exactly as in simulation.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.features = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.action_net(self.features(obs)), -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", default="best_model", help="best_model | model_final | checkpoints/<name>")
    ap.add_argument("--to", type=Path, help="output folder (default: policies/checkpoints/<run name>)")
    args = ap.parse_args()

    model = PPO.load(args.run / f"{args.model}.zip", device="cpu")
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    obs_dim = model.observation_space.shape[0]
    actor = Actor(model.policy).eval()

    # The exported actor must match SB3's deterministic prediction.
    x = np.random.default_rng(0).normal(size=(32, obs_dim)).astype(np.float32)
    ref = model.predict(x, deterministic=True)[0]
    with torch.no_grad():
        out = actor(torch.from_numpy(x)).numpy()
    err = float(np.abs(out - ref).max())
    assert err < 1e-5, f"exported actor disagrees with SB3 by {err}"

    out_dir = args.to or Path("policies/checkpoints") / args.run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.jit.trace(actor, torch.zeros(1, obs_dim)).save(out_dir / "actor.pt")
    shutil.copy(args.run / f"{args.model}.zip", out_dir / "sb3_model.zip")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "spec.json").write_text(json.dumps({
        "source_run": str(args.run), "model": args.model, "obs_dim": obs_dim, "action_dim": 3,
        "action": "normalised velocity in the unit ball, scaled by each drone's max_speed",
        "control_rate_hz": 1.0 / cfg["env"]["dt"], "k_neighbours": cfg["env"]["k_neighbours"],
        "observation_builder": "envs/swarm_core.py SwarmCore.observe",
        # The hardware runner must apply the same filter the policy was trained with:
        # VelocityController(..., collision=collision_filter).
        "collision_filter": cfg["env"].get("collision_filter", {"enabled": False}),
    }, indent=2))
    print(f"exported to {out_dir} (max |actor - sb3| = {err:.2e})")


if __name__ == "__main__":
    main()
