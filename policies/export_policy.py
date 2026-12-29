from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from deploy.policy import numpy_actor
from policies.loader import find_policy_file, load_policy_file


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.action_net(self.extractor.forward_actor(obs)), -1.0, 1.0)


class LinearActor(torch.nn.Module):
    def __init__(self, policy, obs_dim: int):
        super().__init__()
        self.register_buffer("index", torch.tensor(policy.features, dtype=torch.long))
        self.register_buffer("weight", torch.tensor(policy.weight, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(policy.bias, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(obs.index_select(-1, self.index) @ self.weight + self.bias, -1.0, 1.0)


def numpy_weights(actor) -> dict:
    if isinstance(actor, LinearActor):
        return {"kind": np.array("linear"), "index": actor.index.numpy(), "weight": actor.weight.numpy(), "bias": actor.bias.numpy()}
    layers = [m for m in actor.extractor.policy_net if isinstance(m, torch.nn.Linear)] + [actor.action_net]
    acts = {type(m).__name__.lower() for m in actor.extractor.policy_net if not isinstance(m, torch.nn.Linear)}
    if not acts <= {"tanh", "relu"} or len(acts) > 1:
        raise SystemExit(f"unsupported activation {acts}")
    out = {"kind": np.array("mlp"), "activation": np.array(acts.pop() if acts else "tanh"), "n_layers": np.array(len(layers))}
    for i, m in enumerate(layers):
        out[f"w{i}"] = m.weight.detach().numpy().T.astype(np.float32)
        out[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    return out


def load_actor(run: Path, name: str):
    src = find_policy_file(run, name)
    if src is None:
        raise SystemExit(f"no {name}.zip or {name}.json in {run}")
    if src.suffix == ".json":
        policy = load_policy_file(src)
        obs_dim = 22 + 7 * int(yaml.safe_load((run / "config.yaml").read_text())["env"]["k_neighbours"])
        return src, LinearActor(policy, obs_dim).eval(), policy, obs_dim
    model = PPO.load(src, device="cpu")
    return src, Actor(model.policy).eval(), (lambda o: model.predict(o, deterministic=True)[0]),         model.observation_space.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", default="best_model", help="best_model | model_final | checkpoints/<name>")
    ap.add_argument("--to", type=Path, help="output folder (default: policies/checkpoints/<run name>)")
    args = ap.parse_args()

    src, actor, reference, obs_dim = load_actor(args.run, args.model)
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())

    x = np.random.default_rng(0).normal(size=(32, obs_dim)).astype(np.float32)
    ref = reference(x)
    with torch.no_grad():
        out = actor(torch.from_numpy(x)).numpy()
    err = float(np.abs(out - ref).max())
    assert err < 1e-5, f"exported actor disagrees with the trained policy by {err}"

    out_dir = args.to or Path("policies/checkpoints") / args.run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.jit.trace(actor, torch.zeros(1, obs_dim)).save(out_dir / "actor.pt")
    weights = numpy_weights(actor)
    np_err = float(np.abs(numpy_actor(weights)(x) - out).max())
    assert np_err < 1e-4, f"numpy actor disagrees with the exported actor by {np_err}"
    np.savez(out_dir / "actor.npz", **weights)
    shutil.copy(src, out_dir / f"source_model{src.suffix}")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "spec.json").write_text(json.dumps({
        "source_run": str(args.run), "model": args.model, "algo": cfg.get("algo", "ppo"), "obs_dim": obs_dim, "action_dim": 3,
        "action": "normalised velocity in the unit ball, scaled by each drone's max_speed",
        "control_rate_hz": 1.0 / cfg["env"]["dt"], "k_neighbours": cfg["env"]["k_neighbours"],
        "numpy_actor": "actor.npz, loaded by deploy.policy.ExportedPolicy",
        "observation_builder": "envs/swarm_core.py SwarmCore.observe",
        "collision_filter": cfg["env"].get("collision_filter", {"enabled": False}),
    }, indent=2))
    print(f"exported to {out_dir} (max |actor - trained policy| = {err:.2e}, numpy actor {np_err:.2e})")


if __name__ == "__main__":
    main()
