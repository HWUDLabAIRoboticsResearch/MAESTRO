from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml


def numpy_actor(weights):
    w = {k: weights[k] for k in weights.files} if hasattr(weights, "files") else dict(weights)
    if str(w["kind"]) == "linear":
        return lambda o: np.clip(np.asarray(o, dtype=np.float32)[..., w["index"]] @ w["weight"] + w["bias"], -1.0, 1.0)
    n = int(w["n_layers"])
    act = np.tanh if str(w["activation"]) == "tanh" else (lambda x: np.maximum(x, 0.0))

    def f(o):
        h = np.asarray(o, dtype=np.float32)
        for i in range(n):
            h = h @ w[f"w{i}"] + w[f"b{i}"]
            if i < n - 1:
                h = act(h)
        return np.clip(h, -1.0, 1.0)
    return f


class ExportedPolicy:

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.folder = folder
        self.spec = json.loads((folder / "spec.json").read_text())
        self.config = yaml.safe_load((folder / "config.yaml").read_text())
        self.env = self.config["env"]
        self.k = int(self.spec["k_neighbours"])
        self.dt = 1.0 / float(self.spec["control_rate_hz"])
        self.obs_dim = int(self.spec["obs_dim"])
        self.act = numpy_actor(np.load(folder / "actor.npz"))
        self.collision_filter = dict(self.spec.get("collision_filter") or {"enabled": False})

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.act(obs)


GREEDY = "greedy"
MODELS = Path(__file__).resolve().parent / "models"


class GreedyPolicy(ExportedPolicy):

    def __init__(self, spec_folder: str | Path = MODELS / "crazyflie", gain: float = 3.0):
        super().__init__(spec_folder)
        self.folder = GREEDY
        self.gain = gain
        self.act = self._act

    def _act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float64)
        return np.clip(self.gain * o[..., 6:9] + o[..., 9:12], -1.0, 1.0)


def load_policy(folder) -> ExportedPolicy:
    if isinstance(folder, ExportedPolicy):
        return folder
    if str(folder) == GREEDY:
        return GreedyPolicy()
    return ExportedPolicy(folder)
