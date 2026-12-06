"""Shared linear swarm policy optimised by R2PO, applied to every drone's observation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OBS_NAMES = (
    [f"pos_{a}" for a in "xyz"] + [f"vel_{a}" for a in "xyz"] + [f"target_offset_{a}" for a in "xyz"]
    + [f"target_vel_{a}" for a in "xyz"] + ["speed_cap"] + [f"box_lo_{a}" for a in "xyz"]
    + [f"box_hi_{a}" for a in "xyz"] + [f"prev_action_{a}" for a in "xyz"]
    + [f"nb{k}_{f}" for k in range(4) for f in
       [f"offset_{a}" for a in "xyz"] + [f"rel_vel_{a}" for a in "xyz"] + ["present"]]
)
FEATURE_SETS = {
    "compact": [6, 7, 8, 3, 4, 5, 9, 10, 11, 22, 23, 24],
    "full": list(range(len(OBS_NAMES))),
}


def feature_indices(features) -> list[int]:
    return list(FEATURE_SETS[features]) if isinstance(features, str) else [int(i) for i in features]


class LinearSwarmPolicy:
    def __init__(self, weight: np.ndarray, bias: np.ndarray, features):
        self.features = feature_indices(features)
        self.weight = np.asarray(weight, dtype=np.float64).reshape(len(self.features), 3)
        self.bias = np.asarray(bias, dtype=np.float64).reshape(3)

    @classmethod
    def from_params(cls, params, features) -> "LinearSwarmPolicy":
        idx = feature_indices(features)
        p = np.asarray(params, dtype=np.float64).reshape(len(idx) + 1, 3)
        return cls(p[:-1], p[-1], idx)

    def params(self) -> np.ndarray:
        return np.vstack([self.weight, self.bias[None]]).reshape(-1)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)[..., self.features]
        return np.clip(x @ self.weight + self.bias, -1.0, 1.0).astype(np.float32)

    def save(self, path: Path, **extra):
        data = {"algo": "r2po", "policy": "linear", "features": self.features,
                "feature_names": [OBS_NAMES[i] for i in self.features],
                "weight": self.weight.tolist(), "bias": self.bias.tolist(), **extra}
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "LinearSwarmPolicy":
        d = json.loads(Path(path).read_text())
        return cls(d["weight"], d["bias"], d["features"])
