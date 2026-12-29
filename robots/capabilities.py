from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from envs.arena import ARENA_HI, ARENA_LO

ROBOTS_DIR = Path(__file__).resolve().parent
PROFILES_PATH = ROBOTS_DIR / "profiles.yaml"
FLEETS_DIR = ROBOTS_DIR / "fleets"


@dataclass
class RobotProfile:
    name: str
    max_speed: float = 1.0
    z_min: float = float(ARENA_LO[2])
    z_max: float = float(ARENA_HI[2])
    region: tuple[float, float, float, float] | None = None
    endurance_s: float = 300.0
    equipment: list[str] = field(default_factory=list)
    tau_scale: float = 1.0
    accel_scale: float = 1.0

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = ARENA_LO.copy(), ARENA_HI.copy()
        if self.region is not None:
            x0, x1, y0, y1 = self.region
            lo[:2] = np.maximum(lo[:2], [x0, y0])
            hi[:2] = np.minimum(hi[:2], [x1, y1])
        lo[2] = max(lo[2], self.z_min)
        hi[2] = min(hi[2], self.z_max)
        return lo, hi


@dataclass
class FleetConstraints:

    ids: list[str]
    max_speed: np.ndarray
    box_lo: np.ndarray
    box_hi: np.ndarray
    tau_scale: np.ndarray | None = None
    accel_scale: np.ndarray | None = None
    profiles: list[str] | None = None

    def __post_init__(self):
        n = len(self.ids)
        self.tau_scale = np.ones(n) if self.tau_scale is None else np.asarray(self.tau_scale, dtype=np.float64)
        self.accel_scale = np.ones(n) if self.accel_scale is None else np.asarray(self.accel_scale, dtype=np.float64)

    @property
    def n(self) -> int:
        return len(self.ids)


def load_profiles(path: Path = PROFILES_PATH) -> dict[str, RobotProfile]:
    raw = yaml.safe_load(Path(path).read_text())
    return {name: RobotProfile(name=name, **vals) for name, vals in raw.items()}


def load_fleet(fleet: str | Path) -> tuple[list[dict], dict[str, RobotProfile]]:
    path = Path(fleet)
    if not path.suffix:
        path = FLEETS_DIR / f"{fleet}.yaml"
    raw = yaml.safe_load(path.read_text())
    profiles = load_profiles()
    for d in raw["drones"]:
        if d["profile"] not in profiles:
            raise ValueError(f"{path.name}: drone {d['id']} uses unknown profile '{d['profile']}'")
    return raw["drones"], profiles


def fleet_constraints(fleet: str | Path) -> FleetConstraints:
    drones, profiles = load_fleet(fleet)
    boxes = [profiles[d["profile"]].box() for d in drones]
    return FleetConstraints(
        ids=[d["id"] for d in drones],
        max_speed=np.array([profiles[d["profile"]].max_speed for d in drones], dtype=np.float64),
        box_lo=np.stack([b[0] for b in boxes]),
        box_hi=np.stack([b[1] for b in boxes]),
        tau_scale=np.array([profiles[d["profile"]].tau_scale for d in drones], dtype=np.float64),
        accel_scale=np.array([profiles[d["profile"]].accel_scale for d in drones], dtype=np.float64),
        profiles=[d["profile"] for d in drones],
    )


def sample_random_constraints(
    rng: np.random.Generator,
    n: int,
    p_heterogeneous: float = 0.7,
    speed_range: tuple[float, float] = (0.3, 1.0),
    min_z_band: float = 0.3,
    p_region: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_speed = np.ones(n)
    lo = np.tile(ARENA_LO, (n, 1)).astype(np.float64)
    hi = np.tile(ARENA_HI, (n, 1)).astype(np.float64)
    het = rng.random(n) < p_heterogeneous
    for i in np.flatnonzero(het):
        max_speed[i] = rng.uniform(*speed_range)
        if rng.random() < 0.5:
            band = rng.uniform(min_z_band, ARENA_HI[2] - ARENA_LO[2])
            z0 = rng.uniform(ARENA_LO[2], ARENA_HI[2] - band)
            lo[i, 2], hi[i, 2] = z0, z0 + band
        if rng.random() < p_region:
            axis = rng.integers(2)
            if rng.random() < 0.5:
                hi[i, axis] = 0.0
            else:
                lo[i, axis] = 0.0
    return max_speed, lo, hi
