"""Read training runs from experiments/runs/ for the dashboard."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "runs"
STALE_AFTER_S = 120  # a "running" run that has not reported for this long is flagged

X_AXES = {
    "Agent timesteps": "time/total_timesteps",
    "Wall-clock (min)": "time/time_elapsed",
}


@dataclass
class Run:
    path: Path
    name: str          # folder name, unique
    group: str         # config name, shared by seeds of the same experiment
    seed: int | None
    status: dict
    config: dict

    @property
    def state(self) -> str:
        s = self.status.get("state", "unknown")
        if s == "running":
            try:
                age = (datetime.now() - datetime.fromisoformat(self.status["updated_at"])).total_seconds()
                if age > STALE_AFTER_S:
                    return "stale"
            except (KeyError, ValueError):
                pass
        return s


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def list_runs(runs_dir: Path = RUNS_DIR) -> list[Run]:
    runs = []
    if not runs_dir.exists():
        return runs
    for d in sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True):
        if not (d / "config.yaml").exists():
            continue
        try:
            cfg = yaml.safe_load((d / "config.yaml").read_text()) or {}
        except yaml.YAMLError:
            cfg = {}
        m = re.search(r"_s(\d+)$", d.name)
        runs.append(Run(d, d.name, cfg.get("name", d.name), int(m.group(1)) if m else cfg.get("seed"),
                        _read_json(d / "status.json"), cfg))
    return runs


def load_progress(run_path: Path) -> pd.DataFrame:
    """progress.csv written by the SB3 logger. Safe to call while training writes it."""
    p = run_path / "progress.csv"
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(p, on_bad_lines="skip")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()
    if "time/time_elapsed" in df:
        df["time/time_elapsed"] = df["time/time_elapsed"] / 60.0
    return df.apply(pd.to_numeric, errors="coerce")


def list_trajectories(run_path: Path) -> pd.DataFrame:
    """Index of saved eval trajectories: timesteps, fleet, task, path."""
    rows = []
    for f in (run_path / "eval").glob("traj_*.npz"):
        m = re.match(r"traj_(\d+)_(.+)_([a-z0-9]+)\.npz$", f.name)  # fleet names may contain "_"
        if m:
            rows.append({"timesteps": int(m.group(1)), "fleet": m.group(2), "task": m.group(3), "path": f})
    return pd.DataFrame(rows, columns=["timesteps", "fleet", "task", "path"]).sort_values("timesteps")


def load_trajectory(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["metrics"] = json.loads(str(d["metrics"]))
    for k in ("kind", "shape", "fleet"):
        d[k] = str(d[k])
    d["ids"] = [str(i) for i in d["ids"]]
    return d


def ema(y: np.ndarray, weight: float) -> np.ndarray:
    """TensorBoard-style exponential smoothing that ignores NaNs."""
    if weight <= 0:
        return y
    out = np.full_like(y, np.nan, dtype=float)
    last = np.nan
    for i, v in enumerate(y):
        if np.isnan(v):
            continue
        last = v if np.isnan(last) else weight * last + (1 - weight) * v
        out[i] = last
    return out


def aggregate(series: list[tuple[np.ndarray, np.ndarray]], n: int = 200):
    """Mean and std of several (x, y) series on a shared grid (seed aggregation)."""
    series = [(x, y) for x, y in series if len(x) > 1]
    if not series:
        return None
    x_max = min(x.max() for x, _ in series)
    x_min = max(x.min() for x, _ in series)
    if x_max <= x_min:
        return None
    grid = np.linspace(x_min, x_max, n)
    ys = np.stack([np.interp(grid, x, y) for x, y in series])
    return grid, ys.mean(0), ys.std(0), len(series)
