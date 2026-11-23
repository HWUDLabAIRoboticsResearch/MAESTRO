"""3D viewer: run a trained policy (or a baseline) on a chosen fleet and task and replay it in 3D."""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from dashboard.data import list_runs, list_trajectories, load_trajectory  # noqa: E402
from dashboard.plots import trajectory_3d_figure  # noqa: E402
from envs.swarm_env import SwarmEnv, rollout  # noqa: E402
from policies.baselines import greedy_tracking  # noqa: E402
from robots.capabilities import FLEETS_DIR, fleet_constraints  # noqa: E402
from tasks.targets import SHAPES, SWAP_VARIANTS, TASK_KINDS  # noqa: E402

st.set_page_config(page_title="MAESTRO 3D viewer", layout="wide")
RANDOM_FLEET = "random (training distribution)"


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except AttributeError:
        return "light"


@st.cache_resource(show_spinner="Loading model…")
def load_model(path: str, mtime: float):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def model_files(run_path: Path) -> list[str]:
    names = [n for n in ("best_model", "model_final") if (run_path / f"{n}.zip").exists()]
    ck = sorted((run_path / "checkpoints").glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    return names + [f"checkpoints/{p.stem}" for p in ck]


runs = [r for r in list_runs() if model_files(r.path)]
if not runs:
    st.info("No trained models yet. Train one first (see the main page).")
    st.stop()
by_name = {r.name: r for r in runs}

with st.sidebar:
    st.header("3D viewer")
    source = st.radio("Episode", ["Run a new episode", "Saved eval episode"])
    run = by_name[st.selectbox("Run", list(by_name), format_func=lambda n: f"{by_name[n].group} s{by_name[n].seed} · {n[:17]}")]

if source == "Run a new episode":
    with st.sidebar:
        controller = st.radio("Controller", ["Trained policy", "Greedy baseline (no avoidance)"],
                              help="The baseline flies straight at its target, which shows what the policy learned.")
        model_name = st.selectbox("Model", model_files(run.path), disabled=controller != "Trained policy")
        fleets = sorted(p.stem for p in FLEETS_DIR.glob("*.yaml")) + [RANDOM_FLEET]
        fleet = st.selectbox("Fleet", fleets, index=fleets.index("mixed_10") if "mixed_10" in fleets else 0)
        task = st.radio("Task", list(TASK_KINDS), horizontal=True)
        variants = {"formation": SHAPES, "swap": SWAP_VARIANTS}.get(task, ())
        shape = st.selectbox("Shape / variant", ["random", *variants], disabled=not variants)
        seed = st.number_input("Seed (task instance and start positions)", 0, 10**6, 0)
        cf_mode = st.radio("Collision filter", ["As trained", "On", "Off"], horizontal=True,
                           help="Pairwise CBF filter between drones (controllers/velocity_controller.py). "
                                "'As trained' uses the setting in the run's config.")
        go = st.button("Run episode", type="primary", width="stretch")

    if go:
        cfg = yaml.safe_load((run.path / "config.yaml").read_text())
        fc = None if fleet == RANDOM_FLEET else fleet_constraints(fleet)
        if fc is not None and fc.n != cfg["env"]["n_drones"]:
            st.error(f"Fleet {fleet} has {fc.n} drones but this policy was trained with {cfg['env']['n_drones']}.")
            st.stop()
        env_cfg = dict(cfg["env"])
        if cf_mode != "As trained":
            env_cfg["collision_filter"] = {**(env_cfg.get("collision_filter") or {}), "enabled": cf_mode == "On"}
        cf_on = bool((env_cfg.get("collision_filter") or {}).get("enabled"))
        env = SwarmEnv(env_cfg, fleet=fc, seed=int(seed))
        if controller == "Trained policy":
            mp = run.path / f"{model_name}.zip"
            model = load_model(str(mp), mp.stat().st_mtime)
            policy = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
            who = model_name
        else:
            policy, who = greedy_tracking, "greedy baseline"
        with st.spinner("Simulating…"):
            tr = rollout(env, policy, task=task, shape=None if shape == "random" else shape, seed=int(seed))
        tr["fleet"], tr["timesteps"] = fleet, run.status.get("timesteps", 0)
        tr["who"] = f"{who}, collision filter {'on' if cf_on else 'off'}"
        st.session_state["viewer_tr"] = tr
else:
    idx = list_trajectories(run.path)
    if idx.empty:
        st.info("This run has no saved eval episodes.")
        st.stop()
    with st.sidebar:
        fleet = st.selectbox("Fleet", sorted(idx.fleet.unique()))
        task = st.selectbox("Task", sorted(idx.task.unique()))
        sub = idx[(idx.fleet == fleet) & (idx.task == task)]
        step = st.select_slider("Evaluation at", sub.timesteps.tolist(), value=sub.timesteps.iloc[-1],
                                format_func=lambda s: f"{s / 1e6:.2f}M")
    tr = load_trajectory(sub[sub.timesteps == step].path.iloc[0])
    tr["who"] = f"eval at {step / 1e6:.2f}M steps"
    st.session_state["viewer_tr"] = tr

tr = st.session_state.get("viewer_tr")
if tr is None:
    st.info("Pick a fleet and task in the sidebar, then press **Run episode**.")
    st.stop()

m = tr["metrics"]
st.subheader(f"{tr['fleet']} · {tr['kind']} ({tr['shape']}) · {tr['who']}")
c = st.columns(7)
c[0].metric("Collision-free success", "yes" if m.get("safe_success", 0) >= 1 else "no")
c[1].metric("On target", f"{m['drone_success']:.0%}")
c[2].metric("Mean error", f"{m['track_err']:.2f} m")
c[3].metric("Final error", f"{m['final_err']:.2f} m")
c[4].metric("Collisions", m["collisions"])
c[5].metric("Near misses", m["near_misses"])
c[6].metric("Closest approach", f"{m['min_separation']:.2f} m" if "min_separation" in m else "n/a")

st.plotly_chart(trajectory_3d_figure(tr, theme()), width="stretch", theme=None,
                config={"displaylogo": False,
                        "toImageButtonOptions": {"format": "png", "filename": "swarm_3d", "scale": 2}})
st.caption("Drag to rotate, scroll to zoom, ▶ to play in real time. Dotted lines: target paths. Hollow "
           "circles: targets. Drones marked ⚠ are closer than 0.15 m to another drone. Hover a drone for its limits.")

with st.expander("Fleet constraints in this episode"):
    st.dataframe(pd.DataFrame({
        "drone": tr["ids"], "max speed (m/s)": np.round(tr["max_speed"], 2),
        "z min": np.round(tr["box_lo"][:, 2], 2), "z max": np.round(tr["box_hi"][:, 2], 2),
        "x range": [f"{a:.2f} to {b:.2f}" for a, b in zip(tr["box_lo"][:, 0], tr["box_hi"][:, 0])],
        "y range": [f"{a:.2f} to {b:.2f}" for a, b in zip(tr["box_lo"][:, 1], tr["box_hi"][:, 1])],
    }), hide_index=True, width="stretch")

st.divider()
fmts = ["gif"] + (["mp4"] if shutil.which("ffmpeg") else [])
c1, c2, c3 = st.columns([1, 1, 2])
fmt = c1.radio("Animation format", fmts, horizontal=True,
               help=None if "mp4" in fmts else "Install ffmpeg to enable MP4 export.")
rotate = c2.checkbox("Slowly orbit the camera", value=True)
if c3.button("Save animation to the run folder"):
    from dashboard.animate import render_animation
    out = run.path / "figures"
    out.mkdir(exist_ok=True)
    name = f"3d_{tr['fleet']}_{tr['kind']}_{tr['shape']}_{datetime.now():%H%M%S}.{fmt}".replace(" ", "_")
    with st.spinner("Rendering animation (about 20 s)…"):
        path = render_animation(tr, out / name, rotate=rotate)
    st.session_state["viewer_anim"] = path

anim = st.session_state.get("viewer_anim")
if anim and Path(anim).exists():
    st.success(f"Saved {Path(anim).relative_to(ROOT)}")
    st.download_button("Download animation", Path(anim).read_bytes(), file_name=Path(anim).name)
