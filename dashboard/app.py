"""Streamlit training dashboard: live learning curves, per-fleet results, trajectories and figure export."""
from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.data import (  # noqa: E402
    RUNS_DIR, X_AXES, aggregate, ema, list_runs, list_trajectories, load_progress, load_trajectory,
)
from dashboard.plots import (  # noqa: E402
    METRIC_GROUPS, MAX_SERIES, line_chart, metric_title, plotly_config, save_line_figure,
    save_trajectory_figure, trajectory_figure,
)

st.set_page_config(page_title="MAESTRO training", layout="wide")

STATE_LABEL = {
    "running": "● Running", "finished": "✓ Finished", "stopped": "■ Stopped", "crashed": "✕ Crashed",
    "stale": "⚠ No update for 2+ min", "starting": "… Starting", "unknown": "? Unknown",
}
HEADLINE = ["rollout/ep_rew_mean", "swarm/safe_success", "swarm/track_err", "swarm/collisions",
            "eval/safe_success", "eval/track_err"]


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except AttributeError:
        return "light"


@st.cache_data(show_spinner=False)
def cached_progress(path: str, mtime: float) -> pd.DataFrame:
    return load_progress(Path(path))


def progress_df(run) -> pd.DataFrame:
    p = run.path / "progress.csv"
    return cached_progress(str(run.path), p.stat().st_mtime if p.exists() else 0.0)


def short_label(run) -> str:
    stamp = run.name[:17]
    try:
        stamp = datetime.strptime(stamp, "%Y-%m-%d_%H%M%S").strftime("%d %b %H:%M")
    except ValueError:
        pass
    seed = f" s{run.seed}" if run.seed is not None else ""
    return f"{run.group}{seed} · {stamp}"


def fmt_steps(n) -> str:
    n = float(n or 0)
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def fmt_dur(s) -> str:
    if s is None or s < 0:
        return "–"
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


runs = list_runs()
by_name = {r.name: r for r in runs}
run_slot = {r.name: i for i, r in enumerate(reversed(runs))}
group_slot = {}
for r in reversed(runs):
    group_slot.setdefault(r.group, len(group_slot))

with st.sidebar:
    st.title("MAESTRO")
    st.caption("PPO and R2PO training dashboard")

    with st.expander("Start a training run", expanded=not runs):
        configs = sorted((ROOT / "experiments" / "configs").glob("*.yaml"))
        cfg_path = st.selectbox("Config", configs, format_func=lambda p: p.name)
        seeds_txt = st.text_input("Seeds (blank = use config)", "")
        steps_txt = st.text_input("Total timesteps (blank = use config)", "")
        if st.button("Start training", type="primary", width="stretch"):
            cmd = [sys.executable, "-m", "policies.train_ppo", "--config", str(cfg_path)]
            if seeds_txt.strip():
                cmd += ["--seed", *seeds_txt.replace(",", " ").split()]
            if steps_txt.strip():
                cmd += ["--total-timesteps", steps_txt.replace("_", "").replace(",", "").strip()]
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            log = RUNS_DIR / f"_launch_{datetime.now():%Y-%m-%d_%H%M%S}.log"
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT, creationflags=flags)
            st.success(f"Started. Console log: {log.name}")

    with st.expander("Watch in 3D (PyBullet)"):
        st.caption("Opens a PyBullet window with 10 Crazyflies flying the policy. While a run is training, "
                   "'Follow newest checkpoint' reloads the latest checkpoint before every episode.")
        view_runs = [r.name for r in runs]
        view_run = st.selectbox("Run", view_runs, format_func=lambda n: short_label(by_name[n]),
                                key="view_run") if view_runs else None
        view_model = st.radio("Model", ["follow", "best_model", "model_final"], horizontal=True,
                              format_func={"follow": "Follow newest checkpoint", "best_model": "Best",
                                           "model_final": "Final"}.get)
        view_ctrl = st.radio("Controller", ["policy", "greedy"], horizontal=True,
                             format_func={"policy": "Trained policy", "greedy": "Greedy baseline"}.get)
        view_tasks = st.multiselect("Tasks", ["formation", "figure8", "rows", "pairs", "shuffle", "antipodal"],
                                    default=["formation", "figure8", "antipodal"])
        view_fleet = st.selectbox("Fleet", ["homogeneous_10", "mixed_10"])
        view_filter = st.radio("Collision filter", ["as-trained", "on", "off"], horizontal=True)
        view_speed = st.select_slider("Playback speed", [0.5, 1.0, 2.0, 4.0], value=1.0, format_func=lambda s: f"{s:g}x")
        if st.button("Open 3D viewer", width="stretch", disabled=view_run is None and view_ctrl == "policy"):
            cmd = [sys.executable, "-m", "envs.pybullet_view", "--model", view_model, "--controller", view_ctrl,
                   "--fleet", view_fleet, "--filter", view_filter, "--speed", str(view_speed)]
            if view_run:
                cmd += ["--run", str(by_name[view_run].path)]
            if view_tasks:
                cmd += ["--tasks", *view_tasks]
            log = RUNS_DIR / f"_viewer_{datetime.now():%Y-%m-%d_%H%M%S}.log"
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT, creationflags=flags)
            st.success("Viewer opening in a separate window (close it to stop).")

    if not runs:
        st.info("No runs yet in experiments/runs/.")
        st.stop()

    selected = st.multiselect(
        "Runs", list(by_name), default=[runs[0].name], max_selections=MAX_SERIES,
        format_func=lambda n: short_label(by_name[n]),
        help=f"Up to {MAX_SERIES} runs so every line keeps its own colour.",
    )
    agg = st.toggle("Aggregate seeds (mean ± std)", value=False,
                    help="Groups selected runs by config name and plots mean with a ±1 std band.")
    x_name = st.radio("X axis", list(X_AXES), horizontal=True)
    smoothing = st.slider("Smoothing", 0.0, 0.99, 0.6, 0.01, help="Exponential moving average weight.")
    show_raw = st.checkbox("Show raw values behind smoothed lines", value=True)
    st.divider()
    live = st.toggle("Live refresh", value=True)
    interval = st.select_slider("Refresh every", [2, 5, 10, 30, 60], value=5, format_func=lambda s: f"{s} s")
    if st.button("Rescan runs folder", width="stretch"):
        st.rerun()

if not selected:
    st.info("Select at least one run in the sidebar.")
    st.stop()

sel_runs = [by_name[n] for n in selected]
xcol = X_AXES[x_name]
THEME = theme()


def build_series(dfs: dict, key: str) -> list[dict]:
    per_run = []
    for run in sel_runs:
        df = dfs[run.name]
        if df.empty or key not in df or xcol not in df:
            continue
        d = df[[xcol, key]].dropna()
        if d.empty:
            continue
        per_run.append((run, d[xcol].to_numpy(float), d[key].to_numpy(float)))
    if not agg:
        out = []
        for run, x, y in per_run:
            ys = ema(y, smoothing)
            out.append({"name": short_label(run), "color_slot": run_slot[run.name], "x": x, "y": ys,
                        "raw": y if (show_raw and smoothing > 0) else None})
        return out
    groups: dict[str, list] = {}
    for run, x, y in per_run:
        groups.setdefault(run.group, []).append((x, ema(y, smoothing)))
    out = []
    for g, items in groups.items():
        if len(items) == 1:
            x, y = items[0]
            out.append({"name": f"{g} (n=1)", "color_slot": group_slot[g], "x": x, "y": y})
            continue
        res = aggregate(items)
        if res is None:
            continue
        grid, mean, std, n = res
        out.append({"name": f"{g} (n={n})", "color_slot": group_slot[g], "x": grid, "y": mean,
                    "band": (mean - std, mean + std)})
    return out


def available_metrics(dfs: dict, keys: list[str]) -> list[str]:
    return [k for k in keys if any(k in df and df[k].notna().any() for df in dfs.values())]


def chart_grid(dfs: dict, keys: list[str], tab_key: str):
    keys = available_metrics(dfs, keys)
    if not keys:
        st.info("No data for these metrics yet.")
        return
    cols = st.columns(2)
    for i, key in enumerate(keys):
        title, unit = metric_title(key)
        series = build_series(dfs, key)
        if not series:
            continue
        fig = line_chart(series, title, x_name, unit, THEME)
        with cols[i % 2]:
            st.plotly_chart(fig, width="stretch", key=f"{tab_key}:{key}",
                            config=plotly_config(key.replace("/", "_")), theme=None)


def status_cards():
    per_row = 4
    for i in range(0, len(sel_runs), per_row):
        cols = st.columns(per_row)
        for col, run in zip(cols, sel_runs[i:i + per_row]):
            s = run.status
            total, done = s.get("total_timesteps") or 1, s.get("timesteps") or 0
            with col.container(border=True):
                st.markdown(f"**{short_label(run)}**")
                st.caption(STATE_LABEL.get(run.state, run.state))
                st.progress(min(done / total, 1.0))
                st.caption(f"{fmt_steps(done)} / {fmt_steps(total)} steps · {s.get('fps', 0):,} steps/s")
                eta = fmt_dur(s.get("eta_s")) if run.state == "running" else fmt_dur(s.get("elapsed_s"))
                best = s.get("best_eval_return")
                st.caption(("ETA " if run.state == "running" else "Took ") + eta +
                           (f" · best eval {best:.1f} @ {fmt_steps(s.get('best_at'))}" if best is not None else ""))
                if run.state == "running":
                    if (run.path / "STOP").exists():
                        st.caption("Stop requested, finishing current step…")
                    elif st.button("Stop and save", key=f"stop:{run.name}", width="stretch"):
                        (run.path / "STOP").touch()
                        st.rerun()


def trajectories_tab():
    run = by_name[st.selectbox("Run", [r.name for r in sel_runs], format_func=lambda n: short_label(by_name[n]), key="traj_run")]
    idx = list_trajectories(run.path)
    if idx.empty:
        st.info("No evaluation trajectories saved for this run yet.")
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    fleet = c1.selectbox("Fleet", sorted(idx.fleet.unique()), key="traj_fleet")
    task = c2.selectbox("Task", sorted(idx.task.unique()), key="traj_task")
    sub = idx[(idx.fleet == fleet) & (idx.task == task)]
    steps = sub.timesteps.tolist()
    step = c3.select_slider("Evaluation at", steps, value=steps[-1], format_func=fmt_steps, key="traj_step")
    tr = load_trajectory(sub[sub.timesteps == step].path.iloc[0])
    T = len(tr["t"])
    frame = st.slider("Episode time", 0, T - 1, T - 1, format="frame %d", key="traj_frame")

    m = tr["metrics"]
    mc = st.columns(5)
    mc[0].metric("Collision-free success", "yes" if m.get("safe_success", 0) >= 1 else "no")
    mc[1].metric("On target", f"{m['drone_success']:.0%}")
    mc[2].metric("Mean error", f"{m['track_err']:.2f} m")
    mc[3].metric("Collisions", m["collisions"])
    mc[4].metric("Near misses", m["near_misses"])

    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(trajectory_figure(tr, frame, "xy", THEME), width="stretch", theme=None,
                        config=plotly_config(f"traj_{fleet}_{task}_{step}_xy"), key="traj_xy")
    with right:
        st.plotly_chart(trajectory_figure(tr, frame, "xz", THEME), width="stretch", theme=None,
                        config=plotly_config(f"traj_{fleet}_{task}_{step}_xz"), key="traj_xz")
        st.plotly_chart(trajectory_figure(tr, frame, "yz", THEME), width="stretch", theme=None,
                        config=plotly_config(f"traj_{fleet}_{task}_{step}_yz"), key="traj_yz")
    st.caption(f"Task: {tr['kind']} ({tr['shape']}). Dotted lines: targets. Hollow circles: current targets.")

    with st.expander("Fleet constraints in this episode"):
        st.dataframe(pd.DataFrame({
            "drone": tr["ids"], "max speed (m/s)": np.round(tr["max_speed"], 2),
            "z min": np.round(tr["box_lo"][:, 2], 2), "z max": np.round(tr["box_hi"][:, 2], 2),
            "x range": [f"{a:.2f} to {b:.2f}" for a, b in zip(tr["box_lo"][:, 0], tr["box_hi"][:, 0])],
            "y range": [f"{a:.2f} to {b:.2f}" for a, b in zip(tr["box_lo"][:, 1], tr["box_hi"][:, 1])],
        }), hide_index=True, width="stretch")

    if st.button("Save this trajectory figure to the run folder", key="traj_save"):
        out = run.path / "figures"
        out.mkdir(exist_ok=True)
        path = save_trajectory_figure(tr, out / f"traj_{step:010d}_{fleet}_{task}.png")
        st.success(f"Saved {path.relative_to(ROOT)}")


def export_tab(dfs: dict):
    all_keys = [k for g in METRIC_GROUPS.values() for k, _, _ in g]
    extra = sorted({c for df in dfs.values() for c in df.columns if c.startswith("eval_")})
    keys = available_metrics(dfs, all_keys + extra)
    c1, c2, c3 = st.columns([2, 1, 1])
    chosen = c1.multiselect("Metrics to export", keys, default=[k for k in HEADLINE if k in keys],
                            format_func=lambda k: metric_title(k)[0])
    fmt = c2.radio("Format", ["png", "svg", "pdf"], horizontal=True)
    dpi = c3.number_input("DPI (PNG)", 72, 600, 200, 25)
    with_traj = st.checkbox("Also export the latest trajectory of every fleet and task", value=len(sel_runs) == 1)
    st.caption("Exports use the current smoothing, x axis and seed aggregation. Single run: saved into that "
               "run's figures/ folder. Several runs: saved under experiments/figures/.")

    if st.button("Save figures", type="primary", disabled=not chosen):
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out = (sel_runs[0].path / "figures" / stamp) if len(sel_runs) == 1 \
            else ROOT / "experiments" / "figures" / f"{stamp}_compare"
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for key in chosen:
            series = build_series(dfs, key)
            if series:
                title, unit = metric_title(key)
                files.append(save_line_figure(series, title, x_name, unit,
                                              out / f"{key.replace('/', '_')}.{fmt}", dpi=dpi))
        if with_traj:
            for run in sel_runs:
                idx = list_trajectories(run.path)
                for (fleet, task), sub in idx.groupby(["fleet", "task"]):
                    tr = load_trajectory(sub.path.iloc[-1])
                    name = f"traj_{run.group}_s{run.seed}_{fleet}_{task}.{fmt}" if len(sel_runs) > 1 \
                        else f"traj_{fleet}_{task}.{fmt}"
                    files.append(save_trajectory_figure(tr, out / name, dpi=dpi))
        metrics_csv = out / "metrics.csv"
        pd.concat([dfs[r.name].assign(run=r.name) for r in sel_runs]).to_csv(metrics_csv, index=False)
        files.append(metrics_csv)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.name)
        st.session_state["export"] = {"dir": out, "n": len(files), "zip": buf.getvalue(), "name": f"{out.name}.zip"}

    ex = st.session_state.get("export")
    if ex:
        st.success(f"Saved {ex['n']} files to {Path(ex['dir']).relative_to(ROOT)}")
        st.download_button("Download as ZIP", ex["zip"], file_name=ex["name"], mime="application/zip")

    st.divider()
    merged = pd.concat([dfs[r.name].assign(run=r.name) for r in sel_runs])
    st.download_button("Download raw metrics (CSV)", merged.to_csv(index=False).encode(),
                       file_name="metrics.csv", mime="text/csv")


def main_body():
    fresh = {r.name: r for r in list_runs()}
    gone = [n for n in selected if n not in fresh]
    if gone:
        st.warning(f"Run folder deleted, deselect it in the sidebar: {', '.join(gone)}")
    for n in selected:
        if n in fresh:
            by_name[n] = fresh[n]
    sel_runs[:] = [by_name[n] for n in selected if n in fresh]
    if not sel_runs:
        return
    dfs = {r.name: progress_df(r) for r in sel_runs}

    status_cards()
    tabs = st.tabs([*METRIC_GROUPS, "Per fleet / task", "Trajectories", "Export", "Config"])
    for tab, (group, metrics) in zip(tabs, METRIC_GROUPS.items()):
        with tab:
            chart_grid(dfs, [k for k, _, _ in metrics], group)
    with tabs[len(METRIC_GROUPS)]:
        extra = sorted({c for df in dfs.values() for c in df.columns if c.startswith("eval_")})
        st.caption("Deterministic evaluation on fixed task instances, per mock fleet.")
        chart_grid(dfs, extra, "per_fleet")
    with tabs[len(METRIC_GROUPS) + 1]:
        trajectories_tab()
    with tabs[len(METRIC_GROUPS) + 2]:
        export_tab(dfs)
    with tabs[len(METRIC_GROUPS) + 3]:
        for run in sel_runs:
            with st.expander(short_label(run), expanded=len(sel_runs) == 1):
                st.code((run.path / "config.yaml").read_text(), language="yaml")
                st.caption(str(run.path))


any_running = any(by_name[n].state in ("running", "starting") for n in selected)
st.fragment(run_every=interval if (live and any_running) else None)(main_body)()
