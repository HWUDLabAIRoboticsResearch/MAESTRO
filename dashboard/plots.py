"""Chart builders: Plotly for the live dashboard, Matplotlib for exported figures.

Colour rules: each *run* (or seed group) gets a fixed categorical slot based on
its position in the full run list, so selecting/deselecting runs never repaints
the others. At most 8 series per chart. In trajectory plots all drones share
one hue and are told apart by direct labels (10 drones > 8 safe hues).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from envs.arena import ARENA_HI, ARENA_LO  # noqa: E402

PALETTE = {
    "light": {
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        "surface": "#fcfcfb", "text": "#0b0b0b", "text2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e0",
    },
    "dark": {
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        "surface": "#1a1a19", "text": "#f0efec", "text2": "#c3c2b7", "muted": "#8a8984", "grid": "#33332f",
    },
}
MAX_SERIES = 8

# key -> (title, y label). Order defines the dashboard layout.
METRIC_GROUPS: dict[str, list[tuple[str, str, str]]] = {
    "Task performance": [
        ("rollout/ep_rew_mean", "Episode return per drone", "return"),
        ("swarm/safe_success", "Collision-free success rate", "fraction of episodes"),
        ("swarm/success", "Success rate (ignoring collisions)", "fraction of episodes"),
        ("swarm/drone_success", "Drones on target at episode end", "fraction of drones"),
        ("swarm/track_err", "Mean distance to target", "m"),
        ("swarm/tail_err", "Distance to target, last 20% of episode", "m"),
        ("swarm_formation/success", "Success: formation", "fraction of episodes"),
        ("swarm_figure8/success", "Success: figure 8", "fraction of episodes"),
        ("swarm_swap/safe_success", "Collision-free success: swap", "fraction of episodes"),
        ("swarm_swap/track_err", "Distance to target: swap", "m"),
        ("swarm_formation/track_err", "Distance to target: formation", "m"),
        ("swarm_figure8/track_err", "Distance to target: figure 8", "m"),
    ],
    "Safety": [
        ("swarm/collisions", "Collisions per episode (< 0.15 m)", "events"),
        ("swarm/near_misses", "Near misses per episode (< 0.20 m)", "events"),
        ("swarm/boundary_violation", "Box safety-filter intervention", "m/s·s per episode"),
        ("swarm/min_separation", "Closest approach between drones", "m"),
        ("swarm/filter_intervention", "Collision-filter intervention", "m/s per drone-step"),
        ("swarm_swap/filter_intervention", "Collision-filter intervention: swap", "m/s per drone-step"),
        ("swarm/downwash_exposure", "Time in another drone's downwash", "fraction of drone-steps"),
        ("swarm_formation/collisions", "Collisions: formation", "events"),
        ("swarm_figure8/collisions", "Collisions: figure 8", "events"),
        ("swarm_swap/collisions", "Collisions: swap", "events"),
    ],
    "Evaluation": [
        ("eval/episode_return", "Eval return per drone (deterministic)", "return"),
        ("eval/safe_success", "Eval collision-free success rate", "fraction of episodes"),
        ("eval/success", "Eval success rate (ignoring collisions)", "fraction of episodes"),
        ("eval/track_err", "Eval distance to target", "m"),
        ("eval/collisions", "Eval collisions per episode", "events"),
        ("eval/min_separation", "Eval closest approach", "m"),
        ("eval/filter_intervention", "Eval collision-filter intervention", "m/s per drone-step"),
    ],
    "Curriculum": [
        ("curriculum/swap_active", "Drones that swap per swap task", "drones"),
        ("curriculum/replay_buffer", "Stored collision episodes for replay", "episodes"),
    ],
    "Optimisation": [
        ("train/value_loss", "Value loss", "loss"),
        ("train/policy_gradient_loss", "Policy-gradient loss", "loss"),
        ("train/entropy_loss", "Entropy loss", "loss"),
        ("train/approx_kl", "Approximate KL", "KL"),
        ("train/clip_fraction", "Clip fraction", "fraction"),
        ("train/explained_variance", "Explained variance", "R²"),
        ("train/std", "Policy action std", "std"),
        ("train/learning_rate", "Learning rate", "lr"),
        ("time/fps", "Throughput", "agent-steps / s"),
    ],
}
ALL_METRICS = {k: (t, u) for g in METRIC_GROUPS.values() for k, t, u in g}


def metric_title(key: str) -> tuple[str, str]:
    if key in ALL_METRICS:
        return ALL_METRICS[key]
    # dynamic eval_<fleet>/<task>_<metric>
    head, _, tail = key.partition("/")
    unit = "m" if tail.endswith("track_err") else "events" if tail.endswith("collisions") else "fraction"
    return f"{head.removeprefix('eval_')}: {tail.replace('_', ' ')}", unit


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


# ---------------------------------------------------------------------------
# Plotly (live dashboard)
# ---------------------------------------------------------------------------

def _base_layout(fig: go.Figure, title: str, xlabel: str, ylabel: str, theme: str, legend: bool):
    p = PALETTE[theme]
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=p["text"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text2"], size=12),
        margin=dict(l=8, r=8, t=40, b=8), height=300,
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=11)),
    )
    axis = dict(automargin=True, gridcolor=p["grid"], zeroline=False, linecolor=p["grid"], tickfont=dict(color=p["text2"]),
                showspikes=True, spikemode="across", spikethickness=1, spikecolor=p["muted"], spikedash="solid")
    fig.update_xaxes(title=dict(text=xlabel, font=dict(size=11)), **axis)
    fig.update_yaxes(title=dict(text=ylabel, font=dict(size=11)), **axis)


def line_chart(series: list[dict], title: str, xlabel: str, ylabel: str, theme: str = "light") -> go.Figure:
    """series: dicts with name, color_slot, x, y (smoothed), and optional raw or band (lo, hi)."""
    p = PALETTE[theme]
    fig = go.Figure()
    for s in series:
        color = p["series"][s["color_slot"] % MAX_SERIES]
        if s.get("band") is not None:
            lo, hi = s["band"]
            fig.add_trace(go.Scatter(x=np.concatenate([s["x"], s["x"][::-1]]), y=np.concatenate([hi, lo[::-1]]),
                                     fill="toself", fillcolor=_rgba(color, 0.15), line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        if s.get("raw") is not None:
            fig.add_trace(go.Scatter(x=s["x"], y=s["raw"], mode="lines", line=dict(color=_rgba(color, 0.25), width=1),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=s["x"], y=s["y"], mode="lines", name=s["name"],
                                 line=dict(color=color, width=2),
                                 hovertemplate="%{y:.4g}<extra>" + s["name"] + "</extra>"))
    _base_layout(fig, title, xlabel, ylabel, theme, legend=len(series) >= 2)
    return fig


def plotly_config(filename: str) -> dict:
    """Modebar config: the camera button saves a 2x PNG with a meaningful name."""
    return {"displaylogo": False, "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2},
            "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def trajectory_figure(tr: dict, t_idx: int, view: str = "xy", theme: str = "light") -> go.Figure:
    """Top-down (xy) or side (xz / yz) view of one eval episode up to frame t_idx."""
    p = PALETTE[theme]
    ax = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[view]
    names = "xyz"
    pos, tgt, ids = tr["pos"], tr["target"], tr["ids"]
    color = p["series"][0]
    fig = go.Figure()
    lo, hi = ARENA_LO[list(ax)], ARENA_HI[list(ax)]
    fig.add_shape(type="rect", x0=lo[0], y0=lo[1], x1=hi[0], y1=hi[1], line=dict(color=p["muted"], width=1))
    for i in range(pos.shape[1]):
        fig.add_trace(go.Scatter(x=tgt[: t_idx + 1, i, ax[0]], y=tgt[: t_idx + 1, i, ax[1]], mode="lines",
                                 line=dict(color=p["muted"], width=1, dash="dot"), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=pos[: t_idx + 1, i, ax[0]], y=pos[: t_idx + 1, i, ax[1]], mode="lines",
                                 line=dict(color=_rgba(color, 0.55), width=1.5), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=tgt[t_idx, :, ax[0]], y=tgt[t_idx, :, ax[1]], mode="markers", name="target",
                             marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color=p["text2"], width=1.5)),
                             text=ids, hovertemplate="%{text} target (%{x:.2f}, %{y:.2f})<extra></extra>"))
    fig.add_trace(go.Scatter(x=pos[t_idx, :, ax[0]], y=pos[t_idx, :, ax[1]],
                             mode="markers+text" if view == "xy" else "markers", name="drone",
                             marker=dict(size=9, color=color, line=dict(color=p["surface"], width=2)),
                             text=ids, textposition="top center", textfont=dict(size=10, color=p["text2"]),
                             hovertemplate="%{text} (%{x:.2f}, %{y:.2f})<extra></extra>"))
    _base_layout(fig, f"{'Top-down' if view == 'xy' else 'Side'} view, t = {tr['t'][t_idx]:.1f} s",
                 f"{names[ax[0]]} (m)", f"{names[ax[1]]} (m)", theme, legend=True)
    fig.update_layout(height=560 if view == "xy" else 270, hovermode="closest")
    # constrain="domain" shrinks the plot area to keep 1:1 metres instead of padding the range.
    fig.update_xaxes(range=[lo[0] - 0.1, hi[0] + 0.1], constrain="domain", showspikes=False)
    fig.update_yaxes(range=[lo[1] - 0.1, hi[1] + 0.1], scaleanchor="x", scaleratio=1,
                     constrain="domain", showspikes=False)
    return fig


# ---------------------------------------------------------------------------
# Matplotlib (saved figures, always light for reports and slides)
# ---------------------------------------------------------------------------

def _mpl_style(ax, title, xlabel, ylabel):
    p = PALETTE["light"]
    ax.set_title(title, loc="left", fontsize=11, color=p["text"])
    ax.set_xlabel(xlabel, color=p["text2"], fontsize=9)
    ax.set_ylabel(ylabel, color=p["text2"], fontsize=9)
    ax.grid(True, color=p["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p["grid"])
    ax.tick_params(colors=p["text2"], labelsize=8)


def save_line_figure(series: list[dict], title: str, xlabel: str, ylabel: str, path: Path,
                     dpi: int = 200) -> Path:
    p = PALETTE["light"]
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=p["surface"])
    ax.set_facecolor(p["surface"])
    for s in series:
        c = p["series"][s["color_slot"] % MAX_SERIES]
        if s.get("band") is not None:
            ax.fill_between(s["x"], s["band"][0], s["band"][1], color=c, alpha=0.15, linewidth=0)
        if s.get("raw") is not None:
            ax.plot(s["x"], s["raw"], color=c, alpha=0.25, linewidth=0.8)
        ax.plot(s["x"], s["y"], color=c, linewidth=2, label=s["name"])
    _mpl_style(ax, title, xlabel, ylabel)
    if "timesteps" in xlabel:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1e6:g}M" if abs(v) >= 1e6 else f"{v / 1e3:g}k" if v else "0"))
    if len(series) >= 2:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor=p["surface"])
    plt.close(fig)
    return path


def save_trajectory_figure(tr: dict, path: Path, dpi: int = 200) -> Path:
    p = PALETTE["light"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=p["surface"], layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.3]})
    pos, tgt, ids = tr["pos"], tr["target"], tr["ids"]
    for ax, (a, b), title in zip(axes, [(0, 1), (0, 2)], ["Top-down (x, y)", "Side (x, z)"]):
        ax.set_facecolor(p["surface"])
        lo, hi = ARENA_LO[[a, b]], ARENA_HI[[a, b]]
        ax.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, edgecolor=p["muted"], linewidth=1))
        for i in range(pos.shape[1]):
            ax.plot(tgt[:, i, a], tgt[:, i, b], color=p["muted"], linewidth=0.8, linestyle=":")
            ax.plot(pos[:, i, a], pos[:, i, b], color=p["series"][0], alpha=0.6, linewidth=1.2)
            ax.scatter(pos[-1, i, a], pos[-1, i, b], s=30, color=p["series"][0], edgecolor=p["surface"], zorder=3)
            ax.annotate(ids[i], (pos[-1, i, a], pos[-1, i, b]), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7, color=p["text2"])
        ax.scatter(tgt[-1, :, a], tgt[-1, :, b], s=60, facecolors="none", edgecolors=p["text2"], linewidths=1)
        ax.set_xlim(lo[0] - 0.1, hi[0] + 0.1)
        ax.set_ylim(lo[1] - 0.1, hi[1] + 0.1)
        ax.set_aspect("equal", adjustable="box")
        _mpl_style(ax, title, "xyz"[a] + " (m)", "xyz"[b] + " (m)")
    m = tr["metrics"]
    fig.suptitle(f"{tr['fleet']} / {tr['kind']} ({tr['shape']}), {int(tr['timesteps']):,} steps: "
                 f"success {m['success']:.0f}, error {m['track_err']:.3f} m, collisions {m['collisions']}",
                 x=0.01, ha="left", fontsize=10, color=p["text"])
    fig.savefig(path, dpi=dpi, facecolor=p["surface"])
    plt.close(fig)
    return path


def figure_bytes(save_fn, *args, suffix: str = ".png", **kwargs) -> bytes:
    """Render a Matplotlib figure into memory (for st.download_button)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = save_fn(*args, path=Path(d) / f"fig{suffix}", **kwargs)
        return out.read_bytes()



# ---------------------------------------------------------------------------
# 3D replay (Plotly, animated client-side so playback never triggers a rerun)
# ---------------------------------------------------------------------------

def _arena_edges():
    lo, hi = ARENA_LO, ARENA_HI
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    xs, ys, zs = [], [], []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(c[i] != c[j]) == 1:  # corners differing in one coordinate share an edge
                xs += [c[i][0], c[j][0], None]
                ys += [c[i][1], c[j][1], None]
                zs += [c[i][2], c[j][2], None]
    return xs, ys, zs


def _segments(arr: np.ndarray):
    """(T, N, 3) -> x, y, z lists with None between drones (one trace for all paths)."""
    xs, ys, zs = [], [], []
    for i in range(arr.shape[1]):
        xs += list(arr[:, i, 0]) + [None]
        ys += list(arr[:, i, 1]) + [None]
        zs += list(arr[:, i, 2]) + [None]
    return xs, ys, zs


def trajectory_3d_figure(tr: dict, theme: str = "light", stride: int = 2, tail_s: float = 3.0,
                         height: int = 720) -> go.Figure:
    from envs.arena import COLLISION_DIST

    p = PALETTE[theme]
    pos, tgt, t, ids = tr["pos"], tr["target"], tr["t"], tr["ids"]
    T, N = pos.shape[:2]
    dt = float(t[1] - t[0]) if T > 1 else 0.1
    tail = max(1, int(round(tail_s / dt)))
    color = p["series"][0]
    hover = [f"{ids[i]}<br>max speed {tr['max_speed'][i]:.2f} m/s<br>z {tr['box_lo'][i, 2]:.2f} to "
             f"{tr['box_hi'][i, 2]:.2f} m" for i in range(N)]

    def dynamic(k):
        a = max(0, k - tail)
        d = np.linalg.norm(pos[k][:, None] - pos[k][None], axis=-1)
        np.fill_diagonal(d, np.inf)
        hit = d.min(1) < COLLISION_DIST
        labels = [f"{ids[i]} ⚠" if hit[i] else ids[i] for i in range(N)]
        return [
            go.Scatter3d(x=_segments(pos[a:k + 1])[0], y=_segments(pos[a:k + 1])[1], z=_segments(pos[a:k + 1])[2],
                         mode="lines", line=dict(color=color, width=4), opacity=0.6, hoverinfo="skip",
                         showlegend=False),
            go.Scatter3d(x=tgt[k, :, 0], y=tgt[k, :, 1], z=tgt[k, :, 2], mode="markers", name="target",
                         marker=dict(size=9, symbol="circle-open", color=p["text2"], line=dict(width=2)),
                         hoverinfo="skip"),
            go.Scatter3d(x=pos[k, :, 0], y=pos[k, :, 1], z=pos[k, :, 2], mode="markers+text", name="drone",
                         marker=dict(size=[13 if h else 8 for h in hit], color=color,
                                     line=dict(color=p["text"] if theme == "light" else p["surface"], width=1)),
                         text=labels, textposition="top center", textfont=dict(size=11, color=p["text2"]),
                         hovertext=hover, hoverinfo="text"),
        ]

    ex, ey, ez = _arena_edges()
    txs, tys, tzs = _segments(tgt[::stride])
    static = [
        go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color=p["muted"], width=2), hoverinfo="skip",
                     showlegend=False),
        go.Scatter3d(x=txs, y=tys, z=tzs, mode="lines", line=dict(color=p["muted"], width=2, dash="dot"),
                     name="target path", hoverinfo="skip"),
    ]
    frames_idx = list(range(0, T, stride))
    if frames_idx[-1] != T - 1:
        frames_idx.append(T - 1)
    fig = go.Figure(data=static + dynamic(0),
                    frames=[go.Frame(data=dynamic(k), traces=[2, 3, 4], name=str(k)) for k in frames_idx])

    frame_ms = int(1000 * dt * stride)  # real time
    play = dict(label="▶ Play", method="animate",
                args=[None, dict(frame=dict(duration=frame_ms, redraw=True), transition=dict(duration=0),
                                 fromcurrent=True, mode="immediate")])
    pause = dict(label="❚❚ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
    axis = dict(gridcolor=p["grid"], backgroundcolor="rgba(0,0,0,0)", showbackground=False,
                color=p["text2"], zeroline=False)
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", font=dict(color=p["text2"], size=12),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="top", y=1.0, xanchor="right", x=1),
        scene=dict(
            xaxis=dict(title="x (m)", range=[ARENA_LO[0] - 0.05, ARENA_HI[0] + 0.05], **axis),
            yaxis=dict(title="y (m)", range=[ARENA_LO[1] - 0.05, ARENA_HI[1] + 0.05], **axis),
            zaxis=dict(title="z (m)", range=[0.0, ARENA_HI[2] + 0.05], **axis),
            aspectmode="manual",
            # true metric proportions, normalised so the longest side is 1 (keeps the box in view)
            aspectratio=dict(x=(ARENA_HI[0] - ARENA_LO[0]) / 2.4, y=(ARENA_HI[1] - ARENA_LO[1]) / 2.4,
                             z=(ARENA_HI[2] + 0.05) / 2.4),
            camera=dict(eye=dict(x=1.25, y=-1.35, z=0.8), center=dict(x=0, y=0, z=-0.05)),
        ),
        uirevision="keep-camera",  # keep the user's rotation when the figure is re-sent
        updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="bottom",
                          pad=dict(r=10, t=10), buttons=[play, pause], showactive=False,
                          font=dict(color=p["text"]), bgcolor=p["grid"])],
        sliders=[dict(active=0, x=0.18, len=0.8, y=0, yanchor="bottom", pad=dict(t=10),
                      currentvalue=dict(prefix="t = ", suffix=" s", font=dict(color=p["text"], size=13)),
                      font=dict(color=p["text2"], size=10),
                      ticklen=0,
                      # one slider stop per second (playback still uses every frame)
                      steps=[dict(method="animate", label=f"{t[k]:.0f}",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))])
                             for k in frames_idx if k % max(1, int(round(1 / dt))) == 0 or k == frames_idx[-1]])],
    )
    return fig
