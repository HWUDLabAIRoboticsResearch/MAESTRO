"""Render an episode as an animated 3D GIF (or MP4 if ffmpeg is installed), for slides and the demo video."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

from dashboard.plots import PALETTE  # noqa: E402
from envs.arena import ARENA_HI, ARENA_LO, COLLISION_DIST  # noqa: E402


def render_animation(tr: dict, path: Path, fps: float | None = None, stride: int = 2, tail_s: float = 3.0,
                     dpi: int = 110, rotate: bool = True, title: str | None = None) -> Path:
    p = PALETTE["light"]
    pos, tgt, t, ids = tr["pos"], tr["target"], tr["t"], tr["ids"]
    T, N = pos.shape[:2]
    dt = float(t[1] - t[0]) if T > 1 else 0.1
    tail = max(1, int(round(tail_s / dt)))
    frames = list(range(0, T, stride))
    fps = fps or 1.0 / (dt * stride)  # default: real time

    fig = plt.figure(figsize=(8, 6.4), facecolor=p["surface"])
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_facecolor(p["surface"])
    ax.set_xlim(ARENA_LO[0], ARENA_HI[0]); ax.set_ylim(ARENA_LO[1], ARENA_HI[1]); ax.set_zlim(0, ARENA_HI[2])
    ax.set_box_aspect((ARENA_HI[0] - ARENA_LO[0], ARENA_HI[1] - ARENA_LO[1], ARENA_HI[2]))
    for lbl, f in (("x (m)", ax.set_xlabel), ("y (m)", ax.set_ylabel), ("z (m)", ax.set_zlabel)):
        f(lbl, color=p["text2"], fontsize=9)
    ax.tick_params(colors=p["text2"], labelsize=7)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor(p["surface"]); a.pane.set_edgecolor(p["grid"])
        a._axinfo["grid"]["color"] = p["grid"]

    lo, hi = ARENA_LO, ARENA_HI
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(corners[i] != corners[j]) == 1:
                ax.plot(*corners[[i, j]].T, color=p["muted"], linewidth=0.8)
    for i in range(N):
        ax.plot(tgt[:, i, 0], tgt[:, i, 1], tgt[:, i, 2], color=p["muted"], linewidth=0.7, linestyle=":")

    c = p["series"][0]
    tails = [ax.plot([], [], [], color=c, alpha=0.6, linewidth=1.5)[0] for _ in range(N)]
    drones = ax.scatter(pos[0, :, 0], pos[0, :, 1], pos[0, :, 2], s=40, color=c, edgecolors=p["surface"], zorder=5)
    targets = ax.scatter(tgt[0, :, 0], tgt[0, :, 1], tgt[0, :, 2], s=60, facecolors="none",
                         edgecolors=p["text2"], linewidths=1, zorder=4)
    labels = [ax.text(*pos[0, i], ids[i], fontsize=7, color=p["text2"], zorder=6) for i in range(N)]
    head = ax.text2D(0.0, 1.0, "", transform=ax.transAxes, fontsize=10, color=p["text"], va="top")
    m = tr.get("metrics", {})
    title = title or f"{tr.get('fleet', '')} / {tr['kind']} ({tr['shape']})"

    def update(k):
        a = max(0, k - tail)
        for i in range(N):
            tails[i].set_data_3d(pos[a:k + 1, i, 0], pos[a:k + 1, i, 1], pos[a:k + 1, i, 2])
        drones._offsets3d = (pos[k, :, 0], pos[k, :, 1], pos[k, :, 2])
        targets._offsets3d = (tgt[k, :, 0], tgt[k, :, 1], tgt[k, :, 2])
        d = np.linalg.norm(pos[k][:, None] - pos[k][None], axis=-1)
        np.fill_diagonal(d, np.inf)
        hit = d.min(1) < COLLISION_DIST
        for i in range(N):
            labels[i].set_position_3d(pos[k, i] + [0, 0, 0.05])
            labels[i].set_text(f"{ids[i]} !" if hit[i] else ids[i])
        head.set_text(f"{title}   t = {t[k]:4.1f} s" +
                      (f"\nerror {m['track_err']:.3f} m · collisions {m['collisions']}" if m else ""))
        if rotate:
            ax.view_init(elev=28, azim=-60 + 40 * k / max(T - 1, 1))
        return tails + [drones, targets, head, *labels]

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    path = Path(path)
    if path.suffix == ".mp4":
        anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=2400), dpi=dpi)
    else:
        anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
