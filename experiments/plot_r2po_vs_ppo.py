"""Figures comparing R2PO runs with PPO (stored benchmark) and the greedy baseline: learning curves, overall and per-task success."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PPO_CSV = Path("experiments/benchmark_final.csv")
TASKS = ["formation", "rows", "pairs", "shuffle", "figure8", "antipodal"]
C = {"ppo": "#257de0", "r2po": "#f47230", "greedy": "#9a9a9a", "seeds": ["#257de0", "#f47230", "#00b894"]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(bench: Path):
    n = pd.read_csv(bench)
    n = n[n["filter"] == True]
    n["who"] = n.controller.where(n.controller == "greedy", "r2po_s" + n.controller.str[-1])
    p = pd.read_csv(PPO_CSV)
    p = p[(p["filter"] == True) & p.controller.str.contains("ppo_swarm_safe")]
    p["who"] = "ppo_s" + p.controller.str[-1]
    return n, p


def fig_curves(runs, out):
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for i, r in enumerate(runs):
        d = pd.read_csv(r / "progress.csv")
        x = d["time/iterations"]
        axes[0].plot(x, d["r2po/best_reward"], color=C["seeds"][i], lw=2, label=f"seed {i}")
        axes[0].annotate(f"seed {i}: {d['r2po/best_reward'].iloc[-1]:.1f}", (x.iloc[-1], d["r2po/best_reward"].iloc[-1]),
                         xytext=(6, (1 - i) * 9), textcoords="offset points", color=TEXT, fontsize=10, va="center")
        roll = d["swarm/safe_success"].rolling(10, min_periods=1).mean() * 100
        axes[1].plot(x, roll, color=C["seeds"][i], lw=2, label=f"seed {i}")
    axes[0].axhline(70, color=TEXT2, ls="--", lw=1)
    axes[0].text(1, 71.5, "optimum ~70", color=TEXT2, fontsize=9)
    axes[0].set_ylabel("Best reward so far", color=TEXT)
    axes[0].set_ylim(-150, 85)
    axes[1].set_ylabel("Success, no collisions (%)\n10-iteration rolling mean", color=TEXT)
    axes[1].set_xlabel("R2PO iteration", color=TEXT)
    axes[1].set_ylim(0, 105)
    for ax in axes:
        style(ax)
        ax.legend(frameon=False, loc="lower right", fontsize=10)
    axes[0].set_title("R2PO training (gpt-oss:20b), on the 8 tuning episodes", loc="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_overall(n, p, out):
    rows = [(f"PPO seed {s[-1]}", v, C["ppo"]) for s, v in p.groupby("who").safe_success.mean().items()]
    rows += [(f"R2PO seed {s[-1]}", v, C["r2po"]) for s, v in n[n.who != "greedy"].groupby("who").safe_success.mean().items()]
    rows += [("Greedy baseline", n[n.who == "greedy"].safe_success.mean(), C["greedy"])]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = range(len(rows))[::-1]
    ax.barh(list(y), [r[1] * 100 for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, r in zip(y, rows):
        ax.text(r[1] * 100 + 1, yi, f"{r[1]:.1%}", va="center", color=TEXT, fontsize=11)
    ax.set_yticks(list(y), [r[0] for r in rows], color=TEXT, fontsize=11)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Success with no collisions (%), unseen episodes, filter on", color=TEXT)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title("Overall: R2PO vs PPO vs greedy (2 fleets x 6 tasks x 20 episodes)", loc="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_tasks(n, p, out):
    def per(df):
        g = df.groupby(["task", "who"]).safe_success.mean().unstack()
        return g.mean(axis=1) * 100, g.min(axis=1) * 100, g.max(axis=1) * 100
    series = [("PPO (3 seeds)", *per(p), C["ppo"]),
              (f"R2PO ({n[n.who != 'greedy'].who.nunique()} seed{'s' if n[n.who != 'greedy'].who.nunique() > 1 else ''})", *per(n[n.who != "greedy"]), C["r2po"]),
              ("Greedy", *per(n[n.who == "greedy"]), C["greedy"])]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    w = 0.26
    for k, (name, m, lo, hi, col) in enumerate(series):
        xs = [i + (k - 1) * (w + 0.02) for i in range(len(TASKS))]
        vals = [m[t] for t in TASKS]
        ax.bar(xs, vals, w, color=col, label=name)
        if name != "Greedy":
            ax.errorbar(xs, vals, yerr=[[m[t] - lo[t] for t in TASKS], [hi[t] - m[t] for t in TASKS]],
                        fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    ax.set_xticks(range(len(TASKS)), TASKS, color=TEXT, fontsize=11)
    ax.set_ylim(0, 120)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success with no collisions (%)", color=TEXT)
    style(ax)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=10)
    ax.set_title("Per task, unseen episodes, filter on (bar = seed mean, whisker = worst/best seed)",
                 loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True, help="benchmark CSV with the R2PO runs and greedy")
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="R2PO run folders, seed order")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    n, p = load(a.bench)
    fig_curves(a.runs, a.out / "1_r2po_training_curves.png")
    fig_overall(n, p, a.out / "2_overall_vs_ppo.png")
    fig_tasks(n, p, a.out / "3_per_task_vs_ppo.png")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
