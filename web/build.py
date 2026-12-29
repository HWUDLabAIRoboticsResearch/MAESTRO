import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
RUNS = EXP / "runs"
TASKS = ["formation", "rows", "pairs", "shuffle", "figure8", "antipodal"]

FAMILIES = [
    ("baseline", "Baseline"),
    ("ppo", "PPO"),
    ("training", "PPO training variants"),
    ("r2po", "R2PO alone"),
    ("adapter", "PPO + adapter (LLM, random search, BO or CMA-ES)"),
    ("combo", "PPO + R2PO"),
]

NOTES = [
    ("Bayesian optimisation for flying without", "Gaussian-process Bayesian optimisation tunes 5 command settings around frozen PPO, scored with the filter off. No retraining."),
    ("CMA-ES for flying without", "CMA-ES tunes the same 5 command settings with the same budget. No retraining."),
    ("R2PO-tuned adapter for flying without", "R2PO tunes 5 command settings around frozen PPO, scored with the filter off. No retraining."),
    ("R2PO-tuned adapter", "R2PO tunes 9 settings (commands and filter) around frozen PPO, scored with the filter on. No retraining."),
    ("LLM-tuned adapter", "gpt-oss:20b proposes 9 settings around frozen PPO over 12 rounds, scored on 480 validation episodes."),
    ("random-search adapter", "The same 9 settings sampled at random, as a control for the LLM."),
    ("filter settings only", "Only the 4 collision-filter settings from that search, applied to PPO."),
    ("command adjustments only", "Only the 5 command settings from that search, applied to PPO."),
    ("Greedy + ", "Fly straight to the target, with the tuned filter settings."),
    ("without imitation", "Shield-distillation fine-tuning without copying the filter; a control."),
    ("first 3 seeds", "PPO trained 30M steps with the collision filter, downwash, collision replay and a swap curriculum."),
    ("second 3 seeds, final", "The same PPO config trained again; the adapters and shield runs start from these."),
    ("second 3 seeds, best", "Best checkpoint by the built-in evaluation, from the same runs."),
    ("faded out", "The filter is switched off in more and more training episodes."),
    ("half the training", "The filter is off in half of the training episodes."),
    ("Residual PPO", "PPO learns a correction on top of the best frozen R2PO policy."),
    ("real conflicts only", "Shield distillation copying only corrections that prevent a predicted conflict."),
    ("unfiltered episodes only", "Shield distillation copying the filter only in episodes flown without it."),
    ("Shield distillation (", "PPO fine-tuned to copy the collision filter's corrections."),
    ("high reasoning", "R2PO with gpt-oss:20b at high reasoning effort; 12.8 hours for one seed."),
    ("R2PO, 120", "An LLM tunes a 39-number linear policy, 120 iterations."),
    ("R2PO, 150", "An LLM tunes a 39-number linear policy, 150 iterations."),
    ("R2PO, 60", "An LLM tunes a 39-number linear policy, 60 iterations."),
    ("trained without the filter", "PPO trained without the collision filter."),
    ("Greedy (", "Fly straight to the target. The simplest baseline."),
]


def family(name):
    if name.startswith("Greedy"):
        return "baseline"
    if name.startswith("PPO + R2PO") or name.startswith("Residual PPO"):
        return "combo"
    if name.startswith("PPO + "):
        return "adapter"
    if name.startswith("R2PO"):
        return "r2po"
    if name.startswith("PPO, trained"):
        return "ppo"
    return "training"


def clean(cell):
    cell = re.sub(r"[¹²³⁴⁵]", "", cell).replace("**", "").strip()
    code = re.findall(r"`([^`]+)`", cell)
    name = re.sub(r"\s*\(`[^`]+`\)", "", cell).replace("`", "").strip()
    return name, (code[0] if code else None)


def num(cell):
    m = re.search(r"-?\d+(\.\d+)?", cell.replace("**", ""))
    return float(m.group()) if m else None


def tables(text):
    out, cur = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def leaderboard():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    ts = tables(text)
    main = next(t for t in ts if t[0][0] == "Controller" and "Filter on: mean" in t[0][1])
    bytask = next(t for t in ts if t[0][0] == "Controller" and t[0][1] == "formation")
    task_map = {}
    for row in bytask[2:]:
        name, _ = clean(row[0])
        task_map[name] = {t: num(v) for t, v in zip(TASKS, row[1:])}
    rows = []
    for row in main[2:]:
        name, code = clean(row[0])
        seeds = [float(x) for x in re.findall(r"\d+\.\d+|\d+", row[2])] if row[2] != "n/a" else []
        runs = re.search(r"(\d+) runs?", name)
        note = next((n for k, n in NOTES if k in name), "")
        rows.append({
            "name": name,
            "config": code,
            "family": family(name),
            "note": note,
            "runs": int(runs.group(1)) if runs else None,
            "on": num(row[1]),
            "seeds": seeds,
            "err_cm": num(row[3]),
            "sep_m": num(row[4]),
            "off": num(row[5]),
            "col_off": num(row[6]),
            "tasks": task_map.get(name),
        })
    return rows


SEARCHES = {
    "off": {
        "Bayesian optimisation": ["2026-12-29_115946_adapter_tune_off_bo_s0_bo_search", "2026-12-29_122339_adapter_tune_off_bo_s1_bo_search", "2026-12-29_124636_adapter_tune_off_bo_s2_bo_search", "2026-12-29_130950_adapter_tune_off_bo_s3_bo_search", "2026-12-29_133353_adapter_tune_off_bo_s4_bo_search", "2026-12-29_135324_adapter_tune_off_bo_s5_bo_search"],
        "CMA-ES": ["2026-12-29_115122_adapter_tune_off_cmaes_s0_cmaes_search", "2026-12-29_121142_adapter_tune_off_cmaes_s1_cmaes_search", "2026-12-29_123439_adapter_tune_off_cmaes_s2_cmaes_search", "2026-12-29_125853_adapter_tune_off_cmaes_s3_cmaes_search", "2026-12-29_132159_adapter_tune_off_cmaes_s4_cmaes_search", "2026-12-29_134604_adapter_tune_off_cmaes_s5_cmaes_search"],
        "R2PO": ["2026-12-25_140636_r2po_adapter_off_s0", "2026-12-25_161820_r2po_adapter_off_s1", "2026-12-25_213500_r2po_adapter_off_s2"],
        "Random search, R2PO's budget": ["2026-12-25_205836_adapter_tune_off_budget_s0_random_search", "2026-12-25_210431_adapter_tune_off_budget_s1_random_search", "2026-12-25_211300_adapter_tune_off_budget_s2_random_search", "2026-12-29_140026_adapter_tune_off_budget_s3_random_search", "2026-12-29_140710_adapter_tune_off_budget_s4_random_search", "2026-12-29_141357_adapter_tune_off_budget_s5_random_search"],
        "R2PO, own score": ["2026-12-29_115130_r2po_adapter_off_s3", "2026-12-29_122921_r2po_adapter_off_s4", "2026-12-29_130827_r2po_adapter_off_s5"],
        "LLM + flight traces": ["2026-12-25_205836_adapter_tune_off_traces_s0_llm_traces_search", "2026-12-25_210957_adapter_tune_off_traces_s1_llm_traces_search", "2026-12-25_212252_adapter_tune_off_traces_s2_llm_traces_search"],
        "Random search": ["2026-12-25_131234_adapter_tune_off_s0_random_search", "2026-12-25_131903_adapter_tune_off_s1_random_search", "2026-12-25_132820_adapter_tune_off_s2_random_search"],
        "LLM": ["2026-12-25_135329_adapter_tune_off_s0_llm_search", "2026-12-25_150503_adapter_tune_off_s1_llm_search", "2026-12-25_153229_adapter_tune_off_s2_llm_search"],
    },
    "on": {
        "R2PO": ["2026-12-25_131242_r2po_adapter_s0", "2026-12-25_154208_r2po_adapter_s1"],
        "Random search": ["2026-12-25_111509_adapter_tune_random_search", "2026-12-25_133933_adapter_tune_s1_random_search", "2026-12-25_140143_adapter_tune_s2_random_search"],
        "LLM": ["2026-12-25_112437_adapter_tune_llm_search", "2026-12-25_144906_adapter_tune_s1_llm_search", "2026-12-25_151526_adapter_tune_s2_llm_search"],
    },
    "off_ppo1": {
        "R2PO": ["2026-12-25_221234_r2po_adapter_off_ppo1_s0"],
        "Random search": ["2026-12-25_212140_adapter_tune_off_ppo1_s0_random_search"],
    },
}

BENCH = {
    ("off", "Bayesian optimisation"): [f"off_bo_{j}" for j in range(6)],
    ("off", "CMA-ES"): [f"off_cmaes_{j}" for j in range(6)],
    ("off", "R2PO"): ["off_r2po_0", "off_r2po_1", "off_r2po_2"],
    ("off", "R2PO, own score"): ["off_r2po_3", "off_r2po_4", "off_r2po_5"],
    ("off", "Random search, R2PO's budget"): [f"off_randbudget_{j}" for j in range(6)],
    ("off", "LLM + flight traces"): ["off_llmtraces_0", "off_llmtraces_1", "off_llmtraces_2"],
    ("off", "Random search"): ["off_random_0", "off_random_1", "off_random_2"],
    ("off", "LLM"): ["off_llm_0", "off_llm_1", "off_llm_2"],
    ("on", "R2PO"): ["on_r2po_0", "on_r2po_1"],
    ("on", "Random search"): ["@adapter_random", "on_random_1", "on_random_2"],
    ("on", "LLM"): ["@adapter_llm", "on_llm_1", "on_llm_2"],
    ("off_ppo1", "R2PO"): ["off_r2po_ppo1_0"],
    ("off_ppo1", "Random search"): ["off_random_ppo1_0"],
}

SEARCHER_NOTE = {
    "Bayesian optimisation": "Gaussian-process Bayesian optimisation (Optuna), one setting at a time: 141 settings, each scored on 120 episodes, best picked on that score.",
    "CMA-ES": "CMA-ES, 35 rounds of 4 settings: 141 settings, each scored on 120 episodes, best picked on that score.",
    "R2PO, own score": "R2PO picking its best settings on its own 120-episode scores, like the other searches, instead of re-scoring candidates on 480 validation episodes.",
    "R2PO": "R2PO: an LLM proposes settings as unnamed numbers, a critic LLM reviews a flight and revises them, and the better of the two is kept. Each proposal is scored on 120 episodes; its candidates were then re-scored on 480 validation episodes before the best was picked.",
    "Random search": "Settings sampled at random: 48 settings, each scored on 480 validation episodes.",
    "Random search, R2PO's budget": "Random search given R2PO's exact budget: 141 settings, each scored on 120 episodes.",
    "LLM": "gpt-oss:20b sees every earlier trial's per-task success, collisions and closest approach, and proposes 4 settings a round for 12 rounds.",
    "LLM + flight traces": "The same LLM loop, also shown one flight per trial in the format R2PO's critic sees.",
}


def bench(tag):
    pat = f"benchmark_{tag[1:]}_s*.csv" if tag.startswith("@") else f"benchmark_adaptersearch_{tag}_s*.csv"
    fs = sorted(EXP.glob(pat))
    d = pd.concat(pd.read_csv(f).assign(ppo_seed=int(f.stem[-1])) for f in fs)
    return d[d.controller != "greedy"]


def summarise(d):
    on, off = d[d["filter"] == True], d[d["filter"] == False]
    def part(x):
        return {
            "success": round(x.safe_success.mean() * 100, 1),
            "collisions": round(x.collisions.mean(), 2),
            "closest_m": round(float(x.min_separation.min()), 3),
            "err_cm": round(x.tail_err.mean() * 100, 1),
            "seeds": [round(v * 100, 1) for v in x.groupby("ppo_seed").safe_success.mean()],
            "tasks": {t: round(v * 100) for t, v in x.groupby("task").safe_success.mean().items()},
        }
    return {"on": part(on), "off": part(off)}


def curve(folder):
    f = RUNS / folder / "trials.jsonl"
    if folder.startswith("2026-12-29") or not f.exists():
        return None
    scores = [json.loads(l)["score"] for l in f.read_text().splitlines() if l.strip()]
    best, out = 0, []
    for s in scores:
        best = max(best, s)
        out.append(round(best * 100, 1))
    return out


def run_info(folder):
    p = RUNS / folder / "best_settings.yaml"
    if not p.exists():
        return {}
    s = yaml.safe_load(p.read_text())
    info = {
        "adapter": {k: round(v, 2) for k, v in (s.get("adapter") or {}).items()},
        "filter": {k: round(v, 2) for k, v in (s.get("filter") or {}).items()},
        "validation": round(s.get("score", 0) * 100, 1),
    }
    t = RUNS / folder / "trials.jsonl"
    if t.exists():
        trials = [json.loads(l) for l in t.read_text().splitlines() if l.strip()]
        hit = next((x for x in trials if x.get("trial") == s.get("trial")), None)
        if hit and hit.get("reason"):
            info["reason"] = hit["reason"][:600]
    return info


def searches():
    out = []
    for prob, groups in SEARCHES.items():
        for searcher, folders in groups.items():
            for i, (folder, tag) in enumerate(zip(folders, BENCH[(prob, searcher)])):
                out.append({
                    "problem": prob,
                    "searcher": searcher,
                    "run": i + 1,
                    "test": summarise(bench(tag)),
                    "curve": curve(folder),
                    **run_info(folder),
                })
    return out


def ppo_reference():
    d = pd.concat(pd.read_csv(f).assign(ppo_seed=int(f.stem[-1])) for f in sorted(EXP.glob("benchmark_ppo_safe_rerun_model_final_s*.csv")))
    return summarise(d[d.controller != "greedy"])


def main():
    data = {
        "updated": "29 December 2026",
        "tasks": TASKS,
        "families": [{"id": i, "label": l} for i, l in FAMILIES],
        "leaderboard": leaderboard(),
        "searches": searches(),
        "searcher_notes": SEARCHER_NOTE,
        "ppo": ppo_reference(),
    }
    (Path(__file__).parent / "data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(len(data["leaderboard"]), "controllers,", len(data["searches"]), "search runs")


if __name__ == "__main__":
    main()
