# MAESTRO
Multi-Agent Execution via Skill-aware Task and Robot Orchestration (MAESTRO): Give a heterogeneous drone fleet a task in plain language, and MAESTRO picks a learned policy, tunes it to each robot's capabilities, and flies it.

## Where we stand (29 December 2026)

**Success with no collisions on unseen episodes**, in the point-mass simulator. Each seed flies 240 episodes: 2 fleets of 10 drones, 6 tasks, 20 episodes each. Every controller flies the same episodes. Drones closer than 0.15 m count as a collision.

| Controller | Filter on: mean | Filter on: each seed | Final error (filter on) | Closest approach (filter on, worst episode) | Filter off: mean | Collisions per episode (filter off) |
| --- | --- | --- | --- | --- | --- | --- |
| PPO + LLM-tuned adapter (`adapter_tune`), 3 runs ² | 99.6% | 99.4 / 99.6 / 99.7 | 1.8 cm | 0.15 m | 43.7% | 2.79 |
| PPO + random-search adapter, 3 runs ² | 99.4% | 99.4 / 99.4 / 99.2 | 2.4 cm | 0.12 m | 46.1% | 2.47 |
| PPO + R2PO-tuned adapter (`r2po_adapter`), 2 runs ² | 99.4% | 99.6 / 99.4 / 99.2 | 2.2 cm | 0.15 m | 43.7% | 2.84 |
| **PPO + adapter tuned by Bayesian optimisation for flying without the filter** (`--mode bo`), 6 runs ² | 97.2% | 97.4 / 96.7 / 97.4 | 3.8 cm | 0.25 m | **99.9%** | **0.00** |
| PPO + adapter tuned by CMA-ES for flying without the filter (`--mode cmaes`), 6 runs ² | 93.5% | 93.5 / 93.5 / 93.6 | 4.5 cm | 0.23 m | 97.7% | 0.01 |
| PPO + R2PO-tuned adapter for flying without the filter (`r2po_adapter_off`), 6 runs ² | 90.7% | 90.1 / 91.7 / 90.3 | 6.1 cm | 0.21 m | 83.1% | 0.14 |
| PPO + LLM filter settings only, first run ² | 98.8% | 99.2 / 98.3 / 98.8 | 2.2 cm | 0.19 m | n/a ³ | n/a ³ |
| PPO + random-search filter settings only, first run ² | 98.8% | 100.0 / 97.5 / 98.8 | 1.8 cm | 0.14 m | n/a ³ | n/a ³ |
| PPO + random-search command adjustments only, first run ² | 98.5% | 98.3 / 98.3 / 98.8 | 3.0 cm | 0.19 m | 49.9% | 2.16 |
| PPO + LLM command adjustments only, first run ² | 97.2% | 97.5 / 96.7 / 97.5 | 2.6 cm | 0.19 m | 43.6% | 2.59 |
| Greedy + LLM filter settings | 95.8% | n/a | 4.2 cm | 0.18 m | 26.2% | 6.44 |
| Shield distillation without imitation (`ppo_shield_nodistill`) | 94.6% | 96.2 / 94.6 / 92.9 | 3.0 cm | 0.19 m | 37.5% | 3.56 |
| PPO, trained with the filter (`ppo_swarm_safe`), first 3 seeds | 94.4% | 93.8 / 95.0 / 94.6 | 2.9 cm | 0.18 m | 43.9% | 2.99 |
| PPO fine-tuned on Crazyflie physics (`ppo_crazyflie`), final model ⁵ | 94.3% | 96.2 / 93.3 / 93.3 | 3.4 cm | 0.19 m | 39.0% | 3.51 |
| PPO, trained with the filter, second 3 seeds, final model ⁴ | 94.2% | 96.2 / 92.9 / 93.3 | 3.1 cm | 0.18 m | 38.7% | 3.41 |
| PPO, trained with the filter, second 3 seeds, best model ⁴ | 93.9% | 96.2 / 92.9 / 92.5 | 3.2 cm | 0.19 m | 38.3% | 3.47 |
| Filter faded out during training (`ppo_safe_fade`), 1 seed | 93.3% | 93.3 | 2.8 cm | 0.19 m | 36.7% | 3.83 |
| Filter off in half the training episodes (`ppo_safe_mixed`) | 93.2% | 93.3 / 94.6 / 91.7 | 3.0 cm | 0.17 m | 41.0% | 3.28 |
| Residual PPO on the best R2PO policy (`ppo_residual_swarm`) | 92.9% | 93.8 / 92.1 / 92.9 | 3.7 cm | 0.19 m | 45.4% | 1.57 |
| Shield distillation, real conflicts only (`ppo_shield_conflict`) | 92.5% | 93.3 / 92.5 / 91.7 | 4.0 cm | 0.20 m | 42.6% | 1.87 |
| Shield distillation, unfiltered episodes only (`ppo_shield_offonly`) | 92.2% | 92.5 / 91.7 / 92.5 | 3.8 cm | 0.19 m | 47.2% | 2.30 |
| Greedy + random-search filter settings | 91.7% | n/a | 2.8 cm | 0.12 m | 26.2% | 6.44 |
| Shield distillation (`ppo_shield`) | 91.0% | 90.8 / 92.1 / 90.0 | 4.8 cm | 0.20 m | 42.9% | 1.73 |
| R2PO, high reasoning, 120 iterations, 1 seed | 89.6% | 89.6 | 5.0 cm | 0.19 m | 45.4% | 1.82 |
| R2PO, 120 iterations ¹ | 88.5% | 90.8 / 91.2 / 83.3 | 5.2 cm | 0.18 m | 41.5% | 1.91 |
| PPO, trained without the filter (`ppo_swarm_v2`) | 86.1% | 83.3 / 88.3 / 86.7 | 6.3 cm | 0.17 m | 41.4% | 3.20 |
| R2PO, 150 iterations | 85.7% | 90.8 / 73.8 / 92.5 | 8.9 cm | 0.16 m | 37.8% | 3.66 |
| Greedy (fly straight to the target) | 78.3% | n/a | 11.3 cm | 0.17 m | 26.2% | 6.44 |
| R2PO, 60 iterations | 70.3% | 87.9 / 34.2 / 88.8 | 10.1 cm | 0.16 m | 29.7% | 2.68 |

¹ Seed 2 stopped at iteration 56 of 120 when the LLM repeatedly returned no parameters; its best policy up to then is used.

² Settings tuned around seed 0 of the second 3 PPO seeds (final model) only, then applied unchanged to seeds 1 and 2. The search scored settings on separate validation episodes, not on these test episodes.

³ Filter settings do nothing with the filter off, so these match plain PPO.

⁴ Three more seeds trained with the same `ppo_swarm_safe` config. The adapters and the shield distillation runs start from these.

⁵ Each of the second 3 PPO seeds fine-tuned for 10 million steps on Crazyflie 2.x rigid-body physics (see [Fine-tune PPO on Crazyflie physics](#fine-tune-ppo-on-crazyflie-physics)). On the point-mass simulator it matches the model it started from; on Crazyflie physics it stays safe at much higher speeds.

⁶ R2PO's search re-scored each candidate on 480 validation episodes (`rescore`, on by default) and picked the best on that; every other search, and R2PO with `--no-rescore`, picked on its own 120-episode score.

**By task** (filter on, mean of seeds):

| Controller | formation | rows swap | pairs swap | shuffle swap | figure 8 | antipodal swap |
| --- | --- | --- | --- | --- | --- | --- |
| PPO + LLM-tuned adapter (`adapter_tune`), 3 runs | 100% | 100% | 100% | 99% | 99% | 99% |
| PPO + random-search adapter, 3 runs | 100% | 100% | 99% | 99% | 99% | 98% |
| PPO + R2PO-tuned adapter (`r2po_adapter`), 2 runs | 100% | 100% | 100% | 98% | 100% | 99% |
| PPO + Bayesian-optimisation adapter for flying without the filter, 6 runs | 100% | 100% | 100% | 100% | 83% | 100% |
| PPO + CMA-ES adapter for flying without the filter, 6 runs | 98% | 100% | 100% | 100% | 64% | 100% |
| PPO + R2PO-tuned adapter for flying without the filter, 6 runs | 82% | 95% | 100% | 100% | 70% | 96% |
| PPO + LLM filter settings only, first run | 100% | 100% | 99% | 98% | 96% | 100% |
| PPO + random-search filter settings only, first run | 100% | 100% | 98% | 100% | 98% | 97% |
| PPO + random-search command adjustments only, first run | 100% | 100% | 100% | 100% | 91% | 100% |
| PPO + LLM command adjustments only, first run | 100% | 100% | 100% | 99% | 87% | 98% |
| Greedy + LLM filter settings | 100% | 100% | 100% | 98% | 92% | 85% |
| Shield distillation without imitation (`ppo_shield_nodistill`) | 100% | 100% | 99% | 94% | 77% | 98% |
| PPO, trained with the filter (`ppo_swarm_safe`), first 3 seeds | 100% | 100% | 95% | 95% | 79% | 98% |
| PPO, trained with the filter, second 3 seeds, final model | 100% | 100% | 98% | 97% | 76% | 95% |
| PPO, trained with the filter, second 3 seeds, best model | 100% | 100% | 98% | 93% | 76% | 97% |
| Filter faded out during training (`ppo_safe_fade`), 1 seed | 100% | 100% | 100% | 95% | 68% | 98% |
| Filter off in half the training episodes (`ppo_safe_mixed`) | 100% | 100% | 98% | 95% | 70% | 97% |
| Residual PPO on the best R2PO policy (`ppo_residual_swarm`) | 100% | 100% | 100% | 98% | 68% | 92% |
| Shield distillation, real conflicts only (`ppo_shield_conflict`) | 100% | 100% | 98% | 100% | 57% | 100% |
| Shield distillation, unfiltered episodes only (`ppo_shield_offonly`) | 100% | 100% | 98% | 99% | 59% | 97% |
| Greedy + random-search filter settings | 100% | 95% | 80% | 88% | 92% | 95% |
| Shield distillation (`ppo_shield`) | 100% | 100% | 98% | 98% | 50% | 100% |
| R2PO, high reasoning, 120 iterations, 1 seed | 100% | 100% | 92% | 92% | 65% | 88% |
| R2PO, 120 iterations | 100% | 100% | 98% | 95% | 48% | 90% |
| PPO, trained without the filter (`ppo_swarm_v2`) | 100% | 100% | 94% | 91% | 66% | 66% |
| R2PO, 150 iterations | 100% | 99% | 94% | 93% | 63% | 64% |
| Greedy (fly straight to the target) | 100% | 100% | 88% | 82% | 65% | 35% |
| R2PO, 60 iterations | 84% | 84% | 68% | 62% | 40% | 82% |

**Flying without the filter: adapter searches** (filter off, 5 command settings tuned around frozen PPO, each search's best settings tested on the 240 episodes of each of the 3 PPO seeds):

| Search | Each run | Mean | Collisions per episode | formation | rows swap | pairs swap | shuffle swap | figure 8 | antipodal swap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Bayesian optimisation** (`--mode bo`, Gaussian process, 141 settings on 120 episodes) | 99.9 / 99.9 / 99.9 / 99.9 / 99.9 / 99.9 | **99.9%** | **0.00** | 100% | 100% | 100% | 100% | 100% | 99% |
| CMA-ES (`--mode cmaes`, 35 rounds of 4, 141 settings on 120 episodes) | 96.0 / 98.5 / 99.2 / 97.5 / 99.4 / 95.7 | 97.7% | 0.01 | 98% | 100% | 99% | 100% | 93% | 96% |
| R2PO, candidates re-scored on 480 validation episodes (`r2po_adapter_off`) ⁶ | 85.3 / 90.8 / 92.4 | 89.5% | 0.06 | 86% | 95% | 96% | 98% | 91% | 71% |
| Random search with R2PO's budget (141 settings on 120 episodes) | 74.6 / 79.6 / 79.6 / 90.4 / 76.8 / 75.1 | 79.4% | 0.22 | 87% | 84% | 78% | 92% | 92% | 44% |
| R2PO, best picked on its own score (`--no-rescore`) | 75.6 / 78.9 / 76.0 | 76.8% | 0.23 | 79% | 86% | 74% | 89% | 92% | 41% |
| LLM shown the same flight traces as R2PO's critic (`--mode llm_traces`) | 71.7 / 71.9 / 70.3 | 71.3% | 0.41 | 88% | 81% | 61% | 82% | 93% | 23% |
| Random search (49 settings on 480 episodes) | 72.9 / 71.1 / 68.9 | 71.0% | 0.22 | 69% | 74% | 73% | 92% | 79% | 39% |
| LLM (`adapter_tune_off`) | 62.2 / 61.1 / 68.3 | 63.9% | 0.92 | 91% | 79% | 41% | 70% | 98% | 6% |
| R2PO, tuned on PPO seed 1 instead of seed 0 | 83.2 | 83.2% | 0.17 | 85% | 93% | 79% | 93% | 96% | 52% |
| Random search, tuned on PPO seed 1 | 65.8 | 65.8% | 0.41 | 76% | 65% | 65% | 77% | 92% | 19% |
| Plain PPO, no adapter | | 38.7% | 3.41 | | | | | | |

- **With the filter on, the best result is a frozen PPO policy with a tuned run-time adapter: 99.4–99.6%, whichever search tuned it.** In the first LLM run, `gpt-oss:20b`, run locally, proposed 9 settings over 12 rounds of 4: 5 command adjustments (speed, lead on a moving target, extra pull towards the target, and a push away from close neighbours with its radius) and 4 collision-filter settings. Each proposal was scored on 480 validation episodes. Nothing was retrained.
- **Most of that gain comes from retuning the collision filter.** The LLM raised its braking strength γ from 3 to 10 and shortened its look-ahead from 0.25 s to 0.1 s. Those filter settings alone lift PPO to 98.8% and greedy from 78.3% to 95.8%, so the default filter was too cautious. Figure 8, the weakest task for every controller, goes from 76% to 99–100%.
- **The LLM searched far more efficiently than random search, but random search also found it.** With the same budget, random search reached the same best score. Only 4 of its 48 trials scored 99% or more on validation, against 33 of 48 for the LLM. Random search's filter settings also let drones get too close: they collide in the filter-only and greedy rows (closest approach 0.12–0.14 m).
- **Without the filter, an adapter tuned by Bayesian optimisation around frozen PPO is the best result: 38.7% to 99.9% success, with almost no collisions (one pair at 0.142 m in 4,320 test episodes), and no retraining.** All 6 runs found nearly the same settings: the slowest allowed speed (0.5×), most or all of the target's velocity added as lead (0.58–1.0), no extra pull, the strongest neighbour push (2.0) and a push radius of about 0.45 m. Speed and push strength sit at the edges of their ranges, so wider ranges may do better. CMA-ES with the same budget reaches 97.7%. With the filter switched on as well, the Bayesian-optimisation settings score 97.2%, losing only on figure 8 (83%).
- **The LLM-based searches lose to the standard optimisers on this problem.** R2PO's first 3 runs (89.5%) re-scored every candidate on 480 extra validation episodes before picking one, which the other searches did not do ⁶. Picking on its own score like the others, R2PO reaches 76.8% (3 runs), level with random search with the same budget (79.4%, 6 runs). The LLM shown R2PO's flight traces reaches 71.3%, and the plain LLM 63.9%. The plain LLM always sped the drones up (1.2–1.5×), which suits flying with the filter; the winning settings fly slowly and push hard away from neighbours.
- **With the filter on, the three searches tie:** LLM 99.6% (3 runs: 99.9, 99.2, 99.7), random search 99.4% (3 runs: 99.9, 98.5, 99.7), R2PO 99.4% (2 runs: 98.9, 99.9). Each figure covers 720 test episodes, so these gaps are 1–2 episodes.
- **PPO is the strongest trained controller.** A second set of three seeds with the same config scored 94.2%, matching the first set's 94.4% within seed noise.
- **Training for safety without the filter trades away success with it.** Shield distillation (`policies/shield.py`) fine-tunes PPO for 15M steps to copy the collision filter's corrections, while the filter is switched off in a growing share of episodes. It halves collisions without the filter (3.4 to 1.7 per episode) and raises success without it to as much as 47%. But it loses 2–3 points with the filter on, almost all on figure 8. The same fine-tuning without the copying behaves like plain PPO, so the copying causes both effects. Simply switching the filter off in some training episodes (`ppo_safe_mixed`, `ppo_safe_fade`) changed nothing.
- **R2PO does not match PPO.** An LLM tunes a 39-parameter linear policy. Single seeds range from 34% to 92.5%. High reasoning effort scored 89.6% on its one seed but took 12.8 hours, so it was stopped there. PPO trained on top of the best R2PO policy reached 92.9%, barely above that policy's own 92.5%.
- **The filter provides the safety.** With the default filter settings, no PPO or R2PO controller collided in this simulator. With the filter off, no controller succeeds in more than half of the episodes.
- **Tuning PPO's reward with an LLM was stopped after a noise check** (`policies/llm_tune.py`). Three 5M-step runs with identical settings scored 81.7%, 93.3% and 90.0% on validation, and their order did not match their 30M-step results, so short trials could not rank settings. It has no test benchmark.

**On Crazyflie dynamics (PyBullet)**, filter on, 60 episodes per controller: the three `ppo_swarm_safe` seeds score 91.7%, 86.7% and 76.7%, against 63.3% for greedy. Collisions are rare here but not zero. Nothing else has been tested in PyBullet yet, and nothing has been flown on hardware.

**Figures** are in [`experiments/figures/`](experiments/figures):

| Folder | Contents |
| --- | --- |
| [`summary/`](experiments/figures/summary) | every row of the table above in one chart |
| [`adapter_search/`](experiments/figures/adapter_search) | R2PO, LLM, random search, Bayesian optimisation and CMA-ES tuning the adapter, with and without the filter |
| [`adapter_tune/`](experiments/figures/adapter_tune) | the tuned adapters against PPO, with the filter-only and command-only checks, and every search trial |
| [`filter_independence/`](experiments/figures/filter_independence) | filter-off training and shield distillation against PPO |
| [`ppo_residual/`](experiments/figures/ppo_residual) | residual PPO on R2PO against PPO and its R2PO base |
| [`r2po_150it/`](experiments/figures/r2po_150it), [`r2po_gptoss_high_t04/`](experiments/figures/r2po_gptoss_high_t04) | R2PO training curves and benchmarks against PPO |
| [`2026-11-23_meeting/`](experiments/figures/2026-11-23_meeting) | PPO and greedy figures and animations from the 23 November meeting |

Raw results: [`experiments/benchmark_*.csv`](experiments), one file per run and seed. [`benchmark_final.csv`](experiments/benchmark_final.csv) holds the original PPO and greedy runs.

## Setup (Windows, PowerShell)

Everything goes into a project-local virtual environment, so the system Python is never touched.

```powershell
git submodule update --init   # R2PO, under controllers/r2po/R2PO
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Always call `.\.venv\Scripts\python.exe` (or activate with `.\.venv\Scripts\Activate.ps1`) and never a bare `pip install`.

## Train PPO

```powershell
# ~25 s pipeline check
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_quick.yaml
# full run with the collision filter, downwash, replay and curriculum (~75 min per seed on CPU)
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_swarm_safe.yaml
# the earlier setup without the collision filter (~20 min per seed)
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_swarm.yaml
# one seed, custom length
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_swarm_safe.yaml --seed 4 --total-timesteps 10000000
```

Compare trained runs with the greedy baseline on the same episodes (every fleet, formation, figure 8 and each swap variant), with and without the collision filter:

```powershell
.\.venv\Scripts\python.exe -m policies.benchmark (Get-Item experiments/runs/*_ppo_swarm_safe_s*) --filter both --out experiments/benchmark.csv
```

Each seed writes `experiments/runs/<date>_<time>_<name>_s<seed>/`:

| File | Contents |
| --- | --- |
| `config.yaml`, `meta.json` | resolved config with seed, git commit, package versions |
| `progress.csv`, `events.out.tfevents.*` | every metric, per rollout (CSV and TensorBoard) |
| `eval/traj_*.npz`, `eval.jsonl` | deterministic eval episodes on fixed fleets and tasks |
| `best_model.zip`, `model_final.zip`, `checkpoints/` | models |
| `status.json` | live state, progress and ETA, read by the dashboard |
| `figures/` | figures saved from the dashboard |

To stop a run cleanly (it saves the model first), use **Stop and save** in the dashboard, or create an empty file called `STOP` in the run folder.

## Train with R2PO instead of PPO

[R2PO](https://github.com/HWUDLabAIRoboticsResearch/R2PO) (Reflective Prompted Policy Optimization [13]) replaces gradient updates with an LLM: a search LLM proposes the parameters of a linear policy from the history of tried parameters and their rewards, the swarm flies them, and a critic LLM reads the outcome and one representative rollout and revises them; the better of the two is kept. It is included as a git submodule in `controllers/r2po/R2PO` and used unchanged; `controllers/r2po/` adapts it to the swarm.

- One linear policy is shared by every drone, on a 12-number subset of the PPO observation (target offset, own velocity, target velocity, nearest-neighbour offset), so the LLM optimises 39 parameters. `r2po.features: full` uses all 50 observation values (153 parameters).
- Commands go through the same speed caps, box limits and collision filter as PPO.
- Every evaluation uses the same `eval_episodes` scenarios, so two parameter sets are compared on identical episodes; the benchmark then tests unseen episodes.

Pick the swap in the config with `algo: r2po` (see `experiments/configs/r2po_swarm.yaml`) and set the LLM with `r2po.llm_model_name`. Put its key in `.env` (copy `.env.example`); training stops straight away if the key or server is missing.

```powershell
# same training command as PPO; the config's algo decides
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/r2po_swarm.yaml
# choose the LLM and length, or test the pipeline offline with random proposals
.\.venv\Scripts\python.exe -m controllers.r2po.train --config experiments/configs/r2po_swarm.yaml --seed 0 --iterations 60 --llm claude-sonnet-5-5
.\.venv\Scripts\python.exe -m controllers.r2po.train --config experiments/configs/r2po_swarm.yaml --seed 0 --iterations 3 --llm mock
```

R2PO runs write the same `config.yaml`, `status.json` and `progress.csv` as PPO runs (with an extra **R2PO** tab in the dashboard), save `best_model.json`, `latest_model.json` and `model_final.json`, and keep every prompt and LLM answer under `r2po/iteration_*/`. The benchmark, 3D viewer, dashboard and `export_policy` accept PPO and R2PO runs alike.

## Train PPO on top of R2PO (residual)

`algo: ppo_residual` keeps a trained R2PO policy frozen and has PPO learn a correction on top of it: every command is `clip(R2PO(obs) + PPO(obs))`. The correction starts at zero, so training begins from the R2PO policy instead of from random behaviour, and the actor stays frozen for the first `residual.critic_warmup_rollouts` rollouts (10 by default) while the value function catches up. All other settings match `ppo_swarm_safe.yaml`, so the two can be compared at equal timesteps.

```powershell
# --base is an R2PO run folder (its best_model.json is used) or a .json policy file
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_residual_swarm.yaml --base experiments/runs/<r2po run>
```

The run saves a copy of the base policy as `base_policy.json`. The saved `.zip` models contain the base, so the benchmark, viewers, dashboard and `export_policy` treat them like any PPO run.

## Fine-tune PPO to rely less on the filter (shield distillation)

`algo: ppo_shield` starts from trained PPO models (`init_from`, one per seed) and keeps training them with a constant learning rate. After every rollout, the actor is also trained to output the command the collision filter would have sent, given what a frozen copy of the starting policy would have commanded. The filter is switched off in a share of training episodes that grows from `autonomy.min_off` (30%) towards `autonomy.max_off` (90%) as collisions without the filter fall.

- `collision_filter.shield_horizon` copies only the corrections that prevent a predicted conflict within that many seconds (`ppo_shield_conflict.yaml`).
- `shield.only_filter_off` copies only in episodes flown without the filter (`ppo_shield_offonly.yaml`).
- `ppo_shield_nodistill.yaml` is the same fine-tuning without any copying.

```powershell
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_shield.yaml
```

## Tune a run-time adapter around a trained policy with an LLM

`policies/adapter_tune.py` keeps a trained PPO model frozen and searches settings applied around it at run time (`policies/adapter.py`):

- **Command adjustments:** speed, lead on a moving target, extra pull towards the target, and a push away from neighbours closer than a radius.
- **Collision filter:** braking strength γ, look-ahead, safety distance and the sidestep.

Each round, the LLM sees every earlier trial's per-task success, tracking error, collisions and closest approach, and proposes new settings. `--mode random` samples them at random instead, as a control. Every trial flies the same validation episodes (seeds from 30000, separate from the benchmark's), so trials are compared on identical episodes. The search saves its best settings to `best_settings.yaml`, which the benchmark applies with `--adapter`.

```powershell
.\.venv\Scripts\python.exe -m policies.adapter_tune --config experiments/configs/adapter_tune.yaml
.\.venv\Scripts\python.exe -m policies.adapter_tune --config experiments/configs/adapter_tune.yaml --mode random
.\.venv\Scripts\python.exe -m policies.benchmark experiments/runs/<ppo run> --model model_final --filter both --adapter experiments/runs/<search folder>/best_settings.yaml
```

`--mode llm_traces` also shows the LLM one flight from each trial, in the same format R2PO's critic sees. `adapter_tune_off.yaml` tunes only the 5 command settings, scored with the filter off.

`--mode bo` (Gaussian-process Bayesian optimisation, Optuna) and `--mode cmaes` (CMA-ES) are the standard-optimiser baselines. Run them with R2PO's budget:

```
.\.venv\Scripts\python.exe -m policies.adapter_tune --config experiments/configs/adapter_tune_off.yaml --mode bo --rounds 140 --candidates 1 --episodes 10
.\.venv\Scripts\python.exe -m policies.adapter_tune --config experiments/configs/adapter_tune_off.yaml --mode cmaes --rounds 35 --candidates 4 --episodes 10
```

## Tune the run-time adapter with R2PO

`controllers/r2po/adapter_search.py` runs R2PO on the same adapter settings: each R2PO parameter maps onto one setting's range, its critic sees a flight with the adapter applied, and each proposal is scored by collision-free success over 120 episodes. At the end every candidate is re-scored on the 480 validation episodes and the best is saved to `best_settings.yaml`. `r2po_adapter.yaml` tunes all 9 settings with the filter on, `r2po_adapter_off.yaml` the 5 command settings with the filter off.

```powershell
.\.venv\Scripts\python.exe -m controllers.r2po.adapter_search --config experiments/configs/r2po_adapter_off.yaml --seed 0
.\.venv\Scripts\python.exe -m controllers.r2po.adapter_search --config experiments/configs/r2po_adapter_off.yaml --policy experiments/runs/<ppo run>/model_final.zip
```

## Fine-tune PPO on Crazyflie physics

`experiments/configs/ppo_crazyflie.yaml` starts from each seed's point-mass PPO model and trains 10 million more steps on Crazyflie 2.x rigid-body physics (gym-pybullet-drones, PID velocity tracking, drag), at a lower learning rate. 28 PyBullet worlds run in parallel worker processes (`envs/pybullet_vec_env.py`). All drones swap from the start, every speed up to 1 m/s is sampled, and each episode draws a random command delay of 0 to 0.2 s.

```bash
.venv/bin/python -m policies.train_ppo --config experiments/configs/ppo_crazyflie.yaml --seed 0
.venv/bin/python -m policies.export_policy experiments/runs/<run> --model model_final
.venv/bin/python -m deploy.readiness --policy policies/checkpoints/<run> --plants crazyflie --speed-limits 0.3,0.5,0.8,none --out experiments/readiness/sweep_<run>.jsonl
```

Each seed takes about 50 minutes. `deploy/models/crazyflie/` holds the exported seed 2 model, the default policy of the ROS 2 node.

## Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

Opens at http://localhost:8501. It refreshes live while runs are training and has these tabs:

- **Task performance / Safety / Evaluation / Optimisation**: learning curves (return, success, tracking error, collisions, near misses, safety-filter interventions, PPO losses, KL, entropy and more). You can overlay up to 8 runs, or aggregate seeds into a mean ± std band.
- **Per fleet / task**: eval metrics for each mock fleet and task.
- **Trajectories**: replay saved eval episodes (top-down and side views) at any point in training, and see the fleet constraints for that episode.
- **Export**: save the chosen charts as PNG, SVG or PDF (plus the trajectory figures and a metrics CSV) into the run's `figures/` folder, and download them as a ZIP. The camera icon on any chart also saves that chart as a PNG.
- The sidebar can also start new training runs.

## Watch the drones in 3D (PyBullet)

`envs/pybullet_swarm.py` runs the same tasks in [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (Panerati et al., IROS 2021): a Crazyflie 2.x rigid-body model whose motor RPMs come from the DSL cascaded PID controller tracking the policy's velocity setpoints. Observations, filters, rewards and metrics are shared with the point-mass simulator, so only the dynamics change.

```powershell
# open the 3D window on the newest run; while it is training, the newest checkpoint is reloaded every episode
.\.venv\Scripts\python.exe -m envs.pybullet_view
.\.venv\Scripts\python.exe -m envs.pybullet_view --run experiments/runs/<run> --model best_model --tasks antipodal
.\.venv\Scripts\python.exe -m envs.pybullet_view --controller greedy --fleet mixed_10 --speed 2
# benchmark trained policies on Crazyflie dynamics instead of the point-mass model
.\.venv\Scripts\python.exe -m policies.benchmark (Get-Item experiments/runs/*_ppo_swarm_safe_s*) --sim pybullet --filter on --episodes 5
```

The dashboard sidebar has the same viewer under **Watch in 3D (PyBullet)**. Training writes `latest_model.zip` every 5 rollouts (`latest_every_rollouts`) so the viewer can follow it; the viewer never slows training, since training keeps the fast point-mass simulator. Known issue: the library's downwash model (`--physics pyb_gnd_drag_dw` / `pyb_dw`) blows up when two drones are at nearly the same height, so the default is `pyb_drag`.

## Export a policy for the Crazyflies

```powershell
.\.venv\Scripts\python.exe -m policies.export_policy experiments/runs/<run> --model best_model
```

This writes `policies/checkpoints/<run>/actor.pt` (a TorchScript actor checked against SB3) and `actor.npz` (the same actor as NumPy weights, so the drone computer needs no PyTorch), along with the config and an observation/action spec.

## Fly a policy from a plain-language instruction

`deploy/` turns an instruction into a MAESTRO task and flies the exported policy on it. It needs only NumPy, SciPy and PyYAML, so it runs on the ROS machine's system Python.

- `deploy/nl_task.py` asks an LLM (`ollama/<model>` locally, or `gemini/<model>`) for one task: `hover`, `formation` (a named shape or one point per drone; the system picks which drone goes where), `goto` (a point for each named drone, for swaps) or `figure8`. Every answer is checked against each drone's own speed, height band and region, a 0.35 m spacing between targets, no stacking (0.25 m horizontally), and the figure-8 sizes and speeds the policy was trained on. A rejected answer goes back to the LLM with the reason, up to 3 times.
- `deploy/runner.py` builds each drone's observation with the same `build_observation` the simulator uses, runs the policy, then applies the adapter, the speed and box limits and the collision filter in the simulator's order. On a 10-drone mixed fleet it gives exactly the simulator's observations and actions.
- `deploy/sim_check.py` flies the runner against a point-mass plant with noisy poses, velocity estimated from pose differences and a step of command delay.

```powershell
.\.venv\Scripts\python.exe -m deploy.nl_task "form a triangle at 1 metre height" --drones 3
.\.venv\Scripts\python.exe -m deploy.sim_check --instruction "fly a slow figure 8 in the middle of the room" --drones 3 --speed-limit 0.3
.\.venv\Scripts\python.exe -m deploy.sim_check --fleet mixed_10 --start takeoff --instruction "spread out in a grid at 45 cm"
```

`deploy/sim_check.py --plant crazyflie` flies the same runner on Crazyflie 2.x rigid-body dynamics (gym-pybullet-drones with its PID controller tracking the velocity commands), with `--delay-steps`, `--pose-noise` and `--wind`. `deploy/readiness.py` sweeps fleet sizes, tasks, speed caps and conditions on either plant and writes one JSON line per flight.

**Flight readiness on Crazyflie physics** (750 flights: 3, 4 and 6 drones taking off to 0.5 m; hover, five formations, all drones swapping ends, figure 8s at 0.2 and 0.35 m/s; nominal, harsh and windy conditions; 2 seeds):

| Speed cap | 3 drones | 4 drones | 6 drones | Closest approach, worst flight | Failures |
| --- | --- | --- | --- | --- | --- |
| 0.3 m/s | 100% | 100% | 100% | 0.19 m | none |
| 0.4 m/s | 93% | 100% | 94% | 0.12 m | swaps under delay and noise collide |
| 0.5 m/s | 98% | 98% | 94% | 0.10 m | swaps under delay and noise collide |
| 0.6 m/s | 85% | 81% | 83% | 0.08 m | swaps, grids, figure 8s |
| 0.8 m/s | 15% | 23% | 35% | 0.04 m | most tasks |

The point-mass simulator is fine at full speed (1 m/s), so the drop comes from Crazyflie dynamics the policy was not trained on. Chart: [`experiments/figures/readiness/speed_cap.png`](experiments/figures/readiness/speed_cap.png).

**After fine-tuning on Crazyflie physics** (the same sweep with 900 flights per policy, adding an uncapped run; 3 seeds of each):

| Speed cap | PPO | PPO fine-tuned on Crazyflie | Swaps only: PPO | Swaps only: fine-tuned | Drones crashed: PPO / fine-tuned |
| --- | --- | --- | --- | --- | --- |
| 0.3 m/s | 99.8% | 99.1% | 98% | 93% | 0 / 0 |
| 0.4 m/s | 97.3% | 98.4% | 78% | 87% | 0 / 0 |
| 0.5 m/s | 97.6% | 98.0% | 80% | 83% | 0 / 0 |
| 0.6 m/s | 92.2% | **98.9%** | 69% | 91% | 0 / 0 |
| 0.8 m/s | 31.3% | **97.8%** | 0% | 83% | 27 / 1 |
| none (1 m/s) | 10.7% | **75.8%** | 0% | 46% | 228 / 6 |

- Every fine-tuned seed scores 97 to 99% at 0.8 m/s, against 24 to 36% before. Figure-8 tracking error at 0.8 m/s falls from 12 cm to 4 cm.
- Swaps of all drones under harsh or windy conditions are the only failures up to 0.6 m/s, for both. At 0.3 m/s the fine-tuned models are slightly worse at them (4 unsafe flights of 60, against 1).
- On the point-mass test episodes the fine-tuned models match the models they started from (94.3% against 94.2% with the filter on).

First flights should keep `--speed-limit 0.3`, the default; the fine-tuned policy makes 0.5 to 0.6 m/s the next step. Chart: [`experiments/figures/readiness/finetune_speed_cap.png`](experiments/figures/readiness/finetune_speed_cap.png).

## Pick a skill for each task

`deploy/skills.py` keeps a small library of skills (a policy, an adapter and the filter, flown at a speed cap) and picks one per task from measured results. `sweep` flies every skill on Crazyflie physics, `cards` turns the flights into skill cards (`deploy/models/skill_cards.json`), and `select` picks the fastest skill whose lower confidence bound on success is at least 90% for that task kind, fleet size and speed cap.

```
.\.venv\Scripts\python.exe -m deploy.skills sweep --out experiments/skills/cards_sweep.jsonl
.\.venv\Scripts\python.exe -m deploy.skills cards --sweep experiments/skills/cards_sweep.jsonl
.\.venv\Scripts\python.exe -m deploy.skills evaluate --sweep experiments/skills/heldout_sweep.jsonl
.\.venv\Scripts\python.exe -m deploy.skills select --kind goto --drones 3 --cap 0.8
```

On 3,888 held-out flights (3, 5 and 6 drones, new layouts and seeds), the selector reached 99.0% at a 0.8 m/s cap with the most accurate figure 8s (1.7 cm), and never chose the point-mass adapters, which crash at that speed. It did not beat the best single setting, the Crazyflie fine-tuned PPO at 0.5 m/s: 100% and 5.7 s per task against the selector's 6.2 s. One skill dominates after fine-tuning, and the cards (about 27–36 flights each) are too small to tell 97% from 100%. The ROS node does not use the selector.

## Fly on Crazyflies with ROS 2

`ros2_ws/` is a ROS 2 Jazzy workspace with the `crazyflie_maestro` package, so MAESTRO flies the fleet on its own, with crazyswarm2's `crazyflie_server`. The same package is in the Crazyflie ROS 2 repository, where it also reads that repository's `/fleet_status` and takes over drones already in the air.

- `maestro_control` connects to the server, checks each drone's Lighthouse deck and battery, takes off the drones one by one, then asks for instructions. Each one becomes a MAESTRO task through `deploy/nl_task.py`, and `deploy/runner.py` streams the policy's velocity commands on `/<drone>/cmd_velocity_world` at 10 Hz. Type `land`, or press Ctrl+C, to land every drone.
- It holds every drone and stops the round if a pose stops arriving for 0.5 s, jumps more than 0.25 m in one step, or two drones come closer than `--min-separation` (0.15 m).
- `sim_fleet` stands in for `crazyflie_server` with simulated drones (the same services and topics, and the firmware's arming and streaming rules), so the whole path runs without hardware. `--fault drop-pose:<drone>:<s>` or `jump-pose:<drone>:<s>` tests the safety stops.

| Option | Default | |
| --- | --- | --- |
| `--policy` | `deploy/models/crazyflie` | exported policy folder |
| `--speed-limit` | 0.3 | m/s cap on every drone |
| `--filter` | on | MAESTRO collision filter |
| `--adapter` | none | `best_settings.yaml` from an adapter search |
| `--llm` | `ollama/gpt-oss:20b` | or `gemini/<model>`, with `GEMINI_API_KEY` set |
| `--fleet-profiles` | `config/maestro_fleet.yaml` | MAESTRO robot profile for each drone |
| `--dry-run` | off | never arm, take off or send setpoints |
| `--log-file` | none | every control step as JSON lines |

Install ROS 2 Jazzy, crazyswarm2 and the Crazyradio permissions once, then build:

```bash
sudo bash ros2_ws/install_ros_jazzy.sh
cd ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install
source install/setup.bash
```

Test without drones, in two terminals:

```bash
ros2 run crazyflie_maestro sim_fleet --names cfE9,cfEA,cfEB
ros2 run crazyflie_maestro maestro_control
```

Fly the fleet: enable the drones in `ros2_ws/src/crazyflie_maestro/config/crazyflies.yaml`, then

```bash
ros2 launch crazyflie launch.py crazyflies_yaml_file:=$PWD/install/crazyflie_maestro/share/crazyflie_maestro/config/crazyflies.yaml backend:=cpp
ros2 run crazyflie_maestro maestro_control --dry-run
ros2 run crazyflie_maestro maestro_control
```

Start with `--dry-run` and propellers off: moving a drone by hand should change the printed commands the right way. Then fly one drone at 0.3 m/s. The node finds the MAESTRO repository from its own location; from another workspace, set `MAESTRO_ROOT`.

In simulated runs of 3 drones (triangle, swap, slow figure 8, land) the closest pair stayed at 0.27 m, with no collisions, and a stop mid figure 8 landed every drone.

## Design notes for deployment on 10 Crazyflies

- **One shared, decentralised policy.** Every drone runs the same actor on a local observation: its own pose and velocity, its target, its own constraints, and its 4 nearest neighbours. The same checkpoint works for any fleet size, and also for a drone dropping out.
- **High-level actions.** The policy outputs a velocity setpoint at 10 Hz. The Crazyflie onboard controller handles attitude and motors, and the sim models it as a first-order velocity lag with randomised time constant (to be fitted to flight logs).
- **One safety layer for sim and hardware.** `controllers/velocity_controller.py` scales actions by each drone's speed cap and clips them so the drone stays inside its allowed box (Lighthouse arena, height band, region). It then runs the pairwise collision filter described below. `deploy/runner.py` applies the same filters on hardware, with the `collision_filter` settings that `export_policy` writes into `spec.json`.
- **Constraints come from YAML.** Profiles live in `robots/profiles.yaml`, and mock fleets with radio URIs in `robots/fleets/`. Training randomises constraints, so one policy serves every mock fleet.

## Collision avoidance

A learned policy alone only makes collisions unlikely. MAESTRO layers a hard safety filter on top of the policy and trains the policy so that the filter rarely has to step in.

| Part | Where | What it does | Taken from |
| --- | --- | --- | --- |
| Shared decentralised PPO policy | `envs/swarm_vec_env.py`, `policies/train_ppo.py` | One policy for every drone, trained on all drones' experience at once and run on each drone's local observation (own state, target, k nearest neighbours). | Centralised learning, decentralised execution with PPO from Long et al. [1]; nearest-neighbour observations for quadrotor swarms as in Batra et al. [3] |
| Collision and proximity penalties | `envs/swarm_core.py` (`DEFAULT_REWARD`) | Per-step penalty while two drones are closer than 0.15 m, plus a penalty that ramps up inside 0.35 m. | Reward shaping used throughout [1, 3, 4]; our weights |
| Pairwise CBF filter | `controllers/velocity_controller.py` (`collision_filter`) | For each pair, h = &#124;E(p<sub>i</sub> − p<sub>j</sub>)&#124;² − d<sub>safe</sub>² must satisfy ḣ ≥ −γh. Each drone takes half of each pair constraint, so it only needs its own velocity and relative positions. Each command is projected onto these constraints, the speed cap and the box. | Control barrier functions [5]; the even split between the two drones of a pair, from Wang, Ames & Egerstedt [6]; Dykstra's projection algorithm [8] for the per-drone QP |
| Downwash-aware safety region | `collision_filter(z_scale=...)`, `env.downwash` | The safe region is an ellipsoid stretched 2× in z (0.25 m apart horizontally, 0.5 m vertically). The simulator pushes down and shakes a drone flying under another. | z-elongated ellipsoids for Crazyflie downwash from the Crazyswarm work [7]; the downwash force model is our own, uncalibrated approximation |
| Velocity-lag look-ahead and "keep right" sidestep | `collision_filter(lookahead=..., deadlock_bias=...)` | Constraints use positions predicted 0.25 s ahead, which covers the onboard velocity lag. A small sidestep breaks symmetric head-on deadlocks. | Our own heuristics. Deadlocks in symmetric scenarios are a known weakness of CBF filters [6] |
| Filter in the training loop | `env.collision_filter.enabled`, `reward.intervention` | PPO trains with the filter on and is penalised by how much the filter changed its command, so it learns paths that do not rely on the filter. | Training with a safety filter in the loop, which [9] report speeds up convergence; see also [10] |
| Swap curriculum | `env.swap_active`, `env.curriculum` | Swap tasks start with 4 drones moving (the rest hold position) and grow to all 10 by 40% of training. | Curriculum over scenario difficulty [1, 4]; scheduling a curriculum for safety [10] |
| Hard-episode replay | `env.replay` | 20% of training episodes restart from the initial state of an earlier failed episode (a collision or targets not reached). | Adapted from the collision-episode replay of Huang et al. [4]. They replay clipped segments of collision episodes; we replay from the start, and also count missed targets as failures |

Things these sources use that MAESTRO does not have yet:
- an attention encoder over neighbours instead of a fixed k nearest [4, 11];
- a fallback controller that takes over in risky situations on hardware [2].

### References

1. P. Long, T. Fan, X. Liao, W. Liu, H. Zhang, J. Pan. *Towards Optimally Decentralized Multi-Robot Collision Avoidance via Deep Reinforcement Learning.* ICRA 2018. [arXiv:1709.10082](https://arxiv.org/abs/1709.10082)
2. T. Fan, P. Long, W. Liu, J. Pan. *Fully Distributed Multi-Robot Collision Avoidance via Deep Reinforcement Learning for Safe and Efficient Navigation in Complex Scenarios.* [arXiv:1808.03841](https://arxiv.org/abs/1808.03841)
3. S. Batra, Z. Huang, A. Petrenko, T. Kumar, A. Molchanov, G. S. Sukhatme. *Decentralized Control of Quadrotor Swarms with End-to-end Deep Reinforcement Learning.* CoRL 2021. [arXiv:2109.07735](https://arxiv.org/abs/2109.07735)
4. Z. Huang, Z. Yang, R. Krupani, B. Şenbaşlar, S. Batra, G. S. Sukhatme. *Collision Avoidance and Navigation for a Quadrotor Swarm Using End-to-end Deep Reinforcement Learning.* [arXiv:2309.13285](https://arxiv.org/abs/2309.13285)
5. A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, P. Tabuada. *Control Barrier Functions: Theory and Applications.* ECC 2019. [arXiv:1903.11199](https://arxiv.org/abs/1903.11199)
6. L. Wang, A. D. Ames, M. Egerstedt. *Safety Barrier Certificates for Collisions in Multirobot Systems.* IEEE Transactions on Robotics, 2017.
7. J. A. Preiss, W. Hönig, G. S. Sukhatme, N. Ayanian. *Crazyswarm: A Large Nano-Quadcopter Swarm.* ICRA 2017. Also W. Hönig, J. A. Preiss, T. K. S. Kumar, G. S. Sukhatme, N. Ayanian. *Trajectory Planning for Quadrotor Swarms.* IEEE Transactions on Robotics, 2018.
8. J. P. Boyle, R. L. Dykstra. *A Method for Finding Projections onto the Intersection of Convex Sets in Hilbert Spaces.* Lecture Notes in Statistics 37, 1986.
9. *Safe Multi-Agent Reinforcement Learning* (formation control with an MPC safety filter in training). [arXiv:2312.12861](https://arxiv.org/abs/2312.12861)
10. *Resolving Conflicting Constraints in Multi-Agent Reinforcement Learning with Layered Safety.* [arXiv:2505.02293](https://arxiv.org/abs/2505.02293)
11. *AttentionSwarm* (multi-agent PPO with a CBF attention network, Crazyflie 2.1). [arXiv:2503.07376](https://arxiv.org/abs/2503.07376)
12. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347); A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 2021.
13. R. Abu Hara, V. Murarri, C. Zito. *Reflective Prompted Policy Optimization: Trajectory-Grounded Revision and Salience Bias.* 2026. [arXiv:2605.08315](https://arxiv.org/abs/2605.08315)

## Layout

```
envs/          point-mass swarm simulator (batched), SB3 adapter, single-world env, PyBullet backend and 3D viewer
tasks/         task targets: formations (circle, line, grid, triangle, scatter), figure 8, swaps
robots/        capability profiles, mock fleets, constraint sampling
deploy/        plain language -> task, policy runner shared with the ROS 2 node, flight checks on point-mass and Crazyflie physics, deployable policy
ros2_ws/       ROS 2 workspace: crazyflie_maestro node, simulated fleet, fleet configs and ROS install script
policies/      PPO training (plain, residual on R2PO, shield distillation), run-time adapter and its LLM search, LLM reward search, callbacks, benchmark, policy loading and export
controllers/   action -> velocity setpoint, box and collision filters (shared with hardware); r2po/ R2PO trainer, linear policy and adapter search
dashboard/     Streamlit training dashboard
experiments/   configs, runs, benchmark results and figures
allocation/ orchestrator/ hardware/ docs/   (next workstreams)
```
