# MAESTRO
Multi-Agent Execution via Skill-aware Task and Robot Orchestration (MAESTRO): Give a heterogeneous drone fleet a task in plain language, and MAESTRO picks a learned policy, tunes it to each robot's capabilities, and flies it.

## Where we stand (28 December 2026)

The collision filter, the trainers and the benchmark script behind these numbers are on the [`collision-avoidance`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance) branch and not yet in `main`.

**Success with no collisions on unseen episodes**, in the point-mass simulator. Each seed flies 240 episodes: 2 fleets of 10 drones, 6 tasks, 20 episodes each. Every controller flies the same episodes. Drones closer than 0.15 m count as a collision.

| Controller | Filter on: mean | Filter on: each seed | Final error (filter on) | Closest approach (filter on, worst episode) | Filter off: mean | Collisions per episode (filter off) |
| --- | --- | --- | --- | --- | --- | --- |
| **PPO + LLM-tuned adapter** (`adapter_tune`) ² | **99.9%** | 100.0 / 99.6 / 100.0 | 1.8 cm | 0.18 m | 43.6% | 2.59 |
| PPO + random-search adapter ² | 99.9% | 99.6 / 100.0 / 100.0 | 2.6 cm | 0.16 m | 49.9% | 2.16 |
| PPO + R2PO-tuned adapter (`r2po_adapter`), 2 runs ² | 99.4% | 99.6 / 99.4 / 99.2 | 2.2 cm | 0.15 m | 43.7% | 2.84 |
| **PPO + R2PO-tuned adapter for flying without the filter** (`r2po_adapter_off`), 3 runs ² | 91.2% | 90.8 / 91.8 / 91.1 | 5.8 cm | 0.23 m | **89.5%** | **0.06** |
| PPO + LLM filter settings only ² | 98.8% | 99.2 / 98.3 / 98.8 | 2.2 cm | 0.19 m | n/a ³ | n/a ³ |
| PPO + random-search filter settings only ² | 98.8% | 100.0 / 97.5 / 98.8 | 1.8 cm | 0.14 m | n/a ³ | n/a ³ |
| PPO + random-search command adjustments only ² | 98.5% | 98.3 / 98.3 / 98.8 | 3.0 cm | 0.19 m | 49.9% | 2.16 |
| PPO + LLM command adjustments only ² | 97.2% | 97.5 / 96.7 / 97.5 | 2.6 cm | 0.19 m | 43.6% | 2.59 |
| Greedy + LLM filter settings | 95.8% | n/a | 4.2 cm | 0.18 m | 26.2% | 6.44 |
| Shield distillation without imitation (`ppo_shield_nodistill`) | 94.6% | 96.2 / 94.6 / 92.9 | 3.0 cm | 0.19 m | 37.5% | 3.56 |
| PPO, trained with the filter (`ppo_swarm_safe`), first 3 seeds | 94.4% | 93.8 / 95.0 / 94.6 | 2.9 cm | 0.18 m | 43.9% | 2.99 |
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

**By task** (filter on, mean of seeds):

| Controller | formation | rows swap | pairs swap | shuffle swap | figure 8 | antipodal swap |
| --- | --- | --- | --- | --- | --- | --- |
| **PPO + LLM-tuned adapter** (`adapter_tune`) | 100% | 100% | 100% | 100% | 100% | 99% |
| PPO + random-search adapter | 100% | 100% | 100% | 100% | 100% | 99% |
| PPO + R2PO-tuned adapter (`r2po_adapter`), 2 runs | 100% | 100% | 100% | 98% | 100% | 98% |
| PPO + R2PO-tuned adapter for flying without the filter, 3 runs | 85% | 97% | 100% | 100% | 68% | 97% |
| PPO + LLM filter settings only | 100% | 100% | 99% | 98% | 96% | 100% |
| PPO + random-search filter settings only | 100% | 100% | 98% | 100% | 98% | 97% |
| PPO + random-search command adjustments only | 100% | 100% | 100% | 100% | 91% | 100% |
| PPO + LLM command adjustments only | 100% | 100% | 100% | 99% | 87% | 98% |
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
| **R2PO** (`r2po_adapter_off`) | 85.3 / 90.8 / 92.4 | **89.5%** | **0.06** | 85% | 95% | 96% | 98% | 91% | 71% |
| Random search with R2PO's budget (141 settings on 120 episodes) | 74.6 / 79.6 / 79.6 | 77.9% | 0.25 | 88% | 82% | 76% | 90% | 93% | 39% |
| LLM shown the same flight traces as R2PO's critic (`--mode llm_traces`) | 71.7 / 71.9 / 70.3 | 71.3% | 0.41 | 88% | 81% | 61% | 82% | 93% | 23% |
| Random search (49 settings on 480 episodes) | 72.9 / 71.1 / 68.9 | 71.0% | 0.22 | 69% | 74% | 73% | 92% | 79% | 39% |
| LLM (`adapter_tune_off`) | 62.2 / 61.1 / 68.3 | 63.9% | 0.92 | 91% | 79% | 41% | 70% | 98% | 6% |
| R2PO, tuned on PPO seed 1 instead of seed 0 | 83.2 | 83.2% | 0.17 | 85% | 93% | 79% | 93% | 96% | 52% |
| Random search, tuned on PPO seed 1 | 65.8 | 65.8% | 0.41 | 76% | 65% | 65% | 77% | 92% | 19% |
| Plain PPO, no adapter | | 38.7% | 3.41 | | | | | | |

- **The best result so far is a frozen PPO policy with an LLM-tuned run-time adapter: 99.9%.** `gpt-oss:20b`, run locally, proposed 9 settings over 12 rounds of 4: 5 command adjustments (speed, lead on a moving target, extra pull towards the target, and a push away from close neighbours with its radius) and 4 collision-filter settings. Each proposal was scored on 480 validation episodes. Nothing was retrained.
- **Most of that gain comes from retuning the collision filter.** The LLM raised its braking strength γ from 3 to 10 and shortened its look-ahead from 0.25 s to 0.1 s. Those filter settings alone lift PPO to 98.8% and greedy from 78.3% to 95.8%, so the default filter was too cautious. Figure 8, the weakest task for every controller, goes from 76% to 100%.
- **The LLM searched far more efficiently than random search, but random search also found it.** With the same budget, random search reached the same best score. Only 4 of its 48 trials scored 99% or more on validation, against 33 of 48 for the LLM. Random search's filter settings also let drones get too close: they collide in the filter-only and greedy rows (closest approach 0.12–0.14 m).
- **Without the filter, R2PO tuning an adapter around frozen PPO is the best result: 38.7% to 89.5% success, and collisions from 3.4 to 0.06 per episode, with no retraining.** All 3 runs and the run tuned on a different PPO seed beat every other search's best run. Random search with R2PO's exact budget reaches 77.9%, and the LLM shown the same flight traces as R2PO's critic reaches 71.3%, so neither the budget nor the traces explain the gap. The plain LLM always sped the drones up (1.2–1.5×), which suits flying with the filter; R2PO never did (0.5–1.0×) and pushed harder away from close neighbours. Antipodal swaps remain the weak spot at 71%. These settings are for flying without the filter; with it on they score 91.2%, so the filter-on settings should be used then. In the worst test episode two drones still came within about 3 cm.
- **With the filter on, R2PO, the LLM and random search tie at about 99.5%.** Two more runs each of random search and the LLM scored 99.1% and 99.4%, and R2PO 99.4%.
- **PPO is the strongest trained controller.** A second set of three seeds with the same config scored 94.2%, matching the first set's 94.4% within seed noise.
- **Training for safety without the filter trades away success with it.** Shield distillation (`policies/shield.py`) fine-tunes PPO for 15M steps to copy the collision filter's corrections, while the filter is switched off in a growing share of episodes. It halves collisions without the filter (3.4 to 1.7 per episode) and raises success without it to as much as 47%. But it loses 2–3 points with the filter on, almost all on figure 8. The same fine-tuning without the copying behaves like plain PPO, so the copying causes both effects. Simply switching the filter off in some training episodes (`ppo_safe_mixed`, `ppo_safe_fade`) changed nothing.
- **R2PO does not match PPO.** An LLM tunes a 39-parameter linear policy. Single seeds range from 34% to 92.5%. High reasoning effort scored 89.6% on its one seed but took 12.8 hours, so it was stopped there. PPO trained on top of the best R2PO policy reached 92.9%, barely above that policy's own 92.5%.
- **The filter provides the safety.** With the default filter settings, no PPO or R2PO controller collided in this simulator. With the filter off, no controller succeeds in more than half of the episodes.
- **Tuning PPO's reward with an LLM was stopped after a noise check** (`policies/llm_tune.py`). Three 5M-step runs with identical settings scored 81.7%, 93.3% and 90.0% on validation, and their order did not match their 30M-step results, so short trials could not rank settings. It has no test benchmark.

**On Crazyflie dynamics (PyBullet)**, filter on, 60 episodes per controller: the three `ppo_swarm_safe` seeds score 91.7%, 86.7% and 76.7%, against 63.3% for greedy. Collisions are rare here but not zero. Nothing else has been tested in PyBullet yet, and nothing has been flown on hardware.

**Figures** are in [`experiments/figures/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures):

| Folder | Contents |
| --- | --- |
| [`summary/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/summary) | every row of the table above in one chart |
| [`adapter_search/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/adapter_search) | R2PO, LLM and random search tuning the adapter, with and without the filter, and the checks on the R2PO result |
| [`adapter_tune/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/adapter_tune) | the tuned adapters against PPO, with the filter-only and command-only checks, and every search trial |
| [`filter_independence/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/filter_independence) | filter-off training and shield distillation against PPO |
| [`ppo_residual/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/ppo_residual) | residual PPO on R2PO against PPO and its R2PO base |
| [`r2po_150it/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/r2po_150it), [`r2po_gptoss_high_t04/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/r2po_gptoss_high_t04) | R2PO training curves and benchmarks against PPO |
| [`2026-11-23_meeting/`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments/figures/2026-11-23_meeting) | PPO and greedy figures and animations from the 23 November meeting |

Raw results: [`experiments/benchmark_*.csv`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/tree/collision-avoidance/experiments), one file per run and seed. [`benchmark_final.csv`](https://github.com/HWUDLabAIRoboticsResearch/MAESTRO/blob/collision-avoidance/experiments/benchmark_final.csv) holds the original PPO and greedy runs.

## Setup (Windows, PowerShell)

Everything goes into a project-local virtual environment, so the system Python is never touched.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Always call `.\.venv\Scripts\python.exe` (or activate with `.\.venv\Scripts\Activate.ps1`) and never a bare `pip install`.

## Train PPO

```powershell
# ~25 s pipeline check
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_quick.yaml
# full run: 30M agent-steps per seed, seeds 0 1 2 (~20 min per seed on CPU)
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_swarm.yaml
# one seed, custom length
.\.venv\Scripts\python.exe -m policies.train_ppo --config experiments/configs/ppo_swarm.yaml --seed 4 --total-timesteps 10000000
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

## Export a policy for the Crazyflies

```powershell
.\.venv\Scripts\python.exe -m policies.export_policy experiments/runs/<run> --model best_model
```

This writes `policies/checkpoints/<run>/actor.pt` (a TorchScript actor checked against SB3), along with the config and an observation/action spec.

## Design notes for deployment on 10 Crazyflies

- **One shared, decentralised policy.** Every drone runs the same actor on a local observation: its own pose and velocity, its target, its own constraints, and its 4 nearest neighbours. The same checkpoint works for any fleet size, and also for a drone dropping out.
- **High-level actions.** The policy outputs a velocity setpoint at 10 Hz. The Crazyflie onboard controller handles attitude and motors, and the sim models it as a first-order velocity lag with randomised time constant (to be fitted to flight logs).
- **One safety layer for sim and hardware.** `controllers/velocity_controller.py` scales actions by each drone's speed cap and clips them so the drone stays inside its allowed box (Lighthouse arena, height band, region). The same code will run in the hardware adapter.
- **Constraints come from YAML.** Profiles live in `robots/profiles.yaml`, and mock fleets with radio URIs in `robots/fleets/`. Training randomises constraints, so one policy serves every mock fleet.

## Layout

```
envs/          point-mass swarm simulator (batched), SB3 adapter, single-world env
tasks/         task targets: formations (circle, line, grid, triangle, scatter) and figure 8
robots/        capability profiles, mock fleets, constraint sampling
policies/      PPO training, callbacks, policy export
controllers/   action -> velocity / position setpoint, safety filter (shared with hardware)
dashboard/     Streamlit training dashboard
experiments/   configs and runs
allocation/ orchestrator/ hardware/ docs/   (next workstreams)
```
