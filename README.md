# MAESTRO
Multi-Agent Execution via Skill-aware Task and Robot Orchestration (MAESTRO): Give a heterogeneous drone fleet a task in plain language, and MAESTRO picks a learned policy, tunes it to each robot's capabilities, and flies it.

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

This writes `policies/checkpoints/<run>/actor.pt` (a TorchScript actor checked against SB3), along with the config and an observation/action spec.

## Design notes for deployment on 10 Crazyflies

- **One shared, decentralised policy.** Every drone runs the same actor on a local observation: its own pose and velocity, its target, its own constraints, and its 4 nearest neighbours. The same checkpoint works for any fleet size, and also for a drone dropping out.
- **High-level actions.** The policy outputs a velocity setpoint at 10 Hz. The Crazyflie onboard controller handles attitude and motors, and the sim models it as a first-order velocity lag with randomised time constant (to be fitted to flight logs).
- **One safety layer for sim and hardware.** `controllers/velocity_controller.py` scales actions by each drone's speed cap and clips them so the drone stays inside its allowed box (Lighthouse arena, height band, region). It then runs the pairwise collision filter described below. The hardware adapter will use the same `VelocityController`, with the `collision_filter` settings that `export_policy` writes into `spec.json`.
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
policies/      PPO training (plain and residual on R2PO), callbacks, benchmark, policy loading and export
controllers/   action -> velocity setpoint, box and collision filters (shared with hardware); r2po/ R2PO trainer and linear policy
dashboard/     Streamlit training dashboard
experiments/   configs and runs
allocation/ orchestrator/ hardware/ docs/   (next workstreams)
```
