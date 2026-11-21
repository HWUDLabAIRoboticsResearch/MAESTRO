# MAESTRO
Multi-Agent Execution via Skill-aware Task and Robot Orchestration (MAESTRO): Give a heterogeneous drone fleet a task in plain language, and MAESTRO picks a learned policy, tunes it to each robot's capabilities, and flies it.

The full project plan and task list is in [INSTRUCTIONS.md](INSTRUCTIONS.md).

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
