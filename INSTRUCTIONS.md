# Swarm Policy Orchestrator

Learning-based orchestration for heterogeneous drone fleets. An operator gives a task in text or speech, the orchestrator picks a learned policy for it, tunes that policy's parameters to the task and to what each drone can actually do, and the fleet carries it out.

Lab: LAIRR, Heriot-Watt University Dubai
Supervisor: Prof. Claudio Zito
Hardware: Bitcraze Crazyflie 2.1 fleet with Lighthouse positioning

This README is the working task list for the project. It is based on the project meeting with Prof. Claudio (12 Nov 2026). Tick items off as they are done.

---

## 1. What we are building

### 1.1 The idea in one paragraph

Right now our drones fly fixed trajectories: we hardcode where each drone goes, how fast, and in what order. Changing the application (draw a figure 8, inspect a pipe, inspect under a desk) means changing code. Instead, we parameterise a **policy**. The policy maps the task and the current state to an action, and a controller turns that action into a trajectory. Because the core only deals with policies, a new task does not need new code. On top of this sits an **orchestrator** that understands the task from text or speech, chooses the right policy, and optimises its parameters for the task and for the robots available.

### 1.2 Heterogeneous robots and affordances

The robots are not identical. Each robot has functionality that decides which tasks or subtasks it can serve (its "affordance"). When we optimise a task, we take each robot's affordances into account, so this becomes a constrained optimisation problem.

For now the constraints can be simple mock-ups. Examples:

- a drone limited to a certain height band
- a drone with a lower maximum speed
- a drone restricted to a range of motions or a region of the flight area
- a drone that lacks a "sensor" needed for an inspection subtask

When optimising, the system has to find the right drone for each part of the task. If no available drone has a capability the task needs, it has to reallocate so that the maximum amount of the task still gets done.

### 1.3 Policy vs parameters

This distinction is central and should be clear in the code and in the pitch.

- **Changing the policy changes the behaviour.** In a maze, a policy for "explore the whole maze" and a policy for "get out as fast as possible" are different strategies. Tuning the parameters of the exploration policy will never make it the fastest way out.
- **Changing the parameters tunes the behaviour within the same strategy.** Within "get out fast", parameters control things like how much memory of previous states to keep, or how long to explore a new area before committing. Different mazes need different parameters to get the same result.

So the orchestrator does two things: (1) pick the policy that matches the task, and (2) optimise that policy's parameters for this particular task variant and these particular robots. Some policies can also be structured so that changing parameters changes behaviour (for example a time horizon or how many past steps are considered).

### 1.4 Pipeline

```
text / speech command
        |
   orchestrator  --> task spec (what, where, success criteria)
        |
   policy selection + parameter optimisation   <-- robot capability profiles (constraints)
        |
   allocation of subtasks to drones
        |
   learned policy (PPO / SAC): state + task -> action
        |
   controller: action -> setpoints / trajectory
        |
   simulator (training)   or   Crazyflie fleet (deployment)
```

### 1.5 Where this sits in research terms

Phase 1 is not new research. It is a state-of-the-art framework that gives us a base to do research on. The novel part is the orchestrator on top: most existing papers learn a policy for a fixed robot or task, not a layer that interprets tasks and adapts policies across heterogeneous robots. Phase 2 (from January) is where the science starts.

---

## 2. Scope decisions

- **Simulation is needed for training.** PPO and SAC need far too many episodes to train on real drones. We train in simulation and deploy on the Crazyflies for evaluation and the demo video.
- **Policies output high-level actions**, such as velocity or waypoint setpoints, not motor commands. The Crazyflie onboard controller does the low-level flight. This keeps the gap between simulation and hardware small.
- **Hardware layer is reused.** The existing Crazyflie ROS 2 stack (fleet orchestrator, link-loss recovery, dashboard, collision-free planner, emergency stop) is the deployment backend. We do not rewrite it.
- **Flight area bounds** (Lighthouse): x -1.05 to 1.05 m, y -1.20 to 1.20 m, z 0.30 to 1.15 m. Simulation uses the same bounds.

---

## 3. Timeline

| Phase | Dates | Goal |
| --- | --- | --- |
| Phase 1: framework | 12 Nov to about 3 Dec | Working framework, several task scenarios, constraints added, demo video and pitch |
| Break | December | Prof. Claudio in Sydney, then Christmas break |
| Review | Early January | Basic system done, list of problems found, agree how to tackle them |
| Phase 2: science | January onwards | Improve the optimisation compared with the baseline, toward a paper |

**Phase 1 definition of done:** we can give the system a new task in text, without changing any code, and the orchestrator handles it. At least three different tasks run end to end, robot constraints are active, and we have a video of all scenarios plus a pitch of the idea.

---

## 4. Task list

### 4.0 Setup

- [x] Create the repo and the folder structure (section 6)
- [ ] Shared Python environment: Python 3.10+, `gymnasium`, `stable-baselines3`, `numpy`, `pyyaml`, `tensorboard`; later `gym-pybullet-drones`
- [x] Config system (YAML) for tasks, robots, training runs and experiments
- [x] Logging convention: every run saves its config, seed, metrics and checkpoint in `experiments/runs/<date>_<name>/`
- [ ] Short contributing guide: branches per workstream, PR review before merge

### 4.1 Simulation environment

- [x] Point-mass multi-drone environment with the Gymnasium API (fast, for early training)
  - [x] Configurable number of drones, time step and flight bounds matching the lab
  - [x] Observation space: own position and velocity, task-relevant targets, neighbour positions
  - [x] Action space: velocity or waypoint setpoint per drone
  - [x] Collision and out-of-bounds detection, with episode termination or penalty
- [x] Apply robot constraints inside the environment (speed caps, height limits, region limits)
- [ ] Simple top-down rendering for debugging and for the video
- [ ] Second environment on `gym-pybullet-drones` (Crazyflie 2.x model) to check that policies hold up with realistic dynamics
- [ ] Tune the simulator against real flight data (tracking error, response lag) from the Crazyflies

### 4.2 Robot capability model (affordances)

- [ ] Define a robot profile format (YAML): max speed, min and max altitude, allowed region, allowed motions, endurance, equipment flags
- [ ] Define the affordance map: which capabilities each task or subtask needs
- [x] Create a set of mock fleets for testing, for example: all identical; one slow drone; one height-limited drone; one drone without the "inspection sensor"
- [ ] Function that checks whether a drone can serve a subtask (used by allocation)

### 4.3 Task library

Several different tasks, so we can show the method is not task dependent and does not only work because one task is easy.

- [ ] Task spec format: goal, region, subtasks, success criteria, reward terms
- [x] Task: fly a figure 8 (single drone, then several drones in sequence or in phase)
- [ ] Task: form a shape (line, triangle, circle, then a more complex shape)
- [ ] Task: inspect or cover a flat area (coverage of a region at a given height)
- [ ] Task: inspect a low region (the "under the desk" case, which needs height-capable drones)
- [ ] Task variants with different parameters (shape size, area size, speed requirement) to test parameter optimisation
- [ ] Success metrics per task (section 5)

### 4.4 Policy formulation

- [ ] Write the formal problem definition: state, action, reward, episode end, for each task
- [ ] Decide which tasks share a policy and which need their own (see 1.3)
- [ ] Define the tunable parameters of each policy and their valid ranges
- [ ] Document the policy vs parameters split with one worked example (the maze example or a drone equivalent)

### 4.5 Training with PPO and SAC

- [ ] Train PPO and SAC (Stable-Baselines3) on each task in the point-mass environment
- [ ] Fixed seeds and at least 3 seeds per configuration
- [ ] Hyperparameter sweep for the main settings (learning rate, batch size, entropy for SAC)
- [x] Learning curves and evaluation scores saved per run
- [ ] Compare PPO vs SAC per task: final reward, sample efficiency, stability
- [ ] Save the best policy per task to `policies/checkpoints/` with its config

### 4.6 Allocation under constraints

- [ ] Assign subtasks to drones using the capability model
- [ ] When a required capability is missing, reallocate to complete as much of the task as possible, and report what could not be done
- [ ] Non-learned baseline allocator (for example Hungarian assignment on a cost matrix) to compare against
- [ ] Handle a drone dropping out mid-task: reallocate its subtask to the remaining drones

### 4.7 Orchestrator

- [ ] Text command to task spec (LLM, reusing the existing Gemini setup), with output validated against the task spec schema
- [ ] Speech input (speech-to-text in front of the text path)
- [ ] Policy selection: map the task spec to the right trained policy
- [ ] Parameter optimisation: tune the selected policy's parameters for this task variant and this fleet's constraints
- [ ] Clear error messages when a task cannot be done with the current fleet

### 4.8 Controller and hardware deployment

- [ ] Controller layer that turns policy actions into setpoints, with the same interface for the simulator and the real drones
- [ ] Hardware adapter on the existing ROS 2 stack (`crazyflie_py` commands to the fleet server)
- [ ] Safety checks before every hardware run: bounds, separation, battery, emergency stop ready
- [ ] Run each trained policy on the Crazyflies and log real trajectories
- [ ] Compare sim vs real for each task (tracking error, task success)

### 4.9 Evaluation and baseline

- [ ] Evaluation script that runs all tasks on all mock fleets and outputs a results table
- [ ] Baseline: heterogeneous-agent trust-region methods (we heard "HATRPO / HAPPO" in the meeting, to be confirmed with Prof. Claudio)
- [ ] Compare our framework against the baseline on the same tasks and fleets

### 4.10 Demo video and pitch (end of Phase 1)

- [ ] Script for the video: one scenario per task, plus constrained fleets and a dropout case
- [ ] Show that tasks change without code changes (type a new command on screen, fleet adapts)
- [ ] Record simulation and real flights
- [ ] Short pitch explaining the idea (affordances, policy vs parameters, orchestrator), not just the demo
- [ ] Problems log: everything that went wrong or felt weak, for the January review

### 4.11 Phase 2 (January onwards)

- [ ] Review the problems log with Prof. Claudio
- [ ] Find where the optimisation can be improved compared with the baseline
- [ ] Extend the baseline method and measure the difference
- [ ] Plan experiments and the paper

---

## 5. Metrics

| Metric | Used for |
| --- | --- |
| Task success rate | All tasks |
| Shape or path error (distance to target shape or path) | Figure 8, shapes |
| Area covered (%) | Inspection tasks |
| Time to complete the task | All tasks |
| Fraction of the task completed under constraints | Constrained fleets |
| Collisions and near misses (below 0.2 m) | All tasks |
| Recovery time and task completion after a dropout | Dropout runs |
| Training sample efficiency (reward vs environment steps) | PPO vs SAC vs baseline |
| Sim vs real gap (tracking error) | Hardware runs |

---

## 6. Repository layout

```
envs/          simulator wrappers (point-mass first, gym-pybullet-drones later)
tasks/         task specs, rewards and success criteria
robots/        capability profiles, affordance map, mock fleets
policies/      PPO and SAC training, policy definitions, checkpoints
allocation/    capability-aware allocation, baseline allocator
orchestrator/  text/speech to task spec, policy selection, parameter tuning
controllers/   action to setpoint conversion, shared by sim and hardware
hardware/      adapter to the Crazyflie ROS 2 stack, safety checks
experiments/   configs, runs, evaluation scripts, results
docs/          problem formulation, meeting notes, problems log
```

---

## 7. Team and workstreams

| Person | Workstream | Main folders |
| --- | --- | --- |
| Aditya Shibu | Lead, integration, hardware adapter, video and pitch | `hardware/`, `controllers/`, `experiments/` |
| Sadia Samanta | Problem formulation, rewards, PPO and SAC training, baseline reading | `policies/`, `docs/` |
| Shams Al Troudi | Simulation environments, sim to real tuning | `envs/` |
| Sara Shawky | Task library and controller layer | `tasks/`, `controllers/` |
| Ahmed Abdallah | Orchestrator, capability model, allocation | `orchestrator/`, `robots/`, `allocation/` |

---

## 8. Open questions for Prof. Claudio

- [ ] Confirm the baseline method names (HATRPO / HAPPO?)
- [ ] Are simulation for training and hardware for the demo acceptable?
- [ ] Should robots be heterogeneous only through mock constraints for Phase 1, or should we use different hardware too?
- [ ] Which tasks does he want in the video at minimum?
- [ ] Format and audience for the pitch
