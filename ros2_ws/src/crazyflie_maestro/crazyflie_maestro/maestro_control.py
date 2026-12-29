import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from crazyflie_maestro import flight as lc

import rclpy
import rclpy.signals
from rclpy.utilities import remove_ros_args
from crazyflie_interfaces.msg import VelocityWorld
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from crazyflie_py import Crazyswarm

try:
    from crazyflie_orchestrator.msg import FleetStatus
except ImportError:
    FleetStatus = None

POSE_STALE_S = 0.5
POSE_JUMP_M = 0.25
HOLD_GOTO_S = 1.5
RELEASE_WAIT_S = 0.3


def share_config(name):
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('crazyflie_maestro')) / 'config' / name
    except Exception:
        return Path(__file__).resolve().parents[1] / 'config' / name


def parse_args(argv):
    ap = argparse.ArgumentParser(description='Fly a trained MAESTRO policy from plain-language instructions.')
    ap.add_argument('--maestro-root', default=os.environ.get('MAESTRO_ROOT', '') or find_maestro_root(),
                    help='path to the MAESTRO repository (or set MAESTRO_ROOT)')
    ap.add_argument('--policy', default='', help='exported policy folder (python -m policies.export_policy); '
                    'defaults to the Crazyflie fine-tuned policy in deploy/models/crazyflie')
    ap.add_argument('--adapter', help='best_settings.yaml from an adapter search')
    ap.add_argument('--fleet-profiles', default=str(share_config('maestro_fleet.yaml')),
                    help='yaml mapping each drone name to a MAESTRO robot profile')
    ap.add_argument('--filter', choices=['on', 'off'], default='on', help='MAESTRO collision filter')
    ap.add_argument('--speed-limit', type=float, default=0.3, help='cap on every drone\'s speed, m/s')
    ap.add_argument('--llm', default='ollama/gpt-oss:20b', help='ollama/<model> or gemini/<model>')
    ap.add_argument('--task-timeout', type=float, default=40.0, help='seconds before a formation or goto gives up')
    ap.add_argument('--figure8-seconds', type=float, default=30.0)
    ap.add_argument('--min-separation', type=float, default=0.15,
                    help='hold every drone if any two get closer than this, m')
    ap.add_argument('--log-file', default='', help='append every control step to this JSON-lines file')
    ap.add_argument('--dry-run', action='store_true',
                    help='never arm, take off or send setpoints; print the commands the policy would send')
    return ap.parse_args(argv)


class PoseTracker:

    def __init__(self, names, cfs, smoothing=0.5):
        self.names, self.cfs = names, cfs
        self.smoothing = smoothing
        self.last = None
        self.last_t = None
        self.vel = np.zeros((len(names), 3))
        self.changed = np.full(len(names), time.monotonic())
        self.jump = np.zeros(len(names))

    def read(self):
        now = time.monotonic()
        pos = np.array([self.cfs[n].get_position() for n in self.names], dtype=float)
        if self.last is not None:
            dt = max(now - self.last_t, 1e-3)
            self.jump = np.linalg.norm(pos - self.last, axis=1)
            moved = np.any(pos != self.last, axis=1)
            self.changed = np.where(moved, now, self.changed)
            raw = (pos - self.last) / dt
            self.vel = self.smoothing * self.vel + (1 - self.smoothing) * raw
        self.last, self.last_t = pos, now
        stale = [n for n, t in zip(self.names, self.changed) if now - t > POSE_STALE_S]
        return pos, self.vel.copy(), stale


def release_streaming(names, cfs):
    for n in names:
        try:
            cfs[n].notifySetpointsStop()
        except Exception as e:
            lc.tprint(f'[{n}] notify_setpoints_stop failed: {e}')
    time.sleep(RELEASE_WAIT_S)


def hold_all(names, cfs, dry_run):
    if dry_run:
        return
    release_streaming(names, cfs)
    for n in names:
        try:
            cfs[n].goTo([0.0, 0.0, 0.0], 0.0, HOLD_GOTO_S, relative=True)
        except Exception as e:
            lc.tprint(f'[{n}] hold failed: {e}')


def read_decks(names, cfs):
    decks = {}
    for n in names:
        v = cfs[n].getParam('deck.bcLighthouse4')
        decks[n] = '?' if v != v else str(int(v))
    return decks


def preflight(name, cf, deck):
    deadline = time.time() + 3.0
    while not cf.get_status() and time.time() < deadline:
        time.sleep(0.1)
    vbat = cf.get_status().get('battery')
    vbat_str = f'{vbat:.2f} V' if vbat is not None else '? V'
    lc.tprint(f'[{name}] Preflight: deck.bcLighthouse4={deck}  vbat={vbat_str}')
    if deck != '1':
        lc.tprint(f'[{name}] WARNING: Lighthouse deck NOT detected!')
    if vbat is not None and vbat < 3.7:
        lc.tprint(f'[{name}] WARNING: Battery low ({vbat_str}).')


def send_velocity(pub, node, v):
    m = VelocityWorld()
    m.header.stamp = node.get_clock().now().to_msg()
    m.header.frame_id = '/world'
    m.vel.x, m.vel.y, m.vel.z = (float(x) for x in v)
    m.yaw_rate = 0.0
    pub.publish(m)


def run_task(runner, task, names, cfs, vel_pubs, node, tracker, args):
    pos, vel, stale = tracker.read()
    targets = runner.set_task(task, pos, 0.0)
    for w in targets.warnings:
        lc.tprint(f'  note: {w}')
    for n, g in zip(names, targets.base):
        lc.tprint(f'  {n}: target ({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f})' + ('  (figure 8 centre)' if targets.moving else ''))
    limit = args.figure8_seconds if targets.moving else args.task_timeout
    period = runner.dt
    t_start = time.monotonic()
    inside_since, next_log = None, 0.0
    sent = False
    try:
        while not lc._shutdown.is_set():
            t = time.monotonic() - t_start
            if t > limit:
                if not targets.moving:
                    lc.tprint(f'Gave up after {limit:.0f} s; holding where they are.')
                break
            pos, vel, stale = tracker.read()
            if stale and not args.dry_run:
                lc.tprint(f'ABORT round: no new pose from {", ".join(stale)} for {POSE_STALE_S:.1f} s; holding.')
                break
            jumped = [f'{n} {j:.2f} m' for n, j in zip(names, tracker.jump) if j > POSE_JUMP_M]
            if jumped and not args.dry_run:
                lc.tprint(f'ABORT round: pose jumped ({", ".join(jumped)} in one step); holding.')
                break
            v, info = runner.step(pos, vel, t)
            if args.log_file:
                with open(args.log_file, 'a') as f:
                    f.write(json.dumps({'kind': task['kind'], 't': round(t, 3), 'names': names,
                                        'pos': np.round(pos, 4).tolist(), 'vel': np.round(vel, 4).tolist(),
                                        'target': np.round(info['target'], 4).tolist(), 'cmd': np.round(v, 4).tolist(),
                                        'action': np.round(info['action'], 4).tolist(),
                                        'intervention': np.round(info['intervention'], 4).tolist()}) + '\n')
            if info['min_separation'] < args.min_separation and not args.dry_run:
                lc.tprint(f'ABORT round: two drones are {info["min_separation"]:.2f} m apart; holding.')
                break
            if not args.dry_run:
                for n, vi in zip(names, v):
                    send_velocity(vel_pubs[n], node, vi)
                sent = True
            if t >= next_log:
                worst = float(info['dist'].max())
                speeds = ', '.join(f'{n} {np.linalg.norm(vi):.2f}' for n, vi in zip(names, v))
                lc.tprint(f'  t={t:4.1f}s  worst error {worst:.2f} m  closest pair {info["min_separation"]:.2f} m  '
                          f'filter {float(info["intervention"].mean()):.2f}  speeds {speeds}'
                          + ('  (dry run, nothing sent)' if args.dry_run else ''))
                next_log += 1.0
            if info['reached'] and not targets.moving:
                inside_since = inside_since if inside_since is not None else t
                if t - inside_since >= 1.0:
                    lc.tprint(f'Reached the task in {inside_since:.1f} s.')
                    break
            else:
                inside_since = None
            lc._shutdown.wait(max(0.0, t_start + t + period - time.monotonic()))
    finally:
        pos, _, _ = tracker.read()
        if sent:
            hold_all(names, cfs, args.dry_run)
        for n, p in zip(names, pos):
            lc.current_positions[n] = tuple(p)


def find_maestro_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / 'deploy' / 'runner.py').is_file():
            return str(parent)
    return ''


def main(argv=None):
    argv = remove_ros_args(sys.argv if argv is None else argv)[1:]
    args = parse_args(argv)
    if not args.maestro_root:
        raise SystemExit('give --maestro-root or set MAESTRO_ROOT')
    if not args.policy:
        args.policy = str(Path(args.maestro_root) / 'deploy' / 'models' / 'crazyflie')
    lc.install_signal_handlers()
    sys.path.insert(0, str(Path(args.maestro_root).resolve()))
    from deploy.nl_task import plan_task
    from deploy.runner import Fleet, SwarmRunner, load_fleet_file
    from deploy.task import TaskError

    lc.tprint('Connecting to crazyflie_server...')
    original_init = rclpy.init

    def init_without_sigint(*a, **kw):
        kw.setdefault('signal_handler_options', rclpy.signals.SignalHandlerOptions.NO)
        return original_init(*a, **kw)

    rclpy.init = init_without_sigint
    try:
        swarm = Crazyswarm()
    finally:
        rclpy.init = original_init

    cfs = dict(swarm.allcfs.crazyfliesByName)
    names = sorted(cfs)
    lc.tprint(f'Connected to {len(names)} drones: {names}')
    fleet_msg, fleet_seen = {}, threading.Event()

    def on_fleet(msg):
        fleet_msg.update({d.name: d for d in msg.drones})
        fleet_seen.set()
    if FleetStatus is not None:
        swarm.allcfs.create_subscription(FleetStatus, '/fleet_status', on_fleet, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    mission_pub = swarm.allcfs.create_publisher(Bool, lc.MISSION_TOPIC, 10)
    mission_over = threading.Event()
    swarm.allcfs.create_timer(lc.MISSION_HEARTBEAT_S, lambda: mission_pub.publish(Bool(data=not args.dry_run and not mission_over.is_set())))
    decks = read_decks(names, cfs)
    spin = threading.Thread(target=lc._spin_loop, args=(swarm.allcfs,), daemon=True)
    spin.start()
    if not args.dry_run:
        mission_pub.publish(Bool(data=True))
    if not fleet_seen.wait(3.0):
        lc.tprint('No /fleet_status from the server; assuming every drone is on the ground.')
    airborne = sorted(n for n in names if n in fleet_msg and fleet_msg[n].flying)

    profiles = load_fleet_file(args.fleet_profiles)
    flying = []
    try:
        try:
            for n in names:
                preflight(n, cfs[n], decks[n])
            if args.dry_run:
                for n in names:
                    if lc._wait_for_pose(cfs[n]) is not None:
                        flying.append(n)
                    else:
                        lc.tprint(f'[{n}] no pose yet; leaving it out.')
                lc.tprint('DRY RUN: nothing will be armed, take off or receive setpoints.')
            else:
                for n in airborne:
                    lc.adopt_airborne(n, cfs[n])
                lc.tprint('Sequential takeoff (each drone checked clear before the next arms)...')
                for n in names:
                    if n not in airborne and lc.ground_spot_clear(n, cfs[n]):
                        lc.take_off_and_hold(n, cfs[n])
                flying = [n for n in names if n in lc.current_positions]
            if not flying:
                raise lc.CollisionRisk('no drone is available')
            missing = [n for n in flying if n not in profiles]
            if missing:
                lc.tprint(f'No MAESTRO profile for {missing}; using "standard".')
            fleet = Fleet.from_profiles({n: profiles.get(n, 'standard') for n in flying}, args.speed_limit)
            runner = SwarmRunner(args.policy, fleet, args.adapter, filter_enabled=args.filter == 'on')
            tracker = PoseTracker(flying, cfs)
            vel_pubs = {n: swarm.allcfs.create_publisher(VelocityWorld, f'/{n}/cmd_velocity_world', 1) for n in flying}
            for d in fleet.describe():
                lc.tprint(f'  {d["name"]}: {d["profile"]}, top speed {d["max_speed"]:.2f} m/s, '
                          f'box {d["box_lo"]} to {d["box_hi"]}')
            lc.tprint(f'MAESTRO policy {Path(args.policy).name}, collision filter {args.filter}, '
                      f'LLM {args.llm}. Type an instruction, or "land" to stop.')

            rnd = 0
            while not lc._shutdown.is_set():
                print()
                try:
                    instruction = input(f'Instruction (round {rnd + 1}) > ').strip()
                except (EOFError, KeyboardInterrupt):
                    instruction = 'land'
                if lc._shutdown.is_set() or instruction.lower() in lc.STOP_WORDS:
                    break
                rnd += 1
                pos, _, _ = tracker.read()
                lc.tprint(f'--- Round {rnd}: "{instruction}" ---')
                try:
                    task, log = lc.call_with_heartbeat(plan_task, instruction, fleet, pos, llm=args.llm)
                except lc.Abandoned:
                    break
                except (TaskError, Exception) as e:
                    lc.tprint(f'Could not turn that into a safe task: {e}')
                    lc.tprint('Drones are holding. Try rephrasing it.')
                    continue
                if len(log) > 1:
                    lc.tprint(f'  (valid on attempt {len(log)} of {len(log)})')
                lc.tprint(f'Task: {task["kind"]}. {task.get("explanation", "")}')
                try:
                    run_task(runner, task, flying, cfs, vel_pubs, swarm.allcfs, tracker, args)
                except TaskError as e:
                    lc.tprint(f'Task rejected: {e}')
        except lc.CollisionRisk as e:
            lc.tprint(f'ABORT: {e}')
        finally:
            if not args.dry_run:
                lc.tprint('Landing all drones...')
                release_streaming(flying, cfs)
                for n in flying:
                    try:
                        lc.land(n, cfs[n])
                    except Exception as e:
                        lc.tprint(f'[{n}] landing error (it may already be down): {e}')
            mission_over.set()
            mission_pub.publish(Bool(data=False))
            time.sleep(0.2)
            lc._spin_stop.set()
            spin.join(timeout=2.0)
            rclpy.shutdown()
    except KeyboardInterrupt:
        pass
    lc.tprint('All done.')


if __name__ == '__main__':
    main()
