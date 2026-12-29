import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Time as TimeMsg
from crazyflie_interfaces.msg import FullState, Status, VelocityWorld
from crazyflie_interfaces.srv import Arm, GoTo, Land, NotifySetpointsStop, StartTrajectory, Takeoff, UploadTrajectory
try:
    from crazyflie_orchestrator.msg import DroneState, FleetStatus
except ImportError:
    DroneState = FleetStatus = None
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from std_srvs.srv import Empty

PHYSICS_HZ = 100.0
POSE_HZ = 10.0
TAU = 0.15
ACCEL_MAX = 3.0
HL_GAIN = 2.0
STREAM_LEVEL_S = 0.5
STREAM_CUTOFF_S = 2.0
COLLISION_DIST = 0.15
AIRBORNE_Z = 0.08
ARENA_LO = np.array([-1.05, -1.2, 0.0])
ARENA_HI = np.array([1.05, 1.2, 1.5])


def duration_s(d):
    return float(d.sec) + float(d.nanosec) * 1e-9


class Drone:

    def __init__(self, name, uri, pos):
        self.name, self.uri = name, uri
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(3)
        self.armed = False
        self.mode = 'ground'
        self.traj = None
        self.landing = False
        self.stream_vel = np.zeros(3)
        self.stream_pos = None
        self.last_stream = 0.0
        self.release_at = None
        self.crashed = False
        self.leveled = False

    @property
    def flying(self):
        return self.mode != 'ground'

    def plan(self, goal, duration, now):
        self.traj = (self.pos.copy(), np.array(goal, dtype=float), now, max(duration, 0.1))
        self.mode = 'hl'

    def hl_target(self, now):
        start, goal, t0, d = self.traj
        s = np.clip((now - t0) / d, 0.0, 1.0)
        blend = 3 * s ** 2 - 2 * s ** 3
        dblend = (6 * s - 6 * s ** 2) / d if s < 1 else 0.0
        return start + blend * (goal - start), dblend * (goal - start), s >= 1


class SimFleet(Node):

    def __init__(self, robots, pose_noise, log, summary_file, faults):
        super().__init__('crazyflie_server')
        for name, (uri, pos) in robots.items():
            self.declare_parameter(f'robots.{name}.initial_position', [float(v) for v in pos])
            self.declare_parameter(f'robots.{name}.uri', uri)
            self.declare_parameter(f'{name}.params.deck.bcLighthouse4', 1)
        self.faults = faults
        self.fault_seen = set()
        self.rng = np.random.default_rng(0)
        self.pose_noise = pose_noise
        self.log_events = log
        self.summary_file = summary_file
        self.drones = {n: Drone(n, uri, pos) for n, (uri, pos) in robots.items()}
        self.events = []
        self.min_sep = np.inf
        self.min_sep_pair = None
        self.collisions = 0
        self.in_collision = set()
        self.out_of_arena = 0
        self.max_speed = {n: 0.0 for n in self.drones}
        self.stream_msgs = {n: 0 for n in self.drones}
        self.t0 = time.monotonic()
        self.pose_pubs, self.status_pubs = {}, {}
        for n in self.drones:
            self.pose_pubs[n] = self.create_publisher(PoseStamped, f'/{n}/pose', 10)
            self.status_pubs[n] = self.create_publisher(Status, f'/{n}/status', 10)
            self.make_services(f'/{n}', [n])
            self.create_subscription(VelocityWorld, f'/{n}/cmd_velocity_world', lambda m, n=n: self.on_velocity(n, m), 10)
            self.create_subscription(FullState, f'/{n}/cmd_full_state', lambda m, n=n: self.on_full_state(n, m), 10)
        self.make_services('/all', list(self.drones))
        self.fleet_pub = None if FleetStatus is None else self.create_publisher(FleetStatus, '/fleet_status', QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0 / PHYSICS_HZ, self.physics)
        self.create_timer(1.0 / POSE_HZ, self.publish_poses)
        self.create_timer(1.0, self.publish_status)
        self.event(f'sim fleet up with {", ".join(self.drones)}')

    def now(self):
        return time.monotonic() - self.t0

    def event(self, text):
        line = f'[sim {self.now():6.1f}s] {text}'
        self.events.append(line)
        if self.log_events:
            print(line, flush=True)

    def make_services(self, prefix, names):
        self.create_service(Empty, f'{prefix}/emergency', lambda rq, rs: self.on_emergency(names, rs))
        self.create_service(Takeoff, f'{prefix}/takeoff', lambda rq, rs: self.on_takeoff(names, rq, rs))
        self.create_service(Land, f'{prefix}/land', lambda rq, rs: self.on_land(names, rq, rs))
        self.create_service(GoTo, f'{prefix}/go_to', lambda rq, rs: self.on_goto(names, rq, rs))
        self.create_service(UploadTrajectory, f'{prefix}/upload_trajectory', lambda rq, rs: rs)
        self.create_service(StartTrajectory, f'{prefix}/start_trajectory', lambda rq, rs: rs)
        self.create_service(NotifySetpointsStop, f'{prefix}/notify_setpoints_stop', lambda rq, rs: self.on_notify(names, rq, rs))
        self.create_service(Arm, f'{prefix}/arm', lambda rq, rs: self.on_arm(names, rq, rs))

    def on_emergency(self, names, rs):
        for n in names:
            self.cut_motors(n, 'emergency stop')
        return rs

    def on_arm(self, names, rq, rs):
        for n in names:
            d = self.drones[n]
            if not rq.arm and d.flying and not d.crashed:
                self.cut_motors(n, 'disarmed while flying')
            d.armed = rq.arm
            self.event(f'{n} {"armed" if rq.arm else "disarmed"}')
        return rs

    def on_takeoff(self, names, rq, rs):
        for n in names:
            d = self.drones[n]
            if not d.armed:
                self.event(f'{n} takeoff IGNORED: not armed')
                continue
            if d.crashed:
                self.event(f'{n} takeoff IGNORED: crashed')
                continue
            d.plan([d.pos[0], d.pos[1], rq.height], duration_s(rq.duration), self.now())
            d.landing = False
            self.event(f'{n} takeoff to {rq.height:.2f} m')
        return rs

    def accepts_hl(self, d):
        return d.mode != 'stream' or d.release_at is not None

    def on_land(self, names, rq, rs):
        for n in names:
            d = self.drones[n]
            if not d.flying:
                continue
            if not self.accepts_hl(d):
                self.event(f'{n} land IGNORED: streaming setpoints active, call notify_setpoints_stop first')
                continue
            d.plan([d.pos[0], d.pos[1], rq.height], duration_s(rq.duration), self.now())
            d.landing = True
            self.event(f'{n} landing')
        return rs

    def on_goto(self, names, rq, rs):
        for n in names:
            d = self.drones[n]
            if not d.flying:
                continue
            if not self.accepts_hl(d):
                self.event(f'{n} go_to IGNORED: streaming setpoints active, call notify_setpoints_stop first')
                continue
            g = np.array([rq.goal.x, rq.goal.y, rq.goal.z]) + (d.pos if rq.relative else 0)
            d.plan(g, duration_s(rq.duration), self.now())
            d.release_at = None
        return rs

    def on_notify(self, names, rq, rs):
        for n in names:
            d = self.drones[n]
            if d.mode == 'stream':
                d.release_at = self.now() + rq.remain_valid_millisecs / 1000.0
        return rs

    def start_stream(self, n):
        d = self.drones[n]
        if d.mode == 'ground' or d.crashed:
            return False
        if d.mode != 'stream':
            self.event(f'{n} streaming setpoints started')
        d.mode, d.last_stream, d.release_at, d.leveled = 'stream', self.now(), None, False
        self.stream_msgs[n] += 1
        return True

    def on_velocity(self, n, m):
        if self.start_stream(n):
            self.drones[n].stream_vel = np.array([m.vel.x, m.vel.y, m.vel.z])
            self.drones[n].stream_pos = None

    def on_full_state(self, n, m):
        if self.start_stream(n):
            p = m.pose.position
            v = m.twist.linear
            self.drones[n].stream_pos = np.array([p.x, p.y, p.z])
            self.drones[n].stream_vel = np.array([v.x, v.y, v.z])

    def cut_motors(self, n, why):
        d = self.drones[n]
        if d.flying and not d.crashed:
            self.event(f'{n} MOTORS CUT ({why}) at z={d.pos[2]:.2f} m')
            d.crashed = d.pos[2] > AIRBORNE_Z
        d.mode, d.traj = 'falling' if d.pos[2] > 0.01 else 'ground', None

    def physics(self):
        now = self.now()
        dt = 1.0 / PHYSICS_HZ
        for n, d in self.drones.items():
            if d.mode == 'ground':
                d.vel[:] = 0
                continue
            if d.mode == 'falling':
                d.vel[:2] = 0
                d.vel[2] -= 9.81 * dt
                d.pos += d.vel * dt
                if d.pos[2] <= 0:
                    d.pos[2], d.vel[:], d.mode = 0.0, 0.0, 'ground'
                continue
            if d.mode == 'stream':
                age = now - d.last_stream
                if d.release_at is not None and now >= d.release_at:
                    d.plan(d.pos.copy(), 0.1, now)
                    d.release_at = None
                    self.event(f'{n} streaming released to high-level commander')
                elif age > STREAM_CUTOFF_S:
                    self.cut_motors(n, f'no setpoint for {STREAM_CUTOFF_S:.0f} s')
                    continue
                elif age > STREAM_LEVEL_S:
                    if not d.leveled:
                        self.event(f'{n} WARNING no setpoint for {STREAM_LEVEL_S:.1f} s, leveling out')
                        d.leveled = True
                    v_des = np.zeros(3)
                else:
                    v_des = d.stream_vel.copy()
                    if d.stream_pos is not None:
                        v_des = v_des + HL_GAIN * (d.stream_pos - d.pos)
            if d.mode == 'hl':
                p_ref, v_ref, done = d.hl_target(now)
                v_des = v_ref + HL_GAIN * (p_ref - d.pos)
                if done and d.landing and d.pos[2] < 0.03:
                    d.mode, d.landing, d.traj = 'ground', False, None
                    d.pos[2] = 0.0
                    self.event(f'{n} landed')
                    continue
            acc = np.clip((v_des - d.vel) / TAU, -ACCEL_MAX, ACCEL_MAX)
            d.vel += acc * dt
            d.pos += d.vel * dt
            if d.pos[2] < 0:
                d.pos[2], d.vel[2] = 0.0, max(d.vel[2], 0.0)
            self.max_speed[n] = max(self.max_speed[n], float(np.linalg.norm(d.vel)))
            if np.any(d.pos < ARENA_LO - 0.05) or np.any(d.pos > ARENA_HI + 0.05):
                self.out_of_arena += 1
                if self.out_of_arena == 1:
                    self.event(f'{n} WARNING left the flight area at {np.round(d.pos, 2).tolist()}')
        air = [n for n, d in self.drones.items() if d.pos[2] > AIRBORNE_Z]
        for i, a in enumerate(air):
            for b in air[i + 1:]:
                dist = float(np.linalg.norm(self.drones[a].pos - self.drones[b].pos))
                if dist < self.min_sep:
                    self.min_sep, self.min_sep_pair = dist, (a, b)
                key = (a, b)
                if dist < COLLISION_DIST and key not in self.in_collision:
                    self.in_collision.add(key)
                    self.collisions += 1
                    self.event(f'COLLISION {a} and {b} are {dist:.3f} m apart')
                elif dist >= COLLISION_DIST + 0.02:
                    self.in_collision.discard(key)

    def stamp(self):
        t = self.get_clock().now().to_msg()
        return TimeMsg(sec=t.sec, nanosec=t.nanosec)

    def fault_active(self, kind, n):
        for k, name, at in self.faults:
            if k == kind and name == n and self.now() >= at:
                if (k, name) not in self.fault_seen:
                    self.fault_seen.add((k, name))
                    self.event(f'FAULT injected: {k} on {n}')
                return True
        return False

    def publish_poses(self):
        for n, d in self.drones.items():
            if self.fault_active('drop-pose', n):
                continue
            m = PoseStamped()
            m.header.stamp = self.stamp()
            m.header.frame_id = 'world'
            p = d.pos + self.rng.normal(0, self.pose_noise, 3)
            if self.fault_active('jump-pose', n):
                p = p + np.array([0.0, 0.8, 0.0])
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
            m.pose.orientation.w = 1.0
            self.pose_pubs[n].publish(m)

    def publish_status(self):
        fleet = None if FleetStatus is None else FleetStatus()
        if fleet is not None:
            fleet.header.stamp = self.stamp()
        for n, d in self.drones.items():
            s = Status()
            s.header.stamp = self.stamp()
            s.battery_voltage = 4.0
            s.supervisor_info = Status.SUPERVISOR_INFO_CAN_BE_ARMED | (Status.SUPERVISOR_INFO_IS_ARMED if d.armed else 0) | \
                (Status.SUPERVISOR_INFO_IS_FLYING if d.flying else 0)
            self.status_pubs[n].publish(s)
            if fleet is None:
                continue
            ds = DroneState()
            ds.name, ds.uri, ds.state = n, d.uri, DroneState.CONNECTED
            ds.flying = d.flying and not d.crashed
            ds.battery_voltage = 4.0
            fleet.drones.append(ds)
        if fleet is not None:
            self.fleet_pub.publish(fleet)

    def summary(self):
        return {
            'drones': list(self.drones),
            'closest_approach_m': None if not np.isfinite(self.min_sep) else round(self.min_sep, 3),
            'closest_pair': self.min_sep_pair,
            'collisions': self.collisions,
            'crashed': [n for n, d in self.drones.items() if d.crashed],
            'still_flying': [n for n, d in self.drones.items() if d.flying],
            'final_z_m': {n: round(float(d.pos[2]), 2) for n, d in self.drones.items()},
            'max_speed_m_s': {n: round(v, 2) for n, v in self.max_speed.items()},
            'velocity_setpoints_received': self.stream_msgs,
            'left_arena_steps': self.out_of_arena,
            'warnings': [e for e in self.events if any(w in e for w in ('IGNORED', 'WARNING', 'CUT', 'COLLISION', 'FAULT'))],
        }

    def write_summary(self):
        s = self.summary()
        print(json.dumps(s, indent=1), flush=True)
        if self.summary_file:
            Path(self.summary_file).write_text(json.dumps({**s, 'events': self.events}, indent=1))


def load_robots(path, names, spacing):
    robots = {}
    if path and Path(path).exists():
        cfg = yaml.safe_load(Path(path).read_text()) or {}
        for n, r in (cfg.get('robots') or {}).items():
            if r.get('enabled') and (not names or n in names):
                robots[n] = r.get('uri', f'radio://0/80/2M/E7E7E7E7{n[-2:]}')
    for n in names:
        robots.setdefault(n, f'radio://0/80/2M/E7E7E7E7{n[-2:]}')
    count = len(robots)
    xs = (np.arange(count) - (count - 1) / 2) * spacing
    return {n: (uri, [float(x), -0.8, 0.0]) for (n, uri), x in zip(sorted(robots.items()), xs)}


def default_crazyflies_yaml():
    try:
        from ament_index_python.packages import get_package_share_directory
        return str(Path(get_package_share_directory('crazyflie_core')) / 'config' / 'crazyflies.yaml')
    except Exception:
        pass
    try:
        from ament_index_python.packages import get_package_share_directory
        return str(Path(get_package_share_directory('crazyflie_maestro')) / 'config' / 'crazyflies.yaml')
    except Exception:
        return ''


def main(argv=None):
    argv = remove_ros_args(sys.argv if argv is None else argv)[1:]
    ap = argparse.ArgumentParser(description='Simulated fleet with the orchestrator interface, for testing without drones.')
    ap.add_argument('--crazyflies-yaml', default=default_crazyflies_yaml(),
                    help='fly the robots enabled in this file (default: crazyflie_core config, else this package\'s)')
    ap.add_argument('--names', default='', help='comma-separated drone names to add or select')
    ap.add_argument('--spacing', type=float, default=0.6, help='spacing of the ground start line, m')
    ap.add_argument('--pose-noise', type=float, default=0.003, help='pose noise standard deviation, m')
    ap.add_argument('--summary-file', default='', help='write the flight summary and events here on exit')
    ap.add_argument('--fault', action='append', default=[],
                    help='inject a fault, as kind:drone:seconds; kind is drop-pose or jump-pose')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)
    names = [n for n in args.names.split(',') if n]
    robots = load_robots(args.crazyflies_yaml, names, args.spacing)
    if not robots:
        raise SystemExit('no robots: enable some in crazyflies.yaml or pass --names')
    rclpy.init()
    faults = []
    for f in args.fault:
        kind, name, at = f.split(':')
        if kind not in ('drop-pose', 'jump-pose') or name not in robots:
            raise SystemExit(f'bad --fault {f!r}')
        faults.append((kind, name, float(at)))
    node = SimFleet(robots, args.pose_noise, not args.quiet, args.summary_file, faults)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.write_summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
