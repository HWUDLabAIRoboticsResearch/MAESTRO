import math
import signal
import threading
import time
from threading import Event

import rclpy

FLIGHT_HEIGHT = 0.5
MIN_SEPARATION = 0.2
STOP_WORDS = {'land', 'stop', 'quit', 'exit', ''}
MISSION_TOPIC = '/llm_mission/active'
MISSION_HEARTBEAT_S = 1.0

_shutdown = Event()
_spin_stop = Event()
current_positions = {}
_LOG_LOCK = threading.Lock()


def tprint(msg):
    with _LOG_LOCK:
        print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


class CollisionRisk(Exception):
    pass


class Abandoned(Exception):
    pass


class TimedOut(Exception):
    pass


def call_with_heartbeat(fn, *args, heartbeat_s=5.0, poll_s=0.2, max_wait_s=120.0, **kwargs):
    result = {}

    def _run():
        try:
            result['value'] = fn(*args, **kwargs)
        except BaseException as e:
            result['error'] = e

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    elapsed = 0.0
    next_heartbeat = heartbeat_s
    while th.is_alive():
        if _shutdown.is_set():
            tprint('  Shutdown requested; abandoning this request.')
            raise Abandoned()
        if elapsed >= max_wait_s:
            tprint(f'  No response after {max_wait_s:.0f}s; giving up on this request.')
            raise TimedOut(f'no response after {max_wait_s:.0f}s')
        th.join(timeout=poll_s)
        elapsed += poll_s
        if elapsed >= next_heartbeat:
            tprint(f'  ...still planning ({elapsed:.0f}s)')
            next_heartbeat += heartbeat_s
    if 'error' in result:
        raise result['error']
    return result['value']


def check_against_flying_drones(name, pos, min_separation=MIN_SEPARATION):
    x1, y1, _ = pos
    for other_name, other_pos in current_positions.items():
        x2, y2, _ = other_pos
        dist = math.hypot(x1 - x2, y1 - y2)
        if dist < min_separation:
            raise CollisionRisk(
                f'{name} ended up {dist:.2f} m from already-flying {other_name} '
                f'(need >= {min_separation} m)')


def _wait_for_pose(cf, timeout_s=3.0):
    deadline = time.time() + timeout_s
    while not cf.poseStamped and time.time() < deadline:
        time.sleep(0.05)
    return tuple(cf.get_position()) if cf.poseStamped else None


def adopt_airborne(name, cf):
    pos = _wait_for_pose(cf)
    if pos is None:
        raise CollisionRisk(f'{name} is flying but reports no position; cannot plan around it')
    check_against_flying_drones(name, pos)
    current_positions[name] = pos
    tprint(f'[{name}] Already flying; taking over at ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}).')


def ground_spot_clear(name, cf):
    pos = _wait_for_pose(cf)
    if pos is None:
        tprint(f'[{name}] No position yet; not taking it off.')
        return False
    try:
        check_against_flying_drones(name, pos)
    except CollisionRisk as e:
        tprint(f'[{name}] Not taking off: {e}')
        return False
    return True


def take_off_and_hold(name, cf):
    tprint(f'[{name}] Arming...')
    cf.arm(True)
    time.sleep(1.0)
    tprint(f'[{name}] Taking off to {FLIGHT_HEIGHT:.1f} m...')
    cf.takeoff(FLIGHT_HEIGHT, 3.0)
    time.sleep(3.5)
    actual = tuple(cf.get_position())
    check_against_flying_drones(name, actual)
    current_positions[name] = actual
    tprint(f'[{name}] Airborne and clear at ({actual[0]:.2f}, {actual[1]:.2f}, {actual[2]:.2f}).')


def land(name, cf):
    tprint(f'[{name}] Landing...')
    cf.land(0.0, 3.0)
    time.sleep(3.5)
    cf.arm(False)
    tprint(f'[{name}] Disarmed.')


def _shutdown_handler(sig, frame):
    if _shutdown.is_set():
        return
    tprint(f'Signal {sig} received; landing all drones...')
    _shutdown.set()
    raise KeyboardInterrupt()


def _spin_loop(node):
    while not _spin_stop.is_set():
        rclpy.spin_once(node, timeout_sec=0.1)


def install_signal_handlers():
    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)
