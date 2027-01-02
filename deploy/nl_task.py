from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import numpy as np

from deploy.runner import Fleet, load_fleet_file
from deploy.task import FIG8_LENGTH, FIG8_SPACING, FIG8_SPEED, FIG8_WIDTH, KINDS, MIN_SPACING, MIN_XY_SPACING, TaskError, inner_box, resolve
from tasks.targets import TARGET_MARGIN

SHAPES = ("circle", "line", "grid", "triangle", "v")

NUM = {"type": "number"}
SCHEMA = {
    "type": "object",
    "required": ["kind", "explanation"],
    "properties": {
        "explanation": {"type": "string"},
        "kind": {"type": "string", "enum": list(KINDS)},
        "speed": NUM,
        "shape": {"type": "object", "required": ["name", "center_x", "center_y", "z", "size"],
                  "properties": {"name": {"type": "string", "enum": list(SHAPES)}, "center_x": NUM, "center_y": NUM,
                                 "z": NUM, "size": NUM, "rotation_deg": NUM}},
        "points": {"type": "array", "items": {"type": "object", "required": ["x", "y", "z"],
                                              "properties": {"x": NUM, "y": NUM, "z": NUM}}},
        "goals": {"type": "array", "items": {"type": "object", "required": ["drone", "x", "y", "z"],
                                             "properties": {"drone": {"type": "string"}, "x": NUM, "y": NUM, "z": NUM}}},
        "figure8": {"type": "object", "required": ["center_x", "center_y", "z", "width", "length", "speed"],
                    "properties": {"center_x": NUM, "center_y": NUM, "z": NUM, "width": NUM, "length": NUM,
                                   "rotation_deg": NUM, "speed": NUM}},
    },
}


def shape_points(name: str, n: int, cx: float, cy: float, z: float, size: float, rotation_deg: float = 0.0) -> np.ndarray:
    if name == "circle":
        a = 2 * np.pi * np.arange(n) / n
        xy = size * np.column_stack([np.cos(a), np.sin(a)])
    elif name == "line":
        xy = np.column_stack([np.linspace(-size / 2, size / 2, n), np.zeros(n)]) if n > 1 else np.zeros((1, 2))
    elif name == "grid":
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        idx = np.arange(n)
        xy = size * np.column_stack([idx % cols - (cols - 1) / 2, idx // cols - (rows - 1) / 2])
    elif name == "triangle":
        corners = size / np.sqrt(3) * np.array([[np.cos(a), np.sin(a)] for a in np.pi / 2 + 2 * np.pi * np.arange(3) / 3])
        per = np.linspace(0, 3, n, endpoint=False)
        seg, frac = per.astype(int), (per % 1)[:, None]
        xy = corners[seg] + frac * (corners[(seg + 1) % 3] - corners[seg])
    elif name == "v":
        k = np.arange(n) - (n - 1) / 2
        xy = np.column_stack([k * size / max(n - 1, 1), -np.abs(k) * size / max(n - 1, 1)])
        xy[:, 1] -= xy[:, 1].mean()
    else:
        raise TaskError(f"unknown shape {name!r}; use one of {', '.join(SHAPES)}")
    r = np.deg2rad(rotation_deg)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    xy = xy @ rot.T + [cx, cy]
    return np.column_stack([xy, np.full(n, z)])


def to_task(ans: dict, fleet: Fleet) -> dict:
    kind = ans.get("kind")
    task = {"kind": kind}
    if ans.get("speed") is not None:
        task["speed"] = float(ans["speed"])
    n = len(fleet.names)
    if kind == "formation":
        if ans.get("shape"):
            s = ans["shape"]
            pts = shape_points(s["name"], n, float(s["center_x"]), float(s["center_y"]), float(s["z"]),
                               float(s["size"]), float(s.get("rotation_deg") or 0.0))
            task["shape"] = s
        else:
            pts = np.array([[p["x"], p["y"], p["z"]] for p in ans.get("points") or []], dtype=float)
        task["points"] = np.round(pts, 3).tolist()
    elif kind == "goto":
        task["goals"] = {g["drone"]: [float(g["x"]), float(g["y"]), float(g["z"])] for g in ans.get("goals") or []}
    elif kind == "figure8":
        f = ans.get("figure8") or {}
        task["figure8"] = {"center": [f.get("center_x"), f.get("center_y")], "z": f.get("z"), "width": f.get("width"),
                           "length": f.get("length"), "rotation": np.deg2rad(float(f.get("rotation_deg") or 0.0)),
                           "speed": f.get("speed")}
    return task


def build_prompt(instruction: str, fleet: Fleet, pos: np.ndarray, prompt: int = 2) -> str:
    lo, hi = inner_box()
    drones = []
    for d, p in zip(fleet.describe(), pos):
        blo, bhi = np.array(d["box_lo"]) + TARGET_MARGIN, np.array(d["box_hi"]) - TARGET_MARGIN
        drones.append(f"- {d['name']} ({d['profile']}): top speed {d['max_speed']:.2f} m/s, allowed x {blo[0]:.2f}..{bhi[0]:.2f}, "
                      f"y {blo[1]:.2f}..{bhi[1]:.2f}, z {blo[2]:.2f}..{bhi[2]:.2f}; now at "
                      f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
    return f"""You plan tasks for a swarm of {len(fleet.names)} Crazyflie drones flown by a trained policy. Turn the operator's instruction into one task.

Flight area (metres, (0, 0) is the centre of the room, z is height): x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}.

Drones, each with its own limits:
{chr(10).join(drones)}

Task kinds:
- hover: every drone holds where it is. Use it for "stop", "wait", "hold".
- formation: the drones fly to a set of points, and the system chooses which drone takes which point. Give a shape (one of {', '.join(SHAPES)}, with centre, height z and size in metres: the radius for a circle, the length for a line or v, the spacing for a grid, the side for a triangle) or give exactly {len(fleet.names)} points.
- goto: each named drone flies to its own point. Use it when the instruction says which drone goes where, or asks drones to swap places. Give a goal for every drone.
- figure8: all drones fly around one figure 8, spaced along it. Give its centre, height z, width (across x, {FIG8_WIDTH[0]}-{FIG8_WIDTH[1]} m), length (along y, {FIG8_LENGTH[0]}-{FIG8_LENGTH[1]} m), rotation in degrees and speed ({FIG8_SPEED[0]}-{FIG8_SPEED[1]} m/s: about 0.2 is slow, 0.35 normal, 0.5 fast).

Rules:
- Every point must be inside the allowed space of the drone that flies to it.
- Keep every pair of targets at least {MIN_SPACING:.2f} m apart, and at least {MIN_XY_SPACING:.2f} m apart horizontally: never stack drones above each other, because of downwash.
- A figure 8 must fit inside the flight area, and drones on it must stay at least {FIG8_SPACING:.2f} m apart.
- speed is an optional fraction of each drone's top speed, between 0.05 and 1. Use it when the operator asks to go slowly or carefully.
{EXTRA_RULES if prompt >= 2 else ""}- In explanation, say briefly what you chose and why.

Instruction: {instruction}"""


SCHEMA_V2 = {**SCHEMA, "required": ["kind", "speed", "explanation"]}
EXTRA_RULES = """- Always give speed: 1 for normal flight, 0.4 when the operator says slowly, carefully, gently or safely, and 0.25 for very slowly.
- For goto, list a goal for every drone, with drones that do not move given their current position.
- If the instruction asks for something outside the rules, such as a height above the ceiling, use the nearest allowed value and say so in explanation.
"""


def ask_ollama(model: str, prompt: str, url: str, temperature: float = 0.2, think: str | None = "low",
               schema: dict = SCHEMA) -> tuple[dict, dict]:
    payload = {"model": model, "stream": False, "format": schema, "messages": [{"role": "user", "content": prompt}],
               "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 4000}}
    if think is not None:
        payload["think"] = think
    req = urllib.request.Request(f"{url}/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read().decode())
    if "error" in out:
        raise RuntimeError(out["error"])
    return json.loads(out["message"]["content"]), {"tokens": out.get("eval_count")}


def ask_gemini(model: str, prompt: str, schema: dict = SCHEMA) -> tuple[dict, dict]:
    from google import genai
    from google.genai import types
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY")
    if not key:
        raise RuntimeError("set GEMINI_API_KEY or API_KEY for Gemini")
    client = genai.Client(api_key=key)
    resp = client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
        response_mime_type="application/json", response_json_schema=schema, temperature=0.2))
    return json.loads(resp.text), {}


def ask(llm: str, prompt: str, schema: dict = SCHEMA) -> tuple[dict, dict]:
    backend, _, model = llm.partition("/")
    if backend == "ollama":
        return ask_ollama(model, prompt, os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
                          think="low" if model.startswith("gpt-oss") else None, schema=schema)
    if backend == "gemini":
        return ask_gemini(model, prompt, schema)
    raise ValueError("llm must look like ollama/<model> or gemini/<model>")


def plan_task(instruction: str, fleet: Fleet, pos: np.ndarray, llm: str = "ollama/gpt-oss:20b",
              attempts: int = 3, prompt_version: int = 2) -> tuple[dict, list[dict]]:
    pos = np.asarray(pos, dtype=float)
    prompt = build_prompt(instruction, fleet, pos, prompt_version)
    log = []
    for attempt in range(attempts):
        t0 = time.time()
        try:
            ans, meta = ask(llm, prompt, SCHEMA_V2 if prompt_version >= 2 else SCHEMA)
        except Exception as e:
            log.append({"attempt": attempt + 1, "error": f"LLM call failed: {e}"})
            continue
        entry = {"attempt": attempt + 1, "answer": ans, "seconds": round(time.time() - t0, 1), **meta}
        try:
            task = to_task(ans, fleet)
            resolve(task, fleet.names, pos, fleet.max_speed, fleet.box_lo, fleet.box_hi)
        except (TaskError, KeyError, TypeError, ValueError) as e:
            entry["error"] = str(e)
            log.append(entry)
            prompt += (f"\n\nYour previous answer was rejected: {e}\nPrevious answer: {json.dumps(ans)}\n"
                       "Fix it and answer again.")
            continue
        task["explanation"] = ans.get("explanation", "")
        log.append(entry)
        return task, log
    raise TaskError(f"no valid task after {attempts} attempts: " + "; ".join(e.get("error", "") for e in log))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instruction")
    ap.add_argument("--fleet", help="fleet yaml; default 3 standard drones")
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--llm", default="ollama/gpt-oss:20b")
    args = ap.parse_args()
    from deploy.sim_check import parking_grid
    from pathlib import Path
    if args.fleet:
        p = Path(args.fleet)
        assignment = load_fleet_file(p if p.exists() else Path("robots/fleets") / f"{args.fleet}.yaml")
    else:
        assignment = {f"cf{i}": "standard" for i in range(args.drones)}
    fleet = Fleet.from_profiles(assignment)
    pos = np.clip(parking_grid(len(fleet.names)) if len(fleet.names) <= 8 else
                  np.column_stack([np.linspace(-0.8, 0.8, len(fleet.names)), np.full(len(fleet.names), -0.9), np.full(len(fleet.names), 0.5)]),
                  fleet.box_lo + 0.15, fleet.box_hi - 0.15)
    task, log = plan_task(args.instruction, fleet, pos, args.llm)
    print(json.dumps({"task": task, "attempts": log}, indent=1))


if __name__ == "__main__":
    main()
