"""Run the existing single-aircraft UBF scenario with a PyBullet motion adapter."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime

import numpy as np
import pybullet as p

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SOURCE = PROJECT / "runs/single_uav_20260908/scenario.txt"
MODEL = PROJECT / "config/ubf_model.xml"


def scenario():
    """Read this supported scenario, not an incomplete general AFSIM parser."""
    text = SOURCE.read_text(encoding="utf-8")

    def match(pattern):
        found = re.search(pattern, text, re.MULTILINE)
        if not found:
            raise ValueError(f"Unsupported source scenario, missing {pattern}")
        return found.groups()

    route = list(map(float, match(r"ubf_route ([\d.-]+) ([\d.-]+) ([\d.]+) m ([\d.]+) m/sec")))
    start = list(map(float, match(r"position ([\d.]+)n ([\d.]+)w altitude ([\d.]+) m speed ([\d.]+) m/sec")))
    obstacle = list(map(float, match(r"platform obstacle WSF_PLATFORM\s+side red\s+position ([\d.]+)n ([\d.]+)w altitude ([\d.]+) m")))
    start[1] *= -1
    obstacle[1] *= -1
    header = (PROJECT / "plugin/WsfUbfProcessor.hpp").read_text(encoding="utf-8")

    def default(name):
        found = re.search(r"double " + name + r"\{([\d.]+)\}", header)
        if not found:
            raise ValueError(f"Adapter default missing: {name}")
        return float(found[1])

    return dict(
        duration_s=float(match(r"end_time ([\d.]+) sec")[0]),
        decision_dt_s=float(match(r"processor ubf WSF_UBF_PROCESSOR\s+update_interval ([\d.]+) sec")[0]),
        sample_dt_s=float(match(r"execute at_interval_of ([\d.]+) sec")[0]),
        goal=match(r"ubf_goal (\S+)")[0], task=match(r"ubf_task (\S+)")[0],
        route=route, start=start, obstacle=obstacle,
        initial_heading_deg=float(match(r"heading ([\d.]+) deg")[0]),
        collision_distance_m=float(match(r"ubf_collision_distance ([\d.]+) m")[0]),
        safe_separation_m=default("mSafeSeparation"), avoidance_turn_deg=default("mAvoidanceTurn"),
        search_target=match(r"ubf_search_target (\S+)")[0], report_target=match(r"ubf_report_target (\S+)")[0],
        scan_azimuth_deg=float(match(r"ubf_scan_azimuth ([\d.]+)")[0]),
        report_interval_s=float(match(r"ubf_report_interval ([\d.]+) sec")[0]),
        sensor_range_m=1000 * float(match(r"maximum_range ([\d.]+) km")[0]),
        physics_dt_s=1/240, mass_kg=1.0, body_radius_m=1.0, obstacle_radius_m=1.0,
        gravity_mps2=9.80665, acceleration_limit_mps2=9.80665, velocity_response_s=0.5,
    )


def local_position(lla, origin):
    # ponytail: local WGS84 tangent approximation; use full geodesy for long routes.
    lat = math.radians(origin[0])
    a, e2 = 6378137.0, 6.69437999014e-3
    n = a / math.sqrt(1 - e2 * math.sin(lat)**2)
    m = a * (1-e2) / (1-e2 * math.sin(lat)**2)**1.5
    return np.array([math.radians(lla[1]-origin[1]) * (n+origin[2]) * math.cos(lat),
                     math.radians(lla[0]-origin[0]) * (m+origin[2]), lla[2]], dtype=float)


class Core:
    def __init__(self, model=MODEL, mode=None, q_directory=None, seed=1):
        exe = HERE / "build/ubf_bridge.exe"
        sources = [HERE / "bridge.cpp", PROJECT / "src/ubf_core.cpp", PROJECT / "src/ubf_core.hpp", HERE / "build_bridge.cmd"]
        if not exe.exists() or any(f.stat().st_mtime > exe.stat().st_mtime for f in sources):
            subprocess.run(["cmd.exe", "/c", str(HERE / "build_bridge.cmd")], check=True, cwd=HERE)
        command = [str(exe), str(model)]
        if mode is not None:
            command.extend([mode, str(q_directory), str(seed)])
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def tick(self, t, cfg, flags, values, events=(), feedback=()):
        root = ET.Element("tick", time=str(t), agent="uav-1", task=cfg["task"], goal=cfg["goal"])
        for name, items in (("flag", flags), ("value", values),
                            ("attribute", {"search_target": cfg["search_target"], "report_target": cfg["report_target"]})):
            for key, value in items.items():
                ET.SubElement(root, name, key=key, value=str(int(value) if isinstance(value, bool) else value))
        for value in ("waypoint", "safe-hold", "sensor", "communication"):
            ET.SubElement(root, "capability", value=value)
        for value in events:
            ET.SubElement(root, "event", value=value)
        for item in feedback:
            ET.SubElement(root, "feedback", id=item["id"], accepted=str(int(item["accepted"])), detail=item["detail"])
        return self.exchange(root)

    def exchange(self, root):
        self.process.stdin.write(ET.tostring(root, encoding="unicode") + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"UBF bridge terminated: {self.process.poll()}")
        result = ET.fromstring(line)
        if result.tag == "error":
            raise RuntimeError(result.text)
        actions = [dict(node.attrib, parameters={v.attrib["key"]: float(v.attrib["value"]) for v in node})
                   for node in result.findall("action")]
        return actions, result.findtext("trace")

    def close(self):
        self.process.stdin.close()
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise RuntimeError("UBF bridge did not stop")
        finally:
            self.process.stdout.close()
        if code:
            raise RuntimeError(f"UBF bridge exit code {code}")


def heading(velocity, fallback):
    return math.degrees(math.atan2(velocity[0], velocity[1])) % 360 if np.linalg.norm(velocity[:2]) > 1e-9 else fallback


def avoidance(position, velocity, obstacle, cfg):
    """Port the existing NearestThreat heading search; latch at threat entry."""
    relative = obstacle - position
    current = heading(velocity, cfg["initial_heading_deg"])
    bearing = math.degrees(math.atan2(relative[0], relative[1]))
    preferred = -1 if (bearing-current+540) % 360 - 180 > 0 else 1
    best_heading, best_separation = current, -1.0
    for turn in np.arange(cfg["avoidance_turn_deg"], 180.000001, cfg["avoidance_turn_deg"]):
        at_turn = []
        for sign in (preferred, -preferred):
            candidate = (current + sign*turn) % 360
            angle = math.radians(candidate)
            relative_velocity = -cfg["route"][3] * np.array([math.sin(angle), math.cos(angle), 0.0])
            tcpa = max(0.0, -float(relative @ relative_velocity) / float(relative_velocity @ relative_velocity))
            at_turn.append((float(np.linalg.norm(relative + tcpa*relative_velocity)), candidate))
        separation, candidate = max(at_turn, key=lambda pair: pair[0])
        if separation > best_separation:
            best_heading, best_separation = candidate, separation
        if separation >= cfg["safe_separation_m"]:
            break
    return best_heading, best_separation


def state_values(cfg, avoid_heading):
    return dict(route_latitude=cfg["route"][0], route_longitude=cfg["route"][1],
                desired_altitude=cfg["route"][2], desired_speed=cfg["route"][3],
                avoid_heading=avoid_heading, scan_azimuth=cfg["scan_azimuth_deg"], report_interval=cfg["report_interval_s"])


def execute(action, t, body, position, cfg, records):
    kind, params = action["type"], action["parameters"]
    if t > float(action["valid_until"]):
        return False, "expired-at-dispatch"
    if kind in {"GO_TO_WAYPOINT", "AVOID_COLLISION", "HOLD_SAFE"}:
        return True, "pybullet-motion-command-accepted"
    if kind == "SCAN_AREA":
        velocity = np.array(p.getBaseVelocity(body)[0])
        angle = math.radians(heading(velocity, cfg["initial_heading_deg"]) + params["azimuth"])
        direction = np.array([math.sin(angle), math.cos(angle), 0.0])
        start = position + direction * (cfg["body_radius_m"]+0.1)
        hit = p.rayTest(start.tolist(), (position+direction*cfg["sensor_range_m"]).tolist())[0]
        records.append(dict(time=t, type="single_ray_scan", hit_body=hit[0], hit_fraction=hit[2]))
        return True, "pybullet-single-ray-scan-executed"
    if kind == "REPORT_STATUS":
        records.append(dict(time=t, type="local_status_report", target=action["target"], position_m=position.tolist()))
        return True, "local-report-recorded"
    return False, "unsupported-standard-action"


def force_step(body, command, position, velocity, cfg):
    params = command["parameters"]
    if command["type"] == "GO_TO_WAYPOINT":
        target = local_position([params["latitude"], params["longitude"], params["altitude"]], cfg["start"])
        delta = target-position
        desired_heading = math.atan2(delta[0], delta[1])
    else:
        desired_heading = math.radians(params.get("heading", heading(velocity, cfg["initial_heading_deg"])))
    desired_velocity = np.array([params["speed"]*math.sin(desired_heading), params["speed"]*math.cos(desired_heading),
                                 (params["altitude"]-position[2])/cfg["velocity_response_s"]])
    acceleration = (desired_velocity-velocity)/cfg["velocity_response_s"]
    norm = np.linalg.norm(acceleration)
    if norm > cfg["acceleration_limit_mps2"]:
        acceleration *= cfg["acceleration_limit_mps2"]/norm
    # Controller saturation is a physical actuator limit; XML parameters are never clamped.
    force = cfg["mass_kg"] * (acceleration + [0, 0, cfg["gravity_mps2"]])
    p.applyExternalForce(body, -1, force.tolist(), position.tolist(), p.WORLD_FRAME)
    p.stepSimulation()


def plot(rows, cfg, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    # Contract: show actual path and measured separation for one deterministic run.
    obstacle = local_position(cfg["obstacle"], cfg["start"])
    x, y, t, distance = ([r[key] for r in rows] for key in ("east_m", "north_m", "time_s", "separation_m"))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), layout="constrained")
    axes[0].plot(x, y, color="#33658a", lw=2, label="PyBullet trajectory")
    axes[0].scatter([x[0], x[-1]], [y[0], y[-1]], c=["#579675", "#33658a"], zorder=3)
    axes[0].scatter(*obstacle[:2], marker="x", c="#c87652", s=55, label="Obstacle centre")
    axes[0].plot([0, obstacle[0]+50], [0, 0], ":", color="0.65", label="Initial route direction")
    axes[0].set(xlabel="East (m)", ylabel="North (m)", title="a  Actual motion", aspect="equal")
    axes[0].annotate("Start", (x[0], y[0]), xytext=(0, -15), textcoords="offset points", fontsize=8)
    axes[0].annotate(f"{t[-1]:g} s", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8)
    axes[0].annotate("Obstacle", obstacle[:2], xytext=(-15, 12), textcoords="offset points", fontsize=8)
    axes[1].plot(t, distance, color="#33658a", lw=2)
    axes[1].axhline(cfg["collision_distance_m"], ls="--", color="#c87652", label="Warning distance")
    axes[1].axhline(cfg["safe_separation_m"], ls=":", color="0.5", label="Planner CPA threshold")
    axes[1].set(xlabel="Time (s)", ylabel="Centre distance (m)", title="b  Measured obstacle separation")
    axes[1].legend(fontsize=8)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"trajectory.{suffix}", dpi=200)
    plt.close(fig)


def run(output, gui=False, duration=None):
    cfg = scenario()
    if duration is not None:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        cfg["duration_s"] = duration
    steps, decision_steps, sample_steps = [round(cfg[k]/cfg["physics_dt_s"]) for k in ("duration_s", "decision_dt_s", "sample_dt_s")]
    for k, count in zip(("duration_s", "decision_dt_s", "sample_dt_s"), (steps, decision_steps, sample_steps)):
        if count <= 0 or not math.isclose(count*cfg["physics_dt_s"], cfg[k], abs_tol=1e-9):
            raise ValueError(f"{k} must be an integer multiple of the physics step")
    output.mkdir(parents=True, exist_ok=False)
    for source in (SOURCE, MODEL):
        shutil.copy2(source, output/source.name)
    snapshot = output / "source"
    snapshot.mkdir()
    for source in (HERE/"run.py", HERE/"bridge.cpp", HERE/"build_bridge.cmd", HERE/"verify.py",
                   PROJECT/"src/ubf_core.cpp", PROJECT/"src/ubf_core.hpp"):
        shutil.copy2(source, snapshot/source.name)
    (output / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    core = Core(output / MODEL.name)
    client = p.connect(p.GUI if gui else p.DIRECT)
    if client < 0:
        core.close()
        raise RuntimeError("PyBullet connection failed")
    rows, decisions, records, feedback = [], [], [], []
    failures = 0
    contact_steps = 0
    min_distance = float("inf")
    min_time = None
    previous_threat = False
    active_heading = cfg["initial_heading_deg"]
    command = None
    started = time.perf_counter()
    try:
        p.setRealTimeSimulation(0)
        p.setTimeStep(cfg["physics_dt_s"])
        p.setGravity(0, 0, -cfg["gravity_mps2"])
        body_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=cfg["body_radius_m"])
        body_visual = p.createVisualShape(p.GEOM_SPHERE, radius=cfg["body_radius_m"], rgbaColor=[0.2, 0.4, 0.7, 1])
        body = p.createMultiBody(cfg["mass_kg"], body_shape, body_visual, [0, 0, cfg["start"][2]])
        obstacle_position = local_position(cfg["obstacle"], cfg["start"])
        obstacle_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=cfg["obstacle_radius_m"])
        obstacle_visual = p.createVisualShape(p.GEOM_SPHERE, radius=cfg["obstacle_radius_m"], rgbaColor=[0.8, 0.4, 0.2, 1])
        obstacle = p.createMultiBody(0, obstacle_shape, obstacle_visual, obstacle_position.tolist())
        p.changeDynamics(body, -1, linearDamping=0, angularDamping=0)
        angle = math.radians(cfg["initial_heading_deg"])
        # Initial condition only. Every subsequent state comes from stepSimulation.
        p.resetBaseVelocity(body, [cfg["start"][3]*math.sin(angle), cfg["start"][3]*math.cos(angle), 0])
        if gui:
            p.resetDebugVisualizerCamera(650, 0, -80, [230, -100, cfg["start"][2]])
        for step in range(steps+1):
            t = step*cfg["physics_dt_s"]
            position = np.array(p.getBasePositionAndOrientation(body)[0])
            velocity = np.array(p.getBaseVelocity(body)[0])
            obstacle_position = np.array(p.getBasePositionAndOrientation(obstacle)[0])
            if not np.isfinite(np.r_[position, velocity]).all():
                raise RuntimeError("Nonfinite physical state")
            distance = float(np.linalg.norm(obstacle_position-position))
            if distance < min_distance:
                min_distance, min_time = distance, t
            contacts = len(p.getContactPoints(body, obstacle))
            contact_steps += int(contacts > 0)
            if step % decision_steps == 0 and step < steps:
                threat = distance <= cfg["collision_distance_m"]
                events = []
                if threat and not previous_threat:
                    active_heading, cpa = avoidance(position, velocity, obstacle_position, cfg)
                    records.append(dict(time=t, type="collision_warning", distance_m=distance, heading_deg=active_heading, predicted_cpa_m=cpa))
                if threat != previous_threat:
                    events = ["COLLISION_WARNING" if threat else "COLLISION_CLEAR"]
                previous_threat = threat
                flags = dict(collision_threat=threat, route_available=True, in_search_area=True,
                             sensor_available=True, communication_available=True)
                values = state_values(cfg, active_heading)
                actions, trace = core.tick(t, cfg, flags, values, events, feedback)
                feedback = []
                for action in actions:
                    accepted, detail = execute(action, t, body, position, cfg, records)
                    feedback.append(dict(id=action["id"], accepted=accepted, detail=detail))
                    failures += int(not accepted)
                    if accepted and action["type"] in {"GO_TO_WAYPOINT", "AVOID_COLLISION", "HOLD_SAFE"}:
                        command = action
                decisions.append(dict(time_s=t, position_m=position.tolist(), velocity_mps=velocity.tolist(),
                                      flags=flags, values=values, events=events, selected=actions, feedback=feedback, trace=trace))
            if step % sample_steps == 0 or step == steps:
                rows.append(dict(time_s=t, east_m=position[0], north_m=position[1], altitude_m=position[2],
                                 vx_mps=velocity[0], vy_mps=velocity[1], vz_mps=velocity[2], speed_mps=float(np.linalg.norm(velocity)),
                                 heading_deg=heading(velocity, cfg["initial_heading_deg"]), separation_m=distance,
                                 mobility_behavior=command["behavior"] if command else "NONE", contacts=contacts))
            if step == steps:
                break
            if command is None:
                raise RuntimeError("No accepted motion command")
            force_step(body, command, position, velocity, cfg)
            if gui:
                time.sleep(cfg["physics_dt_s"])
    finally:
        p.disconnect(client)
        core.close()
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name, items in (("decisions.jsonl", decisions), ("adapter_events.jsonl", records)):
        (output/name).write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in items), encoding="utf-8")
    selected = sorted({a["behavior"] for d in decisions for a in d["selected"]})
    model_root = ET.parse(MODEL).getroot()
    summary = dict(engine="PyBullet", engine_version=importlib.metadata.version("pybullet"), mode="GUI" if gui else "DIRECT",
                   decision_core="unchanged C++ ubf::Controller + current ubf_model.xml", learning_enabled=False,
                   simulated_duration_s=cfg["duration_s"], wall_time_s=time.perf_counter()-started,
                   physics_steps=steps, samples=len(rows), decisions=len(decisions), minimum_separation_m=min_distance,
                   minimum_time_s=min_time, final_separation_m=rows[-1]["separation_m"], contact_steps=contact_steps,
                   execution_failures=failures, selected_behaviors=selected,
                   model_leaf_behaviors=len(model_root.findall(".//leaf")), exercised_leaf_behaviors=len(selected),
                   collision_cleared=any("COLLISION_CLEAR" in d["events"] for d in decisions),
                   final_mobility_behavior=rows[-1]["mobility_behavior"],
                   final_route_distance_m=float(np.linalg.norm(local_position(cfg["route"], cfg["start"])-position)),
                   limitations=["1 kg force-controlled spherical flight surrogate; no rotor or aerodynamic model",
                                "Global simulation truth supplies obstacle state; local tangent coordinates",
                                "Sensor is a single PyBullet ray; communication is a local report sink",
                                "One deterministic scenario; only selected behaviors exercised; no Q training",
                                "t=0 decision scheduling; final executor feedback is logged but has no subsequent decision tick"])
    inputs = [PROJECT/"src/ubf_core.cpp", PROJECT/"src/ubf_core.hpp", MODEL, SOURCE,
              PROJECT/"plugin/WsfUbfProcessor.cpp", PROJECT/"plugin/WsfUbfProcessor.hpp",
              HERE/"run.py", HERE/"bridge.cpp", HERE/"build_bridge.cmd", HERE/"build/ubf_bridge.exe"]
    summary["source_sha256"] = {str(f.relative_to(PROJECT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows, cfg, output)
    print(json.dumps(dict(output=str(output), **summary), ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / ("pybullet_"+datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--duration", type=float, help="Explicitly override original 12 second duration")
    parser.add_argument("--gui", action="store_true", help="Show PyBullet and run at approximately real time")
    args = parser.parse_args()
    run(args.output.resolve(), args.gui, args.duration)
