"""20-aircraft grouped rescue-beacon search: rules versus frozen UBF Q-learning."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

from run import Core, HERE, MODEL, PROJECT

CONFIG = dict(agents=20, groups=4, agents_per_group=5, targets=3,
              width_m=800.0, height_m=500.0, grid_m=20.0, sensor_footprint_m=28.0,
              speed_mps=20.0, altitude_m=40.0, altitude_spacing_m=3.0,
              mass_kg=1.0, radius_m=0.6, gravity_mps2=9.80665, acceleration_mps2=9.80665,
              response_s=0.6, physics_dt_s=1/30, sensing_dt_s=0.5, decision_dt_s=2.0,
              search_timeout_s=80.0, return_timeout_s=80.0, arrival_radius_m=3.0,
              train_episodes=60, evaluation_pairs=20, representative_seed=10000,
              alpha=0.2, gamma=0.9, epsilon_train=0.2, epsilon_eval=0.0, q_weight=0.25,
              reward_new_cell=0.15, reward_distance_m=-0.01, reward_second=-0.05,
              reward_discovery=4.0, reward_all_found=2.0)
OPTIONS = ("FOLLOW_ROUTE", "SEARCH_NEAREST", "SEARCH_GAIN")
DEGREE_M = 111320.0


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_model(path):
    """Keep the live model and add two equally ranked search-route alternatives."""
    root = ET.parse(MODEL).getroot()
    mobility = root.find("./behaviors/composite[@id='MOBILITY_BEHAVIORS']")
    follow = mobility.find("leaf[@id='FOLLOW_ROUTE']")
    for when in list(follow):
        follow.remove(when)
    ET.SubElement(follow, "when", source="flag", key="search_active", value="true")
    actions = root.find("actions")
    base = actions.find("action[@id='FOLLOW_ROUTE']")
    for option, suffix, order in (("SEARCH_NEAREST", "nearest", 23), ("SEARCH_GAIN", "gain", 24)):
        leaf = deepcopy(follow)
        leaf.set("id", option)
        leaf.set("template", option)
        leaf.set("intent", "search-observed-map-"+suffix)
        mobility.append(leaf)
        action = deepcopy(base)
        action.set("id", option)
        action.set("order", str(order))
        for parameter in action.findall("parameter"):
            if parameter.attrib["source"].startswith("route_"):
                parameter.set("source", suffix+"_"+parameter.attrib["name"])
        actions.append(action)
        for source in ("AVOID_COLLISION", "RETURN_HOME", "SWITCH_SAFE_MODE"):
            ET.SubElement(root.find("behavior-relations"), "relation", type="PREEMPTS", **{"from": source, "to": option, "resource": "MOBILITY"})
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def environment(seed, cfg):
    rng = np.random.default_rng(seed)
    width = cfg["width_m"]/cfg["groups"]
    homes = np.array([[width*(i//5)+(i%5+0.5)*width/5, 15.0,
                       cfg["altitude_m"]+(i%5)*cfg["altitude_spacing_m"]] for i in range(20)])
    target_groups = rng.choice(4, 3, replace=False)
    targets = np.array([[g*width+rng.uniform(20, width-20), rng.uniform(80, cfg["height_m"]-30), 1.0]
                        for g in target_groups])
    return homes, targets


def grids(cfg):
    width = cfg["width_m"]/cfg["groups"]
    return [np.array([(x, y) for y in np.arange(cfg["grid_m"]/2, cfg["height_m"], cfg["grid_m"])
                      for x in np.arange(g*width+cfg["grid_m"]/2, (g+1)*width, cfg["grid_m"])]) for g in range(4)]


def candidate_routes(i, position, covered, grid, goals, homes, cfg):
    """Uses observed coverage and peer reservations only; no target coordinates."""
    group, local = divmod(i, 5)
    width = cfg["width_m"]/4
    remaining = grid[~covered]
    if not len(remaining):
        return np.repeat(homes[i:i+1, :2], 3, axis=0), [0, 0, 0]
    lane = remaining[np.abs(remaining[:, 0]-homes[i, 0]) < width/10]
    if len(lane):
        row = lane[:, 1].min()
        sweep = np.array([homes[i, 0], min(cfg["height_m"]-10, max(row, position[1])+60)])
    else:
        sweep = remaining[np.argmin(np.linalg.norm(remaining-position[:2], axis=1))]
    peers = goals[group*5:(group+1)*5]
    peer_mask = np.arange(5) != local
    free = remaining[np.all(np.linalg.norm(remaining[:, None, :]-peers[None, peer_mask, :], axis=2) > 25, axis=1)]
    if not len(free):
        free = remaining
    distances = np.linalg.norm(free-position[:2], axis=1)
    nearest = free[np.argmin(distances)]
    vector = nearest-position[:2]
    # Continue through the nearest cell so the waypoint does not force a premature stop.
    nearest = position[:2]+vector/max(np.linalg.norm(vector), 1e-9)*60
    nearest = np.clip(nearest, [group*width+5, 5], [(group+1)*width-5, cfg["height_m"]-5])
    local_points = free[(distances >= 25) & (distances <= 100)]
    if not len(local_points):
        local_points = free[np.argsort(distances)[:15]]
    # Greedy information candidate uses a map footprint proxy, never hidden beacon positions.
    gains = (np.linalg.norm(local_points[:, None, :]-remaining[None, :, :], axis=2) <= cfg["sensor_footprint_m"]).sum(axis=1)
    gain = local_points[np.argmax(gains/(1+np.linalg.norm(local_points-position[:2], axis=1)/60))]
    choices = np.array([sweep, nearest, gain])
    expected = []
    for target in choices:
        delta = target-position[:2]
        endpoint = position[:2]+delta*min(1, cfg["speed_mps"]*cfg["decision_dt_s"]/max(np.linalg.norm(delta), 1e-9))
        probes = position[:2]+np.linspace(0.25, 1, 4)[:, None]*(endpoint-position[:2])
        expected.append(int(np.any(np.linalg.norm(remaining[:, None, :]-probes[None, :, :], axis=2) <= cfg["sensor_footprint_m"], axis=1).sum()))
    return choices, expected


def request(core, i, t, stage, choices, expected, coverage, found, homes, feedback, cfg):
    state = f"SEARCH_C{min(2, int(coverage*3))}_N{int(expected[1]>expected[0]+1)}_G{int(expected[2]>expected[0]+1)}_F{found}"
    root = ET.Element("tick", time=str(t), agent=f"uav-{i:02d}", task=state if stage == "search" else stage.upper(), goal="FIND_THREE_RESCUE_BEACONS")
    flags = dict(search_active=stage == "search", return_home_required=stage == "return")
    for key, value in flags.items():
        ET.SubElement(root, "flag", key=key, value=str(int(value)))
    values = dict(desired_altitude=homes[i, 2], desired_speed=cfg["speed_mps"],
                  home_latitude=homes[i, 1]/DEGREE_M, home_longitude=homes[i, 0]/DEGREE_M,
                  home_altitude=homes[i, 2], return_speed=cfg["speed_mps"])
    for prefix, target in zip(("route", "nearest", "gain"), choices):
        values[prefix+"_latitude"] = target[1]/DEGREE_M
        values[prefix+"_longitude"] = target[0]/DEGREE_M
    for key, value in values.items():
        ET.SubElement(root, "value", key=key, value=str(value))
    ET.SubElement(root, "attribute", key="home_target", value="HOME")
    for capability in ("waypoint", "safe-hold"):
        ET.SubElement(root, "capability", value=capability)
    if feedback is not None:
        ET.SubElement(root, "feedback", id=feedback["id"], accepted="1", detail="measured-search-outcome", reward=str(feedback["reward"]))
    actions, trace = core.exchange(root)
    if len(actions) != 1 or actions[0]["type"] not in {"GO_TO_WAYPOINT", "HOLD_SAFE"}:
        raise RuntimeError(f"Unexpected motion decision: {actions}")
    return actions[0], trace, state


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def episode(root, seed, mode, qdir, model, cfg):
    output = root/f"{mode}_{seed:05d}"
    output.mkdir()
    homes, hidden_targets = environment(seed, cfg)
    dump(output/"scenario.json", dict(seed=seed, homes=homes.tolist(), targets=hidden_targets.tolist(), grouping=[i//5 for i in range(20)]))
    core = Core(model, mode, qdir, seed)
    client = p.connect(p.DIRECT)
    if client < 0:
        core.close()
        raise RuntimeError("PyBullet did not connect")
    grid = grids(cfg)
    covered = [np.zeros(len(g), dtype=bool) for g in grid]
    goals = homes[:, :2].copy()
    goal3 = homes.copy()
    rewards = np.zeros(20)
    total_rewards = np.zeros(20)
    lengths = np.zeros(20)
    previous_actions = [None]*20
    action_counts = Counter()
    found = {}
    events, rows, curves, decisions = [], [], [], []
    contact_steps = 0
    minimum_sampled_spacing = float("inf")
    first_found = None
    search_end = None
    search_distance = None
    stage = "search"
    next_decision = True
    dt = cfg["physics_dt_s"]
    sensor_steps = round(cfg["sensing_dt_s"]/dt)
    decision_steps = round(cfg["decision_dt_s"]/dt)
    max_steps = round((cfg["search_timeout_s"]+cfg["return_timeout_s"])/dt)
    started = time.perf_counter()
    trace_stream = gzip.open(output/"core_trace.jsonl.gz", "wt", encoding="utf-8")
    try:
        p.setRealTimeSimulation(0)
        p.setTimeStep(dt)
        p.setGravity(0, 0, -cfg["gravity_mps2"])
        shape = p.createCollisionShape(p.GEOM_SPHERE, radius=cfg["radius_m"])
        bodies = [p.createMultiBody(cfg["mass_kg"], shape, -1, home.tolist()) for home in homes]
        target_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.75)
        target_bodies = [p.createMultiBody(0, target_shape, -1, target.tolist()) for target in hidden_targets]
        for body in bodies:
            p.changeDynamics(body, -1, linearDamping=0, angularDamping=0)
        previous_positions = homes.copy()
        positions = homes.copy()
        velocities = np.zeros_like(positions)
        for step in range(max_steps+1):
            t = round(step*dt, 9)
            positions = np.array([p.getBasePositionAndOrientation(body)[0] for body in bodies])
            velocities = np.array([p.getBaseVelocity(body)[0] for body in bodies])
            if not np.isfinite(np.r_[positions.ravel(), velocities.ravel()]).all():
                raise RuntimeError("Nonfinite PyBullet state")
            travelled = np.linalg.norm(positions-previous_positions, axis=1)
            lengths += travelled
            previous_positions = positions.copy()
            if stage == "search":
                rewards += cfg["reward_distance_m"]*travelled + cfg["reward_second"]*dt
            contact_steps += int(bool(p.getContactPoints()))
            if step % sensor_steps == 0:
                distances = np.linalg.norm(positions[:, None, :]-positions[None, :, :], axis=2)
                np.fill_diagonal(distances, np.inf)
                minimum_sampled_spacing = min(minimum_sampled_spacing, float(distances.min()))
                if stage == "search":
                    for group in range(4):
                        sensed = np.linalg.norm(positions[group*5:(group+1)*5, None, :2]-grid[group][None, :, :], axis=2) <= cfg["sensor_footprint_m"]
                        new = sensed & ~covered[group][None, :]
                        observers = new.sum(axis=0)
                        credit = (new/np.maximum(observers, 1)).sum(axis=1)
                        rewards[group*5:(group+1)*5] += cfg["reward_new_cell"]*credit
                        covered[group] |= sensed.any(axis=0)
                    for target_index, target in enumerate(hidden_targets):
                        if target_index in found:
                            continue
                        candidates = np.flatnonzero(np.linalg.norm(positions[:, :2]-target[:2], axis=1) <= cfg["sensor_footprint_m"])
                        for i in candidates:
                            direction = target-positions[i]
                            start = positions[i]+direction/np.linalg.norm(direction)*(cfg["radius_m"]+0.01)
                            hit = p.rayTest(start.tolist(), target.tolist())[0]
                            if hit[0] in (-1, target_bodies[target_index]):
                                found[target_index] = t
                                rewards[i] += cfg["reward_discovery"]
                                first_found = t if first_found is None else first_found
                                events.append(dict(time_s=t, type="beacon_confirmed", target=int(target_index), agent=int(i), group=int(i//5),
                                                   horizontal_range_m=float(np.linalg.norm(positions[i, :2]-target[:2])), ray_hit=int(hit[0]), position_m=positions[i].tolist()))
                                break
                    if len(found) == 3 or t >= cfg["search_timeout_s"]:
                        search_end, search_distance = t, float(lengths.sum())
                        if len(found) == 3:
                            rewards += cfg["reward_all_found"]
                        events.append(dict(time_s=t, type="search_finished", found=len(found)))
                        stage = "terminal" if mode == "train" else "return"
                        next_decision = True
                curves.append(dict(time_s=t, found=len(found), coverage_pct=100*float(np.concatenate(covered).mean()), distance_m=float(lengths.sum()), stage=stage))
                for i in range(20):
                    rows.append(dict(time_s=t, agent=i, group=i//5, x_m=positions[i, 0], y_m=positions[i, 1], z_m=positions[i, 2],
                                     speed_mps=float(np.linalg.norm(velocities[i])), stage=stage))
            all_home = bool(np.all(np.linalg.norm(positions-homes, axis=1) <= cfg["arrival_radius_m"]) and np.all(np.linalg.norm(velocities, axis=1) < 1))
            if stage == "return" and ((all_home and t > search_end+1) or t >= search_end+cfg["return_timeout_s"]):
                stage = "terminal"
                next_decision = True
                events.append(dict(time_s=t, type="return_finished", all_home=all_home))
            if step % decision_steps == 0 or next_decision:
                for i in range(20):
                    group = i//5
                    choices, expected = candidate_routes(i, positions[i], covered[group], grid[group], goals, homes, cfg) if stage == "search" else (np.repeat(homes[i:i+1, :2], 3, axis=0), [0, 0, 0])
                    feedback = None if previous_actions[i] is None else dict(id=previous_actions[i], reward=float(rewards[i]) if rewards[i] != 0 else -1e-12)
                    if feedback is not None:
                        total_rewards[i] += feedback["reward"]
                    action, trace, state = request(core, i, t, stage, choices, expected, float(covered[group].mean()), len(found), homes, feedback, cfg)
                    trace_stream.write(json.dumps(dict(time_s=t, agent=i, state=state, trace=trace, reward=None if feedback is None else feedback["reward"]), ensure_ascii=False)+"\n")
                    rewards[i] = 0
                    previous_actions[i] = action["id"]
                    if stage != "terminal":
                        params = action["parameters"]
                        if t > float(action["valid_until"]):
                            raise RuntimeError("Expired motion command")
                        goal3[i] = [params["longitude"]*DEGREE_M, params["latitude"]*DEGREE_M, params["altitude"]]
                        goals[i] = goal3[i, :2]
                        action_counts[action["behavior"]] += 1
                        decisions.append(dict(time_s=t, agent=i, stage=stage, behavior=action["behavior"], state=state,
                                              goal_x_m=goals[i, 0], goal_y_m=goals[i, 1], reward=0 if feedback is None else feedback["reward"],
                                              sweep_gain=expected[0], nearest_gain=expected[1], information_gain=expected[2]))
                next_decision = False
            if stage == "terminal":
                break
            desired = (goal3-positions)/cfg["response_s"]
            desired *= np.minimum(1, cfg["speed_mps"]/np.maximum(np.linalg.norm(desired, axis=1), 1e-9))[:, None]
            acceleration = (desired-velocities)/cfg["response_s"]
            acceleration *= np.minimum(1, cfg["acceleration_mps2"]/np.maximum(np.linalg.norm(acceleration, axis=1), 1e-9))[:, None]
            forces = cfg["mass_kg"]*(acceleration+[0, 0, cfg["gravity_mps2"]])
            for body, position, force in zip(bodies, positions, forces):
                p.applyExternalForce(body, -1, force.tolist(), position.tolist(), p.WORLD_FRAME)
            p.stepSimulation()
    finally:
        trace_stream.close()
        p.disconnect(client)
        core.close()
    metrics = dict(seed=seed, mode=mode, found_count=len(found), search_success=len(found) == 3,
                   search_time_s=search_end, first_detection_s=first_found, mission_time_s=t,
                   mission_success=len(found) == 3 and all_home if mode != "train" else None,
                   search_distance_m=search_distance, total_distance_m=float(lengths.sum()),
                   final_coverage_pct=100*float(np.concatenate(covered).mean()), contact_steps=contact_steps,
                   minimum_sampled_spacing_m=minimum_sampled_spacing, return_all_home=all_home if mode != "train" else None,
                   mean_agent_return=float(total_rewards.mean()), action_counts=dict(action_counts),
                   wall_time_s=time.perf_counter()-started, physics_steps=step,
                   scenario_sha256=sha(output/"scenario.json"), trace_sha256=sha(output/"core_trace.jsonl.gz"))
    write_csv(output/"trajectory.csv", rows)
    write_csv(output/"progress.csv", curves)
    write_csv(output/"actions.csv", decisions)
    dump(output/"events.json", events)
    dump(output/"metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=CONFIG["train_episodes"])
    parser.add_argument("--eval-pairs", type=int, default=CONFIG["evaluation_pairs"])
    args = parser.parse_args()
    if args.train_episodes < 1 or args.eval_pairs < 1:
        parser.error("episode counts must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg = dict(CONFIG, train_episodes=args.train_episodes, evaluation_pairs=args.eval_pairs)
    dump(root/"config.json", cfg)
    model = root/"swarm_model.xml"
    build_model(model)
    snapshot = root/"source"
    snapshot.mkdir()
    sources = [HERE/"swarm.py", HERE/"run.py", HERE/"bridge.cpp", HERE/"build_bridge.cmd", PROJECT/"src/ubf_core.cpp", PROJECT/"src/ubf_core.hpp", MODEL]
    for source in sources:
        shutil.copy2(source, snapshot/source.name)
    dump(root/"source_sha256.json", {str(s.relative_to(PROJECT)): sha(s) for s in sources})
    train_dir, evaluation, qdir = root/"training", root/"evaluation", root/"q_tables"
    for directory in (train_dir, evaluation, qdir):
        directory.mkdir()
    training = []
    for seed in range(args.train_episodes):
        metrics = episode(train_dir, seed, "train", qdir, model, cfg)
        training.append({k: v for k, v in metrics.items() if k != "action_counts"})
        print(json.dumps(dict(phase="training", episode=seed+1, found=metrics["found_count"], search_s=metrics["search_time_s"], reward=round(metrics["mean_agent_return"], 3)), ensure_ascii=False), flush=True)
    write_csv(root/"training.csv", training)
    q_before = {f.name: sha(f) for f in qdir.glob("*.tsv")}
    comparisons = []
    for seed in range(10000, 10000+args.eval_pairs):
        for mode in ("rules", "frozen"):
            metrics = episode(evaluation, seed, mode, qdir, model, cfg)
            comparisons.append({k: v for k, v in metrics.items() if k != "action_counts"})
            print(json.dumps(dict(phase="evaluation", seed=seed, method=mode, found=metrics["found_count"], search_s=metrics["search_time_s"], mission_success=metrics["mission_success"]), ensure_ascii=False), flush=True)
    assert q_before == {f.name: sha(f) for f in qdir.glob("*.tsv")}, "Evaluation modified frozen Q tables"
    write_csv(root/"evaluation.csv", comparisons)
    dump(root/"frozen_q_sha256.json", q_before)
    print(f"COMPLETED {root}", flush=True)


if __name__ == "__main__":
    main()
