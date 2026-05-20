from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uav_ubf.pybullet_assets import extract_assets, load_model_profile
from uav_ubf.pybullet_import import import_pybullet_silently

p = import_pybullet_silently()


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_POLICY = (
    "本流程不需要外部数据集；轨迹样本由本地 PyBullet 固定场景生成，"
    "validation_dataset.zip 仅为自动打包的中间验证数据。"
)

CSV_FIELDS = [
    "run_id",
    "data_source",
    "drone_id",
    "drone_index",
    "timestamp",
    "x",
    "y",
    "z",
    "velocity",
    "battery_level",
    "signal_strength",
    "collision_warning",
    "formation_pattern",
    "mission_status",
    "group_id",
    "role",
    "task_region",
    "target_id",
    "phase",
    "policy_action",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed paper-ready PyBullet UAV swarm experiment.")
    parser.add_argument("--models-dir", default="inputs/uav_models")
    parser.add_argument("--out-dir", default="outputs/paper_pybullet_experiment")
    parser.add_argument("--drones", type=int, default=15)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--sim-hz", type=int, default=120)
    parser.add_argument("--control-hz", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--runs", type=int, default=1, help="Number of repeated PyBullet trials to generate.")
    parser.add_argument("--seed", type=int, default=17, help="Base seed for reproducible run perturbations.")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--skip-policy-comparison", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.drones = min(args.drones, 6)
        args.steps = min(args.steps, 160)
        args.episodes = min(args.episodes, 2)
        args.runs = 1
        args.skip_validation = True
        args.skip_policy_comparison = True

    out_dir = resolve(args.out_dir)
    data_dir = out_dir / "data"
    run_data_dir = data_dir / "runs"
    figure_dir = out_dir / "figures"
    report_dir = out_dir / "reports"
    comparison_dir = out_dir / "policy_comparison"
    asset_dir = out_dir / "assets"
    for path in (data_dir, run_data_dir, figure_dir, report_dir, comparison_dir, asset_dir):
        path.mkdir(parents=True, exist_ok=True)

    scenario = paper_scenario()
    asset_source = extract_assets(resolve(args.models_dir), asset_dir)
    model_profile = load_model_profile(asset_dir)
    rows: list[dict[str, object]] = []
    run_summaries: list[dict[str, object]] = []
    for run_id in range(max(1, args.runs)):
        run_rows, run_summary = run_fixed_pybullet_scene(
            asset_dir=asset_dir,
            model_profile=model_profile,
            scenario=scenario,
            drones=args.drones,
            steps=args.steps,
            sim_hz=args.sim_hz,
            control_hz=args.control_hz,
            run_id=run_id,
            seed=args.seed + run_id,
        )
        run_csv = run_data_dir / f"run_{run_id:02d}_actual_trajectory.csv"
        write_rows(run_csv, run_rows)
        rows.extend(run_rows)
        run_summary["trajectory_csv"] = str(run_csv.resolve())
        run_summaries.append(run_summary)

    trajectory_csv = data_dir / "swarm_trajectory.csv"
    validation_zip = data_dir / "validation_dataset.zip"
    event_log_csv = data_dir / "event_log.csv"
    scenario_json = data_dir / "scenario_config.json"
    write_rows(trajectory_csv, rows)
    write_event_log(event_log_csv, scenario, args.steps)
    scenario_json.write_text(json.dumps(scenario, ensure_ascii=False, indent=2), encoding="utf-8")
    with ZipFile(validation_zip, "w") as archive:
        archive.write(trajectory_csv, arcname=trajectory_csv.name)

    figures = {
        "two_dimensional_scene": str((figure_dir / "fig_2d_scene_trajectory.png").resolve()),
        "three_dimensional_trajectory": str((figure_dir / "fig_3d_trajectory.png").resolve()),
        "event_timeline": str((figure_dir / "fig_event_timeline.png").resolve()),
    }
    plot_2d_scene(rows, scenario, Path(figures["two_dimensional_scene"]))
    plot_3d_trajectory(rows, scenario, Path(figures["three_dimensional_trajectory"]))
    plot_event_timeline(event_log_csv, Path(figures["event_timeline"]))

    validation: dict[str, str] = {"status": "skipped"}
    policy_comparison: dict[str, object] = {"status": "skipped"}
    if not args.skip_validation:
        archive_out = out_dir / "validation" / "archive_validation"
        run_python(
            [
                "run_archive_only_validation.py",
                "--zip",
                str(validation_zip),
                "--out-dir",
                str(archive_out),
                "--episodes",
                str(args.episodes),
            ]
        )
        rewrite_archive_summary_policy(archive_out / "summary.json", validation_zip)
        validation = {
            "status": "completed",
            "archive_summary": str((archive_out / "summary.json").resolve()),
        }
        if not args.skip_policy_comparison:
            policy_comparison = generate_policy_comparison(
                actual_rows=rows,
                trajectory_csv=trajectory_csv,
                comparison_dir=comparison_dir,
                asset_dir=asset_dir,
                model_profile=model_profile,
                scenario=scenario,
                drones=args.drones,
                steps=args.steps,
                sim_hz=args.sim_hz,
                control_hz=args.control_hz,
                runs=max(1, args.runs),
                seed=args.seed,
                episodes=args.episodes,
            )

    summary = {
        "experiment": "paper_pybullet_uav_swarm_reconnaissance_tracking",
        "purpose": "Generate reproducible PyBullet data for validating UBF effectiveness in a UAV swarm task.",
        "data_policy": DATA_POLICY,
        "asset_source": asset_source,
        "model_profile": model_profile,
        "scenario": scenario,
        "simulation": {
            "engine": "PyBullet DIRECT",
            "controller": "PID waypoint tracking",
            "runs": max(1, args.runs),
            "run_summaries": run_summaries,
        },
        "outputs": {
            "trajectory_csv": str(trajectory_csv.resolve()),
            "event_log_csv": str(event_log_csv.resolve()),
            "validation_zip": str(validation_zip.resolve()),
            "scenario_config": str(scenario_json.resolve()),
            "run_data_dir": str(run_data_dir.resolve()),
            "figures": figures,
            "validation": validation,
            "policy_comparison": policy_comparison,
        },
        "rows": len(rows),
        "drones": args.drones,
        "steps": args.steps,
        "runs": max(1, args.runs),
    }
    summary_path = report_dir / "experiment_summary.json"
    report_path = report_dir / "validation_report.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report_path, summary)
    print_terminal_summary(summary_path, summary)
    return 0


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def paper_scenario() -> dict[str, object]:
    return {
        "name": "Constrained swarm reconnaissance-confirmation-tracking scenario",
        "base": {"id": "base", "label": "Base", "center": [-18.0, -16.0, 1.4], "size": [8.0, 6.0]},
        "regions": [
            {"id": "region_a", "label": "Reconnaissance Area A", "center": [-12.0, 7.0, 4.2], "size": [14.0, 10.0]},
            {"id": "region_b", "label": "Reconnaissance Area B", "center": [10.0, 9.0, 4.4], "size": [13.0, 9.0]},
            {"id": "tracking_region", "label": "Tracking Area", "center": [13.0, -5.0, 4.8], "size": [11.0, 8.0]},
        ],
        "targets": [
            {"id": "T1", "label": "Target 1", "position": [-15.0, 8.5, 4.2], "detect_time": 260, "confirm_time": 330},
            {"id": "T2", "label": "Target 2", "position": [7.5, 10.5, 4.4], "detect_time": 420, "confirm_time": 480},
            {"id": "T3", "label": "Target 3", "position": [13.0, -5.0, 4.8], "detect_time": 540, "confirm_time": 610},
        ],
        "weak_comm_zone": {
            "id": "weak_comm",
            "label": "Weak Communication Zone",
            "center": [0.5, 0.0],
            "radius": 8.0,
            "start": 620,
            "end": 930,
            "penalty": 26.0,
        },
        "low_energy_drones": [8, 9, 10, 11],
        "low_energy": {"start": 640, "end": 930, "extra_drain": 0.070},
        "groups": {
            "G1": {"drones": [0, 1, 2, 3], "role": "search-confirm", "region": "region_a", "target": "T1"},
            "G2": {"drones": [4, 5, 6, 7], "role": "search-confirm", "region": "region_b", "target": "T2"},
            "G3": {"drones": [8, 9, 10], "role": "track-relay", "region": "tracking_region", "target": "T3"},
            "G4": {"drones": [11], "role": "reserve-recovery", "region": "tracking_region", "target": "T3"},
        },
    }


def run_fixed_pybullet_scene(
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    run_id: int = 0,
    seed: int = 17,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    variation = run_variation(seed)
    client = p.connect(p.DIRECT)
    p.resetSimulation(physicsClientId=client)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(1.0 / sim_hz, physicsClientId=client)
    p.setPhysicsEngineParameter(fixedTimeStep=1.0 / sim_hz, numSolverIterations=50, physicsClientId=client)

    base = scenario["base"]  # type: ignore[index]
    base_center = list(base["center"])  # type: ignore[index]
    drone_ids: list[int] = []
    launch_positions: dict[int, list[float]] = {}
    energy: dict[int, float] = {}
    for drone in range(drones):
        sx, sy = grid_offset(drone, drones, spacing=1.1)
        start = [float(base_center[0]) + sx, float(base_center[1]) + sy, max(1.5, float(base_center[2]))]
        uid = p.loadURDF(str(asset_dir / "cf2x.urdf"), start, p.getQuaternionFromEuler([0, 0, 0]), physicsClientId=client)
        p.changeDynamics(uid, -1, linearDamping=0.05, angularDamping=0.05, physicsClientId=client)
        drone_ids.append(uid)
        launch_positions[uid] = start
        energy[uid] = 99.5 - 0.08 * drone

    mass = float(model_profile["mass_kg"])
    max_speed = float(model_profile["max_speed_mps"])
    thrust_to_weight = float(model_profile["thrust_to_weight"])
    max_force = mass * 9.81 * thrust_to_weight * 0.94
    substeps = max(1, sim_hz // control_hz)
    rows: list[dict[str, object]] = []
    total_force = 0.0

    for timestamp in range(steps):
        targets: dict[int, list[float]] = {}
        metadata: dict[int, dict[str, str]] = {}
        for drone, uid in enumerate(drone_ids):
            target, meta = desired_target_for_drone(drone, timestamp, steps, scenario, launch_positions[uid])
            targets[uid] = apply_run_variation(target, drone, timestamp, variation)
            metadata[uid] = meta

        for _ in range(substeps):
            for uid in drone_ids:
                pos, _ = p.getBasePositionAndOrientation(uid, physicsClientId=client)
                vel, _ = p.getBaseVelocity(uid, physicsClientId=client)
                force = pid_force(targets[uid], pos, vel, mass, max_force)
                total_force += math.sqrt(sum(value * value for value in force))
                p.applyExternalForce(uid, -1, force, [0, 0, 0], p.WORLD_FRAME, physicsClientId=client)
            p.stepSimulation(physicsClientId=client)

        positions: dict[int, tuple[float, float, float]] = {}
        velocities: dict[int, tuple[float, float, float]] = {}
        for uid in drone_ids:
            positions[uid], _ = p.getBasePositionAndOrientation(uid, physicsClientId=client)
            velocities[uid], _ = p.getBaseVelocity(uid, physicsClientId=client)

        collision_flags = proximity_flags(client, drone_ids, velocities)
        for drone, uid in enumerate(drone_ids):
            pos = positions[uid]
            vel = velocities[uid]
            speed = min(max_speed * 1.25, math.sqrt(sum(value * value for value in vel)))
            meta = metadata[uid]
            energy[uid] = max(10.0, energy[uid] - energy_drain(drone, timestamp, steps, speed, max_speed, scenario))
            signal = signal_for(pos, drone, timestamp, steps, scenario)
            rows.append(
                {
                    "run_id": run_id,
                    "data_source": "pybullet_actual",
                    "drone_id": f"r{run_id:02d}_u{drone:02d}",
                    "drone_index": drone,
                    "timestamp": timestamp,
                    "x": round(pos[0], 6),
                    "y": round(pos[1], 6),
                    "z": round(pos[2], 6),
                    "velocity": round(speed, 6),
                    "battery_level": round(energy[uid], 6),
                    "signal_strength": round(signal, 6),
                    "collision_warning": 1 if collision_flags[uid] else 0,
                    "formation_pattern": meta["formation"],
                    "mission_status": meta["mission_status"],
                    "group_id": meta["group_id"],
                    "role": meta["role"],
                    "task_region": meta["task_region"],
                    "target_id": meta["target_id"],
                    "phase": meta["phase"],
                    "policy_action": "",
                }
            )

    p.disconnect(physicsClientId=client)
    return rows, {
        "engine": "PyBullet DIRECT",
        "controller": "PID waypoint tracking",
        "sim_hz": sim_hz,
        "control_hz": control_hz,
        "substeps_per_output": substeps,
        "mean_applied_force": round(total_force / max(1, steps * substeps * drones), 6),
        "run_id": run_id,
        "seed": seed,
        "variation": variation,
    }


def generate_policy_comparison(
    actual_rows: list[dict[str, object]],
    trajectory_csv: Path,
    comparison_dir: Path,
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    runs: int,
    seed: int,
    episodes: int,
) -> dict[str, object]:
    from run_archive_only_validation import ArchiveQLearner, QConfig, load_states

    comparison_dir.mkdir(parents=True, exist_ok=True)
    run_dir = comparison_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    states = load_states(trajectory_csv)
    model = ArchiveQLearner("ubf_q", QConfig(episodes=episodes))
    model.train(states)

    policy_rows: list[dict[str, object]] = []
    policy_run_summaries: list[dict[str, object]] = []
    for run_id in range(runs):
        run_rows, run_summary = run_ubfq_policy_pybullet_scene(
            asset_dir=asset_dir,
            model_profile=model_profile,
            scenario=scenario,
            drones=drones,
            steps=steps,
            sim_hz=sim_hz,
            control_hz=control_hz,
            policy_model=model,
            run_id=run_id,
            seed=seed + 1000 + run_id,
        )
        run_csv = run_dir / f"run_{run_id:02d}_ubfq_policy_trajectory.csv"
        write_rows(run_csv, run_rows)
        run_summary["trajectory_csv"] = str(run_csv.resolve())
        policy_rows.extend(run_rows)
        policy_run_summaries.append(run_summary)

    policy_csv = comparison_dir / "ubf_q_policy_trajectory.csv"
    metrics_csv = comparison_dir / "actual_vs_ubfq_metrics.csv"
    summary_json = comparison_dir / "actual_vs_ubfq_summary.json"
    figures = {
        "state_timeseries": str((comparison_dir / "fig_ubfq_actual_state_timeseries.png").resolve()),
        "metric_similarity": str((comparison_dir / "fig_ubfq_actual_metric_similarity.png").resolve()),
        "trajectory_overlay": str((comparison_dir / "fig_ubfq_actual_trajectory_overlay.png").resolve()),
    }

    write_rows(policy_csv, policy_rows)
    metric_rows = state_similarity_rows(actual_rows, policy_rows)
    write_dict_rows(metrics_csv, metric_rows)
    plot_policy_state_timeseries(actual_rows, policy_rows, Path(figures["state_timeseries"]))
    plot_policy_metric_similarity(metric_rows, Path(figures["metric_similarity"]))
    plot_policy_trajectory_overlay(actual_rows, policy_rows, scenario, Path(figures["trajectory_overlay"]))

    summary = {
        "status": "completed",
        "method": "UBF+Q policy trained on PyBullet actual trajectories, then used to drive a second PyBullet rollout.",
        "actual_data": str(trajectory_csv.resolve()),
        "ubfq_policy_data": str(policy_csv.resolve()),
        "metric_csv": str(metrics_csv.resolve()),
        "figures": figures,
        "policy_run_summaries": policy_run_summaries,
        "metrics": metric_rows,
        "q_table_size": len(model.q_table),
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary"] = str(summary_json.resolve())
    return summary


def run_ubfq_policy_pybullet_scene(
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    policy_model: object,
    run_id: int = 0,
    seed: int = 1017,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    return run_q_policy_pybullet_scene(
        asset_dir=asset_dir,
        model_profile=model_profile,
        scenario=scenario,
        drones=drones,
        steps=steps,
        sim_hz=sim_hz,
        control_hz=control_hz,
        policy_model=policy_model,
        q_mode="ubf_q",
        data_source="ubf_q_policy",
        controller_label="UBF+Q policy target selection with PID waypoint tracking",
        run_id=run_id,
        seed=seed,
    )


def run_btq_policy_pybullet_scene(
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    policy_model: object,
    run_id: int = 0,
    seed: int = 1017,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    return run_q_policy_pybullet_scene(
        asset_dir=asset_dir,
        model_profile=model_profile,
        scenario=scenario,
        drones=drones,
        steps=steps,
        sim_hz=sim_hz,
        control_hz=control_hz,
        policy_model=policy_model,
        q_mode="bt_q",
        data_source="behavior_tree_q_policy",
        controller_label="Behavior Tree + Q policy target selection with PID waypoint tracking",
        run_id=run_id,
        seed=seed,
    )


def run_q_policy_pybullet_scene(
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    policy_model: object,
    q_mode: str,
    data_source: str,
    controller_label: str,
    run_id: int = 0,
    seed: int = 1017,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from run_archive_only_validation import RawState

    variation = run_variation(seed)
    client = p.connect(p.DIRECT)
    p.resetSimulation(physicsClientId=client)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(1.0 / sim_hz, physicsClientId=client)
    p.setPhysicsEngineParameter(fixedTimeStep=1.0 / sim_hz, numSolverIterations=50, physicsClientId=client)

    base = scenario["base"]  # type: ignore[index]
    base_center = list(base["center"])  # type: ignore[index]
    drone_ids: list[int] = []
    launch_positions: dict[int, list[float]] = {}
    energy: dict[int, float] = {}
    previous_battery: dict[int, float] = {}
    previous_signal: dict[int, float] = {}
    for drone in range(drones):
        sx, sy = grid_offset(drone, drones, spacing=1.1)
        start = [float(base_center[0]) + sx, float(base_center[1]) + sy, max(1.5, float(base_center[2]))]
        uid = p.loadURDF(str(asset_dir / "cf2x.urdf"), start, p.getQuaternionFromEuler([0, 0, 0]), physicsClientId=client)
        p.changeDynamics(uid, -1, linearDamping=0.05, angularDamping=0.05, physicsClientId=client)
        drone_ids.append(uid)
        launch_positions[uid] = start
        energy[uid] = 99.5 - 0.08 * drone
        previous_battery[uid] = energy[uid]
        previous_signal[uid] = signal_for(tuple(start), drone, 0, steps, scenario)

    mass = float(model_profile["mass_kg"])
    max_speed = float(model_profile["max_speed_mps"])
    thrust_to_weight = float(model_profile["thrust_to_weight"])
    max_force = mass * 9.81 * thrust_to_weight * 0.94
    substeps = max(1, sim_hz // control_hz)
    rows: list[dict[str, object]] = []
    total_force = 0.0

    for timestamp in range(steps):
        current_positions: dict[int, tuple[float, float, float]] = {}
        current_velocities: dict[int, tuple[float, float, float]] = {}
        for uid in drone_ids:
            current_positions[uid], _ = p.getBasePositionAndOrientation(uid, physicsClientId=client)
            current_velocities[uid], _ = p.getBaseVelocity(uid, physicsClientId=client)
        current_collision_flags = proximity_flags(client, drone_ids, current_velocities)

        targets: dict[int, list[float]] = {}
        metadata: dict[int, dict[str, str]] = {}
        actions: dict[int, str] = {}
        for drone, uid in enumerate(drone_ids):
            nominal_target, meta = desired_target_for_drone(drone, timestamp, steps, scenario, launch_positions[uid])
            pos = current_positions[uid]
            vel = current_velocities[uid]
            speed = min(max_speed * 1.25, math.sqrt(sum(value * value for value in vel)))
            signal = signal_for(pos, drone, timestamp, steps, scenario)
            state = RawState(
                drone_id=f"r{run_id:02d}_u{drone:02d}",
                timestamp=timestamp,
                velocity=speed,
                battery_level=energy[uid],
                signal_strength=signal,
                collision_warning=current_collision_flags[uid],
                formation_pattern=meta["formation"],
                mission_status=meta["mission_status"],
                battery_delta=energy[uid] - previous_battery[uid],
                signal_delta=signal - previous_signal[uid],
            )
            action = choose_q_policy_action(policy_model, state, q_mode)
            action_target = policy_target_for_action(
                action, nominal_target, drone, timestamp, steps, scenario, launch_positions[uid], pos
            )
            targets[uid] = apply_run_variation(action_target, drone, timestamp, variation)
            metadata[uid] = meta
            actions[uid] = action

        for _ in range(substeps):
            for uid in drone_ids:
                pos, _ = p.getBasePositionAndOrientation(uid, physicsClientId=client)
                vel, _ = p.getBaseVelocity(uid, physicsClientId=client)
                force = pid_force(targets[uid], pos, vel, mass, max_force)
                total_force += math.sqrt(sum(value * value for value in force))
                p.applyExternalForce(uid, -1, force, [0, 0, 0], p.WORLD_FRAME, physicsClientId=client)
            p.stepSimulation(physicsClientId=client)

        positions: dict[int, tuple[float, float, float]] = {}
        velocities: dict[int, tuple[float, float, float]] = {}
        for uid in drone_ids:
            positions[uid], _ = p.getBasePositionAndOrientation(uid, physicsClientId=client)
            velocities[uid], _ = p.getBaseVelocity(uid, physicsClientId=client)

        collision_flags = proximity_flags(client, drone_ids, velocities)
        for drone, uid in enumerate(drone_ids):
            pos = positions[uid]
            vel = velocities[uid]
            speed = min(max_speed * 1.25, math.sqrt(sum(value * value for value in vel)))
            meta = metadata[uid]
            previous_battery[uid] = energy[uid]
            energy[uid] = max(10.0, energy[uid] - energy_drain(drone, timestamp, steps, speed, max_speed, scenario))
            signal = signal_for(pos, drone, timestamp, steps, scenario)
            rows.append(
                {
                    "run_id": run_id,
                    "data_source": data_source,
                    "drone_id": f"r{run_id:02d}_u{drone:02d}",
                    "drone_index": drone,
                    "timestamp": timestamp,
                    "x": round(pos[0], 6),
                    "y": round(pos[1], 6),
                    "z": round(pos[2], 6),
                    "velocity": round(speed, 6),
                    "battery_level": round(energy[uid], 6),
                    "signal_strength": round(signal, 6),
                    "collision_warning": 1 if collision_flags[uid] else 0,
                    "formation_pattern": meta["formation"],
                    "mission_status": meta["mission_status"],
                    "group_id": meta["group_id"],
                    "role": meta["role"],
                    "task_region": meta["task_region"],
                    "target_id": meta["target_id"],
                    "phase": meta["phase"],
                    "policy_action": actions[uid],
                }
            )
            previous_signal[uid] = signal

    p.disconnect(physicsClientId=client)
    return rows, {
        "engine": "PyBullet DIRECT",
        "controller": controller_label,
        "sim_hz": sim_hz,
        "control_hz": control_hz,
        "substeps_per_output": substeps,
        "mean_applied_force": round(total_force / max(1, steps * substeps * drones), 6),
        "run_id": run_id,
        "seed": seed,
        "variation": variation,
    }


def choose_ubfq_action(policy_model: object, state: object) -> str:
    return choose_q_policy_action(policy_model, state, "ubf_q")


def choose_q_policy_action(policy_model: object, state: object, q_mode: str) -> str:
    from run_archive_only_validation import candidates_for, encode_state

    key = encode_state(state)  # type: ignore[arg-type]
    candidates = candidates_for(q_mode, state)  # type: ignore[arg-type]
    return policy_model._choose_action(state, key, candidates, 0.0)  # type: ignore[attr-defined]


def policy_target_for_action(
    action: str,
    nominal_target: list[float],
    drone: int,
    timestamp: int,
    steps: int,
    scenario: dict[str, object],
    launch: list[float],
    current_pos: tuple[float, float, float],
) -> list[float]:
    if action == "ReturnOrTerminate":
        return base_recovery_point(scenario, drone)
    if action == "BuildRelay":
        return relay_point(scenario, drone, timestamp)
    if action == "TrackTarget":
        return orbit_target(moving_tracking_target(scenario, timestamp), drone, timestamp, radius=3.1)
    if action == "SearchArea":
        group = group_for_drone(drone, scenario)
        return region_sweep(region_by_id(str(group["region"]), scenario), drone, timestamp)
    if action == "AssignRegion":
        group = group_for_drone(drone, scenario)
        return region_entry(region_by_id(str(group["region"]), scenario), drone, 0.12 * timestamp)
    if action == "SafeGuard":
        angle = 2.0 * math.pi * (drone % 4) / 4.0 + 0.018 * timestamp
        safe_altitude = min(6.2, max(2.4, nominal_target[2] + 0.45))
        return [current_pos[0] + 1.8 * math.cos(angle), current_pos[1] + 1.8 * math.sin(angle), safe_altitude]
    if action == "TaskDegrade":
        return blend_from_launch(launch, base_recovery_point(scenario, drone), timestamp, steps)
    return nominal_target


def run_variation(seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    return {
        "x_bias": round(rng.uniform(-0.45, 0.45), 5),
        "y_bias": round(rng.uniform(-0.45, 0.45), 5),
        "z_bias": round(rng.uniform(-0.10, 0.16), 5),
        "sweep_phase": round(rng.uniform(-0.90, 0.90), 5),
        "disturbance": round(rng.uniform(0.03, 0.11), 5),
    }


def apply_run_variation(target: list[float], drone: int, timestamp: int, variation: dict[str, float]) -> list[float]:
    phase = variation["sweep_phase"] + 0.017 * timestamp + 0.41 * drone
    disturbance = variation["disturbance"]
    return [
        target[0] + variation["x_bias"] + disturbance * math.sin(phase),
        target[1] + variation["y_bias"] + disturbance * math.cos(phase * 0.83),
        max(1.45, target[2] + variation["z_bias"] + 0.04 * math.sin(phase * 0.61)),
    ]


def desired_target_for_drone(
    drone: int,
    timestamp: int,
    steps: int,
    scenario: dict[str, object],
    launch: list[float],
) -> tuple[list[float], dict[str, str]]:
    if scenario.get("tasks"):
        return desired_target_from_configured_tasks(drone, timestamp, steps, scenario, launch)

    phase, mission_status, formation = phase_for_time(timestamp, steps, drone)
    group = group_for_drone(drone, scenario)
    region = region_by_id(str(group["region"]), scenario)
    target_id = ""
    role = str(group["role"])
    center = list(region["center"])  # type: ignore[index]

    if phase == "launch":
        task_point = region_entry(region, drone, 0.35 * timestamp)
    elif phase == "regional_reconnaissance":
        task_point = region_sweep(region, drone, timestamp)
    elif phase == "multi_uav_confirmation":
        target = target_for_confirmation(drone, scenario)
        target_id = str(target["id"])
        task_point = orbit_target(list(target["position"]), drone, timestamp, radius=2.4)
    elif phase == "continuous_tracking":
        target = moving_tracking_target(scenario, timestamp)
        target_id = "T3"
        if drone in {8, 9, 10, 11}:
            task_point = orbit_target(target, drone, timestamp, radius=3.4)
        else:
            task_point = region_sweep(region, drone, timestamp)
    elif phase == "reconfiguration":
        if drone in {8, 9, 10, 11}:
            task_point = base_recovery_point(scenario, drone)
        elif drone in {2, 3, 6, 7}:
            task_point = relay_point(scenario, drone, timestamp)
        else:
            task_point = orbit_target(moving_tracking_target(scenario, timestamp), drone, timestamp, radius=3.2)
        target_id = "T3"
    else:
        task_point = base_recovery_point(scenario, drone)

    target = blend_from_launch(launch, task_point, timestamp, steps)
    meta = {
        "phase": phase,
        "mission_status": mission_status,
        "formation": formation,
        "group_id": str(group["id"]),
        "role": role,
        "task_region": str(region["id"]),
        "target_id": target_id,
    }
    return target, meta


def desired_target_from_configured_tasks(
    drone: int,
    timestamp: int,
    steps: int,
    scenario: dict[str, object],
    launch: list[float],
) -> tuple[list[float], dict[str, str]]:
    group = group_for_drone(drone, scenario)
    task = active_task_for_drone(drone, str(group["id"]), timestamp, scenario)
    region = region_for_task(task, group, scenario)
    task_type = str(task.get("type", "search")).lower()
    target_id = str(task.get("target", "") or "")
    radius = float(task.get("radius", 0.0) or 0.0)

    if task_type in {"launch", "entry", "enter_region"}:
        task_point = region_entry(region, drone, 0.35 * timestamp)
    elif task_type in {"search", "reconnaissance", "survey", "sweep"}:
        task_point = region_sweep(region, drone, timestamp)
    elif task_type in {"confirm", "confirmation", "orbit"}:
        target = target_for_task(task, group, scenario, drone)
        target_id = str(target["id"])
        task_point = orbit_target(list(target["position"]), drone, timestamp, radius=radius or 2.4)
    elif task_type in {"track", "tracking"}:
        target = target_for_task(task, group, scenario, drone)
        target_id = str(target["id"])
        task_point = orbit_target(moving_tracking_target(scenario, timestamp, target_id), drone, timestamp, radius=radius or 3.2)
    elif task_type in {"strike", "engage", "attack"}:
        target = target_for_task(task, group, scenario, drone)
        target_id = str(target["id"])
        task_point = orbit_target(list(target["position"]), drone, timestamp, radius=radius or 1.8)
    elif task_type in {"relay", "communication_relay"}:
        task_point = relay_point(scenario, drone, timestamp)
    elif task_type in {"return", "recovery", "terminate"}:
        task_point = base_recovery_point(scenario, drone)
    else:
        task_point = region_sweep(region, drone, timestamp)

    target = blend_from_launch(launch, task_point, timestamp, steps)
    return target, {
        "phase": str(task.get("id", task_type)),
        "mission_status": str(task.get("mission_status", task.get("missionStatus", "exploration"))),
        "formation": str(task.get("formation", "grid")),
        "group_id": str(group["id"]),
        "role": str(group.get("role", "task")),
        "task_region": str(region["id"]),
        "target_id": target_id,
    }


def active_task_for_drone(
    drone: int,
    group_id: str,
    timestamp: int,
    scenario: dict[str, object],
) -> dict[str, object]:
    matches = []
    for index, task in enumerate(scenario.get("tasks", [])):  # type: ignore[union-attr]
        start = int(task.get("start", 0))
        end = int(task.get("end", 999999))
        if not (start <= timestamp < end):
            continue
        if not task_matches_drone(task, drone, group_id):
            continue
        specificity = 0
        if task.get("drones"):
            specificity += 2
        groups = task_groups(task)
        if group_id in groups:
            specificity += 1
        matches.append((specificity, index, task))
    if matches:
        matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return dict(matches[0][2])
    return {
        "id": "return_recovery",
        "type": "return",
        "mission_status": "return",
        "formation": "line",
        "region": "group",
        "groups": [group_id],
    }


def task_matches_drone(task: dict[str, object], drone: int, group_id: str) -> bool:
    drones = task_drones(task)
    if drones:
        return drone in drones
    groups = task_groups(task)
    return not groups or "*" in groups or group_id in groups


def task_groups(task: dict[str, object]) -> list[str]:
    raw = task.get("groups", [])
    if isinstance(raw, str):
        return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]
    return [str(item) for item in raw]


def task_drones(task: dict[str, object]) -> list[int]:
    raw = task.get("drones", [])
    if isinstance(raw, str):
        raw = [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]
    return [int(value) for value in raw]


def region_for_task(task: dict[str, object], group: dict[str, object], scenario: dict[str, object]) -> dict[str, object]:
    region_id = str(task.get("region", "group") or "group")
    if region_id == "group":
        region_id = str(group.get("region", ""))
    return region_by_id(region_id, scenario)


def target_for_task(
    task: dict[str, object],
    group: dict[str, object],
    scenario: dict[str, object],
    drone: int,
) -> dict[str, object]:
    target_id = str(task.get("target", "") or "")
    if target_id in {"", "auto", "group"}:
        target_id = str(group.get("target", "") or "")
    if target_id:
        return target_by_id(target_id, scenario)
    return target_for_confirmation(drone, scenario)


def phase_for_time(timestamp: int, steps: int, drone: int) -> tuple[str, str, str]:
    if timestamp < 140:
        return "launch", "exploration", "grid"
    if timestamp < 320:
        return "regional_reconnaissance", "exploration", "random"
    if timestamp < 620:
        return "multi_uav_confirmation", "surveillance", "circle"
    if timestamp < 740:
        return "continuous_tracking", "surveillance", "circle"
    if timestamp < 930:
        if drone in {8, 9, 10, 11}:
            return "reconfiguration", "return", "line"
        return "reconfiguration", "surveillance", "line"
    return "return_recovery", "return", "line"


def group_for_drone(drone: int, scenario: dict[str, object]) -> dict[str, object]:
    groups = scenario["groups"]  # type: ignore[index]
    for group_id, group in groups.items():  # type: ignore[union-attr]
        if drone in group["drones"]:
            return {"id": group_id, **group}
    first_region = str((scenario.get("regions") or [{"id": "region"}])[0]["id"])  # type: ignore[index]
    return {"id": "Gx", "role": "reserve", "region": first_region, "target": "", "drones": [drone]}


def region_by_id(region_id: str, scenario: dict[str, object]) -> dict[str, object]:
    for region in scenario["regions"]:  # type: ignore[index]
        if region["id"] == region_id:
            return dict(region)
    return dict(scenario["regions"][0])  # type: ignore[index]


def target_for_confirmation(drone: int, scenario: dict[str, object]) -> dict[str, object]:
    group = group_for_drone(drone, scenario)
    target_id = str(group.get("target", "") or "")
    if target_id:
        return target_by_id(target_id, scenario)
    targets = list(scenario["targets"])  # type: ignore[index]
    group_ids = group_ids_for_scenario(scenario)
    try:
        index = group_ids.index(str(group["id"]))
    except ValueError:
        index = drone
    return dict(targets[index % len(targets)])


def target_by_id(target_id: str, scenario: dict[str, object]) -> dict[str, object]:
    for target in scenario["targets"]:  # type: ignore[index]
        if str(target["id"]) == target_id:
            return dict(target)
    return dict(scenario["targets"][0])  # type: ignore[index]


def region_entry(region: dict[str, object], drone: int, phase: float) -> list[float]:
    center = list(region["center"])  # type: ignore[index]
    return [float(center[0]) + 0.5 * math.sin(phase + drone), float(center[1]), float(center[2])]


def region_sweep(region: dict[str, object], drone: int, timestamp: int) -> list[float]:
    center = list(region["center"])  # type: ignore[index]
    width, depth = [float(value) for value in region["size"]]  # type: ignore[index]
    phase = 0.030 * timestamp + 0.65 * drone
    return [
        float(center[0]) + 0.38 * width * math.sin(phase),
        float(center[1]) + 0.34 * depth * math.cos(phase * 0.75),
        float(center[2]) + 0.18 * math.sin(phase),
    ]


def orbit_target(position: list[float], drone: int, timestamp: int, radius: float) -> list[float]:
    angle = 2.0 * math.pi * (drone % 4) / 4.0 + 0.010 * timestamp
    return [
        float(position[0]) + radius * math.cos(angle),
        float(position[1]) + radius * math.sin(angle),
        float(position[2]) + 0.25 * math.sin(angle + 0.02 * timestamp),
    ]


def moving_tracking_target(scenario: dict[str, object], timestamp: int, target_id: str | None = None) -> list[float]:
    if target_id:
        target = target_by_id(target_id, scenario)
    else:
        target = tracking_target(scenario)
    pos = list(target["position"])  # type: ignore[index]
    vx = float(target.get("vx", 0.012))
    vy = float(target.get("vy", 0.008))
    start = int(float(target.get("move_start", 620)))
    return [
        float(pos[0]) + vx * max(0, timestamp - start),
        float(pos[1]) + vy * math.sin(timestamp * 0.03),
        float(pos[2]),
    ]


def tracking_target(scenario: dict[str, object]) -> dict[str, object]:
    targets = list(scenario["targets"])  # type: ignore[index]
    for target in targets:
        if str(target.get("role", "")).lower() == "tracking":
            return dict(target)
    return dict(targets[-1])


def relay_point(scenario: dict[str, object], drone: int, timestamp: int) -> list[float]:
    zone = scenario.get("weak_comm_zone") or {"center": [0.0, 0.0], "radius": 5.0}
    center = list(zone["center"])  # type: ignore[index]
    angle = 2.0 * math.pi * (drone % 4) / 4.0 + 0.006 * timestamp
    return [float(center[0]) + 5.0 * math.cos(angle), float(center[1]) + 5.0 * math.sin(angle), 6.0]


def base_recovery_point(scenario: dict[str, object], drone: int) -> list[float]:
    base = scenario["base"]  # type: ignore[index]
    center = list(base["center"])  # type: ignore[index]
    ox, oy = grid_offset(drone, swarm_size_from_scenario(scenario), spacing=1.35)
    return [float(center[0]) + ox, float(center[1]) + oy, max(1.6, float(center[2]))]


def blend_from_launch(launch: list[float], task_point: list[float], timestamp: int, steps: int) -> list[float]:
    progress = min(1.0, timestamp / max(1.0, steps * 0.14))
    smooth = progress * progress * (3.0 - 2.0 * progress)
    return [
        launch[0] + (task_point[0] - launch[0]) * smooth,
        launch[1] + (task_point[1] - launch[1]) * smooth,
        max(1.4, launch[2] + (task_point[2] - launch[2]) * smooth),
    ]


def pid_force(
    target: list[float],
    pos: tuple[float, float, float],
    vel: tuple[float, float, float],
    mass: float,
    max_force: float,
) -> list[float]:
    ax = clamp(1.15 * (target[0] - pos[0]) - 0.52 * vel[0], -3.2, 3.2)
    ay = clamp(1.15 * (target[1] - pos[1]) - 0.52 * vel[1], -3.2, 3.2)
    az = clamp(1.90 * (target[2] - pos[2]) - 0.72 * vel[2], -4.6, 4.8)
    fx = mass * ax
    fy = mass * ay
    fz = mass * (9.81 + az)
    fz = clamp(fz, mass * 9.81 * 0.78, max_force * 0.92)
    if pos[2] < 1.2:
        fz = max(fz, mass * 9.81 * 1.12)

    horizontal = math.hypot(fx, fy)
    horizontal_limit = math.sqrt(max(0.0, max_force * max_force - fz * fz))
    if horizontal > horizontal_limit > 0.0:
        scale = horizontal_limit / horizontal
        fx *= scale
        fy *= scale
    return [fx, fy, fz]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def proximity_flags(client: int, drone_ids: list[int], velocities: dict[int, tuple[float, float, float]]) -> dict[int, bool]:
    flags = {uid: False for uid in drone_ids}
    for index, left in enumerate(drone_ids):
        for right in drone_ids[index + 1 :]:
            if p.getClosestPoints(left, right, distance=0.80, physicsClientId=client):
                flags[left] = True
                flags[right] = True
    for uid, vel in velocities.items():
        if math.sqrt(sum(value * value for value in vel)) > 12.5:
            flags[uid] = True
    return flags


def signal_for(pos: tuple[float, float, float], drone: int, timestamp: int, steps: int, scenario: dict[str, object]) -> float:
    base = scenario["base"]  # type: ignore[index]
    base_center = list(base["center"])  # type: ignore[index]
    distance = math.hypot(pos[0] - float(base_center[0]), pos[1] - float(base_center[1]))
    signal = 97.0 - 0.82 * distance
    zone = scenario.get("weak_comm_zone")
    if isinstance(zone, dict):
        zone_center = list(zone["center"])  # type: ignore[index]
        zone_distance = math.hypot(pos[0] - float(zone_center[0]), pos[1] - float(zone_center[1]))
        start = int(float(zone.get("start", 620)))
        end = int(float(zone.get("end", 930)))
        if start <= timestamp <= end and zone_distance <= float(zone.get("radius", 0.0)):
            signal -= float(zone.get("penalty", 26.0)) + 4.0 * math.sin(0.4 * drone)
    low_energy = scenario.get("low_energy", {})
    low_start = int(float(low_energy.get("start", 740))) if isinstance(low_energy, dict) else 740
    low_end = int(float(low_energy.get("end", 930))) if isinstance(low_energy, dict) else 930
    if low_start <= timestamp <= low_end and drone in set(scenario.get("low_energy_drones", [])):  # type: ignore[arg-type]
        signal -= 9.0
    return min(100.0, max(16.0, signal))


def energy_drain(drone: int, timestamp: int, steps: int, speed: float, max_speed: float, scenario: dict[str, object]) -> float:
    drain = 0.026 + 0.016 * min(1.4, speed / max(0.1, max_speed))
    low_energy = scenario.get("low_energy", {})
    low_start = int(float(low_energy.get("start", 640))) if isinstance(low_energy, dict) else 640
    low_end = int(float(low_energy.get("end", 930))) if isinstance(low_energy, dict) else 930
    extra_drain = float(low_energy.get("extra_drain", 0.070)) if isinstance(low_energy, dict) else 0.070
    if low_start <= timestamp <= low_end and drone in set(scenario.get("low_energy_drones", [])):  # type: ignore[arg-type]
        drain += extra_drain
    if timestamp >= 930:
        drain += 0.020
    return drain


def grid_offset(index: int, count: int, spacing: float) -> tuple[float, float]:
    cols = max(1, int(math.ceil(math.sqrt(count))))
    return ((index % cols) - (cols - 1) / 2.0) * spacing, ((index // cols) - (cols - 1) / 2.0) * spacing


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_dict_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_event_log(path: Path, scenario: dict[str, object], steps: int) -> None:
    events = [
        (0, "mission_start", "Swarm launched from base", ""),
        (140, "enter_task_region", "Groups enter reconnaissance areas", ""),
        (260, "target_detected", "Target T1 detected", "T1"),
        (330, "target_confirmed", "Multi-UAV confirmation for T1", "T1"),
        (420, "target_detected", "Target T2 detected", "T2"),
        (480, "target_confirmed", "Multi-UAV confirmation for T2", "T2"),
        (540, "target_detected", "Target T3 detected", "T3"),
        (610, "target_confirmed", "Multi-UAV confirmation for T3", "T3"),
        (640, "continuous_tracking", "Continuous tracking task activated", "T3"),
        (700, "weak_signal", "Weak communication zone encountered", ""),
        (740, "low_battery", "Low-energy subset detected", ""),
        (780, "swarm_reconfiguration", "Relay and recovery behaviors activated", ""),
        (930, "return_required", "Return and recovery phase", ""),
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["timestamp", "event_type", "description", "target_id"])
        writer.writeheader()
        for timestamp, event_type, description, target_id in events:
            if timestamp < steps:
                writer.writerow(
                    {
                        "timestamp": timestamp,
                        "event_type": event_type,
                        "description": description,
                        "target_id": target_id,
                    }
                )


def state_similarity_rows(actual_rows: list[dict[str, object]], policy_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    actual = aggregate_by_timestamp(actual_rows)
    policy = aggregate_by_timestamp(policy_rows)
    common = sorted(set(actual) & set(policy))
    rows: list[dict[str, object]] = []
    for key, label in [
        ("velocity", "Mean velocity"),
        ("battery_level", "Mean battery"),
        ("signal_strength", "Mean signal"),
        ("collision_warning", "Collision warning rate"),
        ("z", "Mean altitude"),
    ]:
        actual_values = [actual[t][key] for t in common]
        policy_values = [policy[t][key] for t in common]
        mae = mean_abs_error(actual_values, policy_values)
        rmse = root_mean_square_error(actual_values, policy_values)
        span = max(actual_values) - min(actual_values) if actual_values else 0.0
        denom = span if span > 1e-9 else max(1.0, abs(sum(actual_values) / max(1, len(actual_values))))
        rows.append(
            {
                "metric": label,
                "actual_mean": round(sum(actual_values) / max(1, len(actual_values)), 6),
                "ubfq_policy_mean": round(sum(policy_values) / max(1, len(policy_values)), 6),
                "mae": round(mae, 6),
                "rmse": round(rmse, 6),
                "normalized_similarity": round(max(0.0, 1.0 - rmse / denom), 6),
            }
        )
    return rows


def aggregate_by_timestamp(rows: list[dict[str, object]]) -> dict[int, dict[str, float]]:
    sums: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))  # type: ignore[assignment]
    counts: dict[int, int] = defaultdict(int)
    for row in rows:
        timestamp = int(float(row["timestamp"]))
        counts[timestamp] += 1
        for key in ("velocity", "battery_level", "signal_strength", "collision_warning", "z"):
            sums[timestamp][key] += float(row[key])
    return {
        timestamp: {key: value / counts[timestamp] for key, value in values.items()}
        for timestamp, values in sums.items()
        if counts[timestamp]
    }


def mean_abs_error(left: list[float], right: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(left, right)) / max(1, len(left))


def root_mean_square_error(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)) / max(1, len(left)))


def plot_policy_state_timeseries(actual_rows: list[dict[str, object]], policy_rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    actual = aggregate_by_timestamp(actual_rows)
    policy = aggregate_by_timestamp(policy_rows)
    timestamps = sorted(set(actual) & set(policy))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), dpi=240)
    for ax, key, title, ylabel in [
        (axes[0][0], "velocity", "Velocity consistency", "m/s"),
        (axes[0][1], "battery_level", "Battery trend consistency", "%"),
        (axes[1][0], "signal_strength", "Signal trend consistency", "%"),
        (axes[1][1], "collision_warning", "Collision warning consistency", "rate"),
    ]:
        ax.plot(timestamps, [actual[t][key] for t in timestamps], color="#1f77b4", linewidth=1.8, label="PyBullet actual")
        ax.plot(timestamps, [policy[t][key] for t in timestamps], color="#d62728", linewidth=1.6, linestyle="--", label="UBF+Q driven")
        ax.set_title(title)
        ax.set_xlabel("Simulation step")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", linewidth=0.6)
    axes[0][0].legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_policy_metric_similarity(rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=240)
    labels = [str(row["metric"]) for row in rows]
    values = [float(row["normalized_similarity"]) for row in rows]
    ax.bar(labels, values, color="#4E79A7", width=0.62)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Normalized similarity")
    ax.set_title("UBF+Q driven rollout vs PyBullet actual data")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    ax.tick_params(axis="x", rotation=20)
    for index, value in enumerate(values):
        ax.text(index, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_policy_trajectory_overlay(
    actual_rows: list[dict[str, object]],
    policy_rows: list[dict[str, object]],
    scenario: dict[str, object],
    path: Path,
) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.6), dpi=240)
    draw_rectangle(ax, scenario["base"], edge="#202426", face="#d7dade", label="Base")  # type: ignore[index]
    for region in scenario["regions"]:  # type: ignore[index]
        draw_rectangle(ax, region, edge="#245f9d", face="#e7f0f8", label=str(region["label"]))
    for target in scenario["targets"]:  # type: ignore[index]
        x, y, _ = target["position"]
        ax.scatter([x], [y], marker="*", s=95, color="#b23b3b", zorder=5)
        ax.text(float(x) + 0.5, float(y) + 0.4, str(target["id"]), fontsize=8)

    for group_id in group_ids_for_rows(actual_rows, policy_rows, scenario):
        actual_track = group_centroid_track(actual_rows, group_id)
        policy_track = group_centroid_track(policy_rows, group_id)
        if actual_track:
            ax.plot(
                [point[0] for point in actual_track],
                [point[1] for point in actual_track],
                color=group_color(group_id),
                linewidth=1.5,
                label=f"{group_id} actual",
            )
        if policy_track:
            ax.plot(
                [point[0] for point in policy_track],
                [point[1] for point in policy_track],
                color=group_color(group_id),
                linewidth=1.3,
                linestyle="--",
                label=f"{group_id} UBF+Q",
            )
    ax.set_title("Group-centroid trajectory comparison")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.legend(loc="upper left", fontsize=6.6, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def group_centroid_track(rows: list[dict[str, object]], group_id: str) -> list[tuple[float, float]]:
    sums: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for row in rows:
        if row.get("group_id") != group_id:
            continue
        timestamp = int(float(row["timestamp"]))
        sums[timestamp][0] += float(row["x"])
        sums[timestamp][1] += float(row["y"])
        sums[timestamp][2] += 1.0
    return [(values[0] / values[2], values[1] / values[2]) for _, values in sorted(sums.items()) if values[2] > 0]


def plot_2d_scene(rows: list[dict[str, object]], scenario: dict[str, object], path: Path) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.6), dpi=300)
    draw_rectangle(ax, scenario["base"], edge="#202426", face="#d7dade", label="Base")  # type: ignore[index]
    for region in scenario["regions"]:  # type: ignore[index]
        center = list(region["center"])
        width, height = [float(value) for value in region["size"]]
        label_xy = (float(center[0]), float(center[1]) + height / 2.0 - 0.7)
        draw_rectangle(ax, region, edge="#245f9d", face="#e7f0f8", label=str(region["label"]), label_xy=label_xy)
    zone = scenario.get("weak_comm_zone")
    if isinstance(zone, dict) and float(zone.get("radius", 0.0)) > 0:
        circle = plt.Circle(tuple(zone["center"]), float(zone["radius"]), fill=False, linestyle="--", color="#b66d17", linewidth=1.4)
        ax.add_patch(circle)
        ax.text(
            float(zone["center"][0]),
            float(zone["center"][1]) - float(zone["radius"]) - 0.8,
            str(zone.get("label", "Weak communication\nzone")).replace(" ", "\n", 1),
            ha="center",
            va="top",
            fontsize=7,
            bbox=label_box(),
        )
    for target in scenario["targets"]:  # type: ignore[index]
        x, y, _ = target["position"]
        ax.scatter([x], [y], marker="*", s=110, color="#b23b3b", zorder=5)
        ax.text(float(x) + 0.5, float(y) + 0.4, str(target["id"]), fontsize=8)
    seen_groups: set[str] = set()
    for drone_id, track in tracks_by_drone(rows).items():
        group = str(track[0].get("group_id", "Gx"))
        label = group if group not in seen_groups else None
        seen_groups.add(group)
        ax.plot(
            [float(item["x"]) for item in track],
            [float(item["y"]) for item in track],
            linewidth=0.72,
            alpha=0.72,
            color=group_color(group),
            label=label,
        )
    ax.set_title("2D mission area and swarm trajectories")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.legend(loc="upper left", fontsize=7, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_3d_trajectory(
    rows: list[dict[str, object]],
    scenario: dict[str, object],
    path: Path,
    title: str = "3D swarm trajectories",
) -> None:
    setup_plot_style()
    fig = plt.figure(figsize=(8.8, 6.4), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    seen_groups: set[str] = set()
    for drone_id, track in tracks_by_drone(rows).items():
        group = str(track[0].get("group_id", "Gx"))
        label = group if group not in seen_groups else None
        seen_groups.add(group)
        ax.plot(
            [float(item["x"]) for item in track],
            [float(item["y"]) for item in track],
            [float(item["z"]) for item in track],
            linewidth=0.74,
            alpha=0.78,
            color=group_color(group),
            label=label,
        )
    for target in scenario["targets"]:  # type: ignore[index]
        x, y, z = target["position"]
        ax.scatter([x], [y], [z], marker="*", s=70, color="#b23b3b")
        ax.text(float(x), float(y), float(z) + 0.3, str(target["id"]), fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Altitude (m)")
    ax.view_init(elev=24, azim=-54)
    ax.legend(loc="upper left", fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_event_timeline(event_log: Path, path: Path) -> None:
    setup_plot_style()
    events = []
    with event_log.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            events.append(row)
    categories = list(dict.fromkeys(row["event_type"] for row in events))
    category_y = {name: index for index, name in enumerate(categories)}
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    for row in events:
        timestamp = float(row["timestamp"])
        event_type = row["event_type"]
        y = category_y[event_type]
        ax.scatter([timestamp], [y], s=42, color="#245f9d")
        ax.vlines(timestamp, y - 0.25, y + 0.25, color="#245f9d", linewidth=1.0)
        label = row["target_id"] or row["description"].split()[0]
        ax.text(timestamp + 8, y + 0.05, label, fontsize=7)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels([name.replace("_", " ") for name in categories])
    ax.set_xlabel("Simulation step")
    ax.set_title("Discrete event timeline")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_rectangle(
    ax: plt.Axes,
    item: object,
    edge: str,
    face: str,
    label: str,
    label_xy: tuple[float, float] | None = None,
) -> None:
    data = dict(item)  # type: ignore[arg-type]
    center = list(data["center"])
    width, height = [float(value) for value in data["size"]]
    rect = plt.Rectangle(
        (float(center[0]) - width / 2, float(center[1]) - height / 2),
        width,
        height,
        edgecolor=edge,
        facecolor=face,
        linewidth=1.4,
        alpha=0.7,
    )
    ax.add_patch(rect)
    x, y = label_xy if label_xy else (float(center[0]), float(center[1]))
    ax.text(x, y, label, ha="center", va="center", fontsize=7.5, bbox=label_box())


def label_box() -> dict[str, object]:
    return {"boxstyle": "square,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.78}


def group_color(group_id: str) -> str:
    palette = [
        "#1f77b4",
        "#2ca02c",
        "#9467bd",
        "#d62728",
        "#ff7f0e",
        "#17becf",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
    ]
    digits = "".join(ch for ch in group_id if ch.isdigit())
    if digits:
        return palette[(int(digits) - 1) % len(palette)]
    return palette[sum(ord(ch) for ch in group_id) % len(palette)]


def group_ids_for_scenario(scenario: dict[str, object]) -> list[str]:
    groups = scenario.get("groups", {})
    return [str(group_id) for group_id in groups] if isinstance(groups, dict) else []


def group_ids_for_rows(
    actual_rows: list[dict[str, object]],
    policy_rows: list[dict[str, object]],
    scenario: dict[str, object],
) -> list[str]:
    ordered = group_ids_for_scenario(scenario)
    seen = set(ordered)
    for row in [*actual_rows, *policy_rows]:
        group_id = str(row.get("group_id", ""))
        if group_id and group_id not in seen:
            ordered.append(group_id)
            seen.add(group_id)
    return ordered


def swarm_size_from_scenario(scenario: dict[str, object]) -> int:
    max_drone = -1
    groups = scenario.get("groups", {})
    if isinstance(groups, dict):
        for group in groups.values():
            for drone in group.get("drones", []):
                max_drone = max(max_drone, int(drone))
    return max(1, max_drone + 1)


def tracks_by_drone(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    tracks: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        tracks.setdefault(str(row["drone_id"]), []).append(row)
    return tracks


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#202426",
            "axes.linewidth": 0.8,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "savefig.bbox": "tight",
        }
    )


def write_markdown_report(path: Path, summary: dict[str, object]) -> None:
    outputs = summary["outputs"]  # type: ignore[index]
    figures = outputs["figures"]  # type: ignore[index]
    policy_comparison = outputs["policy_comparison"]  # type: ignore[index]
    lines = [
        "# PyBullet UAV Swarm Paper Experiment",
        "",
        "## Scenario",
        "",
        "A fixed UAV swarm reconnaissance-confirmation-tracking scenario is simulated in PyBullet.",
        "The swarm launches from a base, enters reconnaissance regions, detects three targets, performs multi-UAV confirmation, tracks the final target, and handles weak communication plus low-energy recovery events.",
        "",
        "## Data Policy",
        "",
        str(summary["data_policy"]),
        "",
        "## Core Outputs",
        "",
        f"- Trajectory CSV: `{outputs['trajectory_csv']}`",
        f"- Event log CSV: `{outputs['event_log_csv']}`",
        f"- Validation dataset ZIP: `{outputs['validation_zip']}`",
        f"- Per-run trajectory directory: `{outputs['run_data_dir']}`",
        f"- 2D figure: `{figures['two_dimensional_scene']}`",
        f"- 3D figure: `{figures['three_dimensional_trajectory']}`",
        f"- Timeline figure: `{figures['event_timeline']}`",
        "",
        "## UBF+Q Driven Comparison",
        "",
        json.dumps(policy_comparison, ensure_ascii=False, indent=2),
        "",
        "## Validation",
        "",
        json.dumps(outputs["validation"], ensure_ascii=False, indent=2),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def rewrite_archive_summary_policy(summary_path: Path, validation_zip: Path) -> None:
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    report["data_policy"] = DATA_POLICY
    report["archive"] = f"{validation_zip.resolve()} (generated by run_paper_pybullet_experiment.py)"
    report["source_dataset_role"] = "PyBullet generated intermediate validation package"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def run_python(args: list[str]) -> None:
    result = subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)


def print_terminal_summary(summary_path: Path, summary: dict[str, object]) -> None:
    outputs = summary["outputs"]  # type: ignore[index]
    figures = outputs["figures"]  # type: ignore[index]
    validation = outputs["validation"]  # type: ignore[index]
    policy_comparison = outputs["policy_comparison"]  # type: ignore[index]
    lines = [
        "PyBullet 论文实验完成。",
        f"数据来源: 本地 PyBullet 固定场景 + UAV 模型资产，不需要外部数据集。",
        f"模型资产: {summary['asset_source']}",
        f"样本规模: {summary['rows']} 行，{summary['runs']} 次重复试验，{summary['drones']} 架无人机，{summary['steps']} 个仿真步。",
        f"轨迹数据: {outputs['trajectory_csv']}",
        f"单次试验数据目录: {outputs['run_data_dir']}",
        f"事件日志: {outputs['event_log_csv']}",
        f"2D 图: {figures['two_dimensional_scene']}",
        f"3D 图: {figures['three_dimensional_trajectory']}",
        f"事件时间线: {figures['event_timeline']}",
        f"实验摘要: {summary_path.resolve()}",
    ]
    if validation["status"] == "completed":  # type: ignore[index]
        lines.extend(
            [
                f"UBF 验证摘要: {validation['archive_summary']}",  # type: ignore[index]
                f"六维指标摘要: {validation['six_dimension_summary']}",  # type: ignore[index]
                f"六维报告: {validation['six_dimension_report']}",  # type: ignore[index]
            ]
        )
    else:
        lines.append("UBF 验证: 已跳过。")
    if policy_comparison["status"] == "completed":  # type: ignore[index]
        policy_figures = policy_comparison["figures"]  # type: ignore[index]
        lines.extend(
            [
                f"UBF+Q 驱动数据: {policy_comparison['ubfq_policy_data']}",  # type: ignore[index]
                f"实际/UBF+Q 指标对比: {policy_comparison['metric_csv']}",  # type: ignore[index]
                f"实际/UBF+Q 时序对比图: {policy_figures['state_timeseries']}",
                f"实际/UBF+Q 轨迹对比图: {policy_figures['trajectory_overlay']}",
            ]
        )
    else:
        lines.append("UBF+Q 驱动对比: 已跳过。")
    print("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
