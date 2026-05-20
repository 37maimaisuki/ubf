from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

from simulation_config import write_simulation_config_xml


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SCALES = (20, 50, 100)
SUMMARY_METRICS = [
    "velocity_rmse",
    "battery_rmse",
    "signal_rmse",
    "collision_rmse",
    "altitude_rmse",
    "metric_similarity",
    "trajectory_rmse",
    "trajectory_consistency",
    "dtw_distance",
    "dtw_similarity",
    "behavior_similarity",
    "collision_warning_rate",
    "low_battery_rate",
    "low_signal_rate",
    "constraint_proxy_rate",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reviewer-requested complex UAV swarm experiments at 20/50/100 node scales."
    )
    parser.add_argument("--scales", nargs="+", type=int, default=list(DEFAULT_SCALES))
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--sim-hz", type=int, default=60)
    parser.add_argument("--control-hz", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260519)
    parser.add_argument("--out-root", default="outputs/reviewer_complex_experiments")
    parser.add_argument("--models-dir", default="inputs/uav_models")
    parser.add_argument("--dtw-stride", type=int, default=5)
    parser.add_argument("--skip-run", action="store_true", help="Only aggregate existing outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_root = resolve(args.out_root)
    config_dir = PROJECT_ROOT / "inputs" / "reviewer_complex"
    log_dir = out_root / "logs"
    config_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for scale in args.scales:
        runtime = build_runtime(scale, args)
        scenario = build_complex_scenario(scale, args.steps)
        config_path = config_dir / f"reviewer_complex_{scale}_uav.xml"
        write_simulation_config_xml(config_path, runtime, scenario)
        command = [
            sys.executable,
            str(PROJECT_ROOT / "run_policy_trajectory_figures.py"),
            "--config",
            str(config_path),
        ]
        if not args.skip_run:
            run_command(command, log_dir / f"uav{scale}_stdout.log", log_dir / f"uav{scale}_stderr.log")
        manifest.append(
            {
                "scale": scale,
                "config": str(config_path.resolve()),
                "out_dir": str(resolve(runtime["out_dir"]).resolve()),
                "command": command,
            }
        )

    per_run_rows: list[dict[str, Any]] = []
    for item in manifest:
        per_run_rows.extend(collect_scale_metrics(Path(item["out_dir"]), int(item["scale"]), args.runs, args.dtw_stride))

    summary_rows = summarize_rows(per_run_rows)
    write_dict_rows(out_root / "reviewer_complex_per_run_metrics.csv", per_run_rows)
    write_dict_rows(out_root / "reviewer_complex_summary.csv", summary_rows)
    summary = {
        "status": "completed",
        "reviewer_experimental_design_requirements": [
            f"Scale experiments at {', '.join(str(scale) for scale in args.scales)} UAV nodes.",
            "At least 10 repeated trials per setting and mean plus standard deviation reporting.",
            "Complex scenario with reconnaissance, strike/effect assessment, tracking, relay, low-energy recovery, and evacuation tasks.",
            "RMSE, DTW, behavior similarity, trajectory consistency, and constraint-stress proxy metrics.",
        ],
        "parameters": {
            "scales": args.scales,
            "runs": args.runs,
            "steps": args.steps,
            "episodes": args.episodes,
            "sim_hz": args.sim_hz,
            "control_hz": args.control_hz,
            "seed": args.seed,
            "dtw_stride": args.dtw_stride,
        },
        "manifest": manifest,
        "outputs": {
            "per_run_metrics": str((out_root / "reviewer_complex_per_run_metrics.csv").resolve()),
            "summary_csv": str((out_root / "reviewer_complex_summary.csv").resolve()),
            "report": str((out_root / "reviewer_complex_report.md").resolve()),
        },
    }
    (out_root / "reviewer_complex_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_root / "reviewer_complex_report.md", summary, summary_rows)
    print(f"Reviewer complex experiment summary: {(out_root / 'reviewer_complex_summary.csv').resolve()}")
    print(f"Reviewer complex experiment report: {(out_root / 'reviewer_complex_report.md').resolve()}")
    return 0


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def build_runtime(scale: int, args: argparse.Namespace) -> dict[str, object]:
    return {
        "models_dir": args.models_dir,
        "out_dir": str(Path(args.out_root) / f"uav{scale}"),
        "drones": scale,
        "steps": args.steps,
        "runs": args.runs,
        "episodes": args.episodes,
        "sim_hz": args.sim_hz,
        "control_hz": args.control_hz,
        "seed": args.seed + scale,
    }


def build_complex_scenario(scale: int, steps: int) -> dict[str, object]:
    groups = split_groups(scale, 4)
    end_step = max(120, int(steps))

    def at(fraction: float) -> int:
        return min(end_step, max(0, int(round(end_step * fraction))))

    group_ids = ["G1", "G2", "G3", "G4"]
    regions = [
        {"id": "region_alpha", "label": "Recon Alpha", "center": [-22.0, 9.0, 4.7], "size": [18.0, 12.0]},
        {"id": "region_bravo", "label": "Recon Bravo", "center": [0.0, 14.0, 4.9], "size": [17.0, 12.0]},
        {"id": "region_charlie", "label": "Tracking Charlie", "center": [21.0, 5.0, 5.1], "size": [16.0, 11.0]},
        {"id": "region_delta", "label": "Support Delta", "center": [11.0, -11.0, 4.8], "size": [16.0, 12.0]},
    ]
    targets = [
        {"id": "T1", "label": "Target 1", "position": [-24.0, 10.0, 4.7], "detect_time": at(0.24), "confirm_time": at(0.36)},
        {"id": "T2", "label": "Target 2", "position": [-1.5, 15.0, 4.9], "detect_time": at(0.30), "confirm_time": at(0.42)},
        {
            "id": "T3",
            "label": "Target 3",
            "position": [21.0, 5.0, 5.1],
            "detect_time": at(0.42),
            "confirm_time": at(0.54),
            "vx": 0.012,
            "vy": 0.008,
            "move_start": at(0.62),
        },
        {
            "id": "T4",
            "label": "Target 4",
            "position": [11.0, -11.0, 4.8],
            "detect_time": at(0.50),
            "confirm_time": at(0.62),
            "vx": -0.010,
            "vy": 0.010,
            "move_start": at(0.62),
        },
    ]
    group_map: dict[str, dict[str, object]] = {}
    for index, group_id in enumerate(group_ids):
        group_map[group_id] = {
            "drones": groups[index],
            "role": ["search-strike-alpha", "search-strike-bravo", "track-charlie", "relay-recovery-delta"][index],
            "region": regions[index]["id"],
            "target": targets[index]["id"],
        }

    low_energy_drones = list(range(max(0, scale - max(4, scale // 4)), scale))
    relay_drones = tail(group_map["G1"]["drones"], 2) + tail(group_map["G2"]["drones"], 2) + tail(group_map["G4"]["drones"], 3)
    return {
        "name": f"Reviewer complex reconnaissance-strike-evacuation scenario ({scale} UAVs)",
        "base": {"id": "base", "label": "Base", "center": [-28.0, -20.0, 1.6], "size": [16.0, 11.0]},
        "regions": regions,
        "targets": targets,
        "weak_comm_zone": {
            "id": "weak_comm",
            "label": "Weak Communication Zone",
            "center": [2.0, -2.0],
            "radius": 11.0,
            "start": at(0.65),
            "end": at(0.90),
            "penalty": 28.0,
        },
        "low_energy_drones": low_energy_drones,
        "low_energy": {"start": at(0.64), "end": at(0.94), "extra_drain": 0.06},
        "groups": group_map,
        "tasks": [
            task("launch", "Launch to four operating regions", "launch", 0, at(0.15), "*", "group", "", "exploration", "grid"),
            task("parallel_recon", "Parallel reconnaissance", "search", at(0.15), at(0.32), "*", "group", "", "exploration", "random"),
            task("confirm_alpha", "G1 confirms T1", "confirm", at(0.32), at(0.50), "G1", "group", "T1", "surveillance", "circle", 3.0),
            task("confirm_bravo", "G2 confirms T2", "confirm", at(0.32), at(0.50), "G2", "group", "T2", "surveillance", "circle", 3.0),
            task("track_charlie", "G3 tracks moving T3", "track", at(0.32), at(0.65), "G3", "group", "T3", "surveillance", "circle", 3.5),
            task("confirm_delta", "G4 confirms T4", "confirm", at(0.38), at(0.65), "G4", "group", "T4", "surveillance", "circle", 3.2),
            task("strike_alpha", "G1 strike/effect assessment for T1", "strike", at(0.50), at(0.65), "G1", "group", "T1", "strike", "circle", 1.8),
            task("strike_bravo", "G2 strike/effect assessment for T2", "strike", at(0.50), at(0.65), "G2", "group", "T2", "strike", "circle", 1.8),
            task(
                "relay_support",
                "Selected relay support through weak communication zone",
                "relay",
                at(0.65),
                at(0.82),
                "G1,G2,G4",
                "group",
                "",
                "surveillance",
                "line",
                drones=relay_drones,
            ),
            task("tracking_support", "G1/G2 reinforce T3 tracking", "track", at(0.65), at(0.82), "G1,G2", "region_charlie", "T3", "surveillance", "line", 3.6),
            task("low_energy_recovery", "G4 low-energy recovery", "return", at(0.65), at(0.94), "G4", "group", "T4", "return", "line"),
            task("evacuation", "Full swarm evacuation and recovery", "return", at(0.82), end_step, "*", "group", "", "return", "line"),
        ],
    }


def split_groups(total: int, groups: int) -> list[list[int]]:
    base = total // groups
    remainder = total % groups
    result: list[list[int]] = []
    start = 0
    for index in range(groups):
        size = base + (1 if index < remainder else 0)
        result.append(list(range(start, start + size)))
        start += size
    return result


def tail(values: object, count: int) -> list[int]:
    items = list(values) if isinstance(values, list) else []
    return [int(value) for value in items[-count:]]


def task(
    task_id: str,
    label: str,
    task_type: str,
    start: int,
    end: int,
    groups: str,
    region: str,
    target: str,
    mission_status: str,
    formation: str,
    radius: float = 0.0,
    drones: list[int] | None = None,
) -> dict[str, object]:
    return {
        "id": task_id,
        "label": label,
        "type": task_type,
        "start": start,
        "end": end,
        "groups": groups,
        "drones": drones or [],
        "region": region,
        "target": target,
        "mission_status": mission_status,
        "formation": formation,
        "radius": radius,
    }


def run_command(command: list[str], stdout_path: Path, stderr_path: Path) -> None:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr, text=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, command)


def collect_scale_metrics(out_dir: Path, scale: int, runs: int, dtw_stride: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id in range(runs):
        actual = load_run_metrics(out_dir / "data" / "runs" / f"run_{run_id:02d}_actual_trajectory.csv")
        for method, filename in [
            ("UBF+Q-learning", f"run_{run_id:02d}_ubfq_policy_trajectory.csv"),
            ("BehaviorTree+Q-learning", f"run_{run_id:02d}_bt_q_policy_trajectory.csv"),
        ]:
            policy = load_run_metrics(out_dir / "policy_comparison" / "runs" / filename)
            row = compare_run_metrics(actual, policy, dtw_stride)
            row.update({"scale": scale, "method": method, "run_id": run_id})
            rows.append(row)
    return rows


def load_run_metrics(path: Path) -> dict[str, Any]:
    sums: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: Counter[int] = Counter()
    phases: Counter[str] = Counter()
    total = 0
    collision = 0
    low_battery = 0
    low_signal = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            timestamp = int(float(row["timestamp"]))
            counts[timestamp] += 1
            total += 1
            for key in ("x", "y", "z", "velocity", "battery_level", "signal_strength", "collision_warning"):
                sums[timestamp][key] += float(row[key])
            phases[str(row.get("phase", ""))] += 1
            collision += 1 if float(row["collision_warning"]) >= 0.5 else 0
            low_battery += 1 if float(row["battery_level"]) < 50.0 else 0
            low_signal += 1 if float(row["signal_strength"]) < 50.0 else 0
    series = {
        timestamp: {key: value / counts[timestamp] for key, value in values.items()}
        for timestamp, values in sums.items()
    }
    return {
        "path": str(path.resolve()),
        "series": series,
        "phases": phases,
        "collision_warning_rate": collision / max(1, total),
        "low_battery_rate": low_battery / max(1, total),
        "low_signal_rate": low_signal / max(1, total),
        "constraint_proxy_rate": (collision + low_battery + low_signal) / max(1, total * 3),
    }


def compare_run_metrics(actual: dict[str, Any], policy: dict[str, Any], dtw_stride: int) -> dict[str, float]:
    actual_series = actual["series"]
    policy_series = policy["series"]
    common = sorted(set(actual_series) & set(policy_series))
    metric_rows: dict[str, float] = {}
    similarities: list[float] = []
    for source_key, metric_name in [
        ("velocity", "velocity_rmse"),
        ("battery_level", "battery_rmse"),
        ("signal_strength", "signal_rmse"),
        ("collision_warning", "collision_rmse"),
        ("z", "altitude_rmse"),
    ]:
        left = [actual_series[t][source_key] for t in common]
        right = [policy_series[t][source_key] for t in common]
        rmse = root_mean_square_error(left, right)
        span = max(left) - min(left) if left else 0.0
        denom = span if span > 1e-9 else max(1.0, abs(sum(left) / max(1, len(left))))
        similarity = max(0.0, 1.0 - rmse / denom)
        metric_rows[metric_name] = round(rmse, 6)
        similarities.append(similarity)

    actual_xyz = [(actual_series[t]["x"], actual_series[t]["y"], actual_series[t]["z"]) for t in common]
    policy_xyz = [(policy_series[t]["x"], policy_series[t]["y"], policy_series[t]["z"]) for t in common]
    trajectory_rmse = vector_rmse(actual_xyz, policy_xyz)
    span = spatial_span(actual_xyz)
    dtw_distance = dtw_path_distance(actual_xyz[::dtw_stride], policy_xyz[::dtw_stride])
    metric_rows.update(
        {
            "metric_similarity": round(sum(similarities) / max(1, len(similarities)), 6),
            "trajectory_rmse": round(trajectory_rmse, 6),
            "trajectory_consistency": round(max(0.0, 1.0 - trajectory_rmse / max(1.0, span)), 6),
            "dtw_distance": round(dtw_distance, 6),
            "dtw_similarity": round(max(0.0, 1.0 - dtw_distance / max(1.0, span)), 6),
            "behavior_similarity": round(distribution_similarity(actual["phases"], policy["phases"]), 6),
            "collision_warning_rate": round(float(policy["collision_warning_rate"]), 6),
            "low_battery_rate": round(float(policy["low_battery_rate"]), 6),
            "low_signal_rate": round(float(policy["low_signal_rate"]), 6),
            "constraint_proxy_rate": round(float(policy["constraint_proxy_rate"]), 6),
        }
    )
    return metric_rows


def root_mean_square_error(left: list[float], right: list[float]) -> float:
    common = min(len(left), len(right))
    if common == 0:
        return 0.0
    return math.sqrt(sum((left[index] - right[index]) ** 2 for index in range(common)) / common)


def vector_rmse(left: list[tuple[float, float, float]], right: list[tuple[float, float, float]]) -> float:
    common = min(len(left), len(right))
    if common == 0:
        return 0.0
    total = 0.0
    for index in range(common):
        total += squared_distance(left[index], right[index])
    return math.sqrt(total / common)


def squared_distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return (left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2 + (left[2] - right[2]) ** 2


def spatial_span(points: list[tuple[float, float, float]]) -> float:
    if not points:
        return 1.0
    xs, ys, zs = zip(*points)
    return math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)


def dtw_path_distance(left: list[tuple[float, float, float]], right: list[tuple[float, float, float]]) -> float:
    if not left or not right:
        return 0.0
    previous = [math.inf] * (len(right) + 1)
    previous[0] = 0.0
    for point_left in left:
        current = [math.inf] * (len(right) + 1)
        for j, point_right in enumerate(right, start=1):
            cost = math.sqrt(squared_distance(point_left, point_right))
            current[j] = cost + min(current[j - 1], previous[j], previous[j - 1])
        previous = current
    return previous[-1] / max(len(left), len(right))


def distribution_similarity(left: Counter[str], right: Counter[str]) -> float:
    left_total = sum(left.values())
    right_total = sum(right.values())
    labels = set(left) | set(right)
    distance = 0.0
    for label in labels:
        distance += abs(left[label] / max(1, left_total) - right[label] / max(1, right_total))
    return max(0.0, 1.0 - 0.5 * distance)


def summarize_rows(per_run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_run_rows:
        grouped[(int(row["scale"]), str(row["method"]))].append(row)
    summaries: list[dict[str, Any]] = []
    for (scale, method), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {"scale": scale, "method": method, "runs": len(rows)}
        for metric in SUMMARY_METRICS:
            values = [float(row[metric]) for row in rows]
            summary[f"{metric}_mean"] = round(statistics.fmean(values), 6)
            summary[f"{metric}_std"] = round(statistics.stdev(values), 6) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def write_dict_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Reviewer Complex Experiment Report",
        "",
        "## Design",
        "",
        f"- Scales: {', '.join(str(item) for item in summary['parameters']['scales'])} UAVs",
        f"- Repeats: {summary['parameters']['runs']} runs per scale",
        f"- Steps per run: {summary['parameters']['steps']}",
        f"- Q-learning episodes: {summary['parameters']['episodes']}",
        f"- PyBullet/control frequency: {summary['parameters']['sim_hz']} Hz / {summary['parameters']['control_hz']} Hz",
        f"- DTW downsample stride: {summary['parameters']['dtw_stride']}",
        "",
        "## Summary",
        "",
        "| Scale | Method | Trajectory RMSE | DTW | Metric similarity | Behavior similarity | Constraint proxy | Collision warning |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {scale} | {method} | {trm:.4f} +/- {trs:.4f} | {dtw:.4f} +/- {dtws:.4f} | {ms:.4f} +/- {mss:.4f} | {bs:.4f} +/- {bss:.4f} | {cp:.4f} +/- {cps:.4f} | {cw:.4f} +/- {cws:.4f} |".format(
                scale=row["scale"],
                method=row["method"],
                trm=row["trajectory_rmse_mean"],
                trs=row["trajectory_rmse_std"],
                dtw=row["dtw_distance_mean"],
                dtws=row["dtw_distance_std"],
                ms=row["metric_similarity_mean"],
                mss=row["metric_similarity_std"],
                bs=row["behavior_similarity_mean"],
                bss=row["behavior_similarity_std"],
                cp=row["constraint_proxy_rate_mean"],
                cps=row["constraint_proxy_rate_std"],
                cw=row["collision_warning_rate_mean"],
                cws=row["collision_warning_rate_std"],
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Constraint proxy combines collision warnings, low battery samples, and low signal samples because the trajectory CSV does not store direct hard-constraint violation counts.",
            "- Current executable baselines are UBF+Q-learning and BehaviorTree+Q-learning. FSM/PPO/DRL are reviewer-requested future baselines unless implemented as separate validated controllers.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
