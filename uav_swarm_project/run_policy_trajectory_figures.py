from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt

from run_archive_only_validation import ArchiveQLearner, QConfig, load_states
from simulation_config import DEFAULT_RUNTIME, load_simulation_config_xml, scenario_with_default_tasks, write_simulation_config_xml
from run_paper_pybullet_experiment import (
    PROJECT_ROOT,
    aggregate_by_timestamp,
    extract_assets,
    group_color,
    load_model_profile,
    paper_scenario,
    plot_2d_scene,
    plot_3d_trajectory,
    plot_policy_trajectory_overlay,
    run_btq_policy_pybullet_scene,
    run_fixed_pybullet_scene,
    run_ubfq_policy_pybullet_scene,
    setup_plot_style,
    state_similarity_rows,
    write_dict_rows,
    write_rows,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the three policy-trajectory simulation figures.")
    parser.add_argument("--config", default="inputs/simulation_config.xml", help="XML simulation config file.")
    parser.add_argument("--write-default-config", default="", help="Write a default XML config to this path and exit.")
    parser.add_argument("--models-dir", default=None, help="Override UAV model asset directory.")
    parser.add_argument("--out-dir", default=None, help="Override experiment output root.")
    parser.add_argument("--drones", type=int, default=None, help="Override number of UAVs in the swarm.")
    parser.add_argument("--steps", type=int, default=None, help="Override PyBullet simulation output steps per run.")
    parser.add_argument("--runs", type=int, default=None, help="Override repeated rollouts to draw in each figure.")
    parser.add_argument("--episodes", type=int, default=None, help="Override Q-learning training episodes.")
    parser.add_argument("--sim-hz", type=int, default=None, help="Override PyBullet simulation frequency.")
    parser.add_argument("--control-hz", type=int, default=None, help="Override waypoint control frequency.")
    parser.add_argument("--seed", type=int, default=None, help="Override base random seed.")
    parser.add_argument("--smoke", action="store_true", help="Fast check mode with smaller parameters.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.write_default_config:
        write_simulation_config_xml(resolve(args.write_default_config), DEFAULT_RUNTIME, paper_scenario())
        print(f"默认 XML 配置已生成: {resolve(args.write_default_config)}")
        return 0

    runtime, scenario = load_runtime_and_scenario(args.config)
    apply_cli_overrides(runtime, args)
    if args.smoke:
        runtime["drones"] = min(int(runtime["drones"]), 6)
        runtime["steps"] = min(int(runtime["steps"]), 120)
        runtime["runs"] = 1
        runtime["episodes"] = min(int(runtime["episodes"]), 2)

    out_root = resolve(runtime["out_dir"])
    data_dir = out_root / "data"
    run_data_dir = data_dir / "runs"
    figure_dir = out_root / "figures"
    comparison_dir = out_root / "policy_comparison"
    comparison_run_dir = comparison_dir / "runs"
    analysis_dir = out_root / "analysis"
    asset_dir = out_root / "assets"
    for path in (data_dir, run_data_dir, figure_dir, comparison_dir, comparison_run_dir, analysis_dir, asset_dir):
        path.mkdir(parents=True, exist_ok=True)

    asset_source = extract_assets(resolve(runtime["models_dir"]), asset_dir)
    model_profile = load_model_profile(asset_dir)

    actual_rows: list[dict[str, object]] = []
    actual_runs: list[dict[str, object]] = []
    for run_id in range(max(1, int(runtime["runs"]))):
        run_rows, run_summary = run_fixed_pybullet_scene(
            asset_dir=asset_dir,
            model_profile=model_profile,
            scenario=scenario,
            drones=int(runtime["drones"]),
            steps=int(runtime["steps"]),
            sim_hz=int(runtime["sim_hz"]),
            control_hz=int(runtime["control_hz"]),
            run_id=run_id,
            seed=int(runtime["seed"]) + run_id,
        )
        run_csv = run_data_dir / f"run_{run_id:02d}_actual_trajectory.csv"
        write_rows(run_csv, run_rows)
        run_summary["trajectory_csv"] = str(run_csv.resolve())
        actual_rows.extend(run_rows)
        actual_runs.append(run_summary)

    trajectory_csv = data_dir / "swarm_trajectory.csv"
    write_rows(trajectory_csv, actual_rows)
    states = load_states(trajectory_csv)

    q_config = QConfig(episodes=int(runtime["episodes"]), seed=int(runtime["seed"]))
    ubf_model = ArchiveQLearner("ubf_q", q_config)
    ubf_model.train(states)
    bt_model = ArchiveQLearner("bt_q", q_config)
    bt_model.train(states)

    ubf_rows, ubf_runs = run_policy_rollouts(
        mode="ubf",
        comparison_run_dir=comparison_run_dir,
        asset_dir=asset_dir,
        model_profile=model_profile,
        scenario=scenario,
        drones=int(runtime["drones"]),
        steps=int(runtime["steps"]),
        sim_hz=int(runtime["sim_hz"]),
        control_hz=int(runtime["control_hz"]),
        runs=max(1, int(runtime["runs"])),
        seed=int(runtime["seed"]) + 1000,
        model=ubf_model,
    )
    bt_rows, bt_runs = run_policy_rollouts(
        mode="bt",
        comparison_run_dir=comparison_run_dir,
        asset_dir=asset_dir,
        model_profile=model_profile,
        scenario=scenario,
        drones=int(runtime["drones"]),
        steps=int(runtime["steps"]),
        sim_hz=int(runtime["sim_hz"]),
        control_hz=int(runtime["control_hz"]),
        runs=max(1, int(runtime["runs"])),
        seed=int(runtime["seed"]) + 1000,
        model=bt_model,
    )

    ubf_csv = comparison_dir / "ubf_q_policy_trajectory.csv"
    bt_csv = comparison_dir / "behavior_tree_q_policy_trajectory.csv"
    ubf_metrics_csv = comparison_dir / "actual_vs_ubfq_metrics.csv"
    bt_metrics_csv = comparison_dir / "actual_vs_btq_metrics.csv"
    write_rows(ubf_csv, ubf_rows)
    write_rows(bt_csv, bt_rows)
    ubf_metrics = relabel_similarity_rows(state_similarity_rows(actual_rows, ubf_rows), "pybullet_actual", "ubf_q_policy")
    bt_metrics = relabel_similarity_rows(state_similarity_rows(actual_rows, bt_rows), "pybullet_actual", "behavior_tree_q_policy")
    write_dict_rows(ubf_metrics_csv, ubf_metrics)
    write_dict_rows(bt_metrics_csv, bt_metrics)

    figures = {
        "actual_2d": figure_dir / "fig_2d_actual_trajectory.png",
        "actual_3d": figure_dir / "fig_3d_actual_trajectory.png",
        "ubf_q_2d": comparison_dir / "fig_2d_ubf_q_policy_trajectory.png",
        "behavior_tree_q_3d": comparison_dir / "fig_3d_behavior_tree_q_policy_trajectory.png",
        "behavior_tree_q_2d": comparison_dir / "fig_2d_behavior_tree_q_policy_trajectory.png",
        "ubf_q_3d": comparison_dir / "fig_3d_ubf_q_policy_trajectory.png",
        "actual_ubf_q_overlay": comparison_dir / "fig_ubfq_actual_trajectory_overlay.png",
        "actual_bt_q_overlay": comparison_dir / "fig_btq_actual_trajectory_overlay.png",
        "actual_ubf_q_state_timeseries": comparison_dir / "fig_ubfq_actual_state_timeseries.png",
        "actual_bt_q_state_timeseries": comparison_dir / "fig_btq_actual_state_timeseries.png",
        "actual_ubf_q_metric_similarity": comparison_dir / "fig_ubfq_actual_metric_similarity.png",
        "actual_bt_q_metric_similarity": comparison_dir / "fig_btq_actual_metric_similarity.png",
        "group_summary_statistics": analysis_dir / "fig_group_summary_statistics.png",
        "policy_action_distribution": analysis_dir / "fig_policy_action_distribution.png",
        "mission_phase_distribution": analysis_dir / "fig_mission_phase_distribution.png",
        "task_timeline": analysis_dir / "fig_task_timeline.png",
    }
    plot_2d_scene(actual_rows, scenario, figures["actual_2d"])
    plot_3d_trajectory(actual_rows, scenario, figures["actual_3d"], title="PyBullet actual 3D swarm trajectories")
    plot_2d_scene(ubf_rows, scenario, figures["ubf_q_2d"])
    plot_2d_scene(bt_rows, scenario, figures["behavior_tree_q_2d"])
    plot_3d_trajectory(
        bt_rows,
        scenario,
        figures["behavior_tree_q_3d"],
        title="Behavior tree+Q driven 3D swarm trajectories",
    )
    plot_3d_trajectory(
        ubf_rows,
        scenario,
        figures["ubf_q_3d"],
        title="UBF+Q driven 3D swarm trajectories",
    )
    plot_policy_trajectory_overlay(actual_rows, ubf_rows, scenario, figures["actual_ubf_q_overlay"])
    plot_policy_trajectory_overlay(actual_rows, bt_rows, scenario, figures["actual_bt_q_overlay"])
    plot_state_timeseries_comparison(
        actual_rows,
        ubf_rows,
        left_label="PyBullet actual",
        right_label="UBF+Q policy",
        path=figures["actual_ubf_q_state_timeseries"],
    )
    plot_state_timeseries_comparison(
        actual_rows,
        bt_rows,
        left_label="PyBullet actual",
        right_label="Behavior tree+Q policy",
        path=figures["actual_bt_q_state_timeseries"],
    )
    plot_metric_similarity(
        ubf_metrics,
        figures["actual_ubf_q_metric_similarity"],
        title="UBF+Q policy vs PyBullet actual data",
    )
    plot_metric_similarity(
        bt_metrics,
        figures["actual_bt_q_metric_similarity"],
        title="Behavior tree+Q policy vs PyBullet actual data",
    )

    group_summary_csv = analysis_dir / "group_summary_statistics.csv"
    action_distribution_csv = analysis_dir / "policy_action_distribution.csv"
    phase_distribution_csv = analysis_dir / "mission_phase_distribution.csv"
    task_timeline_csv = analysis_dir / "task_timeline.csv"
    group_summary = group_summary_rows(
        {
            "pybullet_actual": actual_rows,
            "ubf_q_policy": ubf_rows,
            "behavior_tree_q_policy": bt_rows,
        }
    )
    action_distribution = policy_action_distribution_rows(ubf_rows, bt_rows)
    phase_distribution = mission_phase_distribution_rows(
        {
            "pybullet_actual": actual_rows,
            "ubf_q_policy": ubf_rows,
            "behavior_tree_q_policy": bt_rows,
        }
    )
    task_timeline = task_timeline_rows(scenario)
    write_dict_rows(group_summary_csv, group_summary)
    write_dict_rows(action_distribution_csv, action_distribution)
    write_dict_rows(phase_distribution_csv, phase_distribution)
    write_dict_rows(task_timeline_csv, task_timeline)
    plot_group_summary(group_summary, figures["group_summary_statistics"])
    plot_policy_action_distribution(action_distribution, figures["policy_action_distribution"])
    plot_mission_phase_distribution(phase_distribution, figures["mission_phase_distribution"])
    plot_task_timeline(task_timeline, figures["task_timeline"])

    summary = {
        "status": "completed",
        "asset_source": asset_source,
        "parameters": {
            "config": str(resolve(args.config)) if args.config else "",
            "drones": int(runtime["drones"]),
            "steps": int(runtime["steps"]),
            "runs": max(1, int(runtime["runs"])),
            "episodes": int(runtime["episodes"]),
            "sim_hz": int(runtime["sim_hz"]),
            "control_hz": int(runtime["control_hz"]),
            "seed": int(runtime["seed"]),
        },
        "data": {
            "actual_trajectory": str(trajectory_csv.resolve()),
            "ubf_q_policy_trajectory": str(ubf_csv.resolve()),
            "behavior_tree_q_policy_trajectory": str(bt_csv.resolve()),
            "actual_vs_ubfq_metrics": str(ubf_metrics_csv.resolve()),
            "actual_vs_btq_metrics": str(bt_metrics_csv.resolve()),
            "group_summary_statistics": str(group_summary_csv.resolve()),
            "policy_action_distribution": str(action_distribution_csv.resolve()),
            "mission_phase_distribution": str(phase_distribution_csv.resolve()),
            "task_timeline": str(task_timeline_csv.resolve()),
        },
        "figures": {key: str(path.resolve()) for key, path in figures.items()},
        "policy_run_summaries": {
            "actual": actual_runs,
            "ubf_q": ubf_runs,
            "behavior_tree_q": bt_runs,
        },
        "q_table_sizes": {
            "ubf_q": len(ubf_model.q_table),
            "behavior_tree_q": len(bt_model.q_table),
        },
    }
    summary_path = comparison_dir / "policy_trajectory_figure_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("三种仿真图已生成：")
    for label, path in figures.items():
        print(f"- {label}: {path.resolve()}")
    print(f"摘要: {summary_path.resolve()}")
    return 0


def load_runtime_and_scenario(config_path: str | Path) -> tuple[dict[str, object], dict[str, object]]:
    resolved = resolve(config_path)
    if resolved.exists():
        return load_simulation_config_xml(resolved)
    scenario = scenario_with_default_tasks(paper_scenario())
    return dict(DEFAULT_RUNTIME), scenario


def apply_cli_overrides(runtime: dict[str, object], args: argparse.Namespace) -> None:
    overrides = {
        "models_dir": args.models_dir,
        "out_dir": args.out_dir,
        "drones": args.drones,
        "steps": args.steps,
        "runs": args.runs,
        "episodes": args.episodes,
        "sim_hz": args.sim_hz,
        "control_hz": args.control_hz,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            runtime[key] = value


def relabel_similarity_rows(rows: list[dict[str, object]], left_label: str, right_label: str) -> list[dict[str, object]]:
    labeled: list[dict[str, object]] = []
    for row in rows:
        labeled.append(
            {
                "metric": row["metric"],
                left_label: row["actual_mean"],
                right_label: row["ubfq_policy_mean"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "normalized_similarity": row["normalized_similarity"],
            }
        )
    return labeled


def plot_state_timeseries_comparison(
    left_rows: list[dict[str, object]],
    right_rows: list[dict[str, object]],
    left_label: str,
    right_label: str,
    path: Path,
) -> None:
    setup_plot_style()
    left = aggregate_by_timestamp(left_rows)
    right = aggregate_by_timestamp(right_rows)
    timestamps = sorted(set(left) & set(right))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), dpi=240)
    for ax, key, title, ylabel in [
        (axes[0][0], "velocity", "Velocity consistency", "m/s"),
        (axes[0][1], "battery_level", "Battery trend consistency", "%"),
        (axes[1][0], "signal_strength", "Signal trend consistency", "%"),
        (axes[1][1], "collision_warning", "Collision warning consistency", "rate"),
    ]:
        ax.plot(timestamps, [left[t][key] for t in timestamps], color="#1f77b4", linewidth=1.8, label=left_label)
        ax.plot(timestamps, [right[t][key] for t in timestamps], color="#d62728", linewidth=1.6, linestyle="--", label=right_label)
        ax.set_title(title)
        ax.set_xlabel("Simulation step")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", linewidth=0.6)
    axes[0][0].legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metric_similarity(rows: list[dict[str, object]], path: Path, title: str) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=240)
    labels = [str(row["metric"]) for row in rows]
    values = [float(row["normalized_similarity"]) for row in rows]
    ax.bar(labels, values, color="#4E79A7", width=0.62)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Normalized similarity")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    ax.tick_params(axis="x", rotation=20)
    for index, value in enumerate(values):
        ax.text(index, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def group_summary_rows(datasets: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, data_rows in datasets.items():
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in data_rows:
            grouped[str(row.get("group_id", "Gx"))].append(row)
        for group_id in sorted(grouped):
            group_rows = grouped[group_id]
            drone_count = len({int(float(row["drone_index"])) for row in group_rows})
            rows.append(
                {
                    "dataset": label,
                    "group_id": group_id,
                    "drone_count": drone_count,
                    "samples": len(group_rows),
                    "mean_velocity": round(mean_value(group_rows, "velocity"), 6),
                    "mean_battery": round(mean_value(group_rows, "battery_level"), 6),
                    "min_battery": round(min_value(group_rows, "battery_level"), 6),
                    "mean_signal": round(mean_value(group_rows, "signal_strength"), 6),
                    "collision_warning_rate": round(mean_value(group_rows, "collision_warning"), 6),
                    "mean_altitude": round(mean_value(group_rows, "z"), 6),
                }
            )
    return rows


def policy_action_distribution_rows(ubf_rows: list[dict[str, object]], bt_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counters = {
        "ubf_q_policy": Counter(str(row.get("policy_action", "") or "none") for row in ubf_rows),
        "behavior_tree_q_policy": Counter(str(row.get("policy_action", "") or "none") for row in bt_rows),
    }
    actions = sorted({action for counter in counters.values() for action in counter})
    rows: list[dict[str, object]] = []
    for action in actions:
        item: dict[str, object] = {"policy_action": action}
        for dataset, counter in counters.items():
            total = sum(counter.values()) or 1
            item[f"{dataset}_count"] = counter[action]
            item[f"{dataset}_ratio"] = round(counter[action] / total, 6)
        rows.append(item)
    return rows


def mission_phase_distribution_rows(datasets: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, data_rows in datasets.items():
        total = len(data_rows) or 1
        counter = Counter(str(row.get("phase", "") or "unknown") for row in data_rows)
        for phase in sorted(counter):
            rows.append(
                {
                    "dataset": label,
                    "phase": phase,
                    "samples": counter[phase],
                    "ratio": round(counter[phase] / total, 6),
                }
            )
    return rows


def task_timeline_rows(scenario: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task in scenario.get("tasks", []):  # type: ignore[union-attr]
        rows.append(
            {
                "task_id": task.get("id", ""),
                "label": task.get("label", task.get("id", "")),
                "type": task.get("type", ""),
                "start": int(float(task.get("start", 0))),
                "end": int(float(task.get("end", 0))),
                "groups": ",".join(str(group) for group in task.get("groups", [])),
                "target": task.get("target", ""),
                "formation": task.get("formation", ""),
            }
        )
    return rows


def plot_group_summary(rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    datasets = list(dict.fromkeys(str(row["dataset"]) for row in rows))
    groups = sorted({str(row["group_id"]) for row in rows})
    metrics = [
        ("mean_velocity", "Mean velocity"),
        ("min_battery", "Minimum battery"),
        ("mean_signal", "Mean signal"),
        ("collision_warning_rate", "Collision warning rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), dpi=240)
    width = 0.78 / max(1, len(datasets))
    x_positions = list(range(len(groups)))
    for ax, (metric, title) in zip(axes.flat, metrics):
        for index, dataset in enumerate(datasets):
            values = [
                next((float(row[metric]) for row in rows if row["dataset"] == dataset and row["group_id"] == group), 0.0)
                for group in groups
            ]
            shifted = [x + (index - (len(datasets) - 1) / 2.0) * width for x in x_positions]
            ax.bar(shifted, values, width=width, label=dataset, color=group_color(f"G{index + 1}"))
        ax.set_title(title)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(groups)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    axes.flat[0].legend(loc="best", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_policy_action_distribution(rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    actions = [str(row["policy_action"]) for row in rows]
    datasets = ["ubf_q_policy", "behavior_tree_q_policy"]
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=240)
    width = 0.36
    x_positions = list(range(len(actions)))
    for index, dataset in enumerate(datasets):
        values = [float(row[f"{dataset}_ratio"]) for row in rows]
        shifted = [x + (index - 0.5) * width for x in x_positions]
        ax.bar(shifted, values, width=width, label=dataset, color=group_color(f"G{index + 1}"))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(actions, rotation=25, ha="right")
    ax.set_ylabel("Action ratio")
    ax.set_title("Policy action distribution")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mission_phase_distribution(rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    datasets = list(dict.fromkeys(str(row["dataset"]) for row in rows))
    phases = sorted({str(row["phase"]) for row in rows})
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=240)
    width = 0.78 / max(1, len(datasets))
    x_positions = list(range(len(phases)))
    for index, dataset in enumerate(datasets):
        values = [
            next((float(row["ratio"]) for row in rows if row["dataset"] == dataset and row["phase"] == phase), 0.0)
            for phase in phases
        ]
        shifted = [x + (index - (len(datasets) - 1) / 2.0) * width for x in x_positions]
        ax.bar(shifted, values, width=width, label=dataset, color=group_color(f"G{index + 1}"))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(phases, rotation=20, ha="right")
    ax.set_ylabel("Sample ratio")
    ax.set_title("Mission phase distribution")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_task_timeline(rows: list[dict[str, object]], path: Path) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(10.4, max(4.8, 0.42 * len(rows))), dpi=240)
    for index, row in enumerate(rows):
        start = float(row["start"])
        end = float(row["end"])
        width = max(0.0, end - start)
        first_group = str(row.get("groups", "G1")).split(",")[0]
        ax.barh(index, width, left=start, height=0.55, color=group_color(first_group))
        label = f"{row['task_id']} ({row['groups']})"
        ax.text(start + width * 0.01, index, label, va="center", ha="left", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([str(row["type"]) for row in rows])
    ax.set_xlabel("Simulation step")
    ax.set_title("Configured task timeline")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mean_value(rows: list[dict[str, object]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / max(1, len(rows))


def min_value(rows: list[dict[str, object]], key: str) -> float:
    return min((float(row[key]) for row in rows), default=0.0)


def run_policy_rollouts(
    mode: str,
    comparison_run_dir: Path,
    asset_dir: Path,
    model_profile: dict[str, float | str],
    scenario: dict[str, object],
    drones: int,
    steps: int,
    sim_hz: int,
    control_hz: int,
    runs: int,
    seed: int,
    model: object,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for run_id in range(runs):
        if mode == "ubf":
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
                seed=seed + run_id,
            )
            run_csv = comparison_run_dir / f"run_{run_id:02d}_ubfq_policy_trajectory.csv"
        elif mode == "bt":
            run_rows, run_summary = run_btq_policy_pybullet_scene(
                asset_dir=asset_dir,
                model_profile=model_profile,
                scenario=scenario,
                drones=drones,
                steps=steps,
                sim_hz=sim_hz,
                control_hz=control_hz,
                policy_model=model,
                run_id=run_id,
                seed=seed + run_id,
            )
            run_csv = comparison_run_dir / f"run_{run_id:02d}_bt_q_policy_trajectory.csv"
        else:
            raise ValueError(f"Unsupported policy rollout mode: {mode}")
        write_rows(run_csv, run_rows)
        run_summary["trajectory_csv"] = str(run_csv.resolve())
        rows.extend(run_rows)
        summaries.append(run_summary)
    return rows, summaries


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
