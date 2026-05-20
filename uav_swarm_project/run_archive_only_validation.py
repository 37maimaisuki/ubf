from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from statistics import mean
from typing import Iterable
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib import font_manager


ACTIONS = [
    "SafeGuard",
    "BuildRelay",
    "ReturnOrTerminate",
    "TaskDegrade",
    "TrackTarget",
    "SearchArea",
    "DeliverPayload",
    "KeepFormation",
    "AssignRegion",
]

ACTION_CN = {
    "SafeGuard": "安全保护",
    "BuildRelay": "通信中继",
    "ReturnOrTerminate": "返航终止",
    "TaskDegrade": "任务降级",
    "TrackTarget": "持续跟踪",
    "SearchArea": "区域搜索",
    "DeliverPayload": "载荷投送",
    "KeepFormation": "队形保持",
    "AssignRegion": "区域分配",
}

METRIC_LABELS = {
    "average_reward": "平均奖励",
    "objective_success_rate": "目标成功率",
    "constraint_satisfaction_rate": "约束满足率",
    "collision_handling_rate": "冲突处置率",
    "weak_signal_handling_rate": "弱通信处置率",
    "low_energy_handling_rate": "低能量处置率",
    "mission_match_rate": "任务匹配率",
    "action_stability_rate": "动作稳定率",
}

PLOT_METRICS = list(METRIC_LABELS)


@dataclass(slots=True)
class RawState:
    drone_id: str
    timestamp: int
    velocity: float
    battery_level: float
    signal_strength: float
    collision_warning: bool
    formation_pattern: str
    mission_status: str
    battery_delta: float = 0.0
    signal_delta: float = 0.0

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "RawState":
        return cls(
            drone_id=str(row["drone_id"]),
            timestamp=int(float(row["timestamp"])),
            velocity=float(row["velocity"]),
            battery_level=float(row["battery_level"]),
            signal_strength=float(row["signal_strength"]),
            collision_warning=str(row["collision_warning"]).strip() in {"1", "true", "True"},
            formation_pattern=str(row["formation_pattern"]),
            mission_status=str(row["mission_status"]),
        )


@dataclass(slots=True)
class QConfig:
    episodes: int = 120
    alpha: float = 0.22
    gamma: float = 0.86
    epsilon_start: float = 0.30
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.95
    seed: int = 17


class ArchiveQLearner:
    def __init__(self, mode: str, config: QConfig) -> None:
        if mode not in {"bt_q", "ubf_q"}:
            raise ValueError("mode must be bt_q or ubf_q")
        self.mode = mode
        self.config = config
        self.q_table: dict[tuple[str, str], float] = {}
        self.rng = random.Random(config.seed)

    def train(self, states: list[RawState]) -> list[dict[str, float]]:
        train_states = [state for state in states if split_for_timestamp(state.timestamp) == "train"]
        validation_states = [state for state in states if split_for_timestamp(state.timestamp) == "validation"]
        epsilon = self.config.epsilon_start
        history: list[dict[str, float]] = []
        for episode in range(1, self.config.episodes + 1):
            train_metrics = self._run(train_states, training=True, epsilon=epsilon)
            validation_metrics = self._run(validation_states, training=False, epsilon=0.0)
            history.append(
                {
                    "episode": episode,
                    "epsilon": round(epsilon, 5),
                    "train_avg_reward": train_metrics["average_reward"],
                    "validation_avg_reward": validation_metrics["average_reward"],
                    "train_objective_success": train_metrics["objective_success_rate"],
                    "validation_objective_success": validation_metrics["objective_success_rate"],
                    "q_table_size": len(self.q_table),
                }
            )
            epsilon = max(self.config.epsilon_min, epsilon * self.config.epsilon_decay)
        return history

    def evaluate(self, states: list[RawState], split: str = "test") -> dict[str, float]:
        subset = [state for state in states if split_for_timestamp(state.timestamp) == split]
        return self._run(subset, training=False, epsilon=0.0)

    def _run(self, states: list[RawState], training: bool, epsilon: float) -> dict[str, float]:
        total_reward = 0.0
        objective_success = 0
        constraint_violations = 0
        collision_cases = collision_handled = 0
        weak_signal_cases = weak_signal_handled = 0
        low_energy_cases = low_energy_handled = 0
        mission_cases = mission_matched = 0
        action_switches = 0
        transitions = 0
        previous_by_drone: dict[str, str] = {}
        action_counts = {action: 0 for action in ACTIONS}

        for index, state in enumerate(states):
            key = encode_state(state)
            candidates = candidates_for(self.mode, state)
            action = self._choose_action(state, key, candidates, epsilon)
            feasible = is_feasible(action, state)
            previous_action = previous_by_drone.get(state.drone_id)
            reward = reward_for(action, state, feasible, previous_action)
            next_state = next_state_for_same_drone(states, index)
            next_key = encode_state(next_state)
            if training:
                next_candidates = candidates_for(self.mode, next_state)
                max_next = max(self.q_table.get((next_key, candidate), 0.0) for candidate in next_candidates)
                old_q = self.q_table.get((key, action), 0.0)
                self.q_table[(key, action)] = (1.0 - self.config.alpha) * old_q + self.config.alpha * (
                    reward + self.config.gamma * max_next
                )

            total_reward += reward
            if feasible and action in preferred_actions(state):
                objective_success += 1
            if not feasible:
                constraint_violations += 1
            if state.collision_warning or state.velocity > 13.5:
                collision_cases += 1
                if action == "SafeGuard":
                    collision_handled += 1
            if state.signal_strength < 58 or state.signal_delta < -8:
                weak_signal_cases += 1
                if action == "BuildRelay":
                    weak_signal_handled += 1
            if state.battery_level < 55 or state.battery_delta < -1.5 or state.mission_status == "return":
                low_energy_cases += 1
                if action in {"ReturnOrTerminate", "TaskDegrade"}:
                    low_energy_handled += 1
            if state.mission_status in {"surveillance", "exploration", "delivery", "return"}:
                mission_cases += 1
                if action in mission_actions(state):
                    mission_matched += 1
            if previous_action is not None:
                transitions += 1
                if previous_action != action:
                    action_switches += 1
            previous_by_drone[state.drone_id] = action
            action_counts[action] += 1

        sample_count = max(1, len(states))
        metrics = {
            "samples": float(len(states)),
            "average_reward": round(total_reward / sample_count, 5),
            "objective_success_rate": ratio(objective_success, len(states)),
            "constraint_violations": float(constraint_violations),
            "constraint_satisfaction_rate": ratio(len(states) - constraint_violations, len(states)),
            "collision_handling_rate": ratio(collision_handled, collision_cases),
            "weak_signal_handling_rate": ratio(weak_signal_handled, weak_signal_cases),
            "low_energy_handling_rate": ratio(low_energy_handled, low_energy_cases),
            "mission_match_rate": ratio(mission_matched, mission_cases),
            "action_switch_count": float(action_switches),
            "action_stability_rate": round(1.0 - action_switches / transitions, 5) if transitions else 1.0,
            "q_table_size": float(len(self.q_table)),
        }
        for action, count in action_counts.items():
            metrics[f"action_ratio_{action}"] = round(count / sample_count, 5)
        return metrics

    def _choose_action(self, state: RawState, key: str, candidates: list[str], epsilon: float) -> str:
        if epsilon > 0 and self.rng.random() < epsilon:
            return self.rng.choice(candidates)
        return max(
            candidates,
            key=lambda action: (
                model_prior(self.mode, action, state) + self.q_weight() * self.q_table.get((key, action), 0.0),
                model_prior(self.mode, action, state),
            ),
        )

    def q_weight(self) -> float:
        return 0.20 if self.mode == "ubf_q" else 0.35


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive-only BT+Q vs UBF+Q validation and Chinese charts.")
    parser.add_argument("--zip", default="D:/Users/ubf/archive.zip", help="Dataset archive. No generated data is used.")
    parser.add_argument("--out-dir", default="outputs/archive_only_validation", help="Output directory")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--alpha", type=float, default=0.22)
    parser.add_argument("--gamma", type=float, default=0.86)
    parser.add_argument("--epsilon-start", type=float, default=0.30)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.95)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    data_dir = out_dir / "archive_data"
    charts_dir = out_dir / "charts"
    origin_dir = out_dir / "origin_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    origin_dir.mkdir(parents=True, exist_ok=True)

    csv_path = extract_single_csv(Path(args.zip), data_dir)
    states = load_states(csv_path)
    config = QConfig(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
    )

    bt_model = ArchiveQLearner("bt_q", config)
    bt_history = bt_model.train(states)
    bt_test = bt_model.evaluate(states, split="test")

    ubf_before = ArchiveQLearner("ubf_q", config).evaluate(states, split="test")
    ubf_model = ArchiveQLearner("ubf_q", config)
    ubf_history = ubf_model.train(states)
    ubf_test = ubf_model.evaluate(states, split="test")

    horizontal_rows = comparison_rows(bt_test, ubf_test, "行为树+Q学习", "UBF模式+Q学习")
    vertical_rows = comparison_rows(ubf_before, ubf_test, "UBF训练前", "UBF自训练后")
    action_rows = action_distribution_rows(bt_test, ubf_before, ubf_test)

    write_csv(origin_dir / "horizontal_btq_vs_ubfq.csv", horizontal_rows)
    write_csv(origin_dir / "vertical_ubf_self_training.csv", vertical_rows)
    write_csv(origin_dir / "ubf_self_training_curve.csv", ubf_history)
    write_csv(origin_dir / "bt_training_curve.csv", bt_history)
    write_csv(origin_dir / "action_distribution.csv", action_rows)
    write_origin_notes(origin_dir / "Origin绘图说明.md")

    setup_chinese_font()
    chart_paths = {
        "horizontal": str(charts_dir / "横向对比_行为树Q_vs_UBFQ.png"),
        "vertical": str(charts_dir / "纵向分析_UBF自训练前后.png"),
        "training_curve": str(charts_dir / "UBF自训练曲线.png"),
        "action_distribution": str(charts_dir / "动作选择分布.png"),
    }
    plot_metric_bars(horizontal_rows, "横向对比：行为树+Q学习 与 UBF模式+Q学习", chart_paths["horizontal"])
    plot_metric_bars(vertical_rows, "纵向分析：UBF自训练前后", chart_paths["vertical"])
    plot_training_curve(ubf_history, chart_paths["training_curve"])
    plot_action_distribution(action_rows, chart_paths["action_distribution"])

    report = {
        "data_policy": "仅使用 archive.zip 内 CSV；未生成、未扩增、未使用 AI 创造数据或参考动作标签。",
        "archive": str(Path(args.zip).resolve()),
        "extracted_csv": str(csv_path.resolve()),
        "split_rule": "按 timestamp 切分：0-699 训练，700-849 验证，850+ 测试",
        "split_counts": split_counts(states),
        "raw_data_profile": raw_profile(states),
        "config": asdict(config),
        "behavior_tree_q_test": bt_test,
        "ubf_q_before_training_test": ubf_before,
        "ubf_q_after_training_test": ubf_test,
        "charts": chart_paths,
        "origin_data_dir": str(origin_dir.resolve()),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"summary": str(summary_path.resolve()), **report}, ensure_ascii=False, indent=2))
    return 0


def extract_single_csv(zip_path: Path, output_dir: Path) -> Path:
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    with ZipFile(zip_path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected exactly one CSV in archive, found {csv_names}")
        archive.extract(csv_names[0], output_dir)
        return output_dir / csv_names[0]


def load_states(path: Path) -> list[RawState]:
    states: list[RawState] = []
    previous_by_drone: dict[str, RawState] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            state = RawState.from_row(row)
            previous = previous_by_drone.get(state.drone_id)
            if previous is not None:
                state.battery_delta = state.battery_level - previous.battery_level
                state.signal_delta = state.signal_strength - previous.signal_strength
            previous_by_drone[state.drone_id] = state
            states.append(state)
    return states


def split_for_timestamp(timestamp: int) -> str:
    if timestamp <= 699:
        return "train"
    if timestamp <= 849:
        return "validation"
    return "test"


def split_counts(states: Iterable[RawState]) -> dict[str, int]:
    counts = {"train": 0, "validation": 0, "test": 0}
    for state in states:
        counts[split_for_timestamp(state.timestamp)] += 1
    return counts


def encode_state(state: RawState) -> str:
    return "|".join(
        [
            state.mission_status,
            state.formation_pattern,
            bin_value(state.battery_level, [55, 75, 90], ["低电量", "中电量", "高电量", "满电量"]),
            bin_value(state.signal_strength, [58, 75, 90], ["弱信号", "中信号", "强信号", "优信号"]),
            bin_value(state.velocity, [4, 9, 13.5], ["低速", "中速", "高速", "超速"]),
            "碰撞告警" if state.collision_warning else "无碰撞",
        ]
    )


def candidates_for(mode: str, state: RawState) -> list[str]:
    if mode == "bt_q":
        if state.collision_warning or state.velocity > 13.5:
            return ["SafeGuard", "TaskDegrade", "KeepFormation"]
        if state.battery_level < 55 or state.battery_delta < -1.5 or state.mission_status == "return":
            return ["ReturnOrTerminate", "TaskDegrade", "BuildRelay"]
        if state.signal_strength < 58 or state.signal_delta < -8:
            return ["BuildRelay", "TaskDegrade", "KeepFormation"]
        if state.mission_status == "surveillance":
            return ["TrackTarget", "BuildRelay", "KeepFormation"]
        if state.mission_status == "exploration":
            return ["SearchArea", "AssignRegion", "KeepFormation"]
        if state.mission_status == "delivery":
            return ["DeliverPayload", "BuildRelay", "KeepFormation"]
        return ["KeepFormation", "AssignRegion"]

    candidates = {"KeepFormation", "AssignRegion"}
    if state.collision_warning or state.velocity > 13.5:
        candidates.update({"SafeGuard", "TaskDegrade"})
    if state.signal_strength < 75 or state.signal_delta < -8:
        candidates.update({"BuildRelay", "TaskDegrade"})
    if state.battery_level < 65 or state.battery_delta < -1.5 or state.mission_status == "return":
        candidates.update({"ReturnOrTerminate", "TaskDegrade"})
    if state.mission_status == "surveillance":
        candidates.update({"TrackTarget", "BuildRelay"})
    elif state.mission_status == "exploration":
        candidates.update({"SearchArea", "AssignRegion"})
    elif state.mission_status == "delivery":
        candidates.update({"DeliverPayload", "BuildRelay"})
    feasible = [action for action in candidates if is_feasible(action, state)]
    return sorted(feasible or candidates)


def is_feasible(action: str, state: RawState) -> bool:
    if action in {"SafeGuard", "TaskDegrade", "ReturnOrTerminate"}:
        return True
    if action in {"TrackTarget", "SearchArea", "DeliverPayload"} and state.battery_level < 45:
        return False
    if action in {"TrackTarget", "DeliverPayload"} and state.signal_strength < 45:
        return False
    if action == "BuildRelay" and state.battery_level < 35:
        return False
    if action == "KeepFormation" and state.collision_warning:
        return False
    return True


def preferred_actions(state: RawState) -> set[str]:
    actions = set()
    if state.collision_warning or state.velocity > 13.5:
        actions.add("SafeGuard")
    if state.signal_strength < 58 or state.signal_delta < -8:
        actions.add("BuildRelay")
    if state.battery_level < 55 or state.battery_delta < -1.5:
        actions.update({"ReturnOrTerminate", "TaskDegrade"})
    actions.update(mission_actions(state))
    return actions or {"KeepFormation"}


def mission_actions(state: RawState) -> set[str]:
    if state.mission_status == "surveillance":
        return {"TrackTarget"}
    if state.mission_status == "exploration":
        return {"SearchArea", "AssignRegion"}
    if state.mission_status == "delivery":
        return {"DeliverPayload"}
    if state.mission_status == "return":
        return {"ReturnOrTerminate"}
    return {"KeepFormation"}


def reward_for(action: str, state: RawState, feasible: bool, previous_action: str | None) -> float:
    if not feasible:
        return -1.5
    reward = 0.0
    if state.collision_warning or state.velocity > 13.5:
        reward += 1.6 if action == "SafeGuard" else -0.9
    if state.signal_strength < 58 or state.signal_delta < -8:
        reward += 1.2 if action == "BuildRelay" else -0.45
    if state.battery_level < 55 or state.battery_delta < -1.5:
        reward += 1.1 if action in {"ReturnOrTerminate", "TaskDegrade"} else -0.5
    if state.mission_status == "return":
        reward += 1.0 if action == "ReturnOrTerminate" else -0.35
    elif state.mission_status == "surveillance":
        reward += 0.8 if action == "TrackTarget" else -0.1
    elif state.mission_status == "exploration":
        reward += 0.75 if action in {"SearchArea", "AssignRegion"} else -0.1
    elif state.mission_status == "delivery":
        reward += 0.75 if action == "DeliverPayload" else -0.1
    if action == "KeepFormation" and state.formation_pattern in {"line", "circle", "grid"} and not state.collision_warning:
        reward += 0.2
    if action in {"TrackTarget", "SearchArea", "DeliverPayload"}:
        reward -= max(0.0, (state.velocity - 12.0) / 10.0)
    if previous_action and previous_action != action:
        reward -= 0.03
    return round(reward, 5)


def model_prior(mode: str, action: str, state: RawState) -> float:
    base = {
        "SafeGuard": 0.95,
        "BuildRelay": 0.82,
        "ReturnOrTerminate": 0.80,
        "TaskDegrade": 0.68,
        "TrackTarget": 0.70,
        "SearchArea": 0.66,
        "DeliverPayload": 0.64,
        "KeepFormation": 0.54,
        "AssignRegion": 0.58,
    }[action]
    if mode == "ubf_q":
        if action in preferred_actions(state):
            base += 0.22
        if not is_feasible(action, state):
            base -= 0.50
        if action == "TaskDegrade":
            base -= 0.04
    return base


def next_state_for_same_drone(states: list[RawState], index: int) -> RawState:
    current = states[index]
    for next_state in states[index + 1 : min(len(states), index + 25)]:
        if next_state.drone_id == current.drone_id:
            return next_state
    return current


def comparison_rows(left: dict[str, float], right: dict[str, float], left_name: str, right_name: str) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for key in PLOT_METRICS:
        left_value = float(left.get(key, 0.0))
        right_value = float(right.get(key, 0.0))
        improvement = (right_value - left_value) / abs(left_value) if abs(left_value) > 1e-12 else 0.0
        rows.append(
            {
                "指标": METRIC_LABELS[key],
                left_name: round(left_value, 5),
                right_name: round(right_value, 5),
                "差值": round(right_value - left_value, 5),
                "相对提升率": round(improvement, 6),
            }
        )
    return rows


def action_distribution_rows(
    bt_test: dict[str, float], ubf_before: dict[str, float], ubf_test: dict[str, float]
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for action in ACTIONS:
        rows.append(
            {
                "动作": ACTION_CN[action],
                "行为树+Q学习": bt_test.get(f"action_ratio_{action}", 0.0),
                "UBF训练前": ubf_before.get(f"action_ratio_{action}", 0.0),
                "UBF模式+Q学习": ubf_test.get(f"action_ratio_{action}", 0.0),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_origin_notes(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Origin绘图说明",
                "",
                "数据来源：仅 archive.zip 内 CSV。未生成额外样本，未使用 AI 创造数据或参考动作标签。",
                "",
                "1. horizontal_btq_vs_ubfq.csv：横向对比图，建议分组柱状图。",
                "2. vertical_ubf_self_training.csv：UBF训练前后纵向对比，建议分组柱状图。",
                "3. ubf_self_training_curve.csv：UBF自训练曲线，建议折线图。",
                "4. action_distribution.csv：动作选择分布，建议分组柱状图。",
            ]
        ),
        encoding="utf-8",
    )


def setup_chinese_font() -> None:
    font_paths = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ]
    for path in font_paths:
        if path.exists():
            prop = font_manager.FontProperties(fname=str(path))
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_metric_bars(rows: list[dict[str, float | str]], title: str, output_path: str) -> None:
    labels = [str(row["指标"]) for row in rows]
    left_name, right_name = [key for key in rows[0] if key not in {"指标", "差值", "相对提升率"}]
    left = [float(row[left_name]) for row in rows]
    right = [float(row[right_name]) for row in rows]
    x_values = list(range(len(labels)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=160)
    ax.bar([x - width / 2 for x in x_values], left, width, label=left_name, color="#4E79A7")
    ax.bar([x + width / 2 for x in x_values], right, width, label=right_name, color="#F28E2B")
    ax.set_title(title, fontsize=16)
    ax.set_ylabel("指标值")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curve(history: list[dict[str, float]], output_path: str) -> None:
    episodes = [row["episode"] for row in history]
    train_reward = [row["train_avg_reward"] for row in history]
    validation_reward = [row["validation_avg_reward"] for row in history]
    train_success = [row["train_objective_success"] for row in history]
    validation_success = [row["validation_objective_success"] for row in history]
    fig, ax1 = plt.subplots(figsize=(12.5, 6.8), dpi=160)
    ax1.plot(episodes, train_reward, label="训练平均奖励", color="#4E79A7", linewidth=2)
    ax1.plot(episodes, validation_reward, label="验证平均奖励", color="#59A14F", linewidth=2)
    ax1.set_xlabel("训练轮次")
    ax1.set_ylabel("平均奖励")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(episodes, train_success, label="训练目标成功率", color="#F28E2B", linestyle="--", linewidth=2)
    ax2.plot(episodes, validation_success, label="验证目标成功率", color="#E15759", linestyle="--", linewidth=2)
    ax2.set_ylabel("目标成功率")
    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="lower right")
    ax1.set_title("UBF模式自训练曲线", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_action_distribution(rows: list[dict[str, float | str]], output_path: str) -> None:
    labels = [str(row["动作"]) for row in rows]
    series = ["行为树+Q学习", "UBF训练前", "UBF模式+Q学习"]
    colors = ["#4E79A7", "#BAB0AC", "#F28E2B"]
    x_values = list(range(len(labels)))
    width = 0.26
    fig, ax = plt.subplots(figsize=(13.5, 7.0), dpi=160)
    for offset, name, color in zip([-width, 0.0, width], series, colors):
        ax.bar([x + offset for x in x_values], [float(row[name]) for row in rows], width, label=name, color=color)
    ax.set_title("动作选择分布", fontsize=16)
    ax.set_ylabel("测试集选择比例")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def raw_profile(states: list[RawState]) -> dict[str, float]:
    return {
        "samples": float(len(states)),
        "battery_mean": round(mean(state.battery_level for state in states), 5),
        "signal_mean": round(mean(state.signal_strength for state in states), 5),
        "velocity_mean": round(mean(state.velocity for state in states), 5),
        "collision_warning_rate": round(mean(1.0 if state.collision_warning else 0.0 for state in states), 5),
    }


def bin_value(value: float, thresholds: list[float], labels: list[str]) -> str:
    for threshold, label in zip(thresholds, labels):
        if value < threshold:
            return label
    return labels[-1]


def ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 5) if denominator else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
