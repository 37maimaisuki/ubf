from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import mean
from typing import Iterable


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
            drone_id=row["drone_id"],
            timestamp=int(float(row["timestamp"])),
            velocity=float(row["velocity"]),
            battery_level=float(row["battery_level"]),
            signal_strength=float(row["signal_strength"]),
            collision_warning=str(row["collision_warning"]).strip() in {"1", "true", "True"},
            formation_pattern=row["formation_pattern"],
            mission_status=row["mission_status"],
        )


@dataclass(slots=True)
class RawQConfig:
    episodes: int = 80
    alpha: float = 0.22
    gamma: float = 0.86
    epsilon_start: float = 0.30
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.95
    seed: int = 7


class RawDatasetQLearner:
    def __init__(self, mode: str, config: RawQConfig | None = None) -> None:
        if mode not in {"bt_q", "ubf_q"}:
            raise ValueError("mode must be bt_q or ubf_q")
        self.mode = mode
        self.config = config or RawQConfig()
        self.q_table: dict[tuple[str, str], float] = {}
        self._rng = random.Random(self.config.seed)

    def train(self, states: list[RawState]) -> list[dict[str, float]]:
        train = [state for state in states if split_for_timestamp(state.timestamp) == "train"]
        validation = [state for state in states if split_for_timestamp(state.timestamp) == "validation"]
        epsilon = self.config.epsilon_start
        history: list[dict[str, float]] = []
        for episode in range(1, self.config.episodes + 1):
            train_metrics = self._run(train, training=True, epsilon=epsilon)
            validation_metrics = self._run(validation, training=False, epsilon=0.0)
            history.append(
                {
                    "episode": float(episode),
                    "epsilon": round(epsilon, 5),
                    "train_avg_reward": train_metrics["average_reward"],
                    "validation_avg_reward": validation_metrics["average_reward"],
                    "train_objective_success": train_metrics["objective_success_rate"],
                    "validation_objective_success": validation_metrics["objective_success_rate"],
                    "q_table_size": float(len(self.q_table)),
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
        collision_cases = 0
        collision_handled = 0
        weak_signal_cases = 0
        weak_signal_handled = 0
        low_energy_cases = 0
        low_energy_handled = 0
        action_switches = 0
        previous_by_drone: dict[str, str] = {}
        action_counts = {action: 0 for action in ACTIONS}

        for index, state in enumerate(states):
            key = encode_state(state)
            candidates = candidates_for(self.mode, state)
            action = self._choose_action(key, candidates, epsilon)
            feasible = is_feasible(action, state)
            reward = objective_reward(action, state, feasible)
            next_state = states[index + 1] if index + 1 < len(states) and states[index + 1].drone_id == state.drone_id else state
            next_key = encode_state(next_state)
            if training:
                next_candidates = candidates_for(self.mode, next_state)
                max_next = max(self.q_table.get((next_key, item), 0.0) for item in next_candidates)
                old_q = self.q_table.get((key, action), 0.0)
                self.q_table[(key, action)] = (1.0 - self.config.alpha) * old_q + self.config.alpha * (
                    reward + self.config.gamma * max_next
                )
            total_reward += reward
            if reward > 0.45 and feasible:
                objective_success += 1
            if not feasible:
                constraint_violations += 1
            if state.collision_warning:
                collision_cases += 1
                if action == "SafeGuard":
                    collision_handled += 1
            if state.signal_strength < 58:
                weak_signal_cases += 1
                if action == "BuildRelay":
                    weak_signal_handled += 1
            if state.battery_level < 55 or state.mission_status == "return":
                low_energy_cases += 1
                if action in {"ReturnOrTerminate", "TaskDegrade"}:
                    low_energy_handled += 1
            previous = previous_by_drone.get(state.drone_id)
            if previous and previous != action:
                action_switches += 1
            previous_by_drone[state.drone_id] = action
            action_counts[action] += 1

        n = max(1, len(states))
        result = {
            "samples": float(len(states)),
            "average_reward": round(total_reward / n, 5),
            "objective_success_rate": ratio(objective_success, len(states)),
            "constraint_violations": float(constraint_violations),
            "constraint_satisfaction_rate": ratio(len(states) - constraint_violations, len(states)),
            "collision_handling_rate": ratio(collision_handled, collision_cases),
            "weak_signal_handling_rate": ratio(weak_signal_handled, weak_signal_cases),
            "low_energy_handling_rate": ratio(low_energy_handled, low_energy_cases),
            "action_switch_count": float(action_switches),
            "q_table_size": float(len(self.q_table)),
        }
        for action, count in action_counts.items():
            result[f"action_ratio_{action}"] = round(count / n, 5)
        return result

    def _choose_action(self, key: str, candidates: list[str], epsilon: float) -> str:
        if epsilon > 0 and self._rng.random() < epsilon:
            return self._rng.choice(candidates)
        return max(candidates, key=lambda action: (self.q_table.get((key, action), 0.0), prior_score(action)))


def load_raw_states(path: str | Path) -> list[RawState]:
    states: list[RawState] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        by_drone: dict[str, RawState] = {}
        for row in reader:
            state = RawState.from_row(row)
            previous = by_drone.get(state.drone_id)
            if previous:
                state.battery_delta = state.battery_level - previous.battery_level
                state.signal_delta = state.signal_strength - previous.signal_strength
            by_drone[state.drone_id] = state
            states.append(state)
    return states


def split_for_timestamp(timestamp: int) -> str:
    if timestamp <= 699:
        return "train"
    if timestamp <= 849:
        return "validation"
    return "test"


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
        # Behavior tree branch first, Q-learning only arbitrates inside that branch.
        if state.collision_warning:
            return ["SafeGuard", "KeepFormation"]
        if state.signal_strength < 58:
            return ["BuildRelay", "TaskDegrade"]
        if state.battery_level < 55 or state.mission_status == "return":
            return ["ReturnOrTerminate", "TaskDegrade"]
        if state.mission_status == "surveillance":
            return ["TrackTarget", "KeepFormation"]
        if state.mission_status == "exploration":
            return ["SearchArea", "AssignRegion"]
        if state.mission_status == "delivery":
            return ["DeliverPayload", "KeepFormation"]
        return ["KeepFormation", "AssignRegion"]

    candidates = {"KeepFormation", "AssignRegion"}
    if state.collision_warning or state.velocity > 13.5:
        candidates.update({"SafeGuard", "TaskDegrade"})
    if state.signal_strength < 75:
        candidates.update({"BuildRelay", "TaskDegrade"})
    if state.battery_level < 65 or state.mission_status == "return":
        candidates.update({"ReturnOrTerminate", "TaskDegrade"})
    if state.mission_status == "surveillance":
        candidates.update({"TrackTarget", "BuildRelay"})
    if state.mission_status == "exploration":
        candidates.update({"SearchArea", "AssignRegion"})
    if state.mission_status == "delivery":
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
    if action == "KeepFormation" and state.collision_warning:
        return False
    if action == "BuildRelay" and state.battery_level < 35:
        return False
    return True


def objective_reward(action: str, state: RawState, feasible: bool) -> float:
    if not feasible:
        return -1.5
    reward = 0.0
    if state.collision_warning:
        reward += 1.4 if action == "SafeGuard" else -0.8
    if state.signal_strength < 58:
        reward += 1.1 if action == "BuildRelay" else -0.45
    if state.battery_level < 55:
        reward += 1.1 if action in {"ReturnOrTerminate", "TaskDegrade"} else -0.50
    if state.mission_status == "return":
        reward += 0.95 if action == "ReturnOrTerminate" else -0.35
    elif state.mission_status == "surveillance":
        reward += 0.75 if action == "TrackTarget" else -0.10
    elif state.mission_status == "exploration":
        reward += 0.70 if action in {"SearchArea", "AssignRegion"} else -0.10
    elif state.mission_status == "delivery":
        reward += 0.70 if action == "DeliverPayload" else -0.10
    if action == "KeepFormation" and state.formation_pattern in {"line", "circle", "grid"} and not state.collision_warning:
        reward += 0.25
    if action in {"TrackTarget", "SearchArea", "DeliverPayload"}:
        reward -= max(0.0, (state.velocity - 12.0) / 10.0)
    return round(reward, 5)


def prior_score(action: str) -> float:
    return {
        "SafeGuard": 0.95,
        "BuildRelay": 0.85,
        "ReturnOrTerminate": 0.82,
        "TaskDegrade": 0.75,
        "TrackTarget": 0.70,
        "SearchArea": 0.68,
        "DeliverPayload": 0.66,
        "KeepFormation": 0.60,
        "AssignRegion": 0.55,
    }.get(action, 0.1)


def bin_value(value: float, thresholds: list[float], labels: list[str]) -> str:
    for threshold, label in zip(thresholds, labels):
        if value < threshold:
            return label
    return labels[-1]


def ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 5) if denominator else 0.0


def split_counts(states: Iterable[RawState]) -> dict[str, int]:
    counts = {"train": 0, "validation": 0, "test": 0}
    for state in states:
        counts[split_for_timestamp(state.timestamp)] += 1
    return counts


def average_raw_quality(states: list[RawState]) -> dict[str, float]:
    return {
        "battery_level_mean": round(mean(state.battery_level for state in states), 5),
        "signal_strength_mean": round(mean(state.signal_strength for state in states), 5),
        "collision_warning_rate": round(mean(1.0 if state.collision_warning else 0.0 for state in states), 5),
        "velocity_mean": round(mean(state.velocity for state in states), 5),
    }
