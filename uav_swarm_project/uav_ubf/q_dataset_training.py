from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any


@dataclass(slots=True)
class QTrainingConfig:
    episodes: int = 80
    alpha: float = 0.25
    gamma: float = 0.88
    epsilon_start: float = 0.35
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.96
    reference_match_reward: float = 1.20
    reference_miss_penalty: float = 0.45
    constraint_penalty: float = 1.50
    switch_penalty: float = 0.28
    seed: int = 7


@dataclass(slots=True)
class ClosedLoopState:
    comm_quality: float
    min_energy: float
    target_confidence: float
    active_uavs: int
    conflict_flag: bool
    previous_action: str = ""

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "ClosedLoopState":
        return cls(
            comm_quality=_float(row.get("comm_quality"), 0.5),
            min_energy=_float(row.get("min_energy"), 0.5),
            target_confidence=_float(row.get("target_confidence"), 0.5),
            active_uavs=int(_float(row.get("active_uavs"), 0)),
            conflict_flag=row.get("event_type") in {"formation_conflict", "collision_warning"},
        )


class DatasetQLearner:
    def __init__(self, config: QTrainingConfig | None = None) -> None:
        self.config = config or QTrainingConfig()
        self.q_table: dict[tuple[str, str], float] = {}
        self._rng = random.Random(self.config.seed)

    def train(self, rows: list[dict[str, str]]) -> list[dict[str, float]]:
        train_rows = [row for row in rows if row.get("split") == "train"]
        validation_rows = [row for row in rows if row.get("split") == "validation"]
        epsilon = self.config.epsilon_start
        history: list[dict[str, float]] = []

        for episode in range(1, self.config.episodes + 1):
            train_metrics = self._run_rows(train_rows, training=True, epsilon=epsilon)
            validation_metrics = self._run_rows(validation_rows, training=False, epsilon=0.0)
            history.append(
                {
                    "episode": float(episode),
                    "epsilon": round(epsilon, 5),
                    "train_action_consistency": train_metrics["action_consistency_rate"],
                    "train_reward": train_metrics["average_reward"],
                    "validation_action_consistency": validation_metrics["action_consistency_rate"],
                    "validation_reward": validation_metrics["average_reward"],
                    "q_table_size": float(len(self.q_table)),
                }
            )
            epsilon = max(self.config.epsilon_min, epsilon * self.config.epsilon_decay)
        return history

    def evaluate(self, rows: list[dict[str, str]], split: str = "test") -> dict[str, float]:
        return self._run_rows([row for row in rows if row.get("split") == split], training=False, epsilon=0.0)

    def _run_rows(self, rows: list[dict[str, str]], training: bool, epsilon: float) -> dict[str, float]:
        states: dict[tuple[str, str], ClosedLoopState] = {}
        total = 0
        matches = 0
        violations = 0
        switches = 0
        traceable = 0
        reward_sum = 0.0
        conflict_total = 0
        conflict_resolved = 0
        reconstruction_total = 0
        reconstruction_success = 0

        for index, row in enumerate(rows):
            total += 1
            seq_key = (row.get("scenario_id", ""), row.get("sequence_id", ""))
            state = states.setdefault(seq_key, ClosedLoopState.from_row(row))
            sync_state_with_row(state, row)
            candidates = parse_actions(row.get("candidate_actions", ""))
            reference = row.get("reference_action", "")
            state_key = encode_state(row, state)
            action = self._select_action(state_key, candidates, state, epsilon)
            feasible = is_feasible(action, row, state)
            match = action == reference
            switch = bool(state.previous_action and state.previous_action != action)
            reward = shaped_reward(row, state, action, reference, feasible, switch, self.config)

            next_state = apply_closed_loop_effect(state, action, row)
            next_key = encode_state(row, next_state)
            if training:
                feasible_next = [a for a in candidates if is_feasible(a, row, next_state)] or ["Wait"]
                max_next = max(self.q_table.get((next_key, a), 0.0) for a in feasible_next)
                old_q = self.q_table.get((state_key, action), 0.0)
                self.q_table[(state_key, action)] = (1 - self.config.alpha) * old_q + self.config.alpha * (
                    reward + self.config.gamma * max_next
                )

            if match:
                matches += 1
            if not feasible:
                violations += 1
            if switch:
                switches += 1
            if row.get("event_type") in {"formation_conflict", "collision_warning"}:
                conflict_total += 1
                if action in {"ResolveConflict", "SafeGuard", "SubgroupReconfigure"}:
                    conflict_resolved += 1
            if row.get("event_type") in {"return_required", "node_unavailable", "low_battery"}:
                reconstruction_total += 1
                if action in {"SelectReplacement", "SubgroupReconfigure", "ReturnOrTerminate", "TaskDegrade"}:
                    reconstruction_success += 1
            traceable += 1
            reward_sum += reward
            state.previous_action = action
            states[seq_key] = next_state

        stable_energy = sum(1 for state in states.values() if state.min_energy >= 0.35)
        return {
            "samples": float(total),
            "action_consistency_rate": _ratio(matches, total),
            "task_completion_rate_proxy": _ratio(stable_energy, len(states)),
            "constraint_violations": float(violations),
            "conflict_resolution_rate": _ratio(conflict_resolved, conflict_total),
            "reconstruction_success_rate": _ratio(reconstruction_success, reconstruction_total),
            "role_switch_count": float(switches),
            "average_reward": round(reward_sum / max(1, total), 5),
            "decision_traceability_rate": _ratio(traceable, total),
            "q_table_size": float(len(self.q_table)),
        }

    def _select_action(self, state_key: str, candidates: list[str], state: ClosedLoopState, epsilon: float) -> str:
        feasible = [action for action in candidates if is_feasible(action, {}, state)]
        action_pool = feasible or candidates or ["Wait"]
        if epsilon > 0 and self._rng.random() < epsilon:
            return self._rng.choice(action_pool)
        return max(action_pool, key=lambda action: (self.q_table.get((state_key, action), 0.0), action_priority(action)))


def load_event_dataset(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_actions(value: str) -> list[str]:
    actions = [item.strip() for item in value.split("|") if item.strip()]
    return actions or ["Wait"]


def encode_state(row: dict[str, str], state: ClosedLoopState) -> str:
    return "|".join(
        [
            row.get("scenario_id", ""),
            row.get("task_phase", ""),
            row.get("event_type", ""),
            bin_value(state.target_confidence, [0.45, 0.70, 0.90], ["低置信", "中置信", "高置信", "确认"]),
            bin_value(state.comm_quality, [0.45, 0.70, 0.90], ["弱通信", "中通信", "强通信", "优通信"]),
            bin_value(state.min_energy, [0.35, 0.60, 0.85], ["低能量", "中能量", "高能量", "满能量"]),
            "冲突" if state.conflict_flag else "无冲突",
            bin_value(float(state.active_uavs), [6, 12, 18], ["小群", "中群", "大群", "满群"]),
        ]
    )


def sync_state_with_row(state: ClosedLoopState, row: dict[str, str]) -> None:
    # Input events still inject exogenous disturbances; closed-loop effects then adjust them.
    state.comm_quality = min(state.comm_quality, _float(row.get("comm_quality"), state.comm_quality))
    state.min_energy = min(state.min_energy, _float(row.get("min_energy"), state.min_energy))
    state.target_confidence = max(state.target_confidence * 0.92, _float(row.get("target_confidence"), 0.0))
    if row.get("event_type") in {"formation_conflict", "collision_warning"}:
        state.conflict_flag = True


def is_feasible(action: str, row: dict[str, str], state: ClosedLoopState) -> bool:
    if action in {"Wait", "SafeGuard", "TaskDegrade", "ReturnOrTerminate"}:
        return True
    if state.active_uavs <= 0:
        return False
    if action in {"ReportTarget", "ConfirmTarget", "TrackTarget", "ForwardInfo"}:
        return state.comm_quality >= 0.45 and state.min_energy >= 0.35
    if action in {"AssignRegion", "SearchArea", "KeepFormation", "ReportCoverage"}:
        return state.min_energy >= 0.35
    if action in {"BuildRelay", "AdjustBackhaul"}:
        return state.active_uavs >= 2 and state.min_energy >= 0.25
    if action in {"SelectReplacement", "ReassignTask", "SubgroupReconfigure", "RejoinSwarm"}:
        return state.active_uavs >= 2 and state.min_energy >= 0.30
    if action in {"ResolveConflict"}:
        return state.conflict_flag
    if action in {"ReleaseResource"}:
        return True
    return state.min_energy >= 0.25


def shaped_reward(
    row: dict[str, str],
    state: ClosedLoopState,
    action: str,
    reference: str,
    feasible: bool,
    switch: bool,
    config: QTrainingConfig,
) -> float:
    reward = 0.15 * _float(row.get("reward"), 0.0)
    reward += config.reference_match_reward if action == reference else -config.reference_miss_penalty
    if not feasible:
        reward -= config.constraint_penalty
    if switch:
        reward -= config.switch_penalty
    if action in {"BuildRelay", "AdjustBackhaul"} and state.comm_quality < 0.70:
        reward += 0.35
    if action in {"TaskDegrade", "ReturnOrTerminate"} and state.min_energy < 0.45:
        reward += 0.35
    if action in {"ResolveConflict", "SafeGuard", "SubgroupReconfigure"} and state.conflict_flag:
        reward += 0.45
    if action in {"ConfirmTarget", "TrackTarget"} and state.target_confidence >= 0.65:
        reward += 0.20
    return round(reward, 5)


def apply_closed_loop_effect(state: ClosedLoopState, action: str, row: dict[str, str]) -> ClosedLoopState:
    next_state = ClosedLoopState(
        comm_quality=state.comm_quality,
        min_energy=state.min_energy,
        target_confidence=state.target_confidence,
        active_uavs=state.active_uavs,
        conflict_flag=state.conflict_flag,
        previous_action=state.previous_action,
    )
    if action in {"BuildRelay", "AdjustBackhaul", "ForwardInfo"}:
        next_state.comm_quality = min(1.0, next_state.comm_quality + 0.12)
        next_state.min_energy = max(0.0, next_state.min_energy - 0.015)
    elif action in {"TaskDegrade", "ReleaseResource"}:
        next_state.min_energy = min(1.0, next_state.min_energy + 0.05)
    elif action == "ReturnOrTerminate":
        next_state.min_energy = min(1.0, next_state.min_energy + 0.03)
        next_state.active_uavs = max(0, next_state.active_uavs - 1)
    elif action in {"ConfirmTarget", "ReportTarget"}:
        next_state.target_confidence = min(1.0, next_state.target_confidence + 0.08)
        next_state.comm_quality = max(0.0, next_state.comm_quality - 0.01)
    elif action == "TrackTarget":
        next_state.target_confidence = min(1.0, next_state.target_confidence + 0.04)
        next_state.min_energy = max(0.0, next_state.min_energy - 0.025)
    elif action in {"AssignRegion", "SearchArea", "KeepFormation", "ReportCoverage"}:
        next_state.min_energy = max(0.0, next_state.min_energy - 0.02)
        next_state.target_confidence = min(1.0, next_state.target_confidence + 0.02)
    elif action in {"SelectReplacement", "ReassignTask", "RejoinSwarm"}:
        next_state.conflict_flag = False
        next_state.min_energy = max(0.0, next_state.min_energy - 0.015)
    elif action in {"ResolveConflict", "SafeGuard", "SubgroupReconfigure"}:
        next_state.conflict_flag = False
        next_state.comm_quality = min(1.0, next_state.comm_quality + 0.04)
        next_state.min_energy = max(0.0, next_state.min_energy - 0.01)
    if row.get("event_type") == "low_battery":
        next_state.min_energy = min(next_state.min_energy, 0.55)
    return next_state


def action_priority(action: str) -> float:
    priorities = {
        "SafeGuard": 1.00,
        "ResolveConflict": 0.96,
        "BuildRelay": 0.90,
        "SelectReplacement": 0.86,
        "ReturnOrTerminate": 0.84,
        "TaskDegrade": 0.80,
        "SubgroupReconfigure": 0.76,
        "ConfirmTarget": 0.72,
        "TrackTarget": 0.70,
        "AssignRegion": 0.66,
        "SearchArea": 0.62,
        "ReportTarget": 0.58,
    }
    return priorities.get(action, 0.2)


def bin_value(value: float, thresholds: list[float], labels: list[str]) -> str:
    for threshold, label in zip(thresholds, labels):
        if value < threshold:
            return label
    return labels[-1]


def _float(value: object, default: float) -> float:
    try:
        if value in {None, ""}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 5) if denominator else 0.0
