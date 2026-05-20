from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from .models import Action, ConstraintCheck, SwarmState


@dataclass(slots=True)
class LearningParameters:
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "vote": 0.24,
            "priority": 0.20,
            "utility": 0.22,
            "q_value": 0.12,
            "cost": 0.09,
            "risk": 0.10,
            "switch": 0.03,
        }
    )
    trigger_thresholds: dict[str, float] = field(default_factory=dict)
    role_preferences: dict[str, float] = field(default_factory=dict)
    coordination_policy: dict[str, str] = field(default_factory=dict)
    q_table: dict[tuple[str, str], float] = field(default_factory=dict)
    alpha: float = 0.20
    gamma: float = 0.85
    epsilon: float = 0.0
    training: bool = True
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "vote": (0.10, 0.45),
            "priority": (0.05, 0.40),
            "utility": (0.05, 0.45),
            "q_value": (0.00, 0.30),
            "cost": (0.01, 0.30),
            "risk": (0.01, 0.35),
            "switch": (0.00, 0.20),
        }
    )

    def clip(self) -> None:
        for name, value in list(self.weights.items()):
            low, high = self.bounds.get(name, (0.0, 1.0))
            self.weights[name] = min(high, max(low, value))

    def state_key(self, state: SwarmState) -> str:
        event = state.event_buffer[-1] if state.event_buffer else None
        weak = sum(1 for agent in state.agents.values() if agent.communication == "weak")
        low = sum(1 for agent in state.agents.values() if agent.health == "low_battery")
        conflict_flag = int(state.feedback.conflict_events > state.feedback.resolved_conflicts)
        comm_level = "weak" if weak else "normal"
        energy_level = "low" if low else "normal"
        event_type = event.type if event else "none"
        role_pattern = state.group.formation_pattern or "unknown"
        return "|".join([state.task.phase, event_type, comm_level, energy_level, str(conflict_flag), role_pattern])

    def q_value(self, state: SwarmState, action_type: str) -> float:
        return self.q_table.get((self.state_key(state), action_type), 0.0)


class Arbiter:
    def __init__(self, params: LearningParameters | None = None, max_parallel: int = 1, seed: int = 7) -> None:
        self.params = params or LearningParameters()
        self.max_parallel = max_parallel
        self._rng = random.Random(seed)

    def evaluate(self, candidates: list[Action], state: SwarmState) -> tuple[list[Action], dict[str, Any]]:
        log: dict[str, Any] = {
            "candidate_count": len(candidates),
            "state_key": self.params.state_key(state),
            "filtered": [],
            "scores": [],
            "selected": [],
        }
        valid: list[Action] = []
        for action in candidates:
            action.constraints = self._check_constraints(action, state)
            if action.constraints.feasible:
                valid.append(action)
            else:
                log["filtered"].append(
                    {
                        "action_id": action.action_id,
                        "type": action.type,
                        "target": action.target,
                        "reasons": action.constraints.reasons,
                    }
                )

        if not valid:
            fallback = self._fallback_action()
            log["selected"].append({"action_id": fallback.action_id, "type": fallback.type, "score": 0.0})
            return [fallback], log

        scored = [(self._score(action, state), action) for action in valid]
        scored.sort(key=lambda item: item[0], reverse=True)
        for score, action in scored:
            action.trace["score"] = round(score, 5)
            action.trace["score_terms"] = self._score_terms(action, state)
            log["scores"].append(
                {
                    "action_id": action.action_id,
                    "type": action.type,
                    "target": action.target,
                    "score": round(score, 5),
                    "source": action.source,
                    "q_value": round(self.params.q_value(state, action.type), 5),
                }
            )

        selected = self._select_parallel(scored)
        if self.params.training and self.params.epsilon > 0 and self._rng.random() < self.params.epsilon:
            selected = [self._rng.choice(valid)]
            selected[0].trace["exploration"] = "epsilon_greedy"

        for action in selected:
            log["selected"].append(
                {
                    "action_id": action.action_id,
                    "type": action.type,
                    "target": action.target,
                    "participants": action.participants,
                    "score": action.trace.get("score"),
                }
            )
        return selected, log

    def _check_constraints(self, action: Action, state: SwarmState) -> ConstraintCheck:
        reasons: list[str] = []
        for drone_id in action.participants:
            agent = state.agents.get(str(drone_id))
            if agent is None:
                reasons.append(f"unknown participant {drone_id}")
                continue
            if not agent.available and action.type not in {
                "safety_fallback",
                "task_degrade",
                "return_or_terminate",
            }:
                reasons.append(f"agent {drone_id} unavailable")
            if agent.battery_level < state.constraints.min_battery and action.type not in {
                "handover",
                "task_degrade",
                "safety_fallback",
                "return_or_terminate",
            }:
                reasons.append(f"agent {drone_id} battery below threshold")
            if agent.signal_strength < state.constraints.min_signal and action.type not in {
                "communication_relay",
                "task_degrade",
                "safety_fallback",
                "subgroup_reconfigure",
                "return_or_terminate",
            }:
                reasons.append(f"agent {drone_id} signal below threshold")
            if agent.velocity > state.constraints.max_velocity and action.type not in {
                "safety_fallback",
                "return_or_terminate",
            }:
                reasons.append(f"agent {drone_id} velocity above threshold")
        return ConstraintCheck(feasible=not reasons, reasons=reasons)

    def _score(self, action: Action, state: SwarmState) -> float:
        terms = self._score_terms(action, state)
        return (
            terms["vote"]
            + terms["priority"]
            + terms["utility"]
            + terms["q_value"]
            - terms["cost"]
            - terms["risk"]
            - terms["switch"]
        )

    def _score_terms(self, action: Action, state: SwarmState) -> dict[str, float]:
        weights = self.params.weights
        return {
            "vote": weights["vote"] * action.vote,
            "priority": weights["priority"] * action.priority,
            "utility": weights["utility"] * action.utility,
            "q_value": weights["q_value"] * self.params.q_value(state, action.type),
            "cost": weights["cost"] * action.cost,
            "risk": weights["risk"] * action.risk,
            "switch": weights["switch"] * self._switch_penalty(action, state),
        }

    def _switch_penalty(self, action: Action, state: SwarmState) -> float:
        penalty = 0.0
        for drone_id in action.participants:
            agent = state.agents.get(str(drone_id))
            if agent and agent.last_action_type and agent.last_action_type != action.type:
                penalty += 1.0
        return min(1.0, penalty / max(1, len(action.participants)))

    def _select_parallel(self, scored: list[tuple[float, Action]]) -> list[Action]:
        selected: list[Action] = []
        for _, action in scored:
            if all(not action.conflicts_with(existing) for existing in selected):
                selected.append(action)
            if len(selected) >= self.max_parallel:
                break
        return selected or [scored[0][1]]

    def _fallback_action(self) -> Action:
        return Action(
            source="ArbiterFallback",
            type="wait",
            target="swarm",
            participants=[],
            vote=1.0,
            priority=0.0,
            expected_effect="候选动作不足，等待下一事件或外部状态更新",
            trace={"reason": "no feasible action"},
        )
