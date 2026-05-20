from __future__ import annotations

from dataclasses import dataclass

from .arbiter import LearningParameters
from .models import Action, Event, SwarmState


@dataclass(slots=True)
class LearningStepResult:
    reward: float
    updates: dict[str, object]
    reason: str


class ConstrainedLearningUpdater:
    """Constrained Q-Learning updater used inside the UBF arbiter."""

    def __init__(self, learning_rate: float = 0.015) -> None:
        self.learning_rate = learning_rate

    def update(
        self,
        params: LearningParameters,
        state: SwarmState,
        event: Event,
        selected_actions: list[Action],
        candidate_actions: list[Action] | None = None,
    ) -> LearningStepResult:
        reward = self.evaluate_reward(state, event, selected_actions)
        state_key = params.state_key(state)
        feasible = [action for action in candidate_actions or selected_actions if action.constraints.feasible]
        max_next_q = max((params.q_table.get((state_key, action.type), 0.0) for action in feasible), default=0.0)
        q_updates: dict[str, float] = {}

        for action in selected_actions:
            q_key = (state_key, action.type)
            old_q = params.q_table.get(q_key, 0.0)
            new_q = (1.0 - params.alpha) * old_q + params.alpha * (reward + params.gamma * max_next_q)
            params.q_table[q_key] = new_q
            q_updates[f"{state_key}->{action.type}"] = round(new_q - old_q, 6)

            trigger_key = f"{event.type}:{action.type}"
            params.trigger_thresholds[trigger_key] = _clip(
                params.trigger_thresholds.get(trigger_key, 0.50) - self.learning_rate * reward,
                0.05,
                0.95,
            )
            for drone_id in action.participants:
                pref_key = f"{drone_id}:{action.type}"
                params.role_preferences[pref_key] = _clip(
                    params.role_preferences.get(pref_key, 0.0) + self.learning_rate * reward,
                    -1.0,
                    1.0,
                )
            if event.type in {"collision_warning", "formation_conflict", "weak_signal"}:
                params.coordination_policy[event.type] = action.type

        params.clip()
        state.feedback.reward += reward
        updates = {"q_updates": q_updates, "q_table_size": len(params.q_table)}
        result = LearningStepResult(reward=round(reward, 5), updates=updates, reason="constrained q-learning update")
        state.feedback.updates.append(
            {
                "event_id": event.event_id,
                "event_type": event.type,
                "state_key": state_key,
                "reward": result.reward,
                "updates": updates,
                "reason": result.reason,
            }
        )
        return result

    def evaluate_reward(self, state: SwarmState, event: Event, selected_actions: list[Action]) -> float:
        if not selected_actions:
            return -0.4
        utility = sum(action.utility for action in selected_actions) / len(selected_actions)
        risk = sum(action.risk for action in selected_actions) / len(selected_actions)
        cost = sum(action.cost for action in selected_actions) / len(selected_actions)
        violation_penalty = 0.25 * sum(not action.constraints.feasible for action in selected_actions)
        event_bonus = {
            "collision_warning": 0.15
            if any(a.type in {"conflict_resolve", "safety_fallback"} for a in selected_actions)
            else -0.25,
            "formation_conflict": 0.12
            if any(a.type in {"conflict_resolve", "subgroup_reconfigure"} for a in selected_actions)
            else -0.18,
            "low_battery": 0.12
            if any(a.type in {"handover", "task_degrade", "return_or_terminate"} for a in selected_actions)
            else -0.20,
            "weak_signal": 0.10 if any(a.type == "communication_relay" for a in selected_actions) else -0.12,
            "target_detected": 0.10
            if any(a.type in {"target_report", "cooperative_confirm"} for a in selected_actions)
            else -0.10,
            "target_confirmed": 0.10 if any(a.type == "continuous_track" for a in selected_actions) else -0.10,
            "return_required": 0.12 if any(a.type == "return_or_terminate" for a in selected_actions) else -0.12,
        }.get(event.type, 0.02)
        return _clip(utility + event_bonus - 0.5 * risk - 0.3 * cost - violation_penalty, -1.0, 1.0)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))
