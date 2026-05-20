from __future__ import annotations

from time import perf_counter
from typing import Any

from .arbiter import Arbiter
from .behaviors import Behavior
from .learning import ConstrainedLearningUpdater
from .models import Action, DroneSnapshot, Event, SwarmState, decision_label


class Controller:
    def __init__(
        self,
        behaviors: list[Behavior],
        arbiter: Arbiter,
        learner: ConstrainedLearningUpdater | None = None,
        learning_enabled: bool = True,
    ) -> None:
        self.behaviors = behaviors
        self.arbiter = arbiter
        self.learner = learner or ConstrainedLearningUpdater()
        self.learning_enabled = learning_enabled
        self.arbiter.params.training = learning_enabled
        self.state = SwarmState()

    def ingest_snapshot(self, snapshot: DroneSnapshot) -> None:
        agent = self.state.upsert_agent(snapshot)
        self.state.group.formation_pattern = snapshot.formation_pattern
        if snapshot.mission_status not in self.state.task.active_tasks:
            self.state.task.active_tasks[snapshot.mission_status] = {"status": "active", "first_seen": snapshot.timestamp}
        if snapshot.collision_warning:
            agent.available = False

    def handle_event(self, event: Event) -> dict[str, Any]:
        start = perf_counter()
        self.state.event_buffer.append(event)
        self._update_state_from_event(event)
        digest = self.state.digest(event)
        active_behaviors = [behavior for behavior in self.behaviors if behavior.can_activate(self.state, event)]
        candidates = [action for behavior in active_behaviors if (action := behavior.gen_action(self.state, event)) is not None]
        selected, arbiter_log = self.arbiter.evaluate(candidates, self.state)
        learning_result = None
        if self.learning_enabled:
            learning_result = self.learner.update(self.arbiter.params, self.state, event, selected, candidates)
        else:
            self.state.feedback.reward += self.learner.evaluate_reward(self.state, event, selected)
        self._commit_actions(selected, event)
        latency_ms = (perf_counter() - start) * 1000.0

        record = {
            "event": {
                "event_id": event.event_id,
                "type": event.type,
                "time": event.time,
                "source": event.source,
                "object": event.object,
                "priority": event.priority,
                "attributes": event.attributes,
            },
            "state_digest": digest,
            "active_behaviors": [behavior.behavior_id for behavior in active_behaviors],
            "candidate_count": len(candidates),
            "candidate_actions": [self._action_to_dict(action) for action in candidates],
            "selected_actions": [self._action_to_dict(action) for action in selected],
            "arbiter": arbiter_log,
            "latency_ms": round(latency_ms, 5),
            "learning": None
            if learning_result is None
            else {
                "reward": learning_result.reward,
                "updates": learning_result.updates,
                "reason": learning_result.reason,
            },
        }
        self.state.history.arbiter_logs.append(record)
        return record

    def _update_state_from_event(self, event: Event) -> None:
        if event.type in {"target_detected", "target_confirmed"}:
            self.state.task.phase = "target_response"
        elif event.type in {"collision_warning", "formation_conflict"}:
            self.state.task.phase = "conflict_coordination"
            self.state.feedback.conflict_events += 1
        elif event.type in {"low_battery", "node_unavailable", "task_vacancy", "return_required"}:
            self.state.task.phase = "exception_recovery"
            self.state.feedback.handover_events += 1
        elif event.type in {"mission_start", "mission_change"}:
            self.state.task.phase = "task_allocation"
        elif event.type == "weak_signal":
            self.state.task.phase = "communication_recovery"

    def _commit_actions(self, actions: list[Action], event: Event) -> None:
        for action in actions:
            for drone_id in action.participants:
                agent = self.state.agents.get(str(drone_id))
                if agent:
                    if agent.last_action_type and agent.last_action_type != action.type:
                        self.state.feedback.role_switches += 1
                    agent.last_action_type = action.type
                    agent.last_action_time = event.time
                    if action.type in {"area_allocation", "search_area", "continuous_track", "handover", "subgroup_reconfigure"}:
                        agent.task_load = min(1.0, agent.task_load + 0.08)
                    elif action.type in {"task_degrade", "safety_fallback", "return_or_terminate"}:
                        agent.task_load = max(0.0, agent.task_load - 0.12)
            if action.type == "conflict_resolve":
                self.state.feedback.resolved_conflicts += 1
            if action.type == "handover":
                self.state.feedback.successful_handovers += 1
            self.state.history.recent_actions.append(action)
        if len(self.state.history.recent_actions) > 100:
            self.state.history.recent_actions = self.state.history.recent_actions[-100:]

    def _action_to_dict(self, action: Action) -> dict[str, Any]:
        return {
            "action_id": action.action_id,
            "source": action.source,
            "type": action.type,
            "decision": decision_label(action.type),
            "target": action.target,
            "participants": action.participants,
            "vote": round(action.vote, 4),
            "priority": round(action.priority, 4),
            "cost": round(action.cost, 4),
            "risk": round(action.risk, 4),
            "utility": round(action.utility, 4),
            "score": action.trace.get("score"),
            "expected_effect": action.expected_effect,
            "constraints": {
                "feasible": action.constraints.feasible,
                "reasons": action.constraints.reasons,
            },
            "trace": action.trace,
        }
