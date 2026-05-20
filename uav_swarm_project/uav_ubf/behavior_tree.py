from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Protocol

from .arbiter import Arbiter
from .behaviors import (
    AreaAllocationBehavior,
    AttackTargetBehavior,
    CommunicationRelayBehavior,
    ConflictResolutionBehavior,
    ContinuousTrackBehavior,
    CooperativeConfirmBehavior,
    PackageDeliveryBehavior,
    ReturnTerminateBehavior,
    SearchAreaBehavior,
    SubgroupReconfigureBehavior,
    SafetyFallbackBehavior,
    TargetReportBehavior,
    TaskDegradeBehavior,
    TaskHandoverBehavior,
)
from .data_adapter import CSVDroneEventAdapter
from .learning import ConstrainedLearningUpdater
from .metrics import summarize
from .models import Action, DroneSnapshot, Event, SwarmState, decision_label


class BTNode(Protocol):
    name: str

    def tick(self, state: SwarmState, event: Event) -> Action | None:
        ...


@dataclass(slots=True)
class ConditionAction:
    name: str
    condition: Callable[[SwarmState, Event], bool]
    action_factory: Callable[[SwarmState, Event], Action | None]

    def tick(self, state: SwarmState, event: Event) -> Action | None:
        if not self.condition(state, event):
            return None
        return self.action_factory(state, event)


@dataclass(slots=True)
class PrioritySelector:
    name: str
    children: list[BTNode]

    def tick(self, state: SwarmState, event: Event) -> Action | None:
        for child in self.children:
            action = child.tick(state, event)
            if action is not None:
                action.trace["bt_path"] = f"{self.name}/{child.name}"
                return action
        return None


class BehaviorTreePolicy:
    """Fixed-priority behavior tree baseline for the revised paper comparison."""

    def __init__(self) -> None:
        self._area = AreaAllocationBehavior()
        self._search = SearchAreaBehavior()
        self._report = TargetReportBehavior()
        self._confirm = CooperativeConfirmBehavior()
        self._track = ContinuousTrackBehavior()
        self._attack = AttackTargetBehavior()
        self._delivery = PackageDeliveryBehavior()
        self._handover = TaskHandoverBehavior()
        self._conflict = ConflictResolutionBehavior()
        self._relay = CommunicationRelayBehavior()
        self._reconfigure = SubgroupReconfigureBehavior()
        self._degrade = TaskDegradeBehavior()
        self._safe = SafetyFallbackBehavior()
        self._return = ReturnTerminateBehavior()
        self.root = PrioritySelector(
            "root",
            [
                ConditionAction("安全保护", lambda s, e: e.type == "collision_warning", self._safe.gen_action),
                ConditionAction("返航终止", lambda s, e: e.type == "return_required", self._return.gen_action),
                ConditionAction("冲突消解", lambda s, e: e.type == "formation_conflict", self._conflict.gen_action),
                ConditionAction("通信中继", lambda s, e: e.type == "weak_signal", self._relay.gen_action),
                ConditionAction("节点接替", lambda s, e: e.type in {"low_battery", "node_unavailable", "task_vacancy"}, self._handover.gen_action),
                ConditionAction("任务降级", lambda s, e: e.type in {"low_battery", "node_unavailable"}, self._degrade.gen_action),
                ConditionAction("攻击任务", lambda s, e: e.attributes.get("mission_status") == "attack", self._attack.gen_action),
                ConditionAction("投递任务", lambda s, e: e.attributes.get("mission_status") == "delivery", self._delivery.gen_action),
                ConditionAction("持续跟踪", lambda s, e: e.type == "target_confirmed", self._track.gen_action),
                ConditionAction("协同确认", lambda s, e: e.type == "target_detected" and e.priority >= 0.75, self._confirm.gen_action),
                ConditionAction("目标报告", lambda s, e: e.type in {"target_detected", "mission_change"}, self._report.gen_action),
                ConditionAction("区域分配", lambda s, e: e.type in {"mission_start", "mission_change"}, self._area.gen_action),
                ConditionAction("分散搜索", lambda s, e: e.type in {"mission_start", "target_detected"}, self._search.gen_action),
                ConditionAction("子群重构", lambda s, e: e.type in {"formation_conflict", "weak_signal"}, self._reconfigure.gen_action),
            ],
        )

    def select_action(self, state: SwarmState, event: Event) -> Action | None:
        return self.root.tick(state, event)


class BehaviorTreeSwarmModel:
    def __init__(self) -> None:
        self.state = SwarmState()
        self.policy = BehaviorTreePolicy()
        self.constraint_checker = Arbiter(max_parallel=1)
        self.reward_model = ConstrainedLearningUpdater()
        self.records: list[dict[str, Any]] = []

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
        selected = self.policy.select_action(self.state, event)
        if selected is None:
            selected = Action(
                source="BehaviorTreeFallback",
                type="wait",
                target="swarm",
                participants=[],
                vote=1.0,
                expected_effect="行为树未命中条件，等待下一事件",
                trace={"bt_path": "root/fallback"},
            )
        selected.constraints = self.constraint_checker._check_constraints(selected, self.state)
        if not selected.constraints.feasible:
            self.state.feedback.constraint_violations += 1
        reward = self.reward_model.evaluate_reward(self.state, event, [selected])
        self.state.feedback.reward += reward
        self._commit_actions([selected], event)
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
            "active_behaviors": [selected.source],
            "candidate_count": 1,
            "candidate_actions": [self._action_to_dict(selected)],
            "selected_actions": [self._action_to_dict(selected)],
            "arbiter": {
                "type": "behavior_tree_priority_selector",
                "selected": [{"type": selected.type, "target": selected.target, "score": None}],
                "filtered": [] if selected.constraints.feasible else selected.constraints.reasons,
            },
            "latency_ms": round(latency_ms, 5),
            "learning": {"reward": round(reward, 5), "updates": {}, "reason": "behavior tree fixed policy"},
        }
        self.records.append(record)
        self.state.history.arbiter_logs.append(record)
        return record

    def summary(self) -> dict[str, Any]:
        summary = summarize(self.records, self.state)
        summary["model"] = "behavior_tree"
        return summary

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
                if not agent:
                    continue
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
            if action.type in {"handover", "return_or_terminate"}:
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
            "constraints": {"feasible": action.constraints.feasible, "reasons": action.constraints.reasons},
            "trace": action.trace,
        }


def run_behavior_tree_replay(csv_path: str | Path, max_rows: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    adapter = CSVDroneEventAdapter(csv_path, max_rows=max_rows)
    model = BehaviorTreeSwarmModel()
    for snapshot, events in adapter.events():
        model.ingest_snapshot(snapshot)
        for event in events:
            model.handle_event(event)
    return model.records, model.summary()
