from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from .models import Action, AgentRecord, Event, SwarmState


class Behavior(ABC):
    behavior_id: str
    triggers: set[str]

    def __init__(self, behavior_id: str, triggers: Iterable[str]) -> None:
        self.behavior_id = behavior_id
        self.triggers = set(triggers)

    def can_activate(self, state: SwarmState, event: Event) -> bool:
        return event.type in self.triggers and self.guard(state, event)

    def guard(self, state: SwarmState, event: Event) -> bool:
        return True

    @abstractmethod
    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        raise NotImplementedError

    def trace(self, event: Event) -> dict[str, str]:
        return {"event_id": event.event_id, "event_type": event.type, "source": self.behavior_id}


class AreaAllocationBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("AreaAllocationBehavior", {"mission_start", "mission_change"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        candidates = [agent for agent in state.agents.values() if agent.available]
        if not candidates:
            return None
        participant_ids = [agent.drone_id for agent in sorted(candidates, key=lambda a: a.task_load)[:4]]
        mission = event.attributes.get("mission_status", "exploration")
        priority = state.task.priority_by_mission.get(str(mission), 0.5)
        return Action(
            source=self.behavior_id,
            type="area_allocation",
            target=f"area:{event.scope}",
            participants=participant_ids,
            parameters={"formation": event.attributes.get("formation_pattern", state.group.formation_pattern)},
            vote=0.60 + 0.10 * min(len(participant_ids), 4),
            priority=priority,
            cost=0.20,
            risk=0.12,
            utility=0.70,
            expected_effect="任务区域分配完成，节点角色确定",
            trace=self.trace(event),
        )


class SearchAreaBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("SearchAreaBehavior", {"mission_start", "mission_change", "target_detected"})

    def guard(self, state: SwarmState, event: Event) -> bool:
        return event.attributes.get("mission_status") in {"exploration", "surveillance"} or event.type == "mission_start"

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        searchers = _best_agents(state, need={"search", "track", "report"}, limit=4)
        if not searchers:
            return None
        return Action(
            source=self.behavior_id,
            type="search_area",
            target=f"area:{event.scope}",
            participants=[agent.drone_id for agent in searchers],
            parameters={"coverage_mode": "distributed", "formation": state.group.formation_pattern},
            vote=0.66,
            priority=event.priority,
            cost=0.26,
            risk=0.14,
            utility=0.74,
            expected_effect="Search subgroup assigned and coverage compensation started.",
            trace=self.trace(event),
        )


class TargetReportBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("TargetReportBehavior", {"target_detected", "mission_change"})

    def guard(self, state: SwarmState, event: Event) -> bool:
        return event.attributes.get("mission_status") in {"exploration", "surveillance"}

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        agent = state.agents.get(str(event.source))
        if agent is None:
            return None
        confidence = _confidence(agent)
        return Action(
            source=self.behavior_id,
            type="target_report",
            target=f"target:{event.object}",
            participants=[agent.drone_id],
            parameters={"confidence": round(confidence, 3)},
            vote=0.55 + 0.35 * confidence,
            priority=event.priority,
            cost=0.12,
            risk=max(0.0, 0.40 - confidence),
            utility=0.65,
            expected_effect="目标信息回传并进入确认队列",
            trace=self.trace(event),
        )


class CooperativeConfirmBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("CooperativeConfirmBehavior", {"target_detected", "weak_signal"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        agents = _best_agents(state, need={"confirm", "track", "report"}, limit=3)
        if not agents:
            return None
        mean_signal = sum(agent.signal_strength for agent in agents) / len(agents)
        return Action(
            source=self.behavior_id,
            type="cooperative_confirm",
            target=f"target:{event.object}",
            participants=[agent.drone_id for agent in agents],
            parameters={"mean_signal": round(mean_signal, 2)},
            vote=0.70 if len(agents) > 1 else 0.45,
            priority=event.priority + 0.05,
            cost=0.30 + 0.06 * len(agents),
            risk=0.15 if mean_signal >= 65 else 0.35,
            utility=0.82,
            expected_effect="确认节点选择完成，目标置信度提升",
            trace=self.trace(event),
        )


class ContinuousTrackBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("ContinuousTrackBehavior", {"target_confirmed", "mission_change"})

    def guard(self, state: SwarmState, event: Event) -> bool:
        return event.attributes.get("mission_status") == "surveillance" or event.type == "target_confirmed"

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        trackers = _best_agents(state, need={"track", "report"}, limit=2)
        if not trackers:
            return None
        return Action(
            source=self.behavior_id,
            type="continuous_track",
            target=f"target:{event.object}",
            participants=[agent.drone_id for agent in trackers],
            parameters={"handover_backup": trackers[-1].drone_id},
            vote=0.76,
            priority=event.priority + 0.10,
            cost=0.38,
            risk=0.18,
            utility=0.88,
            expected_effect="跟踪关系稳定，信息回传链路保持",
            trace=self.trace(event),
        )


class AttackTargetBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("AttackTargetBehavior", {"target_confirmed", "mission_change"})

    def guard(self, state: SwarmState, event: Event) -> bool:
        return event.attributes.get("mission_status") == "attack"

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        attackers = _best_agents(state, need={"attack", "track", "confirm"}, limit=3)
        if not attackers:
            return None
        confidence = float(event.attributes.get("target_confidence", 0.7))
        return Action(
            source=self.behavior_id,
            type="attack_target",
            target=f"target:{event.object}",
            participants=[agent.drone_id for agent in attackers],
            parameters={"attack_mode": "coordinated_standoff", "confidence": round(confidence, 3)},
            vote=0.82 + 0.12 * min(1.0, confidence),
            priority=max(0.90, event.priority + 0.08),
            cost=0.42,
            risk=0.26,
            utility=0.93,
            expected_effect="Attack task package assigned with confirmation and standoff coordination.",
            trace=self.trace(event),
        )


class PackageDeliveryBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("PackageDeliveryBehavior", {"mission_change", "target_confirmed"})

    def guard(self, state: SwarmState, event: Event) -> bool:
        return event.attributes.get("mission_status") == "delivery"

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        carriers = _best_agents(state, need={"carry", "handover"}, limit=2)
        if not carriers:
            return None
        return Action(
            source=self.behavior_id,
            type="delivery_drop",
            target=f"area:{event.scope}",
            participants=[agent.drone_id for agent in carriers],
            parameters={"drop_mode": "low_altitude_precise", "formation": event.scope},
            vote=0.80,
            priority=max(0.72, event.priority + 0.06),
            cost=0.34,
            risk=0.18,
            utility=0.86,
            expected_effect="Delivery payload route is assigned and drop zone approach is stabilized.",
            trace=self.trace(event),
        )


class TaskHandoverBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("TaskHandoverBehavior", {"low_battery", "node_unavailable", "task_vacancy", "return_required"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        failed_id = str(event.object)
        failed = state.agents.get(failed_id)
        replacement = _replacement_for(state, failed)
        if replacement is None:
            return None
        return Action(
            source=self.behavior_id,
            type="handover",
            target=f"agent:{failed_id}",
            participants=[replacement.drone_id],
            parameters={"from_agent": failed_id, "new_role": failed.role if failed else "support"},
            vote=0.86,
            priority=event.priority + 0.15,
            cost=0.28,
            risk=0.22,
            utility=0.84,
            expected_effect="接替节点确定，原任务继续执行",
            trace=self.trace(event),
        )


class ConflictResolutionBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("ConflictResolutionBehavior", {"collision_warning", "formation_conflict"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        agent_id = str(event.object)
        return Action(
            source=self.behavior_id,
            type="conflict_resolve",
            target=f"conflict:{event.object}",
            participants=[agent_id],
            parameters={"safe_mode": "separate_and_reform"},
            vote=0.95,
            priority=1.0,
            cost=0.32,
            risk=0.08,
            utility=0.92,
            expected_effect="冲突关系解除，任务覆盖恢复",
            trace=self.trace(event),
        )


class CommunicationRelayBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("CommunicationRelayBehavior", {"weak_signal", "target_confirmed"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        relays = _best_agents(state, need={"relay", "communicate"}, limit=2)
        if not relays:
            return None
        weak_id = str(event.object)
        return Action(
            source=self.behavior_id,
            type="communication_relay",
            target=f"link:{weak_id}",
            participants=[agent.drone_id for agent in relays],
            parameters={"weak_agent": weak_id},
            vote=0.68,
            priority=event.priority,
            cost=0.24,
            risk=0.20,
            utility=0.72,
            expected_effect="信息回传链路保持，通信覆盖恢复",
            trace=self.trace(event),
        )


class SubgroupReconfigureBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("SubgroupReconfigureBehavior", {"formation_conflict", "node_unavailable", "weak_signal", "collision_warning"})

    def gen_action(self, state: SwarmState, event: Event) -> Action | None:
        candidates = [agent for agent in state.agents.values() if agent.available]
        if not candidates:
            return None
        selected = sorted(candidates, key=lambda a: (-a.signal_strength, a.task_load))[:5]
        return Action(
            source=self.behavior_id,
            type="subgroup_reconfigure",
            target=f"subgroup:{event.scope}",
            participants=[agent.drone_id for agent in selected],
            parameters={"reason": event.type, "policy": "split_merge_by_link_quality"},
            vote=0.72,
            priority=event.priority + 0.04,
            cost=0.34,
            risk=0.24,
            utility=0.78,
            expected_effect="Subgroup membership and task dependencies are rebuilt.",
            trace=self.trace(event),
        )


class TaskDegradeBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("TaskDegradeBehavior", {"low_battery", "weak_signal", "node_unavailable", "return_required"})

    def gen_action(self, state: SwarmState, event: Event) -> Action:
        return Action(
            source=self.behavior_id,
            type="task_degrade",
            target=f"task:{event.object}",
            participants=[str(event.object)],
            parameters={"mode": "preserve_core_task"},
            vote=0.56,
            priority=event.priority - 0.05,
            cost=0.10,
            risk=0.16,
            utility=0.50,
            expected_effect="核心任务保留，低收益任务终止或延后",
            trace=self.trace(event),
        )


class SafetyFallbackBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("SafetyFallbackBehavior", {"collision_warning", "node_unavailable"})

    def gen_action(self, state: SwarmState, event: Event) -> Action:
        return Action(
            source=self.behavior_id,
            type="safety_fallback",
            target=f"agent:{event.object}",
            participants=[str(event.object)],
            parameters={"mode": "hold_or_return"},
            vote=1.0,
            priority=1.0,
            cost=0.18,
            risk=0.02,
            utility=0.62,
            expected_effect="触发安全兜底，避免约束越界",
            trace=self.trace(event),
        )


class ReturnTerminateBehavior(Behavior):
    def __init__(self) -> None:
        super().__init__("ReturnTerminateBehavior", {"return_required", "mission_complete", "low_battery", "node_unavailable"})

    def gen_action(self, state: SwarmState, event: Event) -> Action:
        return Action(
            source=self.behavior_id,
            type="return_or_terminate",
            target=f"agent:{event.object}",
            participants=[str(event.object)],
            parameters={"mode": "return_or_end_task", "trigger": event.type},
            vote=0.74 if event.type == "return_required" else 0.58,
            priority=event.priority,
            cost=0.16,
            risk=0.08,
            utility=0.64,
            expected_effect="Return or task termination event is emitted.",
            trace=self.trace(event),
        )


def default_behaviors() -> list[Behavior]:
    return [
        AreaAllocationBehavior(),
        SearchAreaBehavior(),
        TargetReportBehavior(),
        CooperativeConfirmBehavior(),
        ContinuousTrackBehavior(),
        AttackTargetBehavior(),
        PackageDeliveryBehavior(),
        TaskHandoverBehavior(),
        ConflictResolutionBehavior(),
        CommunicationRelayBehavior(),
        SubgroupReconfigureBehavior(),
        TaskDegradeBehavior(),
        SafetyFallbackBehavior(),
        ReturnTerminateBehavior(),
    ]


def _confidence(agent: AgentRecord) -> float:
    battery = max(0.0, min(agent.battery_level, 100.0)) / 100.0
    signal = max(0.0, min(agent.signal_strength, 100.0)) / 100.0
    speed_penalty = min(agent.velocity / 20.0, 0.35)
    return max(0.0, min(1.0, 0.35 * battery + 0.55 * signal + 0.10 - speed_penalty))


def _best_agents(state: SwarmState, need: set[str], limit: int) -> list[AgentRecord]:
    candidates = [
        agent
        for agent in state.agents.values()
        if agent.available and agent.communication == "normal" and agent.capability_tags & need
    ]
    return sorted(candidates, key=lambda a: (a.task_load, -a.battery_level, -a.signal_strength))[:limit]


def _replacement_for(state: SwarmState, failed: AgentRecord | None) -> AgentRecord | None:
    desired = failed.capability_tags if failed else {"handover", "support"}
    candidates = [
        agent
        for agent in state.agents.values()
        if agent.available
        and agent.communication == "normal"
        and (failed is None or agent.drone_id != failed.drone_id)
        and agent.capability_tags & desired
    ]
    if not candidates:
        candidates = [
            agent
            for agent in state.agents.values()
            if agent.available and (failed is None or agent.drone_id != failed.drone_id)
        ]
    return min(candidates, key=lambda a: (a.task_load, -a.battery_level), default=None)
