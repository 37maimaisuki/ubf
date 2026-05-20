from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


ACTION_DECISION_LABELS = {
    "area_allocation": "AssignRegion",
    "search_area": "SearchArea",
    "target_report": "ReportTarget",
    "cooperative_confirm": "ConfirmTarget",
    "continuous_track": "TrackTarget",
    "communication_relay": "BuildRelay",
    "attack_target": "AttackTarget",
    "delivery_drop": "DeliverPayload",
    "handover": "SelectReplacement",
    "subgroup_reconfigure": "SubgroupReconfigure",
    "conflict_resolve": "ResolveConflict",
    "task_degrade": "TaskDegrade",
    "safety_fallback": "SafeGuard",
    "return_or_terminate": "ReturnOrTerminate",
    "wait": "Wait",
}


def decision_label(action_type: str) -> str:
    return ACTION_DECISION_LABELS.get(action_type, action_type)


@dataclass(slots=True)
class DroneSnapshot:
    drone_id: str
    timestamp: float
    x: float
    y: float
    z: float
    velocity: float
    battery_level: float
    signal_strength: float
    collision_warning: bool
    formation_pattern: str
    mission_status: str

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "DroneSnapshot":
        return cls(
            drone_id=str(row["drone_id"]),
            timestamp=float(row["timestamp"]),
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            velocity=float(row["velocity"]),
            battery_level=float(row["battery_level"]),
            signal_strength=float(row["signal_strength"]),
            collision_warning=str(row["collision_warning"]).strip() in {"1", "true", "True"},
            formation_pattern=row["formation_pattern"],
            mission_status=row["mission_status"],
        )


@dataclass(slots=True)
class Event:
    event_id: str
    type: str
    time: float
    source: str
    object: str
    scope: str
    priority: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ConstraintCheck:
    feasible: bool
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Action:
    source: str
    type: str
    target: str
    participants: list[str]
    parameters: dict[str, Any] = field(default_factory=dict)
    vote: float = 0.0
    priority: float = 0.0
    cost: float = 0.0
    risk: float = 0.0
    utility: float = 0.0
    learning_value: float = 0.0
    expected_effect: str = ""
    constraints: ConstraintCheck = field(default_factory=lambda: ConstraintCheck(True))
    trace: dict[str, Any] = field(default_factory=dict)
    action_id: str = field(default_factory=lambda: f"a-{uuid4().hex[:10]}")

    def conflicts_with(self, other: "Action") -> bool:
        if self.type == "wait" or other.type == "wait":
            return False
        if self.type == other.type and self.target == other.target:
            return True
        if self.target == other.target and {self.type, other.type} & {"task_degrade", "handover"}:
            return True
        shared = set(self.participants) & set(other.participants)
        return bool(shared and self.type != other.type)


@dataclass(slots=True)
class AgentRecord:
    drone_id: str
    role: str = "unassigned"
    capability_tags: set[str] = field(default_factory=set)
    task_load: float = 0.0
    health: str = "normal"
    communication: str = "normal"
    available: bool = True
    battery_level: float = 100.0
    signal_strength: float = 100.0
    velocity: float = 0.0
    formation_pattern: str = "unknown"
    mission_status: str = "unknown"
    last_action_type: str = ""
    last_action_time: float = -1.0


@dataclass(slots=True)
class TaskState:
    phase: str = "initializing"
    active_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    completed_tasks: set[str] = field(default_factory=set)
    priority_by_mission: dict[str, float] = field(
        default_factory=lambda: {
            "surveillance": 0.85,
            "exploration": 0.75,
            "delivery": 0.65,
            "attack": 0.95,
            "relay": 0.70,
            "return": 0.55,
        }
    )


@dataclass(slots=True)
class GroupState:
    formation_pattern: str = "unknown"
    subgroup_by_drone: dict[str, str] = field(default_factory=dict)
    conflict_pairs: set[tuple[str, str]] = field(default_factory=set)


@dataclass(slots=True)
class ConstraintState:
    min_battery: float = 50.0
    min_signal: float = 55.0
    max_velocity: float = 13.5
    safe_collision_required: bool = True


@dataclass(slots=True)
class HistoryState:
    recent_actions: list[Action] = field(default_factory=list)
    arbiter_logs: list[dict[str, Any]] = field(default_factory=list)
    state_digests: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class FeedbackState:
    reward: float = 0.0
    constraint_violations: int = 0
    conflict_events: int = 0
    resolved_conflicts: int = 0
    handover_events: int = 0
    successful_handovers: int = 0
    role_switches: int = 0
    updates: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class SwarmState:
    task: TaskState = field(default_factory=TaskState)
    agents: dict[str, AgentRecord] = field(default_factory=dict)
    group: GroupState = field(default_factory=GroupState)
    event_buffer: list[Event] = field(default_factory=list)
    constraints: ConstraintState = field(default_factory=ConstraintState)
    history: HistoryState = field(default_factory=HistoryState)
    feedback: FeedbackState = field(default_factory=FeedbackState)

    def upsert_agent(self, snapshot: DroneSnapshot) -> AgentRecord:
        record = self.agents.get(snapshot.drone_id)
        if record is None:
            record = AgentRecord(drone_id=snapshot.drone_id)
            self.agents[snapshot.drone_id] = record
        record.battery_level = snapshot.battery_level
        record.signal_strength = snapshot.signal_strength
        record.velocity = snapshot.velocity
        record.formation_pattern = snapshot.formation_pattern
        record.mission_status = snapshot.mission_status
        record.available = snapshot.battery_level >= 45.0 and not snapshot.collision_warning
        record.communication = "weak" if snapshot.signal_strength < self.constraints.min_signal else "normal"
        record.health = "low_battery" if snapshot.battery_level < self.constraints.min_battery else "normal"
        record.capability_tags = capability_tags_for(snapshot.mission_status)
        record.role = role_for_mission(snapshot.mission_status)
        return record

    def digest(self, event: Event) -> dict[str, Any]:
        active = sum(1 for agent in self.agents.values() if agent.available)
        weak = sum(1 for agent in self.agents.values() if agent.communication == "weak")
        low = sum(1 for agent in self.agents.values() if agent.health == "low_battery")
        digest = {
            "time": event.time,
            "event_id": event.event_id,
            "event_type": event.type,
            "active_agents": active,
            "weak_signal_agents": weak,
            "low_battery_agents": low,
            "formation": self.group.formation_pattern,
            "phase": self.task.phase,
        }
        self.history.state_digests.append(digest)
        return digest


def role_for_mission(mission_status: str) -> str:
    return {
        "exploration": "scout",
        "surveillance": "tracker",
        "delivery": "carrier",
        "attack": "striker",
        "relay": "relay",
        "return": "relay",
    }.get(mission_status, "support")


def capability_tags_for(mission_status: str) -> set[str]:
    base = {"move", "communicate"}
    return base | {
        "exploration": {"search", "confirm"},
        "surveillance": {"track", "report"},
        "delivery": {"carry", "handover"},
        "attack": {"attack", "track", "confirm", "report"},
        "relay": {"relay", "recover"},
        "return": {"relay", "recover"},
    }.get(mission_status, {"support"})
