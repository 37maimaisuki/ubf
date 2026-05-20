from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mesa
import simpy

from .arbiter import Arbiter
from .behaviors import default_behaviors
from .controller import Controller
from .data_adapter import CSVDroneEventAdapter
from .metrics import attach_weights, summarize
from .models import DroneSnapshot, Event


class UAVAgent(mesa.Agent):
    """Mesa agent that mirrors one UAV's latest replayed physical state."""

    def __init__(self, model: "SwarmMesaModel", drone_id: str) -> None:
        super().__init__(model)
        self.drone_id = drone_id
        self.snapshot: DroneSnapshot | None = None
        self.decision_count = 0
        self.reward = 0.0

    def observe(self) -> dict[str, float | str | bool | None]:
        if self.snapshot is None:
            return {
                "drone_id": self.drone_id,
                "battery_level": None,
                "signal_strength": None,
                "velocity": None,
                "collision_warning": None,
                "mission_status": "unknown",
            }
        return {
            "drone_id": self.drone_id,
            "battery_level": self.snapshot.battery_level,
            "signal_strength": self.snapshot.signal_strength,
            "velocity": self.snapshot.velocity,
            "collision_warning": self.snapshot.collision_warning,
            "mission_status": self.snapshot.mission_status,
        }

    def apply_snapshot(self, snapshot: DroneSnapshot) -> None:
        self.snapshot = snapshot

    def apply_selected_actions(self, actions: list[dict[str, Any]]) -> None:
        for action in actions:
            if self.drone_id in {str(item) for item in action.get("participants", [])}:
                self.decision_count += 1
                self.reward += float(action.get("utility", 0.0)) - float(action.get("risk", 0.0))


class SwarmMesaModel(mesa.Model):
    """Mesa model that owns agents and delegates event decisions to UBF."""

    def __init__(self, learning_enabled: bool = True, seed: int | None = None) -> None:
        super().__init__(rng=seed)
        self.controller = Controller(
            behaviors=default_behaviors(),
            arbiter=Arbiter(),
            learning_enabled=learning_enabled,
        )
        self.uav_agents: dict[str, UAVAgent] = {}
        self.records: list[dict[str, Any]] = []
        self.event_count = 0

    def upsert_uav(self, snapshot: DroneSnapshot) -> UAVAgent:
        agent = self.uav_agents.get(snapshot.drone_id)
        if agent is None:
            agent = UAVAgent(self, snapshot.drone_id)
            self.uav_agents[snapshot.drone_id] = agent
        agent.apply_snapshot(snapshot)
        self.controller.ingest_snapshot(snapshot)
        return agent

    def handle_event(self, event: Event) -> dict[str, Any]:
        record = self.controller.handle_event(event)
        attach_weights(self.records + [record], self.controller.arbiter.params.weights)
        self.records.append(record)
        self.event_count += 1
        selected = record.get("selected_actions", [])
        for agent in self.uav_agents.values():
            agent.apply_selected_actions(selected)
        return record

    def platform_summary(self) -> dict[str, Any]:
        summary = summarize(self.records, self.controller.state)
        summary["final_weights"] = {
            key: round(value, 5) for key, value in self.controller.arbiter.params.weights.items()
        }
        summary["q_table_size"] = len(self.controller.arbiter.params.q_table)
        summary["mesa_agents"] = len(self.uav_agents)
        summary["agent_decisions"] = {
            drone_id: agent.decision_count for drone_id, agent in sorted(self.uav_agents.items())
        }
        return summary


@dataclass(slots=True)
class ReplayResult:
    records: list[dict[str, Any]]
    summary: dict[str, Any]


class SimPyEventReplay:
    """SimPy event queue that replays CSV snapshots into the Mesa/UBF model."""

    def __init__(
        self,
        csv_path: str | Path,
        model: SwarmMesaModel | None = None,
        max_rows: int | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.env = simpy.Environment()
        self.adapter = CSVDroneEventAdapter(self.csv_path, max_rows=max_rows)
        self.model = model or SwarmMesaModel()
        self.last_time = 0.0

    def run(self) -> ReplayResult:
        self.env.process(self._replay_process())
        self.env.run()
        return ReplayResult(records=self.model.records, summary=self.model.platform_summary())

    def _replay_process(self) -> Any:
        for snapshot, events in self.adapter.events():
            delay = max(0.0, snapshot.timestamp - self.last_time)
            self.last_time = snapshot.timestamp
            if delay:
                yield self.env.timeout(delay)
            self.model.upsert_uav(snapshot)
            for event in events:
                self.env.process(self._dispatch_event(event))
        yield self.env.timeout(0)

    def _dispatch_event(self, event: Event) -> Any:
        yield self.env.timeout(0)
        self.model.handle_event(event)
