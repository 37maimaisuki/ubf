from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .data_adapter import CSVDroneEventAdapter
from .models import DroneSnapshot, Event
from .platform import SwarmMesaModel


ACTION_TYPES = [
    "area_allocation",
    "search_area",
    "target_report",
    "cooperative_confirm",
    "continuous_track",
    "handover",
    "subgroup_reconfigure",
    "conflict_resolve",
    "communication_relay",
    "task_degrade",
    "safety_fallback",
    "return_or_terminate",
]


class UBFArbiterGymEnv(gym.Env):
    """Centralized Gymnasium interface for validating learned arbitration biases."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, csv_path: str | Path, max_rows: int | None = 500) -> None:
        super().__init__()
        self.csv_path = Path(csv_path)
        self.max_rows = max_rows
        self.action_space = spaces.Discrete(len(ACTION_TYPES))
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(9,), dtype=np.float32)
        self.model = SwarmMesaModel()
        self.iterator: Any = None
        self.current_snapshot: DroneSnapshot | None = None
        self.pending_events: list[Event] = []
        self.last_record: dict[str, Any] | None = None

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.model = SwarmMesaModel(seed=seed)
        self.iterator = CSVDroneEventAdapter(self.csv_path, max_rows=self.max_rows).events()
        self.current_snapshot = None
        self.pending_events = []
        self.last_record = None
        self._advance_until_event()
        return self._observation(), {"pending_events": len(self.pending_events)}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.pending_events and not self._advance_until_event():
            return self._observation(), 0.0, True, False, {"reason": "end_of_replay"}

        preferred_action = ACTION_TYPES[int(action)]
        event = self.pending_events.pop(0)
        preference_key = f"policy:{event.type}:{preferred_action}"
        self.model.controller.arbiter.params.role_preferences[preference_key] = 1.0
        record = self.model.handle_event(event)
        self.last_record = record
        reward = self._reward_for_preference(preferred_action, record)
        terminated = not self.pending_events and not self._advance_until_event()
        return self._observation(), reward, terminated, False, {"record": record, "preferred_action": preferred_action}

    def render(self) -> str:
        if self.last_record is None:
            return "UBFArbiterGymEnv(waiting)"
        selected = [action["type"] for action in self.last_record.get("selected_actions", [])]
        return f"time={self.last_record['event']['time']} event={self.last_record['event']['type']} selected={selected}"

    def close(self) -> None:
        if hasattr(self.iterator, "close"):
            self.iterator.close()
        self.iterator = None

    def _advance_until_event(self) -> bool:
        if self.iterator is None:
            return False
        for snapshot, events in self.iterator:
            self.current_snapshot = snapshot
            self.model.upsert_uav(snapshot)
            self.pending_events.extend(events)
            if self.pending_events:
                return True
        return bool(self.pending_events)

    def _observation(self) -> np.ndarray:
        snapshot = self.current_snapshot
        if snapshot is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        event = self.pending_events[0] if self.pending_events else None
        event_type_index = _event_type_index(event.type if event else "")
        return np.asarray(
            [
                snapshot.battery_level / 100.0,
                snapshot.signal_strength / 100.0,
                min(snapshot.velocity / 20.0, 1.0),
                1.0 if snapshot.collision_warning else 0.0,
                event.priority if event else 0.0,
                event_type_index / 8.0,
                _mission_index(snapshot.mission_status) / 4.0,
                _formation_index(snapshot.formation_pattern) / 4.0,
                len(self.model.uav_agents) / 100.0,
            ],
            dtype=np.float32,
        )

    def _reward_for_preference(self, preferred_action: str, record: dict[str, Any]) -> float:
        selected = record.get("selected_actions", [])
        if not selected:
            return -0.2
        best = selected[0]
        reward = float(best.get("utility", 0.0)) - float(best.get("risk", 0.0)) - 0.2 * float(best.get("cost", 0.0))
        if any(action.get("type") == preferred_action for action in selected):
            reward += 0.25
        return float(np.clip(reward, -1.0, 1.0))


class UBFParallelSwarmEnv(ParallelEnv):
    """PettingZoo parallel environment where each drone can express a role intent."""

    metadata = {"name": "ubf_parallel_swarm_v0", "render_modes": ["ansi"]}

    def __init__(self, csv_path: str | Path, max_rows: int | None = 500) -> None:
        self.csv_path = Path(csv_path)
        self.max_rows = max_rows
        self.possible_agents: list[str] = []
        self.agents: list[str] = []
        self.model = SwarmMesaModel()
        self.iterator: Any = None
        self.pending_events: list[Event] = []
        self.last_snapshot_by_agent: dict[str, DroneSnapshot] = {}

    def observation_space(self, agent: str) -> spaces.Box:
        return spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)

    def action_space(self, agent: str) -> spaces.Discrete:
        return spaces.Discrete(len(ACTION_TYPES))

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        self.model = SwarmMesaModel(seed=seed)
        self.iterator = CSVDroneEventAdapter(self.csv_path, max_rows=self.max_rows).events()
        self.pending_events = []
        self.last_snapshot_by_agent = {}
        self._advance_until_event()
        self.possible_agents = sorted(self.last_snapshot_by_agent)
        self.agents = list(self.possible_agents)
        return self._observations(), {agent: {} for agent in self.agents}

    def step(
        self, actions: dict[str, int]
    ) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict]]:
        for agent_id, action in actions.items():
            preferred = ACTION_TYPES[int(action)]
            self.model.controller.arbiter.params.role_preferences[f"{agent_id}:{preferred}"] = 1.0

        rewards = {agent_id: 0.0 for agent_id in self.agents}
        infos = {agent_id: {} for agent_id in self.agents}
        if self.pending_events:
            event = self.pending_events.pop(0)
            record = self.model.handle_event(event)
            for selected in record.get("selected_actions", []):
                value = float(selected.get("utility", 0.0)) - float(selected.get("risk", 0.0))
                for participant in selected.get("participants", []):
                    if str(participant) in rewards:
                        rewards[str(participant)] += value
            for agent_id in infos:
                infos[agent_id] = {"event": record["event"], "selected_actions": record["selected_actions"]}

        done = not self.pending_events and not self._advance_until_event()
        terminations = {agent_id: done for agent_id in self.agents}
        truncations = {agent_id: False for agent_id in self.agents}
        observations = self._observations()
        if done:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def render(self) -> str:
        return f"agents={len(self.agents)} pending_events={len(self.pending_events)}"

    def close(self) -> None:
        if hasattr(self.iterator, "close"):
            self.iterator.close()
        self.iterator = None

    def _advance_until_event(self) -> bool:
        if self.iterator is None:
            return False
        for snapshot, events in self.iterator:
            self.last_snapshot_by_agent[snapshot.drone_id] = snapshot
            self.model.upsert_uav(snapshot)
            if snapshot.drone_id not in self.possible_agents:
                self.possible_agents.append(snapshot.drone_id)
            self.pending_events.extend(events)
            if self.pending_events:
                self.agents = sorted(self.last_snapshot_by_agent)
                return True
        return bool(self.pending_events)

    def _observations(self) -> dict[str, np.ndarray]:
        return {agent_id: self._observe_agent(agent_id) for agent_id in self.agents}

    def _observe_agent(self, agent_id: str) -> np.ndarray:
        snapshot = self.last_snapshot_by_agent.get(agent_id)
        if snapshot is None:
            return np.zeros((6,), dtype=np.float32)
        return np.asarray(
            [
                snapshot.battery_level / 100.0,
                snapshot.signal_strength / 100.0,
                min(snapshot.velocity / 20.0, 1.0),
                1.0 if snapshot.collision_warning else 0.0,
                _mission_index(snapshot.mission_status) / 4.0,
                _formation_index(snapshot.formation_pattern) / 4.0,
            ],
            dtype=np.float32,
        )


def _mission_index(name: str) -> int:
    return {"return": 0, "delivery": 1, "exploration": 2, "surveillance": 3}.get(name, 4)


def _formation_index(name: str) -> int:
    return {"random": 0, "line": 1, "circle": 2, "grid": 3}.get(name, 4)


def _event_type_index(name: str) -> int:
    known = [
        "mission_start",
        "mission_change",
        "target_detected",
        "target_confirmed",
        "node_unavailable",
        "formation_conflict",
        "collision_warning",
        "low_battery",
        "weak_signal",
    ]
    return known.index(name) if name in known else 0
