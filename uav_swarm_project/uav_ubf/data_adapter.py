from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from .models import DroneSnapshot, Event


class CSVDroneEventAdapter:
    """Convert continuous CSV snapshots into task-level discrete events."""

    def __init__(
        self,
        csv_path: str | Path,
        low_battery_threshold: float = 55.0,
        weak_signal_threshold: float = 58.0,
        max_rows: int | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.low_battery_threshold = low_battery_threshold
        self.weak_signal_threshold = weak_signal_threshold
        self.max_rows = max_rows

    def snapshots(self) -> Iterator[DroneSnapshot]:
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader):
                if self.max_rows is not None and index >= self.max_rows:
                    return
                yield DroneSnapshot.from_csv_row(row)

    def events(self) -> Iterator[tuple[DroneSnapshot, list[Event]]]:
        last_status: dict[str, str] = {}
        last_formation: dict[str, str] = {}
        seen_first = False
        for row_index, snapshot in enumerate(self.snapshots()):
            events: list[Event] = []
            if not seen_first:
                seen_first = True
                events.append(self._event("mission_start", snapshot, priority=0.70, row_index=row_index))

            if last_status.get(snapshot.drone_id) != snapshot.mission_status:
                event_type = self._status_to_event(snapshot.mission_status)
                events.append(self._event(event_type, snapshot, priority=self._priority(snapshot), row_index=row_index))

            if last_formation.get(snapshot.drone_id) and last_formation[snapshot.drone_id] != snapshot.formation_pattern:
                events.append(self._event("formation_conflict", snapshot, priority=0.78, row_index=row_index))

            if snapshot.collision_warning:
                events.append(self._event("collision_warning", snapshot, priority=1.00, row_index=row_index))
            if snapshot.battery_level < self.low_battery_threshold:
                events.append(self._event("low_battery", snapshot, priority=0.86, row_index=row_index))
            if snapshot.signal_strength < self.weak_signal_threshold:
                events.append(self._event("weak_signal", snapshot, priority=0.74, row_index=row_index))

            last_status[snapshot.drone_id] = snapshot.mission_status
            last_formation[snapshot.drone_id] = snapshot.formation_pattern
            yield snapshot, events

    def _status_to_event(self, mission_status: str) -> str:
        return {
            "exploration": "target_detected",
            "surveillance": "target_confirmed",
            "attack": "target_confirmed",
            "delivery": "mission_change",
            "relay": "weak_signal",
            "return": "return_required",
        }.get(mission_status, "mission_change")

    def _priority(self, snapshot: DroneSnapshot) -> float:
        priority = {
            "surveillance": 0.86,
            "attack": 0.94,
            "exploration": 0.78,
            "delivery": 0.68,
            "relay": 0.72,
            "return": 0.58,
        }.get(snapshot.mission_status, 0.50)
        if snapshot.collision_warning:
            priority = 1.0
        if snapshot.battery_level < self.low_battery_threshold:
            priority = max(priority, 0.84)
        return priority

    def _event(self, event_type: str, snapshot: DroneSnapshot, priority: float, row_index: int) -> Event:
        return Event(
            event_id=f"e-{row_index}-{snapshot.drone_id}-{event_type}",
            type=event_type,
            time=snapshot.timestamp,
            source=snapshot.drone_id,
            object=snapshot.drone_id,
            scope=snapshot.formation_pattern,
            priority=priority,
            attributes={
                "drone_id": snapshot.drone_id,
                "mission_status": snapshot.mission_status,
                "formation_pattern": snapshot.formation_pattern,
                "battery_level": snapshot.battery_level,
                "signal_strength": snapshot.signal_strength,
                "velocity": snapshot.velocity,
                "position": [snapshot.x, snapshot.y, snapshot.z],
                "target_confidence": self._target_confidence(snapshot),
                "reference_action": self._reference_action(event_type, snapshot),
            },
        )

    def _target_confidence(self, snapshot: DroneSnapshot) -> float:
        signal = max(0.0, min(snapshot.signal_strength, 100.0)) / 100.0
        energy = max(0.0, min(snapshot.battery_level, 100.0)) / 100.0
        return round(0.65 * signal + 0.35 * energy, 4)

    def _reference_action(self, event_type: str, snapshot: DroneSnapshot) -> str:
        if event_type in {"mission_start", "mission_change"}:
            if snapshot.mission_status == "delivery":
                return "DeliverPayload"
            if snapshot.mission_status == "attack":
                return "AttackTarget"
            return "AssignRegion"
        if event_type == "target_detected":
            return "ConfirmTarget" if snapshot.signal_strength >= self.weak_signal_threshold else "BuildRelay"
        if event_type == "target_confirmed":
            if snapshot.mission_status == "attack":
                return "AttackTarget"
            return "TrackTarget"
        if event_type == "weak_signal":
            return "BuildRelay"
        if event_type == "low_battery":
            return "SelectReplacement" if snapshot.battery_level >= 50.0 else "TaskDegrade"
        if event_type == "return_required":
            return "ReturnOrTerminate"
        if event_type == "formation_conflict":
            return "SubgroupReconfigure"
        if event_type == "collision_warning":
            return "SafeGuard"
        if event_type == "node_unavailable":
            return "SelectReplacement"
        return "Wait"
