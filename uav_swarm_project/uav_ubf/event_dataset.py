from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .platform import SimPyEventReplay, SwarmMesaModel


SCENARIO_BY_EVENT = {
    "mission_start": ("S1_area_search", "区域搜索"),
    "mission_change": ("S1_area_search", "区域搜索"),
    "target_detected": ("S2_target_confirm_track", "目标确认与跟踪"),
    "target_confirmed": ("S2_target_confirm_track", "目标确认与跟踪"),
    "node_unavailable": ("S3_node_failure_handover", "节点失联与任务接替"),
    "return_required": ("S3_node_failure_handover", "节点失联与任务接替"),
    "weak_signal": ("S4_comm_relay", "通信中继与链路瓶颈"),
    "low_battery": ("S5_resource_degrade", "资源受限与任务降级"),
    "formation_conflict": ("S6_multi_event_conflict", "多事件冲突"),
    "collision_warning": ("S6_multi_event_conflict", "多事件冲突"),
}


FIELDNAMES = [
    "split",
    "scenario_id",
    "scenario_name",
    "sequence_id",
    "step",
    "event_type",
    "event_priority",
    "swarm_size",
    "active_uavs",
    "task_phase",
    "target_confidence",
    "comm_quality",
    "min_energy",
    "failed_nodes",
    "candidate_actions",
    "reference_action",
    "ubf_q_action",
    "hard_constraint_pass",
    "reward",
]


def build_swarm_ubf_evt_rows(csv_path: str | Path, limit: int = 600) -> list[dict[str, Any]]:
    model = SwarmMesaModel(learning_enabled=True)
    replay = SimPyEventReplay(csv_path, model=model)
    records = replay.run().records
    rows: list[dict[str, Any]] = []
    sequence_by_scenario: dict[str, int] = {}
    step_by_scenario: dict[str, int] = {}

    for record in records:
        event = record["event"]
        event_type = event["type"]
        scenario_id, scenario_name = SCENARIO_BY_EVENT.get(event_type, ("S0_other", "其他事件"))
        if scenario_id == "S0_other":
            continue
        if scenario_id not in sequence_by_scenario:
            sequence_by_scenario[scenario_id] = len(sequence_by_scenario) + 1
            step_by_scenario[scenario_id] = 0
        step_by_scenario[scenario_id] += 1
        selected = record.get("selected_actions", [])
        candidates = record.get("candidate_actions", [])
        attrs = event.get("attributes", {})
        reward = record.get("learning", {}).get("reward") if record.get("learning") else 0.0
        rows.append(
            {
                "split": _split_for_index(len(rows)),
                "scenario_id": scenario_id,
                "scenario_name": scenario_name,
                "sequence_id": sequence_by_scenario[scenario_id],
                "step": step_by_scenario[scenario_id],
                "event_type": event_type,
                "event_priority": round(float(event.get("priority", 0.0)), 4),
                "swarm_size": int(record.get("state_digest", {}).get("active_agents", 0))
                + int(record.get("state_digest", {}).get("low_battery_agents", 0)),
                "active_uavs": record.get("state_digest", {}).get("active_agents", 0),
                "task_phase": record.get("state_digest", {}).get("phase", ""),
                "target_confidence": attrs.get("target_confidence", ""),
                "comm_quality": round(float(attrs.get("signal_strength", 0.0)) / 100.0, 4),
                "min_energy": round(float(attrs.get("battery_level", 0.0)) / 100.0, 4),
                "failed_nodes": event.get("object", "") if event_type in {"node_unavailable", "return_required"} else "",
                "candidate_actions": "|".join(action.get("decision", "") for action in candidates),
                "reference_action": attrs.get("reference_action", ""),
                "ubf_q_action": selected[0].get("decision", "") if selected else "Wait",
                "hard_constraint_pass": all(action.get("constraints", {}).get("feasible", False) for action in selected),
                "reward": reward,
            }
        )
        if len(rows) >= limit:
            break
    return rows


def write_swarm_ubf_evt(csv_path: str | Path, out_path: str | Path, limit: int = 600) -> list[dict[str, Any]]:
    rows = build_swarm_ubf_evt_rows(csv_path, limit=limit)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _split_for_index(index: int) -> str:
    if index < 400:
        return "train"
    if index < 500:
        return "validation"
    return "test"
