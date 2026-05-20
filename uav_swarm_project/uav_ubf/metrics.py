from __future__ import annotations

from typing import Any

from .models import SwarmState


def summarize(records: list[dict[str, Any]], state: SwarmState) -> dict[str, Any]:
    event_count = len(records)
    selected_actions = [action for record in records for action in record["selected_actions"]]
    conflict_total = state.feedback.conflict_events
    handover_total = state.feedback.handover_events
    traceable = sum(1 for action in selected_actions if action.get("trace"))
    consistent = 0
    reference_total = 0
    for record in records:
        reference = record.get("event", {}).get("attributes", {}).get("reference_action")
        if reference:
            reference_total += 1
            selected = record.get("selected_actions", [])
            if any(action.get("decision") == reference for action in selected):
                consistent += 1
    latency_values = [float(record.get("latency_ms", 0.0)) for record in records]
    return {
        "events_processed": event_count,
        "actions_selected": len(selected_actions),
        "action_consistency_rate": _ratio(consistent, reference_total),
        "task_completion_rate_proxy": _task_completion_proxy(state),
        "constraint_violations": state.feedback.constraint_violations,
        "conflict_resolution_rate": _ratio(state.feedback.resolved_conflicts, conflict_total),
        "reconstruction_success_rate": _ratio(state.feedback.successful_handovers, handover_total),
        "role_switch_count": state.feedback.role_switches,
        "average_event_response_latency_ms": round(sum(latency_values) / max(1, len(latency_values)), 5),
        "average_collaboration_reward": round(state.feedback.reward / max(1, event_count), 5),
        "decision_traceability_rate": _ratio(traceable, len(selected_actions)),
        "final_weights": {k: round(v, 5) for k, v in records[-1].get("arbiter_weights", {}).items()}
        if records
        else {},
        "phase": state.task.phase,
        "active_agents": sum(1 for agent in state.agents.values() if agent.available),
        "known_agents": len(state.agents),
        "q_update_count": len(state.feedback.updates),
    }


def attach_weights(records: list[dict[str, Any]], weights: dict[str, float]) -> None:
    if records:
        records[-1]["arbiter_weights"] = dict(weights)


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 1.0
    return round(numerator / denominator, 5)


def _task_completion_proxy(state: SwarmState) -> float:
    active = len(state.task.active_tasks)
    if active == 0:
        return 0.0
    stable_agents = sum(
        1
        for agent in state.agents.values()
        if agent.available and agent.battery_level >= state.constraints.min_battery and agent.signal_strength >= state.constraints.min_signal
    )
    return round(min(1.0, stable_agents / max(1, len(state.agents))), 5)
