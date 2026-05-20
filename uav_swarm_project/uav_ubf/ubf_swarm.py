from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .behaviors import Behavior, default_behaviors
from .models import Action, Event, SwarmState
from .ubf_core import (
    ActivationFusionArbiter,
    CompositeBehavior,
    QVoteArbiter,
    UBFAction,
    UBFState,
    WeightedVoteArbiter,
    legacy_action_to_ubf,
    ubf_action_to_legacy,
)


class LegacyBehaviorLeaf:
    """
    Adapter from the existing UAV leaf behavior to the paper-style UBF interface.

    The wrapped behavior still implements the domain rule, while this adapter
    exposes gen_action(state) and returns a parameter-voted UBFAction.
    """

    def __init__(self, behavior: Behavior) -> None:
        self.behavior = behavior
        self.behavior_id = behavior.behavior_id

    def gen_action(self, state: UBFState) -> UBFAction | None:
        swarm_state = state.get("swarm_state")
        event = state.get("event")
        if not isinstance(swarm_state, SwarmState) or not isinstance(event, Event):
            return None
        if not self.behavior.can_activate(swarm_state, event):
            return None
        action = self.behavior.gen_action(swarm_state, event)
        if action is None:
            return None
        ubf_action = legacy_action_to_ubf(action)
        ubf_action.metadata.update(
            {
                "leaf_behavior": self.behavior_id,
                "event_id": event.event_id,
                "event_type": event.type,
            }
        )
        return ubf_action


def build_swarm_ubf_hierarchy(
    behaviors: list[Behavior] | None = None,
    root_arbiter: QVoteArbiter | WeightedVoteArbiter | ActivationFusionArbiter | None = None,
) -> CompositeBehavior:
    """
    Build the UAV swarm UBF hierarchy described by the reference paper.

    Leaf behaviors generate recommendations. Composite behaviors collect child
    recommendations and arbitrate them into one action. The root composite is
    the active behavior that a controller can hot-swap or tick.
    """

    leaf_by_id = {behavior.behavior_id: LegacyBehaviorLeaf(behavior) for behavior in (behaviors or default_behaviors())}

    task_process = CompositeBehavior(
        "TaskProcessComposite",
        _pick(
            leaf_by_id,
            [
                "AreaAllocationBehavior",
                "SearchAreaBehavior",
                "TargetReportBehavior",
                "PackageDeliveryBehavior",
                "AttackTargetBehavior",
            ],
        ),
        WeightedVoteArbiter("TaskProcess.WTA"),
    )
    target_process = CompositeBehavior(
        "TargetProcessComposite",
        _pick(
            leaf_by_id,
            [
                "CooperativeConfirmBehavior",
                "ContinuousTrackBehavior",
            ],
        ),
        ActivationFusionArbiter("TargetProcess.Fusion"),
    )
    recovery_process = CompositeBehavior(
        "RecoveryProcessComposite",
        _pick(
            leaf_by_id,
            [
                "TaskHandoverBehavior",
                "TaskDegradeBehavior",
                "SafetyFallbackBehavior",
                "ReturnTerminateBehavior",
            ],
        ),
        WeightedVoteArbiter(
            "RecoveryProcess.WTA",
            weights={
                "SafetyFallbackBehavior": 1.20,
                "TaskHandoverBehavior": 1.10,
                "ReturnTerminateBehavior": 1.05,
            },
        ),
    )
    coordination_process = CompositeBehavior(
        "CoordinationProcessComposite",
        _pick(
            leaf_by_id,
            [
                "ConflictResolutionBehavior",
                "CommunicationRelayBehavior",
                "SubgroupReconfigureBehavior",
            ],
        ),
        ActivationFusionArbiter(
            "CoordinationProcess.Fusion",
            weights={
                "ConflictResolutionBehavior": 1.25,
                "CommunicationRelayBehavior": 1.00,
                "SubgroupReconfigureBehavior": 0.95,
            },
        ),
    )

    root = CompositeBehavior(
        "UAVSwarmUBFRoot",
        [task_process, target_process, recovery_process, coordination_process],
        root_arbiter or QVoteArbiter("UAVSwarmRoot.QVote"),
    )
    return root


@dataclass(slots=True)
class SwarmUBFDecision:
    ubf_action: UBFAction
    legacy_action: Action
    log: dict[str, Any]


class SwarmUBFStructure:
    """
    Thin facade for validating the rewritten UBF hierarchy with current data.

    It does not replace the historical experiment controller; it exposes the
    paper-faithful structure so experiments can compare direct legacy arbitration
    with composite UBF arbitration.
    """

    def __init__(
        self,
        behaviors: list[Behavior] | None = None,
        root_arbiter: QVoteArbiter | WeightedVoteArbiter | ActivationFusionArbiter | None = None,
    ) -> None:
        self.root = build_swarm_ubf_hierarchy(behaviors, root_arbiter)

    def decide(self, state: SwarmState, event: Event) -> SwarmUBFDecision:
        ubf_state = UBFState.from_swarm_state(state, event=event)
        ubf_action = self.root.gen_action(ubf_state)
        legacy_action = ubf_action_to_legacy(ubf_action)
        return SwarmUBFDecision(
            ubf_action=ubf_action,
            legacy_action=legacy_action,
            log={
                "root": self.root.behavior_id,
                "event_id": event.event_id,
                "event_type": event.type,
                "action_type": ubf_action.action_type,
                "vote": ubf_action.vote,
                "parameters": ubf_action.parameter_values(),
                "parameter_votes": ubf_action.parameter_votes(),
                "metadata": ubf_action.metadata,
            },
        )


def _pick(leaf_by_id: dict[str, LegacyBehaviorLeaf], names: list[str]) -> list[LegacyBehaviorLeaf]:
    return [leaf_by_id[name] for name in names if name in leaf_by_id]
