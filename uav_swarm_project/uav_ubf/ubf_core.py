from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
from uuid import uuid4

from .models import Action, ConstraintCheck, SwarmState


@dataclass(slots=True)
class ActionParameter:
    """One executable action parameter with its own recommendation vote."""

    name: str
    value: Any
    vote: float = 0.0
    source: str = ""


@dataclass(slots=True)
class UBFAction:
    """
    Paper-style UBF action.

    It carries execution parameters and a vote for each parameter. If the
    overall vote is not explicitly assigned, it defaults to the maximum
    parameter vote, matching the reference UBF description.
    """

    action_type: str
    source: str
    parameters: dict[str, ActionParameter] = field(default_factory=dict)
    overall_vote: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    action_id: str = field(default_factory=lambda: f"ubf-{uuid4().hex[:10]}")

    @property
    def vote(self) -> float:
        if self.overall_vote is not None:
            return self.overall_vote
        return max((parameter.vote for parameter in self.parameters.values()), default=0.0)

    def set_parameter(self, name: str, value: Any, vote: float, source: str | None = None) -> None:
        self.parameters[name] = ActionParameter(
            name=name,
            value=value,
            vote=float(vote),
            source=source or self.source,
        )

    def parameter_values(self) -> dict[str, Any]:
        return {name: parameter.value for name, parameter in self.parameters.items()}

    def parameter_votes(self) -> dict[str, float]:
        return {name: parameter.vote for name, parameter in self.parameters.items()}


@dataclass(slots=True)
class UBFState:
    """
    UBF blackboard state.

    The controller updates this object from sensors or simulation events, then
    sends it into behaviors. Behaviors read from the blackboard and may keep
    private internal state, but should not mutate the controlled agent directly.
    """

    perception: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_swarm_state(cls, swarm_state: SwarmState, **extra: Any) -> "UBFState":
        perception = {"swarm_state": swarm_state, **extra}
        return cls(perception=perception)

    def get(self, key: str, default: Any = None) -> Any:
        return self.perception.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.perception[key] = value

    def signature(self) -> str:
        swarm_state = self.perception.get("swarm_state")
        event = self.perception.get("event")
        if isinstance(swarm_state, SwarmState):
            phase = swarm_state.task.phase
            weak = sum(1 for agent in swarm_state.agents.values() if agent.communication == "weak")
            low = sum(1 for agent in swarm_state.agents.values() if agent.health == "low_battery")
            event_type = getattr(event, "type", "none")
            return f"{phase}|{event_type}|weak:{weak}|low:{low}|formation:{swarm_state.group.formation_pattern}"
        return "|".join(f"{key}:{type(value).__name__}" for key, value in sorted(self.perception.items()))


class BehaviorProtocol(Protocol):
    behavior_id: str

    def gen_action(self, state: UBFState) -> UBFAction | None:
        ...


class AbstractBehavior:
    def __init__(self, behavior_id: str) -> None:
        self.behavior_id = behavior_id

    def gen_action(self, state: UBFState) -> UBFAction | None:
        raise NotImplementedError


class LeafBehavior(AbstractBehavior):
    """
    UBF leaf behavior with user-supplied action generation logic.

    The callback receives the shared UBFState and the leaf's private state
    dictionary, then returns one recommendation action or None.
    """

    def __init__(
        self,
        behavior_id: str,
        generator: Callable[[UBFState, dict[str, Any]], UBFAction | None],
    ) -> None:
        super().__init__(behavior_id)
        self.generator = generator
        self.private_state: dict[str, Any] = {}

    def gen_action(self, state: UBFState) -> UBFAction | None:
        return self.generator(state, self.private_state)


class ArbiterProtocol(Protocol):
    name: str

    def evaluate(self, actions: list[UBFAction], state: UBFState) -> UBFAction:
        ...


class BaseArbiter:
    def __init__(self, name: str, weights: dict[str, float] | None = None) -> None:
        self.name = name
        self.weights = weights or {}

    def behavior_weight(self, action: UBFAction) -> float:
        return self.weights.get(action.source, 1.0)

    def evaluate(self, actions: list[UBFAction], state: UBFState) -> UBFAction:
        raise NotImplementedError

    def fallback(self, reason: str = "no child recommendation") -> UBFAction:
        action = UBFAction("wait", self.name, overall_vote=0.0, metadata={"reason": reason})
        action.set_parameter("mode", "wait", 0.0, self.name)
        return action


class WeightedVoteArbiter(BaseArbiter):
    """
    Competitive winner-take-all arbiter.

    It selects the child action with the highest overall vote after applying
    optional behavior weights.
    """

    def __init__(self, name: str = "WeightedVoteArbiter", weights: dict[str, float] | None = None) -> None:
        super().__init__(name, weights)

    def evaluate(self, actions: list[UBFAction], state: UBFState) -> UBFAction:
        if not actions:
            return self.fallback()
        scored = [(action.vote * self.behavior_weight(action), action) for action in actions]
        score, selected = max(scored, key=lambda item: item[0])
        selected.metadata = {
            **selected.metadata,
            "arbiter": self.name,
            "arbiter_mode": "winner_take_all",
            "weighted_vote": round(score, 6),
            "state_signature": state.signature(),
        }
        return selected


class ActivationFusionArbiter(BaseArbiter):
    """
    Cooperative activation-fusion arbiter.

    It produces one unified action by choosing each parameter from the child
    recommendation that gives that parameter the highest weighted vote.
    """

    def __init__(self, name: str = "ActivationFusionArbiter", weights: dict[str, float] | None = None) -> None:
        super().__init__(name, weights)

    def evaluate(self, actions: list[UBFAction], state: UBFState) -> UBFAction:
        if not actions:
            return self.fallback()
        fused = UBFAction("fused", self.name)
        contributors: dict[str, str] = {}
        best_votes: dict[str, float] = {}
        for action in actions:
            weight = self.behavior_weight(action)
            for name, parameter in action.parameters.items():
                weighted_vote = parameter.vote * weight
                if weighted_vote > best_votes.get(name, float("-inf")):
                    best_votes[name] = weighted_vote
                    fused.parameters[name] = ActionParameter(
                        name=name,
                        value=parameter.value,
                        vote=weighted_vote,
                        source=parameter.source or action.source,
                    )
                    contributors[name] = action.source
        if "action_type" in fused.parameters:
            fused.action_type = str(fused.parameters["action_type"].value)
        else:
            best_action = max(actions, key=lambda action: action.vote * self.behavior_weight(action))
            fused.action_type = best_action.action_type
            fused.set_parameter("action_type", best_action.action_type, best_action.vote, best_action.source)
            contributors["action_type"] = best_action.source
        fused.overall_vote = max(best_votes.values(), default=max((action.vote for action in actions), default=0.0))
        fused.metadata.update(
            {
                "arbiter": self.name,
                "arbiter_mode": "activation_fusion",
                "contributors": contributors,
                "state_signature": state.signature(),
            }
        )
        return fused


class QVoteArbiter(WeightedVoteArbiter):
    """
    Learning-aware UBF arbiter.

    The Q table is intentionally small and externalizable: keys are
    (state_signature, action_type). This keeps learning inside the arbiter while
    preserving the paper's Behavior/Controller separation.
    """

    def __init__(
        self,
        name: str = "QVoteArbiter",
        weights: dict[str, float] | None = None,
        q_table: dict[tuple[str, str], float] | None = None,
        q_weight: float = 0.25,
    ) -> None:
        super().__init__(name, weights)
        self.q_table = q_table or {}
        self.q_weight = q_weight

    def evaluate(self, actions: list[UBFAction], state: UBFState) -> UBFAction:
        if not actions:
            return self.fallback()
        state_key = state.signature()
        scored = []
        for action in actions:
            behavior_score = action.vote * self.behavior_weight(action)
            q_score = self.q_weight * self.q_table.get((state_key, action.action_type), 0.0)
            scored.append((behavior_score + q_score, behavior_score, q_score, action))
        score, behavior_score, q_score, selected = max(scored, key=lambda item: item[0])
        selected.metadata = {
            **selected.metadata,
            "arbiter": self.name,
            "arbiter_mode": "q_weighted_vote",
            "weighted_vote": round(behavior_score, 6),
            "q_score": round(q_score, 6),
            "combined_score": round(score, 6),
            "state_signature": state_key,
        }
        return selected

    def update(self, state_key: str, action_type: str, reward: float, next_best: float, alpha: float, gamma: float) -> None:
        old = self.q_table.get((state_key, action_type), 0.0)
        self.q_table[(state_key, action_type)] = (1.0 - alpha) * old + alpha * (reward + gamma * next_best)


class CompositeBehavior(AbstractBehavior):
    """
    UBF composite behavior.

    It owns child behaviors and one arbiter. Its public interface is identical
    to a leaf behavior: gen_action(state) returns one Action object.
    """

    def __init__(
        self,
        behavior_id: str,
        children: list[BehaviorProtocol] | None = None,
        arbiter: ArbiterProtocol | None = None,
    ) -> None:
        super().__init__(behavior_id)
        self.children = children or []
        self.arbiter = arbiter or WeightedVoteArbiter(f"{behavior_id}.WTA")

    def add_child(self, behavior: BehaviorProtocol) -> None:
        self.children.append(behavior)

    def set_arbiter(self, arbiter: ArbiterProtocol) -> None:
        self.arbiter = arbiter

    def gen_action(self, state: UBFState) -> UBFAction:
        recommendations = [
            action
            for child in self.children
            if (action := child.gen_action(state)) is not None
        ]
        action = self.arbiter.evaluate(recommendations, state)
        action.metadata.setdefault("composite", self.behavior_id)
        action.metadata.setdefault("child_count", len(self.children))
        action.metadata.setdefault("recommendation_count", len(recommendations))
        return action


class UBFController:
    """
    Strategy-pattern controller for a UBF agent or system.

    The controller updates a state object, queries the current active behavior,
    then explicitly executes the returned action via the configured executor.
    """

    def __init__(
        self,
        active_behavior: BehaviorProtocol,
        state_provider: Callable[[], UBFState],
        action_executor: Callable[[UBFAction], Any] | None = None,
    ) -> None:
        self.active_behavior = active_behavior
        self.state_provider = state_provider
        self.action_executor = action_executor or (lambda action: None)
        self.history: list[dict[str, Any]] = []

    def set_active_behavior(self, behavior: BehaviorProtocol) -> None:
        self.active_behavior = behavior

    def tick(self) -> UBFAction:
        state = self.state_provider()
        action = self.active_behavior.gen_action(state)
        if action is None:
            action = UBFAction("wait", "UBFController", overall_vote=0.0)
            action.set_parameter("mode", "wait", 0.0)
        result = self.action_executor(action)
        self.history.append(
            {
                "state_signature": state.signature(),
                "behavior": self.active_behavior.behavior_id,
                "action_id": action.action_id,
                "action_type": action.action_type,
                "vote": action.vote,
                "execution_result": result,
            }
        )
        return action


def legacy_action_to_ubf(action: Action) -> UBFAction:
    ubf_action = UBFAction(
        action_type=action.type,
        source=action.source,
        overall_vote=action.vote,
        metadata={
            "legacy_action_id": action.action_id,
            "priority": action.priority,
            "cost": action.cost,
            "risk": action.risk,
            "utility": action.utility,
            "expected_effect": action.expected_effect,
            "trace": dict(action.trace),
        },
    )
    ubf_action.set_parameter("action_type", action.type, action.vote, action.source)
    ubf_action.set_parameter("target", action.target, action.priority or action.vote, action.source)
    ubf_action.set_parameter("participants", list(action.participants), action.vote, action.source)
    ubf_action.set_parameter("parameters", dict(action.parameters), action.utility or action.vote, action.source)
    ubf_action.set_parameter("cost", action.cost, max(0.0, 1.0 - action.cost), action.source)
    ubf_action.set_parameter("risk", action.risk, max(0.0, 1.0 - action.risk), action.source)
    return ubf_action


def ubf_action_to_legacy(action: UBFAction) -> Action:
    values = action.parameter_values()
    metadata = action.metadata
    action_type = str(values.get("action_type", action.action_type))
    participants = values.get("participants", [])
    if participants is None:
        participants = []
    if not isinstance(participants, list):
        participants = [str(participants)]
    parameters = values.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {"value": parameters}
    target = str(values.get("target", "swarm"))
    return Action(
        source=action.source,
        type=action_type,
        target=target,
        participants=[str(participant) for participant in participants],
        parameters=parameters,
        vote=action.vote,
        priority=float(metadata.get("priority", action.parameters.get("target", ActionParameter("target", None)).vote)),
        cost=float(values.get("cost", metadata.get("cost", 0.0))),
        risk=float(values.get("risk", metadata.get("risk", 0.0))),
        utility=float(metadata.get("utility", action.parameters.get("parameters", ActionParameter("parameters", None)).vote)),
        expected_effect=str(metadata.get("expected_effect", "")),
        constraints=ConstraintCheck(True),
        trace={
            "ubf_action_id": action.action_id,
            "ubf_metadata": metadata,
            **metadata.get("trace", {}),
        },
    )
