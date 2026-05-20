# UBF UAV Swarm Discrete-Event Behavior Model

This project implements the revised paper's UBF-based UAV swarm discrete-event decision model with a constrained Q-Learning arbiter. The UBF structure has been rewritten against `ubf_reference.pdf` ("Unified Behavior Framework for Discrete Event Simulation Systems"): behaviors expose `gen_action(state)`, leaf and composite behaviors share the same interface, composite behaviors own arbiters, actions carry parameter-level votes plus an optional overall vote, and the controller explicitly executes the returned action.

## What Is Implemented

- `UBFState`: blackboard-style perception state sent from controller to behaviors.
- `UBFAction`: paper-style action object with executable parameters, parameter votes, and optional overall vote.
- `LeafBehavior`: user-defined behavior logic that returns one recommended `UBFAction`.
- `CompositeBehavior`: behavior hierarchy node that calls child `gen_action(state)` methods and returns one arbiter-unified `UBFAction`.
- `WeightedVoteArbiter`: winner-take-all arbitration based on overall vote and behavior weights.
- `ActivationFusionArbiter`: parameter-level action fusion based on per-parameter votes.
- `QVoteArbiter`: learning-aware arbiter using `(state_signature, action_type)` Q values while preserving the UBF behavior/controller separation.
- `SwarmUBFStructure`: adapts the existing UAV leaf behaviors into a paper-style composite UBF hierarchy for validation.
- Legacy `State`/`Action`/`Behavior`/`Controller`: preserved for UBF compatibility tests and connected through conversion helpers.

## Rewritten UBF Structure

The canonical paper-style implementation is in:

- `uav_ubf/ubf_core.py`: Action object, State object, leaf behavior, composite behavior, WTA arbiter, activation-fusion arbiter, Q arbiter, and strategy-pattern controller.
- `uav_ubf/ubf_swarm.py`: UAV-specific adapter that wraps existing domain behaviors as UBF leaves and builds the hierarchy:

```text
UAVSwarmUBFRoot (QVoteArbiter)
  ├─ TaskProcessComposite (WeightedVoteArbiter)
  ├─ TargetProcessComposite (ActivationFusionArbiter)
  ├─ RecoveryProcessComposite (WeightedVoteArbiter)
  └─ CoordinationProcessComposite (ActivationFusionArbiter)
```

This structure follows the reference paper's separation: behaviors only recommend actions; arbiters select or fuse recommendations; the controller or experiment runner applies the action to the simulated swarm.

The earlier experiment controller still provides the full discrete-event replay loop:

- `State`: task, agent, group, constraint, history, and feedback state objects.
- `Behavior`: reusable UAV leaf behaviors for area allocation, distributed search, target reporting, cooperative confirmation, continuous tracking, communication relay, task handover, subgroup reconfiguration, conflict resolution, task degradation, safety fallback, and return/termination.
- `Action`: legacy action object with source, type, target, participants, vote, priority, cost, risk, expected effect, constraints, and trace fields.
- `Arbiter`: hard-constraint filtering followed by constrained Q-Learning scoring:

```text
J(a) = w_v*Vote + w_p*Priority + w_u*Utility + w_q*Q(z,a)
        - w_c*Cost - w_r*Risk - w_h*Switch
```

- `Controller`: event queue loop following `read_event -> update_state -> activate -> collect -> arbitrate -> log`.
- `Learning`: Q-table updates with `Q(z,a) <- (1-alpha)Q(z,a) + alpha[r + gamma max Q(z',a')]`, without changing the control loop or hard constraints.
- `CSVDroneEventAdapter`: converts the provided continuous drone CSV snapshots into task-level discrete events.
- `Swarm-UBF-Evt`: constructive event-level dataset export with `scenario_id`, `candidate_actions`, `reference_action`, `ubf_q_action`, hard-constraint status, and reward.

## Run

Install dependencies:

```powershell
python -m pip install -r .\requirements.txt
```

Generate the three policy-trajectory simulation figures from the XML-driven startup script:

```powershell
python .\run_policy_trajectory_figures.py --config .\inputs\simulation_config.xml
```

To create a fresh editable XML template:

```powershell
python .\run_policy_trajectory_figures.py --write-default-config .\inputs\simulation_config.xml
```

The XML config controls swarm size, runtime steps/runs, groups, task count/type/time windows, task regions, target count/coordinates, weak communication zone, and low-energy UAVs. The script writes the three paper figures under `outputs/paper_pybullet_experiment/policy_comparison/`:

- `fig_3d_behavior_tree_q_policy_trajectory.png`
- `fig_3d_ubf_q_policy_trajectory.png`
- `fig_ubfq_actual_trajectory_overlay.png`

Run the unit smoke test:

```powershell
python -m unittest discover -s tests
```

Active project-level Python files:

- `run_policy_trajectory_figures.py`: user-facing startup script for XML-driven simulation and the three required figures.
- `simulation_config.py`: XML config writer/reader/validator.
- `run_paper_pybullet_experiment.py`: PyBullet scene, task logic, and plotting engine.
- `run_archive_only_validation.py`: Q-policy learner dependency used by the startup script.

## Outputs

- `outputs/paper_pybullet_experiment/data/swarm_trajectory.csv`: original PyBullet-driven trajectory data.
- `outputs/paper_pybullet_experiment/policy_comparison/ubf_q_policy_trajectory.csv`: UBF+Q driven trajectory data.
- `outputs/paper_pybullet_experiment/policy_comparison/behavior_tree_q_policy_trajectory.csv`: behavior-tree+Q driven trajectory data.
- `outputs/paper_pybullet_experiment/policy_comparison/fig_3d_behavior_tree_q_policy_trajectory.png`: behavior-tree+Q 3D trajectory figure.
- `outputs/paper_pybullet_experiment/policy_comparison/fig_3d_ubf_q_policy_trajectory.png`: UBF+Q 3D trajectory figure.
- `outputs/paper_pybullet_experiment/policy_comparison/fig_ubfq_actual_trajectory_overlay.png`: original trajectory vs UBF+Q 2D overlay figure.
- `outputs/paper_pybullet_experiment/policy_comparison/policy_trajectory_figure_summary.json`: generated data, figures, and run parameters summary.
