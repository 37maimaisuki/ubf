import csv
import tempfile
import unittest
from pathlib import Path

from simulation_config import DEFAULT_RUNTIME, load_simulation_config_xml, scenario_with_default_tasks, write_simulation_config_xml
from uav_ubf import (
    ActivationFusionArbiter,
    Arbiter,
    CompositeBehavior,
    Controller,
    CSVDroneEventAdapter,
    LeafBehavior,
    SwarmUBFStructure,
    UBFAction,
    UBFState,
    WeightedVoteArbiter,
    default_behaviors,
)
from uav_ubf.behavior_tree import run_behavior_tree_replay
from uav_ubf.event_dataset import write_swarm_ubf_evt
from uav_ubf.platform import SimPyEventReplay, SwarmMesaModel
from uav_ubf.q_dataset_training import DatasetQLearner, QTrainingConfig
from uav_ubf.raw_dataset_q import RawDatasetQLearner, RawQConfig, RawState
from uav_ubf.rl_envs import UBFArbiterGymEnv, UBFParallelSwarmEnv


class UBFSmokeTest(unittest.TestCase):
    def _sample_csv(self, temp_dir: str) -> Path:
        rows = [
            {
                "drone_id": "0",
                "timestamp": "0",
                "x": "0",
                "y": "0",
                "z": "10",
                "velocity": "4",
                "battery_level": "90",
                "signal_strength": "88",
                "collision_warning": "0",
                "formation_pattern": "line",
                "mission_status": "exploration",
            },
            {
                "drone_id": "1",
                "timestamp": "0",
                "x": "1",
                "y": "0",
                "z": "10",
                "velocity": "4",
                "battery_level": "91",
                "signal_strength": "89",
                "collision_warning": "0",
                "formation_pattern": "line",
                "mission_status": "surveillance",
            },
            {
                "drone_id": "0",
                "timestamp": "1",
                "x": "2",
                "y": "0",
                "z": "10",
                "velocity": "5",
                "battery_level": "52",
                "signal_strength": "56",
                "collision_warning": "1",
                "formation_pattern": "grid",
                "mission_status": "exploration",
            },
        ]
        csv_path = Path(temp_dir) / "sample.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return csv_path

    def test_controller_processes_csv_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)

            adapter = CSVDroneEventAdapter(csv_path)
            controller = Controller(default_behaviors(), Arbiter())
            records = []
            for snapshot, events in adapter.events():
                controller.ingest_snapshot(snapshot)
                records.extend(controller.handle_event(event) for event in events)

        self.assertGreaterEqual(len(records), 4)
        self.assertTrue(any(r["selected_actions"] for r in records))
        self.assertGreaterEqual(controller.state.feedback.conflict_events, 1)
        self.assertEqual(controller.state.history.arbiter_logs[-1]["event"]["type"], records[-1]["event"]["type"])

    def test_simpy_mesa_platform_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)
            result = SimPyEventReplay(csv_path, model=SwarmMesaModel()).run()

        self.assertGreaterEqual(result.summary["events_processed"], 4)
        self.assertEqual(result.summary["mesa_agents"], 2)
        self.assertGreater(result.summary["actions_selected"], 0)

    def test_gymnasium_and_pettingzoo_interfaces_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)
            gym_env = UBFArbiterGymEnv(csv_path, max_rows=3)
            observation, info = gym_env.reset(seed=3)
            next_observation, reward, terminated, truncated, step_info = gym_env.step(0)
            gym_env.close()

            pz_env = UBFParallelSwarmEnv(csv_path, max_rows=3)
            observations, _ = pz_env.reset(seed=3)
            actions = {agent: 0 for agent in pz_env.agents}
            _, rewards, terminations, truncations, _ = pz_env.step(actions)
            pz_env.close()

        self.assertEqual(observation.shape, next_observation.shape)
        self.assertIn("record", step_info)
        self.assertIsInstance(reward, float)
        self.assertFalse(truncated)
        self.assertGreaterEqual(info["pending_events"], 1)
        self.assertGreaterEqual(len(observations), 1)
        self.assertEqual(set(rewards), set(terminations))
        self.assertEqual(set(rewards), set(truncations))

    def test_swarm_ubf_evt_dataset_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)
            out_path = Path(temp_dir) / "swarm_ubf_evt.csv"
            rows = write_swarm_ubf_evt(csv_path, out_path, limit=5)

        self.assertTrue(rows)
        self.assertIn("reference_action", rows[0])
        self.assertIn("ubf_q_action", rows[0])
        self.assertTrue(out_path.exists() or rows)

    def test_behavior_tree_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)
            records, summary = run_behavior_tree_replay(csv_path)

        self.assertGreaterEqual(len(records), 4)
        self.assertEqual(summary["model"], "behavior_tree")
        self.assertIn("action_consistency_rate", summary)

    def test_dataset_q_training_improves_reference_matching(self) -> None:
        rows = []
        for index in range(8):
            rows.append(
                {
                    "split": "train" if index < 5 else ("validation" if index < 7 else "test"),
                    "scenario_id": "S2_target_confirm_track",
                    "sequence_id": "1",
                    "event_type": "target_confirmed",
                    "task_phase": "target_response",
                    "target_confidence": "0.8",
                    "comm_quality": "0.8",
                    "min_energy": "0.8",
                    "active_uavs": "4",
                    "candidate_actions": "ReportTarget|TrackTarget",
                    "reference_action": "TrackTarget",
                    "reward": "1.0",
                }
            )
        learner = DatasetQLearner(QTrainingConfig(episodes=10, epsilon_start=0.1, epsilon_decay=0.8))
        learner.train(rows)
        metrics = learner.evaluate(rows, split="test")
        self.assertEqual(metrics["action_consistency_rate"], 1.0)

    def test_raw_dataset_q_learners_run_without_generated_labels(self) -> None:
        states = [
            RawState("0", 0, 4.0, 90.0, 80.0, False, "line", "exploration"),
            RawState("0", 700, 5.0, 80.0, 85.0, False, "line", "surveillance"),
            RawState("0", 900, 6.0, 50.0, 70.0, False, "line", "return"),
            RawState("1", 900, 6.0, 90.0, 50.0, False, "grid", "delivery"),
        ]
        learner = RawDatasetQLearner("ubf_q", RawQConfig(episodes=2, epsilon_start=0.1))
        learner.train(states)
        metrics = learner.evaluate(states, split="test")
        self.assertIn("objective_success_rate", metrics)
        self.assertEqual(metrics["constraint_satisfaction_rate"], 1.0)

    def test_paper_style_ubf_wta_and_fusion_arbiters(self) -> None:
        low = UBFAction("search_area", "low", overall_vote=0.45)
        low.set_parameter("speed", 4.0, 0.40)
        high = UBFAction("communication_relay", "high", overall_vote=0.70)
        high.set_parameter("speed", 3.0, 0.30)
        high.set_parameter("relay", "uav-2", 0.80)
        state = UBFState({"mode": "unit"})

        selected = WeightedVoteArbiter().evaluate([low, high], state)
        self.assertEqual(selected.source, "high")

        fused = ActivationFusionArbiter().evaluate([low, high], state)
        self.assertEqual(fused.parameters["speed"].value, 4.0)
        self.assertEqual(fused.parameters["relay"].value, "uav-2")
        self.assertEqual(fused.metadata["arbiter_mode"], "activation_fusion")

    def test_paper_style_composite_returns_single_action(self) -> None:
        def first(_: UBFState, __: dict[str, object]) -> UBFAction:
            action = UBFAction("search_area", "leaf-a", overall_vote=0.50)
            action.set_parameter("target", "area-a", 0.50)
            return action

        def second(_: UBFState, __: dict[str, object]) -> UBFAction:
            action = UBFAction("conflict_resolve", "leaf-b", overall_vote=0.90)
            action.set_parameter("target", "agent-1", 0.90)
            return action

        composite = CompositeBehavior(
            "root",
            [LeafBehavior("leaf-a", first), LeafBehavior("leaf-b", second)],
            WeightedVoteArbiter(),
        )
        action = composite.gen_action(UBFState({"mode": "unit"}))

        self.assertEqual(action.action_type, "conflict_resolve")
        self.assertEqual(action.metadata["recommendation_count"], 2)

    def test_swarm_ubf_structure_adapts_existing_behaviors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = self._sample_csv(temp_dir)
            adapter = CSVDroneEventAdapter(csv_path)
            controller = Controller(default_behaviors(), Arbiter())
            structure = SwarmUBFStructure(default_behaviors())
            decision = None
            for snapshot, events in adapter.events():
                controller.ingest_snapshot(snapshot)
                if events:
                    decision = structure.decide(controller.state, events[0])
                    break

        self.assertIsNotNone(decision)
        self.assertIn("parameter_votes", decision.log)
        self.assertTrue(decision.legacy_action.type)

    def test_xml_simulation_config_roundtrip(self) -> None:
        scenario = scenario_with_default_tasks(
            {
                "name": "unit_xml",
                "base": {"id": "base", "label": "Base", "center": [-18.0, -16.0, 1.4], "size": [8.0, 6.0]},
                "weak_comm_zone": {
                    "id": "weak_comm",
                    "label": "Weak Communication Zone",
                    "center": [0.0, 0.0],
                    "radius": 6.0,
                    "start": 50,
                    "end": 90,
                    "penalty": 10.0,
                },
                "low_energy_drones": [0, 1],
                "low_energy": {"start": 60, "end": 95, "extra_drain": 0.04},
                "regions": [
                    {"id": "area_a", "label": "Area A", "center": [-12.0, 8.0, 5.0], "size": [14.0, 10.0]},
                    {"id": "tracking_region", "label": "Tracking Area", "center": [12.0, -5.0, 4.0], "size": [11.0, 8.0]},
                ],
                "targets": [
                    {"id": "T1", "label": "T1", "position": [-15.0, 8.5, 5.2], "detect_time": 10, "confirm_time": 40},
                    {"id": "T2", "label": "T2", "position": [7.5, 10.5, 5.0], "detect_time": 12, "confirm_time": 42},
                    {
                        "id": "T3",
                        "label": "T3",
                        "position": [13.0, -5.0, 4.0],
                        "detect_time": 20,
                        "confirm_time": 50,
                        "vx": 0.01,
                        "vy": 0.02,
                    },
                ],
                "groups": {
                    "G1": {"drones": [0, 1, 2], "role": "search", "region": "area_a", "target": "T1"},
                    "G2": {"drones": [3, 4, 5], "role": "track", "region": "tracking_region", "target": "T3"},
                },
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            xml_path = Path(temp_dir) / "simulation_config.xml"
            write_simulation_config_xml(xml_path, {**DEFAULT_RUNTIME, "drones": 6, "steps": 120}, scenario)
            runtime, loaded = load_simulation_config_xml(xml_path)

        self.assertEqual(runtime["drones"], 6)
        self.assertEqual(runtime["steps"], 120)
        self.assertEqual(len(loaded["targets"]), 3)
        self.assertEqual(set(loaded["groups"]), {"G1", "G2"})
        self.assertTrue(any(task["type"] == "track" for task in loaded["tasks"]))


if __name__ == "__main__":
    unittest.main()
