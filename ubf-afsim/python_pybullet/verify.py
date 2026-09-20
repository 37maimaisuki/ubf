"""Small integration check for core reuse, rejection, feedback and physical motion."""
import json
from pathlib import Path
import sys

import numpy as np
import pybullet as p

from run import Core, execute, local_position, scenario, state_values


def main():
    cfg = scenario()
    flags = dict(route_available=True, collision_threat=False, in_search_area=True,
                 sensor_available=True, communication_available=True)
    core = Core()
    try:
        actions, _ = core.tick(0, cfg, flags, state_values(cfg, 135))
        assert {a["behavior"] for a in actions} == {"FOLLOW_ROUTE", "SEARCH_AREA", "REPORT_STATUS"}
        feedback = [dict(id=a["id"], accepted=True, detail="verification-feedback") for a in actions]
        flags["collision_threat"] = True
        actions, trace = core.tick(1, cfg, flags, state_values(cfg, 135), feedback=feedback)
        assert "AVOID_COLLISION" in {a["behavior"] for a in actions}
        assert "FOLLOW_ROUTE" not in {a["behavior"] for a in actions}
        assert "verification-feedback" in trace and "exclusive-conflict" in trace
        for t, values in ((2, dict(state_values(cfg, 135), desired_speed=81)),
                          (3, {k: v for k, v in state_values(cfg, 135).items() if k != "desired_speed"})):
            actions, trace = core.tick(t, cfg, flags, values)
            assert not any(a["type"] in {"GO_TO_WAYPOINT", "AVOID_COLLISION"} for a in actions)
            expected = "out-of-range:desired_speed" if t == 2 else "missing-or-invalid-state:desired_speed"
            assert expected in trace
        flags["collision_threat"] = False
        actions, _ = core.tick(4, cfg, flags, state_values(cfg, 135))
        assert "FOLLOW_ROUTE" in {a["behavior"] for a in actions}
    finally:
        core.close()
    assert execute({"type": "UNKNOWN", "parameters": {}, "valid_until": "1"}, 0, -1, np.zeros(3), cfg, [])[0] is False
    client = p.connect(p.DIRECT)
    try:
        p.setTimeStep(0.01)
        p.setGravity(0, 0, 0)
        body = p.createMultiBody(baseMass=1)
        p.changeDynamics(body, -1, linearDamping=0, angularDamping=0)
        for _ in range(100):
            p.applyExternalForce(body, -1, [1, 0, 0], [0, 0, 0], p.WORLD_FRAME)
            p.stepSimulation()
        assert abs(p.getBaseVelocity(body)[0][0]-1.0) < 1e-8
        assert abs(p.getBasePositionAndOrientation(body)[0][0]-0.505) < 1e-8
    finally:
        p.disconnect(client)
    if len(sys.argv) > 1:
        output = Path(sys.argv[1])
        summary = json.loads((output/"summary.json").read_text(encoding="utf-8"))
        decisions = [json.loads(line) for line in (output/"decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        assert summary["physics_steps"] == round(summary["simulated_duration_s"]*240)
        assert summary["execution_failures"] == 0
        assert summary["contact_steps"] == 0
        assert summary["minimum_separation_m"] > cfg["body_radius_m"]+cfg["obstacle_radius_m"]
        assert "AVOID_COLLISION" in summary["selected_behaviors"]
        assert any("pybullet-motion-command-accepted" in d["trace"] for d in decisions[1:])
        assert all(d["flags"]["collision_threat"] == (np.linalg.norm(
            local_position(cfg["obstacle"], cfg["start"])-d["position_m"]) <= cfg["collision_distance_m"])
                   for d in decisions)
    print("PASS: core arbitration, feedback, missing/out-of-range rejection, unsupported actions, PyBullet force integration and run evidence")


if __name__ == "__main__":
    main()
