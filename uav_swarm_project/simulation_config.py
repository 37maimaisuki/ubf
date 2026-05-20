from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


DEFAULT_RUNTIME = {
    "models_dir": "inputs/uav_models",
    "out_dir": "outputs/paper_pybullet_experiment",
    "drones": 15,
    "steps": 1000,
    "runs": 3,
    "episodes": 80,
    "sim_hz": 120,
    "control_hz": 20,
    "seed": 17,
}


def scenario_with_default_tasks(scenario: dict[str, object]) -> dict[str, object]:
    configured = deepcopy(scenario)
    configured.setdefault(
        "tasks",
        [
            {
                "id": "launch",
                "label": "Launch to assigned regions",
                "type": "launch",
                "start": 0,
                "end": 140,
                "groups": ["*"],
                "region": "group",
                "target": "",
                "mission_status": "exploration",
                "formation": "grid",
            },
            {
                "id": "regional_reconnaissance",
                "label": "Regional reconnaissance",
                "type": "search",
                "start": 140,
                "end": 320,
                "groups": ["*"],
                "region": "group",
                "target": "",
                "mission_status": "exploration",
                "formation": "random",
            },
            {
                "id": "confirm_g1",
                "label": "G1 confirms target T1",
                "type": "confirm",
                "start": 320,
                "end": 620,
                "groups": ["G1"],
                "region": "group",
                "target": "T1",
                "mission_status": "surveillance",
                "formation": "circle",
                "radius": 2.4,
            },
            {
                "id": "confirm_g2",
                "label": "G2 confirms target T2",
                "type": "confirm",
                "start": 320,
                "end": 620,
                "groups": ["G2"],
                "region": "group",
                "target": "T2",
                "mission_status": "surveillance",
                "formation": "circle",
                "radius": 2.4,
            },
            {
                "id": "confirm_tracking_groups",
                "label": "Tracking groups confirm T3",
                "type": "confirm",
                "start": 320,
                "end": 620,
                "groups": ["G3", "G4"],
                "region": "tracking_region",
                "target": "T3",
                "mission_status": "surveillance",
                "formation": "circle",
                "radius": 2.4,
            },
            {
                "id": "continuous_tracking",
                "label": "Continuous tracking",
                "type": "track",
                "start": 620,
                "end": 740,
                "groups": ["G3", "G4"],
                "region": "tracking_region",
                "target": "T3",
                "mission_status": "surveillance",
                "formation": "circle",
                "radius": 3.4,
            },
            {
                "id": "search_support_during_tracking",
                "label": "Search support during tracking",
                "type": "search",
                "start": 620,
                "end": 740,
                "groups": ["G1", "G2"],
                "region": "group",
                "target": "",
                "mission_status": "surveillance",
                "formation": "circle",
            },
            {
                "id": "relay_support",
                "label": "Relay support for weak communication",
                "type": "relay",
                "start": 740,
                "end": 930,
                "drones": [2, 3, 6, 7],
                "groups": ["G1", "G2"],
                "region": "group",
                "target": "",
                "mission_status": "surveillance",
                "formation": "line",
            },
            {
                "id": "tracking_support",
                "label": "Remaining groups support T3 tracking",
                "type": "track",
                "start": 740,
                "end": 930,
                "groups": ["G1", "G2"],
                "region": "tracking_region",
                "target": "T3",
                "mission_status": "surveillance",
                "formation": "line",
                "radius": 3.2,
            },
            {
                "id": "low_energy_recovery",
                "label": "Low-energy recovery",
                "type": "return",
                "start": 740,
                "end": 930,
                "groups": ["G3", "G4"],
                "region": "tracking_region",
                "target": "T3",
                "mission_status": "return",
                "formation": "line",
            },
            {
                "id": "return_recovery",
                "label": "Return and recovery",
                "type": "return",
                "start": 930,
                "end": 999999,
                "groups": ["*"],
                "region": "group",
                "target": "",
                "mission_status": "return",
                "formation": "line",
            },
        ],
    )
    weak_zone = configured.setdefault(
        "weak_comm_zone",
        {"id": "weak_comm", "label": "Weak Communication Zone", "center": [0.0, 0.0], "radius": 0.0},
    )
    if isinstance(weak_zone, dict):
        weak_zone.setdefault("start", 620)
        weak_zone.setdefault("end", 930)
        weak_zone.setdefault("penalty", 26.0)
    configured.setdefault("low_energy", {"start": 640, "end": 930, "extra_drain": 0.07})
    return configured


def write_simulation_config_xml(path: str | Path, runtime: dict[str, Any], scenario: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scenario = scenario_with_default_tasks(scenario)

    root = ET.Element("simulationConfig", {"version": "1"})
    ET.SubElement(
        root,
        "runtime",
        {
            "modelsDir": str(runtime.get("models_dir", DEFAULT_RUNTIME["models_dir"])),
            "outDir": str(runtime.get("out_dir", DEFAULT_RUNTIME["out_dir"])),
            "drones": str(runtime.get("drones", DEFAULT_RUNTIME["drones"])),
            "steps": str(runtime.get("steps", DEFAULT_RUNTIME["steps"])),
            "runs": str(runtime.get("runs", DEFAULT_RUNTIME["runs"])),
            "episodes": str(runtime.get("episodes", DEFAULT_RUNTIME["episodes"])),
            "simHz": str(runtime.get("sim_hz", DEFAULT_RUNTIME["sim_hz"])),
            "controlHz": str(runtime.get("control_hz", DEFAULT_RUNTIME["control_hz"])),
            "seed": str(runtime.get("seed", DEFAULT_RUNTIME["seed"])),
        },
    )

    environment = ET.SubElement(root, "environment", {"name": str(scenario.get("name", "simulation"))})
    base = scenario.get("base", {})
    if isinstance(base, dict):
        center = _point3(base.get("center", [-18.0, -16.0, 1.4]))
        size = _size2(base.get("size", [8.0, 6.0]))
        ET.SubElement(
            environment,
            "base",
            {
                "id": str(base.get("id", "base")),
                "label": str(base.get("label", "Base")),
                "x": _num(center[0]),
                "y": _num(center[1]),
                "z": _num(center[2]),
                "width": _num(size[0]),
                "depth": _num(size[1]),
            },
        )

    zone = scenario.get("weak_comm_zone")
    if isinstance(zone, dict):
        center = _point2(zone.get("center", [0.0, 0.0]))
        ET.SubElement(
            environment,
            "weakCommunicationZone",
            {
                "id": str(zone.get("id", "weak_comm")),
                "label": str(zone.get("label", "Weak Communication Zone")),
                "x": _num(center[0]),
                "y": _num(center[1]),
                "radius": _num(zone.get("radius", 0.0)),
                "start": str(int(float(zone.get("start", 620)))),
                "end": str(int(float(zone.get("end", 930)))),
                "penalty": _num(zone.get("penalty", 26.0)),
            },
        )

    low_energy = scenario.get("low_energy", {})
    low_energy_drones = scenario.get("low_energy_drones", [])
    if isinstance(low_energy, dict):
        ET.SubElement(
            environment,
            "lowEnergy",
            {
                "drones": _join_ints(low_energy_drones),
                "start": str(int(float(low_energy.get("start", 640)))),
                "end": str(int(float(low_energy.get("end", 930)))),
                "extraDrain": _num(low_energy.get("extra_drain", 0.07)),
            },
        )

    regions_node = ET.SubElement(environment, "regions")
    for region in scenario.get("regions", []):  # type: ignore[union-attr]
        center = _point3(region.get("center", [0.0, 0.0, 3.0]))
        size = _size2(region.get("size", [8.0, 8.0]))
        ET.SubElement(
            regions_node,
            "region",
            {
                "id": str(region.get("id", "region")),
                "label": str(region.get("label", region.get("id", "region"))),
                "x": _num(center[0]),
                "y": _num(center[1]),
                "z": _num(center[2]),
                "width": _num(size[0]),
                "depth": _num(size[1]),
            },
        )

    targets_node = ET.SubElement(environment, "targets")
    for target in scenario.get("targets", []):  # type: ignore[union-attr]
        position = _point3(target.get("position", [0.0, 0.0, 3.0]))
        ET.SubElement(
            targets_node,
            "target",
            {
                "id": str(target.get("id", "T")),
                "label": str(target.get("label", target.get("id", "Target"))),
                "x": _num(position[0]),
                "y": _num(position[1]),
                "z": _num(position[2]),
                "detectTime": str(int(float(target.get("detect_time", 0)))),
                "confirmTime": str(int(float(target.get("confirm_time", 0)))),
                "vx": _num(target.get("vx", 0.012 if target.get("id") == "T3" else 0.0)),
                "vy": _num(target.get("vy", 0.008 if target.get("id") == "T3" else 0.0)),
            },
        )

    groups_node = ET.SubElement(environment, "groups")
    groups = scenario.get("groups", {})
    if isinstance(groups, dict):
        for group_id, group in groups.items():
            ET.SubElement(
                groups_node,
                "group",
                {
                    "id": str(group_id),
                    "role": str(group.get("role", "search")),
                    "region": str(group.get("region", "")),
                    "target": str(group.get("target", "")),
                    "drones": _join_ints(group.get("drones", [])),
                },
            )

    tasks_node = ET.SubElement(environment, "tasks")
    for task in scenario.get("tasks", []):  # type: ignore[union-attr]
        attrs = {
            "id": str(task.get("id", "task")),
            "label": str(task.get("label", task.get("id", "task"))),
            "type": str(task.get("type", "search")),
            "start": str(int(float(task.get("start", 0)))),
            "end": str(int(float(task.get("end", 999999)))),
            "groups": ",".join(str(value) for value in task.get("groups", ["*"])),
            "drones": _join_ints(task.get("drones", [])),
            "region": str(task.get("region", "group")),
            "target": str(task.get("target", "")),
            "missionStatus": str(task.get("mission_status", "exploration")),
            "formation": str(task.get("formation", "grid")),
            "radius": _num(task.get("radius", 0.0)),
        }
        ET.SubElement(tasks_node, "task", attrs)

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def load_simulation_config_xml(path: str | Path) -> tuple[dict[str, Any], dict[str, object]]:
    root = ET.parse(path).getroot()
    runtime_node = root.find("runtime")
    runtime = dict(DEFAULT_RUNTIME)
    if runtime_node is not None:
        runtime.update(
            {
                "models_dir": runtime_node.get("modelsDir", runtime["models_dir"]),
                "out_dir": runtime_node.get("outDir", runtime["out_dir"]),
                "drones": _int_attr(runtime_node, "drones", runtime["drones"]),
                "steps": _int_attr(runtime_node, "steps", runtime["steps"]),
                "runs": _int_attr(runtime_node, "runs", runtime["runs"]),
                "episodes": _int_attr(runtime_node, "episodes", runtime["episodes"]),
                "sim_hz": _int_attr(runtime_node, "simHz", runtime["sim_hz"]),
                "control_hz": _int_attr(runtime_node, "controlHz", runtime["control_hz"]),
                "seed": _int_attr(runtime_node, "seed", runtime["seed"]),
            }
        )

    environment = root.find("environment")
    if environment is None:
        raise ValueError("XML config must contain <environment>.")
    scenario: dict[str, object] = {"name": environment.get("name", "XML simulation scenario")}

    base_node = environment.find("base")
    if base_node is None:
        raise ValueError("XML config must contain <base>.")
    scenario["base"] = {
        "id": base_node.get("id", "base"),
        "label": base_node.get("label", "Base"),
        "center": [_float_attr(base_node, "x", 0.0), _float_attr(base_node, "y", 0.0), _float_attr(base_node, "z", 1.4)],
        "size": [_float_attr(base_node, "width", 8.0), _float_attr(base_node, "depth", 6.0)],
    }

    zone_node = environment.find("weakCommunicationZone")
    if zone_node is not None:
        scenario["weak_comm_zone"] = {
            "id": zone_node.get("id", "weak_comm"),
            "label": zone_node.get("label", "Weak Communication Zone"),
            "center": [_float_attr(zone_node, "x", 0.0), _float_attr(zone_node, "y", 0.0)],
            "radius": _float_attr(zone_node, "radius", 0.0),
            "start": _int_attr(zone_node, "start", 620),
            "end": _int_attr(zone_node, "end", 930),
            "penalty": _float_attr(zone_node, "penalty", 26.0),
        }

    low_energy_node = environment.find("lowEnergy")
    if low_energy_node is not None:
        scenario["low_energy_drones"] = _parse_ints(low_energy_node.get("drones", ""))
        scenario["low_energy"] = {
            "start": _int_attr(low_energy_node, "start", 640),
            "end": _int_attr(low_energy_node, "end", 930),
            "extra_drain": _float_attr(low_energy_node, "extraDrain", 0.07),
        }
    else:
        scenario["low_energy_drones"] = []
        scenario["low_energy"] = {"start": 640, "end": 930, "extra_drain": 0.0}

    scenario["regions"] = [
        {
            "id": node.get("id", "region"),
            "label": node.get("label", node.get("id", "region")),
            "center": [_float_attr(node, "x", 0.0), _float_attr(node, "y", 0.0), _float_attr(node, "z", 3.0)],
            "size": [_float_attr(node, "width", 8.0), _float_attr(node, "depth", 8.0)],
        }
        for node in environment.findall("./regions/region")
    ]

    scenario["targets"] = [
        {
            "id": node.get("id", "T"),
            "label": node.get("label", node.get("id", "Target")),
            "position": [_float_attr(node, "x", 0.0), _float_attr(node, "y", 0.0), _float_attr(node, "z", 3.0)],
            "detect_time": _int_attr(node, "detectTime", 0),
            "confirm_time": _int_attr(node, "confirmTime", 0),
            "vx": _float_attr(node, "vx", 0.0),
            "vy": _float_attr(node, "vy", 0.0),
        }
        for node in environment.findall("./targets/target")
    ]

    groups: dict[str, dict[str, object]] = {}
    for node in environment.findall("./groups/group"):
        group_id = node.get("id", "G")
        groups[group_id] = {
            "drones": _parse_ints(node.get("drones", "")),
            "role": node.get("role", "search"),
            "region": node.get("region", ""),
            "target": node.get("target", ""),
        }
    scenario["groups"] = groups

    scenario["tasks"] = [
        {
            "id": node.get("id", "task"),
            "label": node.get("label", node.get("id", "task")),
            "type": node.get("type", "search"),
            "start": _int_attr(node, "start", 0),
            "end": _int_attr(node, "end", 999999),
            "groups": _parse_strings(node.get("groups", "*")),
            "drones": _parse_ints(node.get("drones", "")),
            "region": node.get("region", "group"),
            "target": node.get("target", ""),
            "mission_status": node.get("missionStatus", "exploration"),
            "formation": node.get("formation", "grid"),
            "radius": _float_attr(node, "radius", 0.0),
        }
        for node in environment.findall("./tasks/task")
    ]
    validate_simulation_config(runtime, scenario)
    return runtime, scenario


def validate_simulation_config(runtime: dict[str, Any], scenario: dict[str, object]) -> None:
    drones = int(runtime.get("drones", 0))
    if drones <= 0:
        raise ValueError("runtime drones must be greater than 0.")
    if int(runtime.get("steps", 0)) <= 0:
        raise ValueError("runtime steps must be greater than 0.")
    regions = {str(region["id"]) for region in scenario.get("regions", [])}  # type: ignore[index]
    targets = {str(target["id"]) for target in scenario.get("targets", [])}  # type: ignore[index]
    if not regions:
        raise ValueError("XML config must define at least one region.")
    if not targets:
        raise ValueError("XML config must define at least one target.")
    groups = scenario.get("groups", {})
    if not isinstance(groups, dict) or not groups:
        raise ValueError("XML config must define at least one group.")
    for group_id, group in groups.items():
        region = str(group.get("region", ""))
        if region and region not in regions:
            raise ValueError(f"group {group_id} references unknown region: {region}")
        target = str(group.get("target", ""))
        if target and target not in targets:
            raise ValueError(f"group {group_id} references unknown target: {target}")
        for drone in group.get("drones", []):
            if int(drone) < 0 or int(drone) >= drones:
                raise ValueError(f"group {group_id} references drone {drone}, outside swarm size {drones}.")
    for task in scenario.get("tasks", []):  # type: ignore[union-attr]
        region = str(task.get("region", ""))
        if region and region != "group" and region not in regions:
            raise ValueError(f"task {task.get('id')} references unknown region: {region}")
        target = str(task.get("target", ""))
        if target and target not in {"auto", "group"} and target not in targets:
            raise ValueError(f"task {task.get('id')} references unknown target: {target}")
        if int(task.get("end", 0)) <= int(task.get("start", 0)):
            raise ValueError(f"task {task.get('id')} end must be greater than start.")


def _float_attr(node: ET.Element, name: str, default: float) -> float:
    value = node.get(name)
    return default if value in (None, "") else float(value)


def _int_attr(node: ET.Element, name: str, default: int) -> int:
    value = node.get(name)
    return default if value in (None, "") else int(float(value))


def _parse_ints(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(item.strip()) for item in value.replace("，", ",").split(",") if item.strip()]


def _parse_strings(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.replace("，", ",").split(",") if item.strip()]


def _point3(value: object) -> list[float]:
    values = list(value) if isinstance(value, (list, tuple)) else [0.0, 0.0, 3.0]
    while len(values) < 3:
        values.append(3.0)
    return [float(values[0]), float(values[1]), float(values[2])]


def _point2(value: object) -> list[float]:
    values = list(value) if isinstance(value, (list, tuple)) else [0.0, 0.0]
    while len(values) < 2:
        values.append(0.0)
    return [float(values[0]), float(values[1])]


def _size2(value: object) -> list[float]:
    values = list(value) if isinstance(value, (list, tuple)) else [8.0, 8.0]
    while len(values) < 2:
        values.append(values[0] if values else 8.0)
    return [float(values[0]), float(values[1])]


def _num(value: object) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:.6g}"


def _join_ints(values: object) -> str:
    if values in (None, ""):
        return ""
    return ",".join(str(int(value)) for value in values) if isinstance(values, (list, tuple, set)) else str(values)
