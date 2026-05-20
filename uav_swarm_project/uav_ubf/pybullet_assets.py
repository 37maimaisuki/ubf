from __future__ import annotations

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from zipfile import ZipFile


GYM_ZIP = "uav_model_1.zip"
GYM_DIR = "uav_model_1"
ASSET_PREFIX = "gym-pybullet-drones-main/gym_pybullet_drones/assets/"
CF2X_URDF = ASSET_PREFIX + "cf2x.urdf"
RACER_URDF = ASSET_PREFIX + "racer.urdf"
CF2_DAE = ASSET_PREFIX + "cf2.dae"
BETA_TRAJ = ASSET_PREFIX + "beta-traj.csv"
REQUIRED_ASSETS = [
    (CF2X_URDF, "cf2x.urdf"),
    (RACER_URDF, "racer.urdf"),
    (CF2_DAE, "cf2.dae"),
    (BETA_TRAJ, "beta-traj.csv"),
]


def extract_assets(models_dir: Path, asset_dir: Path) -> str:
    """Copy the PyBullet UAV assets from an extracted folder or local zip file."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    extracted_root = models_dir / GYM_DIR
    if extracted_root.exists():
        for source, target in REQUIRED_ASSETS:
            source_path = extracted_root / source
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            shutil.copy2(source_path, asset_dir / target)
        return str(extracted_root.resolve())

    model_zip = models_dir / GYM_ZIP
    if not model_zip.exists():
        raise FileNotFoundError(f"Neither extracted model dir nor zip exists: {extracted_root} / {model_zip}")
    with ZipFile(model_zip) as archive:
        for source, target in REQUIRED_ASSETS:
            with archive.open(source) as src, (asset_dir / target).open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return str(model_zip.resolve())


def load_model_profile(asset_dir: Path) -> dict[str, float | str]:
    cf2x = parse_urdf_properties((asset_dir / "cf2x.urdf").read_text(encoding="utf-8"))
    racer = parse_urdf_properties((asset_dir / "racer.urdf").read_text(encoding="utf-8"))
    return {
        "primary_model": "Crazyflie 2.x X-layout",
        "mass_kg": float(cf2x["mass"]),
        "arm_m": float(cf2x["arm"]),
        "max_speed_mps": round(float(cf2x["max_speed_kmh"]) / 3.6, 5),
        "thrust_to_weight": float(cf2x["thrust2weight"]),
        "kf": float(cf2x["kf"]),
        "km": float(cf2x["km"]),
        "racer_reference_max_speed_mps": round(float(racer["max_speed_kmh"]) / 3.6, 5),
    }


def parse_urdf_properties(text: str) -> dict[str, str]:
    root = ET.fromstring(text)
    props = dict(root.find("properties").attrib) if root.find("properties") is not None else {}
    mass = root.find(".//mass")
    if mass is not None:
        props["mass"] = mass.attrib.get("value", "0")
    return props
