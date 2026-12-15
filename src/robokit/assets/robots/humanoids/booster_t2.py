"""Booster T2 assets, from Booster's booster_assets (BSD-3-Clause)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_description/humanoids/booster_t2/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/booster_t2/T2_31dof.urdf"
