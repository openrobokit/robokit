"""Unitree H2 assets, from Unitree's unitree_ros (BSD-3-Clause)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_description/humanoids/unitree_h2/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/unitree_h2/H2.urdf"
