"""Leju Kuavo S45 assets, from Leju's kuavo-ros-opensource (MIT)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_mj_description/humanoids/kuavo_s45/**"])
MJCF_PATH: Path = _DIR / "robots/robot_mj_description/humanoids/kuavo_s45/xml/biped_s45.xml"
