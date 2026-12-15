"""Apptronik Apollo assets, from MuJoCo Menagerie (Apache-2.0)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_mj_description/humanoids/apptronik_apollo/**"])
MJCF_PATH: Path = _DIR / "robots/robot_mj_description/humanoids/apptronik_apollo/apptronik_apollo.xml"
