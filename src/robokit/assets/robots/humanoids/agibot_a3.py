"""AgiBot A3 assets, from AgiBot's A3-A3U-robot-model (Mulan PSL v2)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_description/humanoids/agibot_a3/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/agibot_a3/urdf/model.urdf"
