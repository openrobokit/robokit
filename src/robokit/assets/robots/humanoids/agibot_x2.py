"""AgiBot X2 Ultra assets, from AgiBot's agibot_x2_urdf (Mulan PSL v2)."""

from pathlib import Path

from robokit.assets import fetch


_DIR = fetch(["robots/robot_description/humanoids/agibot_x2/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/agibot_x2/X2-Ultra.urdf"
