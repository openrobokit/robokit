"""TienKung 2 Lite assets, from X-Humanoid's TienKung-Lab (BSD-3-Clause)."""

from pathlib import Path

from robokit.assets import fetch, with_links


_DIR = fetch(["robots/robot_description/humanoids/tienkung2_lite/**"])
URDF_PATH: Path = _DIR / "robots/robot_description/humanoids/tienkung2_lite/urdf/tienkung2_lite.urdf"
URDF_HANDS_PATH: Path = with_links(
    URDF_PATH,
    {
        "left_hand_link": ("elbow_pitch_l_link", (-0.015, 0.0, -0.355)),
        "right_hand_link": ("elbow_pitch_r_link", (-0.015, 0.0, -0.355)),
    },
)  # its forearms' ends
