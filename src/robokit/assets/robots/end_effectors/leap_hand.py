"""LEAP Hand assets."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/leap_hand/**",
        "robots/robot_mj_description/end_effectors/leap_hand/**",
        "robots/collision_spheres/leap_hand_right/**",
        "robots/contact_points/leap_hand_right/**",
        "robots/self_collision/leap_hand_right/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/leap_hand/leap_hand_right_glb.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/leap_hand/leap_hand_left_glb.urdf"
MJCF_PATH_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/leap_hand/leap_hand_right.xml"
URDF_GLB_FLOATING_BASE_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/leap_hand/leap_hand_right_glb_floating_base.urdf"
)
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/leap_hand_right/collision_spheres.yaml"
CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/leap_hand_right/contact_points.json"
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/leap_hand_right/ignore.sphere.yml"
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/leap_hand_right/ignore.capsule.yml"
MOUNT_LINK_NAME_RIGHT: str = "base"
MOUNT_LINK_NAME_LEFT: str = "base"
EE_COORD_SPEC_RIGHT = hand_axes.LEAP_HAND_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.LEAP_HAND_LEFT
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"), 0.0
)
REST_Q_LEFT: Dict[str, float] = dict(REST_Q_RIGHT)

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
DEX_MJCF_RIGHT: Path = MJCF_PATH_RIGHT
PHYSICS_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/leap_hand/leap_hand_right_physics.xml"
DEX_ROOT_RIGHT = "base"
DEX_PALM_RIGHT = EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    "thumb": ("thumb_fingertip", (0.0, -0.06, -0.015)), "index": ("fingertip", (0.0, -0.05, 0.015)),
    "middle": ("fingertip_2", (0.0, -0.05, 0.015)), "ring": ("fingertip_3", (0.0, -0.05, 0.015)),
}  # fmt: skip
"""Each finger's tip: its distal body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {"thumb": "13", "index": "1", "middle": "5", "ring": "9"}
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {"thumb": "12", "index": "0", "middle": "4", "ring": "8"}
"""Each finger's knuckle abduction joint, where it has one."""
