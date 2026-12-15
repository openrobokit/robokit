"""Inspire Hand assets."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/inspire_hand/**",
        "robots/robot_mj_description/end_effectors/inspire_hand/**",
        "robots/collision_spheres/inspire_hand_right/**",
        "robots/collision_spheres/inspire_hand_left/**",
        "robots/contact_points/inspire_hand_right/**",
        "robots/contact_avoid_points/inspire_hand_right/**",
        "robots/self_collision/inspire_hand_right/**",
        "robots/self_collision/inspire_hand_left/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/inspire_hand/inspire_hand_right.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/inspire_hand/inspire_hand_left.urdf"
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/inspire_hand_right/collision_spheres.yaml"
COLLISION_SPHERE_PATH_LEFT: Path = _DIR / "robots/collision_spheres/inspire_hand_left/collision_spheres.yaml"
CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/inspire_hand_right/contact_points.json"
CONTACT_AVOID_POINTS_PATH_RIGHT: Path = (
    _DIR / "robots/contact_avoid_points/inspire_hand_right/contact_avoid_points.json"
)
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/inspire_hand_right/ignore.capsule.yml"
URDF_NO_MIMIC_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/inspire_hand/inspire_hand_right_no_mimic.urdf"
)
URDF_FLOATING_BASE_NO_MIMIC_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/inspire_hand/inspire_hand_right_floating_base_no_mimic.urdf"
)
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/inspire_hand_right/ignore.sphere.yml"
CAPSULE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/inspire_hand_left/ignore.capsule.yml"
SPHERE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/inspire_hand_left/ignore.sphere.yml"
MOUNT_LINK_NAME_RIGHT: str = "base"
MOUNT_LINK_NAME_LEFT: str = "base"
EE_COORD_SPEC_RIGHT = hand_axes.INSPIRE_HAND_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.INSPIRE_HAND_LEFT
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    (
        "thumb_proximal_yaw_joint",
        "thumb_proximal_pitch_joint",
        "index_proximal_joint",
        "middle_proximal_joint",
        "ring_proximal_joint",
        "pinky_proximal_joint",
    ),
    0.0,
)
REST_Q_RIGHT["thumb_proximal_pitch_joint"] = 0.14
REST_Q_LEFT: Dict[str, float] = dict.fromkeys(REST_Q_RIGHT, 0.0)

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
DEX_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/inspire_hand/inspire_hand_right.xml"
PHYSICS_MJCF_RIGHT: Path = DEX_MJCF_RIGHT.with_name("inspire_hand_right_physics.xml")
SPIDER_MJCF_RIGHT: Path = DEX_MJCF_RIGHT  # SPIDER's
SPIDER_PHYSICS_MJCF_RIGHT: Path = PHYSICS_MJCF_RIGHT
"""SPIDER's MJCF (12 joints, 12 servos), its base joints removed."""
DEX_ROOT_RIGHT = "right_hand_base"
DEX_PALM_RIGHT = EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    "thumb": ("right_thumb_distal", (0.0159104, 0.0156076, -0.00599021)),
    "index": ("right_index_intermediate", (-0.00412053, 0.0433132, -0.00501047)),
    "middle": ("right_middle_intermediate", (-0.00426879, 0.0466043, -0.00498678)),
    "ring": ("right_ring_intermediate", (-0.00366554, 0.0433541, -0.00501047)),
    "pinky": ("right_pinky_intermediate", (-0.00260734, 0.0362776, -0.00501047)),
}
"""Each finger's tip (its MJCF's `right_<finger>_tip` site): its body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {
    f: f"right_{f}_proximal_pitch_joint" if f == "thumb" else f"right_{f}_proximal_joint" for f in DEX_TIPS_RIGHT
}
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {"thumb": "right_thumb_proximal_yaw_joint"}
"""Each finger's knuckle abduction joint, where it has one."""
