"""Sharpa Wave Hand assets."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/sharpa_hand/**",
        "robots/robot_mj_description/end_effectors/sharpa_hand/**",
        "robots/collision_spheres/sharpa_hand_right/**",
        "robots/collision_spheres/sharpa_hand_left/**",
        "robots/contact_points/sharpa_hand_right/**",
        "robots/contact_points/sharpa_hand_left/**",
        "robots/self_collision/sharpa_hand_right/**",
        "robots/self_collision/sharpa_hand_left/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/sharpa_hand/right_sharpa_wave.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/sharpa_hand/left_sharpa_wave.urdf"
MJCF_PATH_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/right_hand.xml"
MJCF_PATH_LEFT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/left_hand.xml"
# the same hands with the finger collision capsules and cylinders refit to the visual meshes (see its CHANGELOG)
MJCF_PATH_RIGHT_FIT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/right_hand_fit.xml"
MJCF_PATH_LEFT_FIT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/left_hand_fit.xml"
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/sharpa_hand_right/collision_spheres.yaml"
COLLISION_SPHERE_PATH_LEFT: Path = _DIR / "robots/collision_spheres/sharpa_hand_left/collision_spheres.yaml"
CONTACT_POINTS_DIR_RIGHT: Path = _DIR / "robots/contact_points/sharpa_hand_right"
CONTACT_POINTS_DIR_LEFT: Path = _DIR / "robots/contact_points/sharpa_hand_left"
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/sharpa_hand_right/ignore.sphere.yml"
SPHERE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/sharpa_hand_left/ignore.sphere.yml"
URDF_FLOATING_BASE_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/sharpa_hand/sharpa_hand_right_floating_base.urdf"
)
URDF_FLOATING_BASE_PATH_LEFT: Path = (
    _DIR / "robots/robot_description/end_effectors/sharpa_hand/sharpa_hand_left_floating_base.urdf"
)
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/sharpa_hand_right/ignore.capsule.yml"
CAPSULE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/sharpa_hand_left/ignore.capsule.yml"
MOUNT_LINK_NAME_RIGHT: str = "right_hand_C_MC"
MOUNT_LINK_NAME_LEFT: str = "left_hand_C_MC"
EE_COORD_SPEC_RIGHT = hand_axes.SHARPA_HAND_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.SHARPA_HAND_LEFT
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    (
        "right_thumb_CMC_FE",
        "right_thumb_CMC_AA",
        "right_thumb_MCP_FE",
        "right_thumb_MCP_AA",
        "right_thumb_IP",
        "right_index_MCP_FE",
        "right_index_MCP_AA",
        "right_index_PIP",
        "right_index_DIP",
        "right_middle_MCP_FE",
        "right_middle_MCP_AA",
        "right_middle_PIP",
        "right_middle_DIP",
        "right_ring_MCP_FE",
        "right_ring_MCP_AA",
        "right_ring_PIP",
        "right_ring_DIP",
        "right_pinky_CMC",
        "right_pinky_MCP_FE",
        "right_pinky_MCP_AA",
        "right_pinky_PIP",
        "right_pinky_DIP",
    ),
    0.0,
)
REST_Q_LEFT: Dict[str, float] = {name.replace("right_", "left_", 1): value for name, value in REST_Q_RIGHT.items()}

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
DEX_MJCF_RIGHT: Path = MJCF_PATH_RIGHT
PHYSICS_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/right_hand_physics.xml"
PHYSICS_MJCF_LEFT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/left_hand_physics.xml"
SPIDER_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/sharpa_hand/spider/right_hand.xml"
SPIDER_PHYSICS_MJCF_RIGHT: Path = SPIDER_MJCF_RIGHT.with_name("right_hand_physics.xml")
DEX_ROOT_RIGHT = "right_hand_C_MC"
DEX_PALM_RIGHT = EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    f: (f"right_{f}_DP", (0.0276 if f == "thumb" else 0.026, 0.0, 0.0))
    for f in ("thumb", "index", "middle", "ring", "pinky")
}
"""Each finger's tip: its distal body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {f: f"right_{f}_CMC_FE" if f == "thumb" else f"right_{f}_MCP_FE" for f in DEX_TIPS_RIGHT}
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {f: f"right_{f}_CMC_AA" if f == "thumb" else f"right_{f}_MCP_AA" for f in DEX_TIPS_RIGHT}
"""Each finger's knuckle abduction joint, where it has one."""
