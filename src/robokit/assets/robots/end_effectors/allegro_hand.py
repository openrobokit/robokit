"""Allegro Hand assets."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/allegro_hand/**",
        "robots/robot_mj_description/end_effectors/allegro_hand/**",
        "robots/collision_spheres/allegro_hand_right/**",
        "robots/contact_points/allegro_hand_right/**",
        "robots/self_collision/allegro_hand_right/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/allegro_hand/allegro_hand_right.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/allegro_hand/allegro_hand_left.urdf"
URDF_GLB_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/allegro_hand/allegro_hand_right_glb.urdf"
URDF_GLB_FLOATING_BASE_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/allegro_hand/allegro_hand_right_glb_floating_base.urdf"
)
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/allegro_hand_right/collision_spheres.yaml"
CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/allegro_hand_right/contact_points.json"
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/allegro_hand_right/ignore.capsule.yml"
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/allegro_hand_right/ignore.sphere.yml"
MOUNT_LINK_NAME_RIGHT: str = "base_link"
MOUNT_LINK_NAME_LEFT: str = "base_link"
EE_COORD_SPEC_RIGHT = hand_axes.ALLEGRO_HAND_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.ALLEGRO_HAND_LEFT
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    (
        "joint_0.0",
        "joint_1.0",
        "joint_2.0",
        "joint_3.0",
        "joint_4.0",
        "joint_5.0",
        "joint_6.0",
        "joint_7.0",
        "joint_8.0",
        "joint_9.0",
        "joint_10.0",
        "joint_11.0",
        "joint_12.0",
        "joint_13.0",
        "joint_14.0",
        "joint_15.0",
    ),
    0.0,
)
REST_Q_RIGHT["joint_12.0"] = 0.263
REST_Q_LEFT: Dict[str, float] = dict(REST_Q_RIGHT)

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
DEX_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/allegro_hand/allegro_hand_right.xml"
PHYSICS_MJCF_RIGHT: Path = DEX_MJCF_RIGHT.with_name("allegro_hand_right_physics.xml")
SPIDER_MJCF_RIGHT: Path = DEX_MJCF_RIGHT  # SPIDER's
SPIDER_PHYSICS_MJCF_RIGHT: Path = PHYSICS_MJCF_RIGHT
"""SPIDER's MJCF, its base joints removed."""
DEX_ROOT_RIGHT = "right_palm"
DEX_PALM_RIGHT = EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    "thumb": ("right_th_tip", (0.01, 0.0, 0.039)), "index": ("right_ff_tip", (0.01, 0.0, 0.029)),
    "middle": ("right_mf_tip", (0.01, 0.0, 0.029)), "ring": ("right_rf_tip", (0.01, 0.0, 0.029)),
}  # fmt: skip
"""Each finger's tip (its MJCF's `right_<finger>_tip` site): its body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {f: f"right_{f}_proximal_joint" for f in DEX_TIPS_RIGHT}
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {f: f"right_{f}_base_joint" for f in DEX_TIPS_RIGHT}
"""Each finger's knuckle abduction joint (the first joint)."""
