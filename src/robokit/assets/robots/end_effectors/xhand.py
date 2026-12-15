"""XHand assets."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes
from robokit.utils.ee_coord_utils import HandCoordinateSpec


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/xhand/**",
        "robots/collision_spheres/xhand_right/**",
        "robots/contact_points/xhand_right/**",
        "robots/contact_avoid_points/xhand_right/**",
        "robots/self_collision/xhand_right/**",
        "robots/robot_mj_description/end_effectors/xhand/**",
        "robots/contact_points/xarm_xhand_mj/**",
        "robots/contact_avoid_points/xarm_xhand_mj/**",
        "robots/self_collision/xhand_mj_right/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/xhand/xhand_right.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/xhand/xhand_left.urdf"
URDF_GLB_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/xhand/xhand_right_glb.urdf"
URDF_GLB_FLOATING_BASE_PATH_RIGHT: Path = (
    _DIR / "robots/robot_description/end_effectors/xhand/xhand_right_glb_floating_base.urdf"
)
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/xhand_right/collision_spheres.yaml"
CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/xhand_right/contact_points.json"
CONTACT_POINTS_TIP_PATH_RIGHT: Path = _DIR / "robots/contact_points/xhand_right/contact_points_tip.json"
CONTACT_AVOID_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_avoid_points/xhand_right/contact_avoid_points.json"
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/xhand_right/ignore.capsule.yml"
MJCF_PATH_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/xhand/xhand.xml"
MJCF_SERVO_PATH_RIGHT: Path = (  # servo values like the other hands' (the teleop rig's are 25000 N m/rad)
    _DIR / "robots/robot_mj_description/end_effectors/xhand/xhand_right_servo.xml"
)
MJ_CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/xarm_xhand_mj/contact_points.json"
MJ_CONTACT_AVOID_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_avoid_points/xarm_xhand_mj/contact_avoid_points.json"
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/xhand_right/ignore.sphere.yml"
MJ_CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/xhand_mj_right/ignore.capsule.yml"
MOUNT_LINK_NAME_RIGHT: str = "right_hand_link"
MOUNT_LINK_NAME_LEFT: str = "left_hand_link"
EE_COORD_SPEC_RIGHT = hand_axes.XHAND_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.XHAND_LEFT
BASE_LINK_COORD_SPEC_RIGHT = HandCoordinateSpec(palm_forward_axis="x", four_fingers_up_axis="z")  # `base_link`'s
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    (
        "right_hand_thumb_bend_joint",
        "right_hand_thumb_rota_joint1",
        "right_hand_thumb_rota_joint2",
        "right_hand_index_bend_joint",
        "right_hand_index_joint1",
        "right_hand_index_joint2",
        "right_hand_mid_joint1",
        "right_hand_mid_joint2",
        "right_hand_ring_joint1",
        "right_hand_ring_joint2",
        "right_hand_pinky_joint1",
        "right_hand_pinky_joint2",
    ),
    0.0,
)
REST_Q_LEFT: Dict[str, float] = {name.replace("right_", "left_", 1): value for name, value in REST_Q_RIGHT.items()}
MJCF_MOUNT_LINK_NAME_RIGHT: str = MOUNT_LINK_NAME_RIGHT
MJCF_EE_COORD_SPEC_RIGHT = HandCoordinateSpec(palm_forward_axis="y", four_fingers_up_axis="-z")
MJCF_MOUNT_COORD_SPEC_RIGHT = MJCF_EE_COORD_SPEC_RIGHT.mount_spec
MJCF_REST_Q_RIGHT: Dict[str, float] = {f"{name}_xh": value for name, value in REST_Q_RIGHT.items()}

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
_DEX = {"thumb": "thumb_rota_link2", "index": "index_rota_link2", "middle": "mid_link2", "ring": "ring_link2",
        "pinky": "pinky_link2"}  # fmt: skip
DEX_MJCF_RIGHT: Path = MJCF_SERVO_PATH_RIGHT
PHYSICS_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/xhand/xhand_right_servo_physics.xml"
SPIDER_MJCF_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/xhand/spider/xhand_right.xml"
SPIDER_PHYSICS_MJCF_RIGHT: Path = SPIDER_MJCF_RIGHT.with_name("xhand_right_physics.xml")
DEX_ROOT_RIGHT = "right_hand_link"
DEX_PALM_RIGHT = MJCF_EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    f: (f"right_hand_{b}", (0.046, 0.0, 0.004) if f == "thumb" else (0.002, 0.0, -0.038)) for f, b in _DEX.items()
}
"""Each finger's tip: its distal body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {f: f"right_hand_{j}_xh" for f, j in (("thumb", "thumb_rota_joint1"), ("index", "index_joint1"),
                  ("middle", "mid_joint1"), ("ring", "ring_joint1"), ("pinky", "pinky_joint1"))}  # fmt: skip
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {f: f"right_hand_{f}_bend_joint_xh" for f in ("thumb", "index")}
"""Each finger's knuckle abduction joint, where it has one."""
