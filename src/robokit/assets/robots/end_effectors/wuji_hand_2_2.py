"""Wuji Hand 2.2 assets (Wuji Technology, MIT): Hand 2.1 plus a tactile pad link on each fingertip."""

from pathlib import Path
from typing import Dict, Tuple

from robokit.assets import fetch
from robokit.assets.robots.end_effectors import hand_axes


_DIR = fetch(
    [
        "robots/robot_description/end_effectors/wuji_hand_2_2/**",
        "robots/robot_mj_description/end_effectors/wuji_hand_2_2/**",
        "robots/collision_spheres/wuji_hand_2_2_right/**",
        "robots/collision_spheres/wuji_hand_2_2_left/**",
        "robots/contact_points/wuji_hand_2_2_right/**",
        "robots/contact_points/wuji_hand_2_2_left/**",
        "robots/self_collision/wuji_hand_2_2_right/**",
        "robots/self_collision/wuji_hand_2_2_left/**",
    ]
)
URDF_PATH_RIGHT: Path = _DIR / "robots/robot_description/end_effectors/wuji_hand_2_2/wuji_hand_2_2_right.urdf"
URDF_PATH_LEFT: Path = _DIR / "robots/robot_description/end_effectors/wuji_hand_2_2/wuji_hand_2_2_left.urdf"
MJCF_PATH_RIGHT: Path = _DIR / "robots/robot_mj_description/end_effectors/wuji_hand_2_2/wuji_hand_2_2_right.xml"
MJCF_PATH_LEFT: Path = _DIR / "robots/robot_mj_description/end_effectors/wuji_hand_2_2/wuji_hand_2_2_left.xml"
COLLISION_SPHERE_PATH_RIGHT: Path = _DIR / "robots/collision_spheres/wuji_hand_2_2_right/collision_spheres.yaml"
COLLISION_SPHERE_PATH_LEFT: Path = _DIR / "robots/collision_spheres/wuji_hand_2_2_left/collision_spheres.yaml"
CONTACT_POINTS_PATH_RIGHT: Path = _DIR / "robots/contact_points/wuji_hand_2_2_right/contact_points.json"
CONTACT_POINTS_PATH_LEFT: Path = _DIR / "robots/contact_points/wuji_hand_2_2_left/contact_points.json"
SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/wuji_hand_2_2_right/ignore.sphere.yml"
SPHERE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/wuji_hand_2_2_left/ignore.sphere.yml"
CAPSULE_SELF_COLLISION_IGNORE_PATH_RIGHT: Path = _DIR / "robots/self_collision/wuji_hand_2_2_right/ignore.capsule.yml"
CAPSULE_SELF_COLLISION_IGNORE_PATH_LEFT: Path = _DIR / "robots/self_collision/wuji_hand_2_2_left/ignore.capsule.yml"
MOUNT_LINK_NAME_RIGHT: str = "r_mount"
MOUNT_LINK_NAME_LEFT: str = "l_mount"
EE_COORD_SPEC_RIGHT = hand_axes.WUJI_HAND_2_2_RIGHT
EE_COORD_SPEC_LEFT = hand_axes.WUJI_HAND_2_2_LEFT
MOUNT_COORD_SPEC_RIGHT = EE_COORD_SPEC_RIGHT.mount_spec
MOUNT_COORD_SPEC_LEFT = EE_COORD_SPEC_LEFT.mount_spec
REST_Q_RIGHT: Dict[str, float] = dict.fromkeys(
    ["r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip"]
    + [
        f"r_{finger}_{joint}"
        for finger in ("index_finger", "middle_finger", "ring_finger", "pinky")
        for joint in ("mcp_flex", "mcp_abd", "pip", "dip")
    ],
    0.0,
)
REST_Q_LEFT: Dict[str, float] = {"l_" + name[2:]: value for name, value in REST_Q_RIGHT.items()}

# --- the dex tasks' hand: its MJCF, root body, palm axes there, and per finger its tip and knuckle joints ---
_DEX = {
    f: f"r_{f}" if f in ("thumb", "pinky") else f"r_{f}_finger" for f in ("thumb", "index", "middle", "ring", "pinky")
}
DEX_MJCF_RIGHT: Path = MJCF_PATH_RIGHT
PHYSICS_MJCF_RIGHT: Path = MJCF_PATH_RIGHT.with_name("wuji_hand_2_2_right_physics.xml")
PHYSICS_MJCF_LEFT: Path = MJCF_PATH_LEFT.with_name("wuji_hand_2_2_left_physics.xml")
DEX_ROOT_RIGHT = "r_mount"
DEX_PALM_RIGHT = EE_COORD_SPEC_RIGHT
DEX_TIPS_RIGHT: Dict[str, Tuple[str, Tuple[float, float, float]]] = {
    f: (f"{p}_distal", (0.0, 0.0, -0.0299 if f == "thumb" else -0.0246)) for f, p in _DEX.items()
}
"""Each finger's tip: its distal body and the pad's centre in that body's frame, m."""
DEX_FLEX_RIGHT = {f: f"{p}_cmc_flex" if f == "thumb" else f"{p}_mcp_flex" for f, p in _DEX.items()}
"""Each finger's knuckle flexion joint (the thumb's: its base flexion)."""
DEX_ABD_RIGHT = {f: f"{p}_cmc_abd" if f == "thumb" else f"{p}_mcp_abd" for f, p in _DEX.items()}
"""Each finger's knuckle abduction joint, where it has one."""
