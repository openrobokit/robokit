"""OpenArm 1.0 unimanual and bimanual collision-hull models."""

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Tuple


if TYPE_CHECKING:
    import mujoco  # pyright: ignore[reportMissingImports]


_MODEL_DIR = Path(__file__).with_name("openarm_model")
MJCF_PATH = _MODEL_DIR / "openarm.xml"
BIMANUAL_MJCF_PATH = _MODEL_DIR / "openarm_bimanual.xml"
ARM_JOINT_NAMES = tuple(f"openarm_joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("openarm_finger_joint1", "openarm_finger_joint2")
HAND_LINK_NAME = "openarm_hand"
TCP_LINK_NAME = "openarm_ee_tcp"
FINGER_LINK_NAMES = ("openarm_right_finger", "openarm_left_finger")
HOME: Tuple[float, ...] = (1.57, 0.0, -1.57, 1.57, 0.0, 0.0, 0.0, 0.044, 0.044)
REST_Q: Dict[str, float] = dict(zip((*ARM_JOINT_NAMES, *FINGER_JOINT_NAMES), HOME))


def build_spec(bimanual: bool = False, prefix: str = "") -> "mujoco.MjSpec":
    """Assemble the physical arm model with MuJoCo 3.3.4+ and an optional name prefix.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> model = build_spec(prefix="robot/").compile()
        >>> model.njnt, model.nu, model.body("robot/openarm_ee_tcp").id > 0
        (9, 0, True)
    """
    from robokit.sim import mjcf_scene

    return mjcf_scene.build_robot_spec(BIMANUAL_MJCF_PATH if bimanual else MJCF_PATH, prefix=prefix)
