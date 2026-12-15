"""Human source skeletons: each one's joint for every SMPL-X body part a robot can track, and its T-pose."""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class HumanSkeleton:
    """A human motion source's skeleton, read raw: its joints by body part, and their orientations in a T-pose."""

    joints: Dict[str, str]
    """Its joint per SMPL-X body part (`pelvis`, `spine3`, `left_hip`, ..., `right_shoulder`), as its clips name it."""
    q_wxyz_world_joint: Dict[str, Tuple[float, float, float, float]]
    """Each part's joint orientation in a T-pose facing +x, z up: a link's rotation offset is from it."""
    t_world_joint: Dict[str, Tuple[float, float, float]]
    """Each part's joint position in that T-pose (m, the pelvis at the origin): the robot is posed alike."""
    flex: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            f"{s}_{j}": (1.0 if j == "elbow" else -1.0, 0.0, 0.0) for s in ("left", "right") for j in ("knee", "elbow")
        }
    )
    """The way a part's segment moves as its joint bends in that T-pose (knees back, elbows forward)."""


_LIMBS = ("hip", "knee", "ankle", "elbow", "wrist", "shoulder")
_PARTS = ("pelvis", "spine3", *(f"{side}_{part}" for side in ("left", "right") for part in _LIMBS))

# SMPL-X: joint frames the body's (x left, y up, z forward), knees and elbows on their hinges; joints at its zero pose
SMPLX_SKELETON = HumanSkeleton(
    joints={part: part for part in _PARTS},
    q_wxyz_world_joint={
        **dict.fromkeys(_PARTS, (0.5, 0.5, 0.5, 0.5)),
        "left_knee": (0.5402, 0.5126, 0.4855, 0.4579),
        "right_knee": (0.4579, 0.4855, 0.5126, 0.5402),
        "left_elbow": (0.4159, 0.5735, 0.5608, 0.4285),
        "right_elbow": (0.4285, 0.5608, 0.5735, 0.4159),
    },
    t_world_joint={
        "pelvis": (0.0000, 0.0000, 0.0000),
        "spine3": (-0.0051, -0.0046, 0.2940),
        "left_hip": (-0.0260, 0.0582, -0.0928),
        "left_knee": (-0.0354, 0.1129, -0.4715),
        "left_ankle": (-0.0673, 0.0694, -0.8746),
        "left_elbow": (-0.0703, 0.4151, 0.3645),
        "left_wrist": (-0.0727, 0.6671, 0.3877),
        "left_shoulder": (-0.0278, 0.1610, 0.4367),
        "right_hip": (-0.0213, -0.0633, -0.1039),
        "right_knee": (-0.0381, -0.1075, -0.4663),
        "right_ankle": (-0.0583, -0.0921, -0.8770),
        "right_elbow": (-0.0576, -0.4261, 0.3953),
        "right_wrist": (-0.0730, -0.6753, 0.3908),
        "right_shoulder": (-0.0312, -0.1549, 0.4318),
    },
)

# NVIDIA SOMA's 77-joint skeleton (BONES-SEED's BVHs); its T-pose is its base rig's (soma_base_skel_minimal.bvh)
SOMA_SKELETON = HumanSkeleton(
    joints={
        "pelvis": "Hips",
        "spine3": "Chest",
        "left_hip": "LeftLeg",
        "left_knee": "LeftShin",
        "left_ankle": "LeftFoot",
        "left_elbow": "LeftForeArm",
        "left_wrist": "LeftHand",
        "right_hip": "RightLeg",
        "right_knee": "RightShin",
        "right_ankle": "RightFoot",
        "right_elbow": "RightForeArm",
        "right_wrist": "RightHand",
        "left_shoulder": "LeftArm",
        "right_shoulder": "RightArm",
    },
    q_wxyz_world_joint={
        "pelvis": (-0.5055, 0.5040, 0.4945, 0.4960),
        "spine3": (-0.4911, 0.5125, 0.4900, 0.5060),
        "left_hip": (-0.5, 0.5, -0.5, -0.5),
        "left_knee": (-0.5, 0.5, -0.5, -0.5),
        "left_ankle": (-0.6881, 0.7012, -0.1307, -0.1332),
        "left_elbow": (0.0, 0.7071, 0.7071, 0.0),
        "left_wrist": (-0.0545, 0.7139, 0.6970, -0.0392),
        "right_hip": (-0.5, 0.5, 0.5, 0.5),
        "right_knee": (-0.5, 0.5, 0.5, 0.5),
        "right_ankle": (-0.1307, 0.1332, 0.6881, 0.7012),
        "right_elbow": (-0.7071, 0.0, 0.0, -0.7071),
        "right_wrist": (-0.6970, -0.0392, -0.0545, -0.7139),
        "left_shoulder": (0.0000, -0.7076, -0.7066, 0.0000),
        "right_shoulder": (0.7076, 0.0000, 0.0000, 0.7066),
    },
    t_world_joint={
        "pelvis": (0.0000, 0.0000, 0.0000),
        "spine3": (-0.0097, 0.0002, 0.1962),
        "left_hip": (0.0242, 0.1007, -0.0846),
        "left_knee": (0.0242, 0.1007, -0.5169),
        "left_ankle": (0.0242, 0.1007, -0.9399),
        "left_elbow": (-0.0117, 0.4516, 0.4279),
        "left_wrist": (-0.0113, 0.7225, 0.4279),
        "left_shoulder": (-0.0121, 0.1642, 0.4279),
        "right_hip": (0.0242, -0.1003, -0.0838),
        "right_knee": (0.0242, -0.1003, -0.5175),
        "right_ankle": (0.0242, -0.1003, -0.9401),
        "right_elbow": (-0.0136, -0.4514, 0.4275),
        "right_wrist": (-0.0139, -0.7227, 0.4275),
        "right_shoulder": (-0.0131, -0.1640, 0.4275),
    },
)

# Ubisoft's LAFAN1 BVH skeleton; its T-pose is the mean of its 77 clips' first frames, each turned to face +x
LAFAN1_SKELETON = HumanSkeleton(
    joints={
        "pelvis": "Hips",
        "spine3": "Spine2",
        "left_hip": "LeftUpLeg",
        "left_knee": "LeftLeg",
        "left_ankle": "LeftFoot",
        "left_elbow": "LeftForeArm",
        "left_wrist": "LeftHand",
        "right_hip": "RightUpLeg",
        "right_knee": "RightLeg",
        "right_ankle": "RightFoot",
        "right_elbow": "RightForeArm",
        "right_wrist": "RightHand",
        "left_shoulder": "LeftArm",
        "right_shoulder": "RightArm",
    },
    q_wxyz_world_joint={
        "pelvis": (-0.4890, 0.4863, 0.5106, 0.5135),
        "spine3": (-0.5355, 0.5344, 0.4624, 0.4624),
        "left_hip": (0.5174, 0.5028, 0.5213, -0.4557),
        "left_knee": (0.4791, 0.4127, 0.5912, -0.5007),
        "left_ankle": (0.7023, 0.6812, 0.1995, -0.0542),
        "left_elbow": (0.8007, 0.0348, -0.1314, 0.5834),
        "left_wrist": (0.7260, 0.1125, -0.0813, 0.6735),
        "right_hip": (-0.5093, -0.5134, -0.4718, 0.5045),
        "right_knee": (-0.4064, -0.4712, -0.5031, 0.5997),
        "right_ankle": (-0.6758, -0.7067, -0.0340, 0.2066),
        "right_elbow": (-0.0078, -0.8031, 0.5814, -0.1306),
        "right_wrist": (-0.0713, -0.7378, 0.6623, -0.1092),
        "left_shoulder": (0.6886, -0.0535, -0.0032, 0.7231),
        "right_shoulder": (0.0842, -0.6815, 0.7269, 0.0005),
    },
    t_world_joint={
        "pelvis": (0.0000, 0.0000, 0.0000),
        "spine3": (-0.0086, -0.0013, 0.3156),
        "left_hip": (0.0185, 0.1054, 0.0025),
        "left_knee": (0.0358, 0.1301, -0.4293),
        "left_ankle": (-0.0486, 0.1330, -0.8436),
        "left_elbow": (-0.0198, 0.4930, 0.4921),
        "left_wrist": (0.0487, 0.7201, 0.5560),
        "left_shoulder": (-0.0065, 0.1704, 0.5171),
        "right_hip": (0.0185, -0.1055, 0.0013),
        "right_knee": (0.0379, -0.1190, -0.4315),
        "right_ankle": (-0.0571, -0.1245, -0.8434),
        "right_elbow": (-0.0172, -0.4959, 0.4735),
        "right_wrist": (0.0536, -0.7264, 0.5303),
        "right_shoulder": (-0.0010, -0.1738, 0.5137),
    },
)


__all__ = ["LAFAN1_SKELETON", "SMPLX_SKELETON", "SOMA_SKELETON", "HumanSkeleton"]
