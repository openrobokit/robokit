"""Berkeley Humanoid Lite presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import berkeley_humanoid_lite
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's Berkeley Humanoid Lite link; offsets and scales follow from both T-poses when a retargeter loads
BHL_LINKS = {
    "pelvis": "imu_2",
    "left_hip": "leg_left_hip_pitch",
    "left_knee": "leg_left_knee_pitch",
    "left_ankle": "leg_left_ankle_roll",
    "left_shoulder": "arm_left_shoulder_yaw",
    "left_elbow": "arm_left_elbow_pitch",
    "left_wrist": "arm_left_hand_link",
    "right_hip": "leg_right_hip_pitch",
    "right_knee": "leg_right_knee_pitch",
    "right_ankle": "leg_right_ankle_roll",
    "right_shoulder": "arm_right_shoulder_yaw",
    "right_elbow": "arm_right_elbow_pitch",
    "right_wrist": "arm_right_hand_link",
}

bhl_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(berkeley_humanoid_lite.URDF_PATH),
    collision_spheres_path=berkeley_humanoid_lite.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=berkeley_humanoid_lite.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=BHL_LINKS,
)
bhl_soma = dataclasses.replace(bhl_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
bhl_lafan1 = dataclasses.replace(bhl_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
bhl_smplx_sc = copy.deepcopy(bhl_smplx)
bhl_smplx_sc.term("self_collision").weight = 300.0
bhl_soma_sc = copy.deepcopy(bhl_soma)
bhl_soma_sc.term("self_collision").weight = 300.0
bhl_lafan1_sc = copy.deepcopy(bhl_lafan1)
bhl_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "BHL_LINKS",
    "bhl_lafan1",
    "bhl_lafan1_sc",
    "bhl_smplx",
    "bhl_smplx_sc",
    "bhl_soma",
    "bhl_soma_sc",
]
