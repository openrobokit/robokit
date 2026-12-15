"""HighTorque Hi presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import hightorque_hi
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's HighTorque Hi link; offsets and scales follow from both T-poses when a retargeter loads
HI_LINKS = {
    "pelvis": "base_link",
    "spine3": "waist_yaw_link",
    "left_hip": "l_hip_thigh_link",
    "left_knee": "l_hip_calf_link",
    "left_ankle": "l_ankle_roll_link",
    "left_shoulder": "l_upper_arm_link",
    "left_elbow": "l_elbow_link",
    "left_wrist": "l_wrist_link",
    "right_hip": "r_hip_thigh_link",
    "right_knee": "r_hip_calf_link",
    "right_ankle": "r_ankle_roll_link",
    "right_shoulder": "r_upper_arm_link",
    "right_elbow": "r_elbow_link",
    "right_wrist": "r_wrist_link",
}

hi_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(hightorque_hi.URDF_PATH), links=HI_LINKS)
hi_soma = dataclasses.replace(hi_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "HI_LINKS",
    "hi_smplx",
    "hi_soma",
]
