"""Fourier N1 presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import fourier_n1
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Fourier N1 link; offsets and scales follow from both T-poses when a retargeter loads
N1_LINKS = {
    "pelvis": "base_link",
    "spine3": "torso_link",
    "left_hip": "left_thigh_yaw_link",
    "left_knee": "left_shank_pitch_link",
    "left_ankle": "left_foot_pitch_link",
    "left_shoulder": "left_upper_arm_yaw_link",
    "left_elbow": "left_lower_arm_pitch_link",
    "left_wrist": "left_end_effector_link",
    "right_hip": "right_thigh_yaw_link",
    "right_knee": "right_shank_pitch_link",
    "right_ankle": "right_foot_pitch_link",
    "right_shoulder": "right_upper_arm_yaw_link",
    "right_elbow": "right_lower_arm_pitch_link",
    "right_wrist": "right_end_effector_link",
}

n1_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(fourier_n1.URDF_PATH), links=N1_LINKS)
n1_soma = dataclasses.replace(n1_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "N1_LINKS",
    "n1_smplx",
    "n1_soma",
]
