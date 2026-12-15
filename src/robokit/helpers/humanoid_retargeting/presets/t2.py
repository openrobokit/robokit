"""Booster T2 presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import booster_t2
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Booster T2 link; offsets and scales follow from both T-poses when a retargeter loads
T2_LINKS = {
    "pelvis": "waist_yaw_link",
    "spine3": "trunk",
    "left_hip": "left_hip_yaw_link",
    "left_knee": "left_knee_pitch_link",
    "left_ankle": "left_ankle_roll_link",
    "left_shoulder": "left_elbow_pitch_link",
    "left_elbow": "left_elbow_yaw_link",
    "left_wrist": "left_wrist_roll_link",
    "right_hip": "right_hip_yaw_link",
    "right_knee": "right_knee_pitch_link",
    "right_ankle": "right_ankle_roll_link",
    "right_shoulder": "right_elbow_pitch_link",
    "right_elbow": "right_elbow_yaw_link",
    "right_wrist": "right_wrist_roll_link",
}

t2_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(booster_t2.URDF_PATH), links=T2_LINKS)
t2_soma = dataclasses.replace(t2_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "T2_LINKS",
    "t2_smplx",
    "t2_soma",
]
