"""Unitree H2 presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import unitree_h2
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Unitree H2 link; offsets and scales follow from both T-poses when a retargeter loads
H2_LINKS = {
    "pelvis": "pelvis",
    "spine3": "torso_link",
    "left_hip": "left_hip_yaw_link",
    "left_knee": "left_knee_link",
    "left_ankle": "left_ankle_roll_link",
    "left_shoulder": "left_shoulder_yaw_link",
    "left_elbow": "left_elbow_link",
    "left_wrist": "left_wrist_yaw_link",
    "right_hip": "right_hip_yaw_link",
    "right_knee": "right_knee_link",
    "right_ankle": "right_ankle_roll_link",
    "right_shoulder": "right_shoulder_yaw_link",
    "right_elbow": "right_elbow_link",
    "right_wrist": "right_wrist_yaw_link",
}

h2_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(unitree_h2.URDF_PATH), links=H2_LINKS)
h2_soma = dataclasses.replace(h2_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "H2_LINKS",
    "h2_smplx",
    "h2_soma",
]
