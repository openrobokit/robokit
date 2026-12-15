"""AgiBot A3 presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import agibot_a3
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's AgiBot A3 link; offsets and scales follow from both T-poses when a retargeter loads
A3_LINKS = {
    "pelvis": "pelvis_link",
    "spine3": "torso_Link",
    "left_hip": "left_hip_yaw_Link",
    "left_knee": "left_knee_Link",
    "left_ankle": "left_ankle_roll_Link",
    "left_shoulder": "left_shoulder_yaw_Link",
    "left_elbow": "left_elbow_Link",
    "left_wrist": "left_wrist_yaw_Link",
    "right_hip": "right_hip_yaw_Link",
    "right_knee": "right_knee_Link",
    "right_ankle": "right_ankle_roll_Link",
    "right_shoulder": "right_shoulder_yaw_Link",
    "right_elbow": "right_elbow_Link",
    "right_wrist": "right_wrist_yaw_Link",
}

a3_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(agibot_a3.URDF_PATH), links=A3_LINKS)
a3_soma = dataclasses.replace(a3_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "A3_LINKS",
    "a3_smplx",
    "a3_soma",
]
