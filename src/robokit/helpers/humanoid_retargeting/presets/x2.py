"""AgiBot X2 Ultra presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import agibot_x2
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's AgiBot X2 Ultra link; offsets and scales follow from both T-poses when a retargeter loads
X2_LINKS = {
    "pelvis": "pelvis",
    "spine3": "torso_link",
    "left_hip": "left_hip_yaw_link",
    "left_knee": "left_knee_link",
    "left_ankle": "left_ankle_roll_link",
    "left_shoulder": "left_shoulder_yaw_link",
    "left_elbow": "left_elbow_link",
    "left_wrist": "left_wrist_roll_link",
    "right_hip": "right_hip_yaw_link",
    "right_knee": "right_knee_link",
    "right_ankle": "right_ankle_roll_link",
    "right_shoulder": "right_shoulder_yaw_link",
    "right_elbow": "right_elbow_link",
    "right_wrist": "right_wrist_roll_link",
}

x2_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(agibot_x2.URDF_PATH), links=X2_LINKS)
x2_soma = dataclasses.replace(x2_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "X2_LINKS",
    "x2_smplx",
    "x2_soma",
]
