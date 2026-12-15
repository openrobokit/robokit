"""Apptronik Apollo presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import apptronik_apollo
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Apptronik Apollo link; offsets and scales follow from both T-poses when a retargeter loads
APOLLO_LINKS = {
    "pelvis": "base_link",
    "spine3": "torso_link",
    "left_hip": "l_hip_fe_link",
    "left_knee": "l_knee_fe_link",
    "left_ankle": "l_foot_link",
    "left_shoulder": "l_shoulder_fe_link",
    "left_elbow": "l_elbow_fe_link",
    "left_wrist": "l_wrist_pitch_link",
    "right_hip": "r_hip_fe_link",
    "right_knee": "r_knee_fe_link",
    "right_ankle": "r_foot_link",
    "right_shoulder": "r_shoulder_fe_link",
    "right_elbow": "r_elbow_fe_link",
    "right_wrist": "r_wrist_pitch_link",
}

apollo_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(apptronik_apollo.MJCF_PATH), links=APOLLO_LINKS)
apollo_soma = dataclasses.replace(apollo_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "APOLLO_LINKS",
    "apollo_smplx",
    "apollo_soma",
]
