"""Unitree H1 presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import unitree_h1
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's Unitree H1 link; offsets and scales follow from both T-poses when a retargeter loads
H1_LINKS = {
    "pelvis": "pelvis",
    "spine3": "torso_link",
    "left_hip": "left_hip_pitch_link",
    "left_knee": "left_knee_link",
    "left_ankle": "left_ankle_link",
    "left_shoulder": "left_shoulder_yaw_link",
    "left_elbow": "left_elbow_link",
    "left_wrist": "left_hand_link",
    "right_hip": "right_hip_pitch_link",
    "right_knee": "right_knee_link",
    "right_ankle": "right_ankle_link",
    "right_shoulder": "right_shoulder_yaw_link",
    "right_elbow": "right_elbow_link",
    "right_wrist": "right_hand_link",
}

h1_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(unitree_h1.URDF_HANDS_PATH),
    collision_spheres_path=unitree_h1.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=unitree_h1.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=H1_LINKS,
)
h1_soma = dataclasses.replace(h1_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
h1_lafan1 = dataclasses.replace(h1_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
h1_smplx_sc = copy.deepcopy(h1_smplx)
h1_smplx_sc.term("self_collision").weight = 300.0
h1_soma_sc = copy.deepcopy(h1_soma)
h1_soma_sc.term("self_collision").weight = 300.0
h1_lafan1_sc = copy.deepcopy(h1_lafan1)
h1_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "H1_LINKS",
    "h1_lafan1",
    "h1_lafan1_sc",
    "h1_smplx",
    "h1_smplx_sc",
    "h1_soma",
    "h1_soma_sc",
]
