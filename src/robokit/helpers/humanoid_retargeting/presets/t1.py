"""Booster T1 presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import booster_t1
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's Booster T1 link; offsets and scales follow from both T-poses when a retargeter loads
T1_LINKS = {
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

t1_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(booster_t1.URDF_PATH),
    collision_spheres_path=booster_t1.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=booster_t1.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=T1_LINKS,
)
t1_soma = dataclasses.replace(t1_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
t1_lafan1 = dataclasses.replace(t1_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
t1_smplx_sc = copy.deepcopy(t1_smplx)
t1_smplx_sc.term("self_collision").weight = 300.0
t1_soma_sc = copy.deepcopy(t1_soma)
t1_soma_sc.term("self_collision").weight = 300.0
t1_lafan1_sc = copy.deepcopy(t1_lafan1)
t1_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "T1_LINKS",
    "t1_lafan1",
    "t1_lafan1_sc",
    "t1_smplx",
    "t1_smplx_sc",
    "t1_soma",
    "t1_soma_sc",
]
