"""Booster K1 presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import booster_k1
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's Booster K1 link; offsets and scales follow from both T-poses when a retargeter loads
K1_LINKS = {
    "pelvis": "Trunk",
    "spine3": "Head_1",  # turned only: its head's yaw link turns as the trunk but for yaw
    "left_hip": "Left_Hip_Yaw",
    "left_knee": "Left_Shank",
    "left_ankle": "left_foot_link",
    "left_shoulder": "Left_Arm_3",
    "left_elbow": "left_hand_link",
    "left_wrist": "left_hand_end_ball",
    "right_hip": "Right_Hip_Yaw",
    "right_knee": "Right_Shank",
    "right_ankle": "right_foot_link",
    "right_shoulder": "Right_Arm_3",
    "right_elbow": "right_hand_link",
    "right_wrist": "right_hand_end_ball",
}

k1_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(booster_k1.URDF_PATH),
    collision_spheres_path=booster_k1.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=booster_k1.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=K1_LINKS,
)
# no waist: its trunk turns between the human's pelvis and chest, so it leans with the human's upper body
k1_soma = dataclasses.replace(k1_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
k1_lafan1 = dataclasses.replace(k1_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
k1_smplx_sc = copy.deepcopy(k1_smplx)
k1_smplx_sc.term("self_collision").weight = 300.0
k1_soma_sc = copy.deepcopy(k1_soma)
k1_soma_sc.term("self_collision").weight = 300.0
k1_lafan1_sc = copy.deepcopy(k1_lafan1)
k1_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "K1_LINKS",
    "k1_lafan1",
    "k1_lafan1_sc",
    "k1_smplx",
    "k1_smplx_sc",
    "k1_soma",
    "k1_soma_sc",
]
