"""Fourier GR3 presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import fourier_gr3
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's Fourier GR3 link; offsets and scales follow from both T-poses when a retargeter loads
GR3_LINKS = {
    "pelvis": "base_link",
    "spine3": "torso_link",
    "left_hip": "left_thigh_yaw_link",
    "left_knee": "left_shank_pitch_link",
    "left_ankle": "left_foot_roll_link",
    "left_shoulder": "left_upper_arm_yaw_link",
    "left_elbow": "left_lower_arm_pitch_link",
    "left_wrist": "left_end_effector_link",
    "right_hip": "right_thigh_yaw_link",
    "right_knee": "right_shank_pitch_link",
    "right_ankle": "right_foot_roll_link",
    "right_shoulder": "right_upper_arm_yaw_link",
    "right_elbow": "right_lower_arm_pitch_link",
    "right_wrist": "right_end_effector_link",
}

gr3_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(fourier_gr3.URDF_PATH),
    collision_spheres_path=fourier_gr3.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=fourier_gr3.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=GR3_LINKS,
)
gr3_soma = dataclasses.replace(gr3_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
gr3_lafan1 = dataclasses.replace(gr3_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
gr3_smplx_sc = copy.deepcopy(gr3_smplx)
gr3_smplx_sc.term("self_collision").weight = 300.0
gr3_soma_sc = copy.deepcopy(gr3_soma)
gr3_soma_sc.term("self_collision").weight = 300.0
gr3_lafan1_sc = copy.deepcopy(gr3_lafan1)
gr3_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "GR3_LINKS",
    "gr3_lafan1",
    "gr3_lafan1_sc",
    "gr3_smplx",
    "gr3_smplx_sc",
    "gr3_soma",
    "gr3_soma_sc",
]
