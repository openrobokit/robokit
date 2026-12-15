"""Tienkung Lite presets: whole clips from SMPL-X or SOMA humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import tienkung_lite
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Tienkung Lite link; offsets and scales follow from both T-poses when a retargeter loads
TIENKUNG_LITE_LINKS = {
    "pelvis": "pelvis",
    "spine3": "waist_link",
    "left_hip": "hip_pitch_l_link",
    "left_knee": "knee_pitch_l_link",
    "left_ankle": "ankle_roll_l_link",
    "left_shoulder": "shoulder_yaw_l_link",
    "left_elbow": "elbow_l_link",
    "left_wrist": "left_hand_link",
    "right_hip": "hip_pitch_r_link",
    "right_knee": "knee_pitch_r_link",
    "right_ankle": "ankle_roll_r_link",
    "right_shoulder": "shoulder_yaw_r_link",
    "right_elbow": "elbow_r_link",
    "right_wrist": "right_hand_link",
}

tienkung_lite_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(tienkung_lite.URDF_HANDS_PATH),
    collision_spheres_path=tienkung_lite.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=tienkung_lite.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=TIENKUNG_LITE_LINKS,
)
tienkung_lite_soma = dataclasses.replace(tienkung_lite_smplx, skeleton=SOMA_SKELETON)

# self-collision weighted while stepping
tienkung_lite_smplx_sc = copy.deepcopy(tienkung_lite_smplx)
tienkung_lite_smplx_sc.term("self_collision").weight = 300.0
tienkung_lite_soma_sc = copy.deepcopy(tienkung_lite_soma)
tienkung_lite_soma_sc.term("self_collision").weight = 300.0


__all__ = [
    "TIENKUNG_LITE_LINKS",
    "tienkung_lite_smplx",
    "tienkung_lite_smplx_sc",
    "tienkung_lite_soma",
    "tienkung_lite_soma_sc",
]
