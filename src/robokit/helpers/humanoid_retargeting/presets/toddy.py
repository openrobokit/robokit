"""ToddlerBot 2xc presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import toddlerbot_2xc
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's ToddlerBot 2xc link; offsets and scales follow from both T-poses when a retargeter loads
TODDY_LINKS = {
    "pelvis": "pelvis_link",
    "spine3": "torso",
    "left_hip": "left_hip_yaw_link",
    "left_knee": "left_knee_link",
    "left_ankle": "left_ankle_roll_link",
    "left_shoulder": "left_shoulder_yaw_link",
    "left_elbow": "left_elbow_roll_link",
    "left_wrist": "left_hand",
    "right_hip": "right_hip_yaw_link",
    "right_knee": "right_knee_link",
    "right_ankle": "right_ankle_roll_link",
    "right_shoulder": "right_shoulder_yaw_link",
    "right_elbow": "right_elbow_roll_link",
    "right_wrist": "right_hand",
}

toddy_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(toddlerbot_2xc.URDF_PATH),
    collision_spheres_path=toddlerbot_2xc.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=toddlerbot_2xc.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=TODDY_LINKS,
)
toddy_soma = dataclasses.replace(toddy_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
toddy_lafan1 = dataclasses.replace(toddy_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
toddy_smplx_sc = copy.deepcopy(toddy_smplx)
toddy_smplx_sc.term("self_collision").weight = 300.0
toddy_soma_sc = copy.deepcopy(toddy_soma)
toddy_soma_sc.term("self_collision").weight = 300.0
toddy_lafan1_sc = copy.deepcopy(toddy_lafan1)
toddy_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "TODDY_LINKS",
    "toddy_lafan1",
    "toddy_lafan1_sc",
    "toddy_smplx",
    "toddy_smplx_sc",
    "toddy_soma",
    "toddy_soma_sc",
]
