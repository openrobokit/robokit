"""EngineAI PM01 presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import engineai_pm01
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's EngineAI PM01 link; offsets and scales follow from both T-poses when a retargeter loads
PM01_LINKS = {
    "pelvis": "LINK_BASE",
    "spine3": "LINK_TORSO_YAW",
    "left_hip": "LINK_HIP_YAW_L",
    "left_knee": "LINK_KNEE_PITCH_L",
    "left_ankle": "LINK_ANKLE_ROLL_L",
    "left_shoulder": "LINK_SHOULDER_YAW_L",
    "left_elbow": "LINK_ELBOW_PITCH_L",
    "left_wrist": "LINK_ELBOW_END_L",
    "right_hip": "LINK_HIP_YAW_R",
    "right_knee": "LINK_KNEE_PITCH_R",
    "right_ankle": "LINK_ANKLE_ROLL_R",
    "right_shoulder": "LINK_SHOULDER_YAW_R",
    "right_elbow": "LINK_ELBOW_PITCH_R",
    "right_wrist": "LINK_ELBOW_END_R",
}

pm01_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(engineai_pm01.URDF_PATH),
    collision_spheres_path=engineai_pm01.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=engineai_pm01.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=PM01_LINKS,
)
pm01_soma = dataclasses.replace(pm01_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
pm01_lafan1 = dataclasses.replace(pm01_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
pm01_smplx_sc = copy.deepcopy(pm01_smplx)
pm01_smplx_sc.term("self_collision").weight = 300.0
pm01_soma_sc = copy.deepcopy(pm01_soma)
pm01_soma_sc.term("self_collision").weight = 300.0
pm01_lafan1_sc = copy.deepcopy(pm01_lafan1)
pm01_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "PM01_LINKS",
    "pm01_lafan1",
    "pm01_lafan1_sc",
    "pm01_smplx",
    "pm01_smplx_sc",
    "pm01_soma",
    "pm01_soma_sc",
]
