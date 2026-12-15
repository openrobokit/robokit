"""PND Adam Lite presets: whole clips from SMPL-X, SOMA or LAFAN1 humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import pnd_adam_lite
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import LAFAN1_SKELETON, SOMA_SKELETON


# each body part's PND Adam Lite link; offsets and scales follow from both T-poses when a retargeter loads
ADAM_LITE_LINKS = {
    "pelvis": "pelvis",
    "spine3": "torso",
    "left_hip": "thighLeft",
    "left_knee": "shinLeft",
    "left_ankle": "toeLeft",
    "left_shoulder": "shoulderYawLeft",
    "left_elbow": "elbowLeft",
    "left_wrist": "wristYawLeft",
    "right_hip": "thighRight",
    "right_knee": "shinRight",
    "right_ankle": "toeRight",
    "right_shoulder": "shoulderYawRight",
    "right_elbow": "elbowRight",
    "right_wrist": "wristYawRight",
}

adam_lite_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(pnd_adam_lite.URDF_PATH),
    collision_spheres_path=pnd_adam_lite.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=pnd_adam_lite.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=ADAM_LITE_LINKS,
)
adam_lite_soma = dataclasses.replace(adam_lite_smplx, skeleton=SOMA_SKELETON)
# LAFAN1: its actor's height and its base lifted to the floor, as the G1's; untuned
adam_lite_lafan1 = dataclasses.replace(adam_lite_smplx, skeleton=LAFAN1_SKELETON, human_height_assumption=1.91)

# self-collision weighted while stepping
adam_lite_smplx_sc = copy.deepcopy(adam_lite_smplx)
adam_lite_smplx_sc.term("self_collision").weight = 300.0
adam_lite_soma_sc = copy.deepcopy(adam_lite_soma)
adam_lite_soma_sc.term("self_collision").weight = 300.0
adam_lite_lafan1_sc = copy.deepcopy(adam_lite_lafan1)
adam_lite_lafan1_sc.term("self_collision").weight = 300.0


__all__ = [
    "ADAM_LITE_LINKS",
    "adam_lite_lafan1",
    "adam_lite_lafan1_sc",
    "adam_lite_smplx",
    "adam_lite_smplx_sc",
    "adam_lite_soma",
    "adam_lite_soma_sc",
]
