"""PAL Talos presets: whole clips from SMPL-X or SOMA humans; `_sc` also clear of itself."""

import copy
import dataclasses

from robokit.assets.robots.humanoids import pal_talos
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's PAL Talos link; offsets and scales follow from both T-poses when a retargeter loads
TALOS_LINKS = {
    "pelvis": "base_link",
    "spine3": "torso_2_link",
    "left_hip": "leg_left_3_link",
    "left_knee": "leg_left_4_link",
    "left_ankle": "leg_left_6_link",
    "left_shoulder": "arm_left_3_link",
    "left_elbow": "arm_left_4_link",
    "left_wrist": "arm_left_7_link",
    "right_hip": "leg_right_3_link",
    "right_knee": "leg_right_4_link",
    "right_ankle": "leg_right_6_link",
    "right_shoulder": "arm_right_3_link",
    "right_elbow": "arm_right_4_link",
    "right_wrist": "arm_right_7_link",
}

talos_smplx = HumanoidRetargeterOfflineConfig(
    urdf_path=str(pal_talos.URDF_PATH),
    collision_spheres_path=pal_talos.COLLISION_SPHERE_FULL_BODY_PATH,
    self_collision_ignore_path=pal_talos.SPHERE_SELF_COLLISION_IGNORE_PATH,
    links=TALOS_LINKS,
)
talos_soma = dataclasses.replace(talos_smplx, skeleton=SOMA_SKELETON)

# self-collision weighted while stepping
talos_smplx_sc = copy.deepcopy(talos_smplx)
talos_smplx_sc.term("self_collision").weight = 300.0
talos_soma_sc = copy.deepcopy(talos_soma)
talos_soma_sc.term("self_collision").weight = 300.0


__all__ = [
    "TALOS_LINKS",
    "talos_smplx",
    "talos_smplx_sc",
    "talos_soma",
    "talos_soma_sc",
]
