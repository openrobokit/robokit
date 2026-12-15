"""Leju Kuavo S45 presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import kuavo_s45
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's Leju Kuavo S45 link; offsets and scales follow from both T-poses when a retargeter loads
KUAVO_LINKS = {
    "pelvis": "base_link",
    "left_hip": "leg_l3_link",
    "left_knee": "leg_l4_link",
    "left_ankle": "leg_l6_link",
    "left_shoulder": "zarm_l3_link",
    "left_elbow": "zarm_l4_link",
    "left_wrist": "zarm_l7_link",
    "right_hip": "leg_r3_link",
    "right_knee": "leg_r4_link",
    "right_ankle": "leg_r6_link",
    "right_shoulder": "zarm_r3_link",
    "right_elbow": "zarm_r4_link",
    "right_wrist": "zarm_r7_link",
}

kuavo_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(kuavo_s45.MJCF_PATH), links=KUAVO_LINKS)
kuavo_soma = dataclasses.replace(kuavo_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "KUAVO_LINKS",
    "kuavo_smplx",
    "kuavo_soma",
]
