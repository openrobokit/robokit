"""TienKung 2 Lite presets: whole clips from SMPL-X or SOMA humans; no `_sc`, as it has no collision spheres."""

import dataclasses

from robokit.assets.robots.humanoids import tienkung2_lite
from robokit.helpers.humanoid_retargeting.config import HumanoidRetargeterOfflineConfig
from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON


# each body part's TienKung 2 Lite link; offsets and scales follow from both T-poses when a retargeter loads
TIENKUNG_LINKS = {
    "pelvis": "pelvis",
    "left_hip": "hip_yaw_l_link",
    "left_knee": "knee_pitch_l_link",
    "left_ankle": "ankle_roll_l_link",
    "left_shoulder": "shoulder_yaw_l_link",
    "left_elbow": "elbow_pitch_l_link",
    "left_wrist": "left_hand_link",
    "right_hip": "hip_yaw_r_link",
    "right_knee": "knee_pitch_r_link",
    "right_ankle": "ankle_roll_r_link",
    "right_shoulder": "shoulder_yaw_r_link",
    "right_elbow": "elbow_pitch_r_link",
    "right_wrist": "right_hand_link",
}

tienkung_smplx = HumanoidRetargeterOfflineConfig(urdf_path=str(tienkung2_lite.URDF_HANDS_PATH), links=TIENKUNG_LINKS)
tienkung_soma = dataclasses.replace(tienkung_smplx, skeleton=SOMA_SKELETON)


__all__ = [
    "TIENKUNG_LINKS",
    "tienkung_smplx",
    "tienkung_soma",
]
