"""xArm7 with Ability Hand offline retargeting presets."""

from copy import deepcopy
from dataclasses import replace

from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.helpers.hand_retargeting.config import (
    HandContext,
    HandSpec,
    HandTrajectoryConfig,
)
from robokit.helpers.hand_retargeting.presets import ability
from robokit.helpers.hand_retargeting.presets._common import (
    FIVE_FINGERTIPS,
    TARGET_CHAINS,
    TARGET_NAMES,
    XARM7_INIT_Q,
    kinematics_config,
    object_collision_config,
    offline_config,
)


_LINKS = {
    "wrist": "base",
    "thumb_tip": "thumb_tip",
    "index_tip": "index_tip",
    "middle_tip": "middle_tip",
    "ring_tip": "ring_tip",
    "pinky_tip": "pinky_tip",
}


spec = HandSpec(
    floating_base=False,
    target_names=TARGET_NAMES,
    target_link_names=_LINKS,
    target_chains=TARGET_CHAINS,
    root_target_name="wrist",
    contact_target_names=FIVE_FINGERTIPS,
    root_link_coord_spec=ability.spec.root_link_coord_spec,
    init_q_by_name=dict(XARM7_INIT_Q),
)
trajectory = HandTrajectoryConfig(target_scale=0.99)
trajectory.term("positions").weight = 24.0


spec_no_mimic = spec
trajectory_no_mimic = HandTrajectoryConfig(target_scale=0.99)
trajectory_no_mimic.term("positions").weight = 26.0

online = replace(  # Ability's online tuning plus fingertip positions
    ability.online,
    terms=[
        FrameVectorCost(
            targets=HandContext.POINTS,
            target_names=HandContext.TARGET_NAMES,
            target_links=HandContext.TARGET_LINK_NAMES,
            weight=dict.fromkeys(FIVE_FINGERTIPS, 3.0),
            weight_mode="normalized",
            huber_delta=0.05,
            name="positions",
        ),
        *deepcopy(ability.online.terms),
    ],
)

offline = offline_config(spec, online)


offline_kinematics = kinematics_config(offline)
offline_object_collision = object_collision_config(offline)


__all__ = [
    "offline",
    "offline_kinematics",
    "offline_object_collision",
    "online",
    "spec",
    "spec_no_mimic",
    "trajectory",
    "trajectory_no_mimic",
]
