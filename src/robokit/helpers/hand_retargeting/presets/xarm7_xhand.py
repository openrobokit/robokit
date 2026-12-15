"""xArm7 with XHand retargeting presets."""

from dataclasses import replace

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.hand_retargeting.config import (
    HandContext,
    HandRetargeterOnlineConfig,
    HandTrajectoryConfig,
)
from robokit.helpers.hand_retargeting.presets._common import (
    FIVE_FINGERTIPS,
    FIVE_ROOT_JOINT_PAIRS,
    FIVE_ROOT_TIP_PAIRS,
    FIVE_TIP_PAIRS,
    XARM7_INIT_Q,
    contact_config,
    correspondences,
    kinematics_config,
    object_collision_config,
    offline_config,
    refine_config,
)
from robokit.helpers.hand_retargeting.presets.xhand import (
    _DIRECTION_PAIRS,
    _LINKS,
    _VECTOR_LINKS,
)
from robokit.helpers.hand_retargeting.presets.xhand import (
    spec as _XHAND_SPEC,
)


ctx = HandContext  # the values the retargeters give their templates
_HAND_JOINTS = tuple(
    f"right_hand_{name}"
    for name in (
        "thumb_bend_joint",
        "thumb_rota_joint1",
        "thumb_rota_joint2",
        "index_bend_joint",
        "index_joint1",
        "index_joint2",
        "mid_joint1",
        "mid_joint2",
        "ring_joint1",
        "ring_joint2",
        "pinky_joint1",
        "pinky_joint2",
    )
)


spec = replace(
    _XHAND_SPEC,
    floating_base=False,
    init_q_by_name=dict(XARM7_INIT_Q),
    rest_q_by_name=dict(XARM7_INIT_Q),
)
online = HandRetargeterOnlineConfig(
    terms=[
        FrameVectorCost(
            targets=ctx.POINTS,
            target_names=ctx.TARGET_NAMES,
            target_links=ctx.TARGET_LINK_NAMES,
            weight=dict.fromkeys(FIVE_FINGERTIPS, 3.0),
            weight_mode="normalized",
            huber_delta=0.05,
            name="positions",
        ),
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight={
                **correspondences(_VECTOR_LINKS, FIVE_ROOT_TIP_PAIRS + FIVE_ROOT_JOINT_PAIRS, 0.05),
                **correspondences(_VECTOR_LINKS, FIVE_TIP_PAIRS, 0.1),
            },
            weight_mode="cost",
            huber_on_norm=True,
            huber_delta=0.02,
            soft_gate_start_distance=0.04032,
            soft_gate_full_distance=0.01008,
            name="vectors",
        ),
        FrameVectorCost(
            targets=ctx.DIRECTIONS,
            target_names=ctx.TARGET_NAMES,
            weight=correspondences(_LINKS, _DIRECTION_PAIRS),
            weight_mode="normalized",
            direction_only=True,
            name="directions",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.02, name="smoothness"),
        ConfigurationCost(rest_q=ctx.REST_Q, weight=0.005, name="rest"),
        PositionLimit(weight=1.0, name="position_limit"),
    ],
    output_ema_alpha=0.8,
)
trajectory = HandTrajectoryConfig()
trajectory.term("positions").weight = 32.0
trajectory.solver = replace(trajectory.solver, max_iter=35)  # a batch's slowest captures reach a single one's cost

trajectory_contact = contact_config(trajectory)  # the mapped points plus contacts, through the object
trajectory_contact.term("collision").weight = 0.0
trajectory_refine = refine_config(  # the hand's joints alone pressed onto contacts, clear of the object
    replace(
        trajectory,
        optimize_base=False,
        active_joint_names=_HAND_JOINTS,
        locked_prefix_frames=2,
    )
)
trajectory_refine.term("contact").weight = 300.0
trajectory_refine.term("contact").contact_margin = 0.0
trajectory_refine.term("anchor").dense_term.weight = 10.0
trajectory_refine.term("acceleration").weight = 20.0
trajectory_refine.term("collision").weight = 100.0
trajectory_refine.term("collision").margin = 0.0

offline = offline_config(spec, online)


offline_kinematics = kinematics_config(offline)
offline_object_collision = object_collision_config(offline)


__all__ = [
    "offline",
    "offline_kinematics",
    "offline_object_collision",
    "online",
    "spec",
    "trajectory",
    "trajectory_contact",
    "trajectory_refine",
]
