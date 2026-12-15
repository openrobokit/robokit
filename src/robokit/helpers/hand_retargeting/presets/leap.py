"""LEAP Hand retargeting presets."""

from copy import deepcopy
from dataclasses import replace
from typing import cast

from robokit.assets.robots.end_effectors import hand_axes
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.hand_retargeting.config import (
    HandContext,
    HandRetargeterOnlineConfig,
    HandSpec,
    HandTrajectoryConfig,
    _online_solver,
)
from robokit.helpers.hand_retargeting.presets._common import (
    FOUR_DIRECTION_PAIRS,
    FOUR_FINGERTIPS,
    FOUR_PINCH_PAIRS,
    FOUR_ROOT_TIP_PAIRS,
    FOUR_TIP_PAIRS,
    TARGET_CHAINS,
    TARGET_NAMES,
    correspondences,
    kinematics_config,
    object_collision_config,
    offline_config,
)
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import Stage
from robokit.utils.ee_coord_utils import MANO_LEFT_HAND_COORD_SPEC


ctx = HandContext  # the values the retargeters give their templates


_LINKS = {
    "wrist": "base",
    "thumb_cmc": "thumb_pip",
    "thumb_mcp": "thumb_dip",
    "thumb_ip": "thumb_fingertip",
    "thumb_tip": "thumb_tip_head",
    "index_mcp": "pip",
    "index_pip": "dip",
    "index_dip": "fingertip",
    "index_tip": "index_tip_head",
    "middle_mcp": "pip_2",
    "middle_pip": "dip_2",
    "middle_dip": "fingertip_2",
    "middle_tip": "middle_tip_head",
    "ring_mcp": "pip_3",
    "ring_pip": "dip_3",
    "ring_dip": "fingertip_3",
    "ring_tip": "ring_tip_head",
}
_OFFLINE_LINKS = {
    name: _LINKS[name]
    for name in (
        "wrist",
        "thumb_mcp",
        "thumb_tip",
        "index_pip",
        "index_tip",
        "middle_pip",
        "middle_tip",
        "ring_pip",
        "ring_tip",
    )
}
spec = HandSpec(
    floating_base=True,
    target_names=TARGET_NAMES,
    target_link_names=_OFFLINE_LINKS,
    target_chains=TARGET_CHAINS,
    root_target_name="wrist",
    contact_target_names=FOUR_FINGERTIPS,
    root_link_coord_spec=hand_axes.LEAP_HAND_RIGHT,
)
online = HandRetargeterOnlineConfig(  # tuned on DexYCB subjects 01/02 (RetargetingKit benchmark)
    terms=[
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight=correspondences(_LINKS, FOUR_ROOT_TIP_PAIRS, 1.0),
            weight_mode="cost",
            huber_on_norm=True,
            soft_gate_start_distance=0.04096,
            soft_gate_full_distance=0.01024,
            name="vectors",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.02, name="smoothness"),
        ConfigurationCost(rest_q=ctx.REST_Q, weight=0.001, name="rest"),
        PositionLimit(weight=1.0, name="position_limit"),
    ],
    target_scale=1.2797727584838867,
    solver=_online_solver((6, 10, 14)),
    base_init_sample_range=(0.0, 0.0, 0.0),
)
trajectory = HandTrajectoryConfig(target_scale=1.28)
trajectory.term("positions").weight = 26.0


spec_left = replace(
    spec,
    target_link_names=_LINKS,
    root_link_coord_spec=hand_axes.LEAP_HAND_LEFT,
    target_coord_spec=MANO_LEFT_HAND_COORD_SPEC,
)
online_left = HandRetargeterOnlineConfig(
    terms=[
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight={
                **correspondences(_LINKS, FOUR_ROOT_TIP_PAIRS, 0.1),
                **correspondences(_LINKS, FOUR_TIP_PAIRS, 0.3),
            },
            weight_mode="cost",
            huber_on_norm=True,
            huber_delta=0.02,
            soft_gate_start_distance=0.064,
            soft_gate_full_distance=0.016,
            name="vectors",
        ),
        FrameVectorCost(
            targets=ctx.DIRECTIONS,
            target_names=ctx.TARGET_NAMES,
            weight=correspondences(_LINKS, FOUR_DIRECTION_PAIRS),
            weight_mode="normalized",
            direction_only=True,
            name="directions",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.05, name="smoothness"),
        PositionLimit(weight=1.0, name="position_limit"),
    ],
    pinch_correspondences=tuple(correspondences(_LINKS, FOUR_PINCH_PAIRS)),
    target_scale=1.6,
)

# one LM step a frame, always taken (each window's first frame converges over ten first), as shadow.py's
_step = replace(cast(LMOptimizerConfig, online.solver.stages[0].optimizer), lm_lambda=0.03, rho_min=-float("inf"))
_offline_solver = replace(online.solver, stages=[Stage(1, optimizer=_step)])
offline = offline_config(spec, online, sigma=2.0, solver=_offline_solver, start_iters=10)
offline_left = offline_config(spec_left, online_left, sigma=2.0, solver=_offline_solver, start_iters=10)


offline_kinematics = kinematics_config(offline)
offline_object_collision = object_collision_config(offline)
offline_kinematics_left = kinematics_config(offline_left)
offline_object_collision_left = object_collision_config(offline_left)
trajectory_left = deepcopy(trajectory)  # the same settings, on spec_left


__all__ = [
    "offline",
    "offline_kinematics",
    "offline_kinematics_left",
    "offline_left",
    "offline_object_collision",
    "offline_object_collision_left",
    "online",
    "online_left",
    "spec",
    "spec_left",
    "trajectory",
    "trajectory_left",
]
