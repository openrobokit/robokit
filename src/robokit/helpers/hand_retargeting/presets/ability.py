"""Ability Hand retargeting presets."""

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
)
from robokit.helpers.hand_retargeting.presets._common import (
    FIVE_FINGERTIPS,
    FIVE_PINCH_PAIRS,
    FIVE_ROOT_TIP_PAIRS,
    FIVE_TIP_PAIRS,
    TARGET_CHAINS,
    TARGET_NAMES,
    correspondences,
    kinematics_config,
    object_collision_config,
    offline_config,
)
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.utils.ee_coord_utils import MANO_LEFT_HAND_COORD_SPEC


ctx = HandContext  # the values the retargeters give their templates


_ONLINE_LINKS = {
    "wrist": "base",
    "thumb_cmc": "thumb_L1",
    "thumb_mcp": "thumb_L2",
    "thumb_tip": "thumb_tip",
    "index_mcp": "index_L1",
    "index_tip": "index_tip",
    "middle_mcp": "middle_L1",
    "middle_tip": "middle_tip",
    "ring_mcp": "ring_L1",
    "ring_tip": "ring_tip",
    "pinky_mcp": "pinky_L1",
    "pinky_tip": "pinky_tip",
}
_OFFLINE_LINKS = {
    "wrist": "base",
    "thumb_mcp": "thumb_L2",
    "thumb_tip": "thumb_tip",
    "index_pip": "index_L2",
    "index_tip": "index_tip",
    "middle_pip": "middle_L2",
    "middle_tip": "middle_tip",
    "ring_pip": "ring_L2",
    "ring_tip": "ring_tip",
    "pinky_pip": "pinky_L2",
    "pinky_tip": "pinky_tip",
}
_DIRECTION_PAIRS = (
    ("thumb_cmc", "thumb_mcp"),
    ("thumb_mcp", "thumb_tip"),
    ("index_mcp", "index_tip"),
    ("middle_mcp", "middle_tip"),
    ("ring_mcp", "ring_tip"),
    ("pinky_mcp", "pinky_tip"),
)


spec = HandSpec(
    floating_base=True,
    target_names=TARGET_NAMES,
    target_link_names=_OFFLINE_LINKS,
    target_chains=TARGET_CHAINS,
    root_target_name="wrist",
    contact_target_names=FIVE_FINGERTIPS,
    root_link_coord_spec=hand_axes.ABILITY_HAND_RIGHT,
)
online = HandRetargeterOnlineConfig(  # tuned on DexYCB subjects 01/02 (RetargetingKit benchmark)
    terms=[
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight=correspondences(_ONLINE_LINKS, FIVE_ROOT_TIP_PAIRS, 1.0),
            weight_mode="cost",
            huber_on_norm=True,
            huber_delta=0.001,
            soft_gate_start_distance=0.0198,
            soft_gate_full_distance=0.00495,
            name="vectors",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.01, name="smoothness"),
        ConfigurationCost(rest_q=ctx.REST_Q, weight=0.001, name="rest"),
        PositionLimit(weight=1.0, name="position_limit"),
    ],
    target_scale=0.998100757598877,
    output_ema_alpha=0.7,
    solver=PopulationSolverConfig(
        stages=[
            Stage(6, 16, LMOptimizerConfig(lm_lambda=0.001, lambda_min=1e-07)),
            Stage(10, 4),
            Stage(284, 1),
        ],
        cuda_graph_mode="full",
    ),
    base_init_sample_range=(0.0, 0.0, 0.0),
)
trajectory = HandTrajectoryConfig(target_scale=0.99)
trajectory.term("positions").weight = 24.0


spec_left = replace(
    spec,
    target_link_names=_ONLINE_LINKS,
    root_link_coord_spec=hand_axes.ABILITY_HAND_LEFT,
    target_coord_spec=MANO_LEFT_HAND_COORD_SPEC,
)
online_left = HandRetargeterOnlineConfig(
    terms=[
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight={
                **correspondences(_ONLINE_LINKS, FIVE_ROOT_TIP_PAIRS, 1.0 / 15.0),
                **correspondences(_ONLINE_LINKS, FIVE_TIP_PAIRS, 0.2),
            },
            weight_mode="cost",
            huber_on_norm=True,
            huber_delta=0.02,
            soft_gate_start_distance=0.044,
            soft_gate_full_distance=0.011,
            name="vectors",
        ),
        FrameVectorCost(
            targets=ctx.DIRECTIONS,
            target_names=ctx.TARGET_NAMES,
            weight=correspondences(_ONLINE_LINKS, _DIRECTION_PAIRS),
            weight_mode="normalized",
            direction_only=True,
            name="directions",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.05, name="smoothness"),
        PositionLimit(weight=1.0, name="position_limit"),
    ],
    pinch_correspondences=tuple(correspondences(_ONLINE_LINKS, FIVE_PINCH_PAIRS)),
    target_scale=1.1,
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
