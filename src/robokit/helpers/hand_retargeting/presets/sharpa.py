"""Sharpa Wave Hand retargeting presets."""

from copy import deepcopy
from dataclasses import replace
from typing import cast

from robokit.assets.robots.end_effectors import hand_axes
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.hand_retargeting.config import (
    HandContext,
    HandRetargeterOnlineConfig,
    HandSpec,
    HandTrajectoryConfig,
    _online_solver,
)
from robokit.helpers.hand_retargeting.presets._common import (
    FIVE_FINGERTIPS,
    FIVE_ROOT_TIP_PAIRS,
    TARGET_CHAINS,
    TARGET_NAMES,
    correspondences,
    kinematics_config,
    object_collision_config,
    offline_config,
    refine_config,
)
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import Stage
from robokit.utils.ee_coord_utils import MANO_LEFT_HAND_COORD_SPEC


ctx = HandContext  # the values the retargeters give their templates


_LINKS = {
    "wrist": "right_hand_C_MC",
    "thumb_cmc": "right_thumb_MC",
    "thumb_mcp": "right_thumb_PP",
    "thumb_ip": "right_thumb_DP",
    "thumb_tip": "right_thumb_fingertip",
    "index_mcp": "right_index_PP",
    "index_pip": "right_index_MP",
    "index_dip": "right_index_DP",
    "index_tip": "right_index_fingertip",
    "middle_mcp": "right_middle_PP",
    "middle_pip": "right_middle_MP",
    "middle_dip": "right_middle_DP",
    "middle_tip": "right_middle_fingertip",
    "ring_mcp": "right_ring_PP",
    "ring_pip": "right_ring_MP",
    "ring_dip": "right_ring_DP",
    "ring_tip": "right_ring_fingertip",
    "pinky_mcp": "right_pinky_PP",
    "pinky_pip": "right_pinky_MP",
    "pinky_dip": "right_pinky_DP",
    "pinky_tip": "right_pinky_fingertip",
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
        "pinky_pip",
        "pinky_tip",
    )
}


spec = HandSpec(
    floating_base=True,
    target_names=TARGET_NAMES,
    target_link_names=_OFFLINE_LINKS,
    target_chains=TARGET_CHAINS,
    root_target_name="wrist",
    contact_target_names=FIVE_FINGERTIPS,
    root_link_coord_spec=hand_axes.SHARPA_HAND_RIGHT,
)
online = HandRetargeterOnlineConfig(  # tuned on DexYCB subjects 01/02 (RetargetingKit benchmark)
    terms=[
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight=correspondences(_LINKS, FIVE_ROOT_TIP_PAIRS, 1.0),
            weight_mode="cost",
            huber_on_norm=True,
            soft_gate_start_distance=0.024,
            soft_gate_full_distance=0.006,
            name="vectors",
        ),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.02, name="smoothness"),
        ConfigurationCost(rest_q=ctx.REST_Q, weight=0.001, name="rest"),
        PositionLimit(weight=1.0, name="position_limit"),
        SelfCollisionCost(weight=10.0, margin=0.002, max_active_pairs=32, name="self_collision"),
    ],
    target_scale=1.1541533470153809,
    solver=_online_solver((6, 10, 14)),
    base_init_sample_range=(0.0, 0.0, 0.0),
)
trajectory = HandTrajectoryConfig(target_scale=1.2)  # smooth tracking of the hand and its wrist
trajectory.term("positions").weight = 26.0
trajectory.term("velocity").weight = 30.0
trajectory.term("acceleration").weight = 10.0
trajectory.term("root_smoothness").base_weight[3:6] = 50.0
# the tracked hand pressed onto surface contacts, its base kept and clear of the object
trajectory_refine = refine_config(replace(trajectory, optimize_base=False))
trajectory_refine.term("acceleration").weight = 100.0
trajectory_refine.term("contact").weight = 100.0
trajectory_refine.term("contact").contact_margin = 0.0
trajectory_refine.term("surface_contact").weight = 300.0
trajectory_refine.term("collision").weight = 100.0
trajectory_refine.term("collision").margin = 0.0
trajectory_refine.term("anchor").dense_term.weight = 20.0
# point contacts with the base refined too, no object collision (GigaHands)
trajectory_refine_point = refine_config(trajectory)
trajectory_refine_point.term("acceleration").weight = 100.0
trajectory_refine_point.term("contact").weight = 300.0
trajectory_refine_point.term("contact").contact_margin = 0.0
trajectory_refine_point.term("collision").weight = 0.0
trajectory_refine_point.term("anchor").dense_term.weight = 10.0
trajectory_refine_point.term("root_smoothness").base_weight[0:3] = 30.0
trajectory_refine_point.term("base_anchor").dense_term.base_weight = 50.0


spec_left = replace(
    spec,
    target_link_names={name: link.replace("right_", "left_") for name, link in spec.target_link_names.items()},
    root_link_coord_spec=hand_axes.SHARPA_HAND_LEFT,
    target_coord_spec=MANO_LEFT_HAND_COORD_SPEC,
)
online_left = deepcopy(online)  # the same settings, on the left hand's links
online_left.term("vectors").weight = correspondences(
    {name: link.replace("right_", "left_") for name, link in _LINKS.items()}, FIVE_ROOT_TIP_PAIRS, 1.0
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
    "trajectory_refine",
    "trajectory_refine_point",
]
