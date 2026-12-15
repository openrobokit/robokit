"""Wuji Hand 2.2 retargeting presets."""

from copy import deepcopy
from dataclasses import replace
from typing import cast

from robokit.assets.robots.end_effectors import hand_axes
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.hand_retargeting.config import HandContext, HandRetargeterOnlineConfig, HandSpec, _online_solver
from robokit.helpers.hand_retargeting.presets._common import (
    FIVE_FINGERTIPS,
    FIVE_ROOT_TIP_PAIRS,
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
    "wrist": "r_mount",
    "thumb_cmc": "r_thumb_proximal_abd",
    "thumb_mcp": "r_thumb_middle",
    "thumb_ip": "r_thumb_distal",
    "thumb_tip": "r_thumb_tip",
    **{
        f"{finger}_{joint}": f"r_{link}_{part}"
        for finger, link in (
            ("index", "index_finger"),
            ("middle", "middle_finger"),
            ("ring", "ring_finger"),
            ("pinky", "pinky"),
        )
        for joint, part in (("mcp", "proximal_abd"), ("pip", "middle"), ("dip", "distal"), ("tip", "tip"))
    },
}
_LINKS_LEFT = {name: "l_" + link[2:] for name, link in _LINKS.items()}
_OFFLINE = (
    "wrist",
    "thumb_mcp",
    "thumb_tip",
    *(f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("pip", "tip")),
)


spec = HandSpec(
    floating_base=True,
    target_names=TARGET_NAMES,
    target_link_names={name: _LINKS[name] for name in _OFFLINE},
    target_chains=TARGET_CHAINS,
    root_target_name="wrist",
    contact_target_names=FIVE_FINGERTIPS,
    root_link_coord_spec=hand_axes.WUJI_HAND_2_2_RIGHT,
)
online = HandRetargeterOnlineConfig(  # Sharpa's, scaled to the Wuji's 21 cm wrist-to-middle-tip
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
    ],
    target_scale=1.18,
    solver=_online_solver((6, 10, 14)),
    base_init_sample_range=(0.0, 0.0, 0.0),
)
# one LM step a frame, always taken (each window's first frame converges over ten first), as shadow.py's
_step = replace(cast(LMOptimizerConfig, online.solver.stages[0].optimizer), lm_lambda=0.03, rho_min=-float("inf"))
_offline_solver = replace(online.solver, stages=[Stage(1, optimizer=_step)])
offline = offline_config(spec, online, sigma=2.0, solver=_offline_solver, start_iters=10)


spec_left = replace(
    spec,
    target_link_names={name: _LINKS_LEFT[name] for name in _OFFLINE},
    root_link_coord_spec=hand_axes.WUJI_HAND_2_2_LEFT,
    target_coord_spec=MANO_LEFT_HAND_COORD_SPEC,
)
online_left = replace(online, terms=deepcopy(online.terms))
online_left.term("vectors").weight = correspondences(_LINKS_LEFT, FIVE_ROOT_TIP_PAIRS, 1.0)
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
]
