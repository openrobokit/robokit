"""Module-level HEC preset constants."""

import math
from dataclasses import replace
from typing import List, Optional, Sequence, cast

import numpy as np

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.helpers.hand_eye_calibration.config import (
    HandEyeCalibratorConfig,
    PyramidLevel,
    QposTrajectoryCalibratorConfig,
    _default_levels,
)
from robokit.helpers.hand_eye_calibration.mask_alignment_cost import MaskAlignmentOffsetCost
from robokit.lie.se3 import se3_identity
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.optimizer import ResidualCost
from robokit.opt.population_solver import PopulationSolverConfig, Stage


# --- camera calibration -----------------------------------------------------
_levels = _default_levels()

rgb = HandEyeCalibratorConfig()
rgbd = HandEyeCalibratorConfig(levels=_levels[:-2] + [replace(level, use_depth=True) for level in _levels[-2:]])
depth = HandEyeCalibratorConfig(levels=[replace(level, use_depth=True) for level in _levels])
rgb_single_level = replace(  # the full-resolution level alone, with the whole pyramid's iteration budget
    rgb,
    levels=[rgb.levels[-1]],
    solver=replace(rgb.solver, stages=[Stage(rgb.solver.num_iters, 1, cast(list, rgb.solver.optimizer)[-1])]),
)
rgb_rough = replace(  # a first guess dragged by hand: seeds 0.6 m and 1.2 rad wide, from 1/16 scale, funnelled 64 to 1
    rgb,
    candidate_noise_t=0.6,
    candidate_noise_r=1.2,
    levels=[
        PyramidLevel(downscale=16, blur_sigma=2.5, patience=5, obs_subset_size=5),
        PyramidLevel(downscale=8, blur_sigma=1.8, patience=4, obs_subset_size=5),
        PyramidLevel(downscale=4, blur_sigma=1.2, patience=4, obs_subset_size=8),
        PyramidLevel(downscale=2, blur_sigma=0.6, patience=4),
        PyramidLevel(downscale=1, blur_sigma=0.0, patience=8),
    ],
    solver=replace(
        rgb.solver,
        stages=[
            replace(stage, iters=iters, num_candidates=width)
            for stage, iters, width in zip(rgb.solver.stages, (30, 20, 20, 20, 60), (64, 16, 8, 4, 1))
        ],
    ),
)


def build_offset_config(
    pixels: float,
    joints: Optional[Sequence[int]] = None,
    link: Optional[str] = None,
    link_dofs: Sequence[int] = (0, 1, 2, 3, 4, 5),
    prior_weight: float = 2.5e-4,
) -> HandEyeCalibratorConfig:
    """`rgb` that also fits joint zero offsets and/or a link's mount offset, each held near zero by a rest term.

    Args:
        pixels: The target masks' pixels: a one-sigma offset (0.035 rad, 0.01 m) costs `prior_weight` per pixel.
        joints: The joints whose zero offsets are fitted.
        link: The link whose mount offset is fitted.
        link_dofs: The mount offset's twist dofs fitted: translation 0-2, rotation 3-5.
        prior_weight: The rest terms' strength; 0 drops them.

    Example:
        >>> # xdoctest: +REQUIRES(module:nvdiffrast)
        >>> config = build_offset_config(1e4, joints=range(7))
        >>> [type(term).__name__ for term in config.terms]
        ['MaskAlignmentOffsetCost', 'ConfigurationCost']
    """
    scale = math.sqrt(prior_weight * pixels)
    terms: List[ResidualCost] = [
        MaskAlignmentOffsetCost(offset_joints=joints, offset_link=link, offset_link_dofs=link_dofs)
    ]
    if joints is not None and prior_weight > 0:
        rest_q = np.zeros(len(joints), dtype=np.float32)
        terms.append(ConfigurationCost(rest_q=rest_q, weight=scale / 0.035, var_key=VarKey.QPOS_OFFSET))
    if link is not None and prior_weight > 0:
        terms.append(
            ConfigurationCost(
                T_world_base_rest=se3_identity(shape=(1,), device="cuda:0"),
                base_weight=[scale / 0.01] * 3 + [scale / 0.035] * 3,
                include_joints=False,
                var_key=VarKey.MOUNT_OFFSET,
            )
        )
    return replace(rgb, terms=terms)


# --- unknown frame qpos ------------------------------------------------------
_lm = LMOptimizerConfig(lm_lambda=1e-3, rho_min=1e-3, early_stopping_interval=2)
# Screen broad seeds once, then refine a smaller beam until image convergence.
rgb_qpos = replace(
    rgb,
    levels=[
        PyramidLevel(8, 2.0, 5),
        PyramidLevel(4, 1.0, 4),
        PyramidLevel(1, 0.0, 5),
    ],
    solver=PopulationSolverConfig(stages=[Stage(1, 512, _lm), Stage(39, 64), Stage(40, 8)]),
    optimize_q=True,
    optimize_camera=False,
    candidate_noise_q=None,
    restart_mismatch=0.02,
    max_restarts=2,
)
rgb_qpos_camera = replace(rgb_qpos, optimize_camera=True)

# --- coupled trajectories ---------------------------------------------------
rgb_qpos_trajectory = QposTrajectoryCalibratorConfig(
    frame=replace(
        rgb_qpos,
        solver=replace(
            rgb_qpos.solver,
            stages=[replace(s, num_candidates=n) for s, n in zip(rgb_qpos.solver.stages, (1024, 32, 8))],
        ),
        max_restarts=0,
        candidate_metric="iou",
        keypoint_sigma=16.0,
        keypoint_huber_delta=24.0,
    ),
    initialization_frames=4,
    initialization_paths=rgb_qpos.solver.num_candidates[-1],
    initialization_repairs=1,
    initialization_seconds=18.0,
    levels=[PyramidLevel(4, 1.0, 5), PyramidLevel(2, 0.6, 5), PyramidLevel(1, 0.0, 5)],
    solver=PopulationSolverConfig(
        stages=[Stage(16, 1, replace(_lm, lambda_min=1e-4, linear_solver="torch_cholesky")), Stage(16), Stage(16)]
    ),
    velocity_weight=0.015,
    acceleration_weight=0.05,
)
rgb_qpos_trajectory_camera = replace(rgb_qpos_trajectory, optimize_camera=True, camera_prior_weight=0.5)

__all__ = [
    "build_offset_config",
    "depth",
    "rgb",
    "rgb_qpos",
    "rgb_qpos_camera",
    "rgb_qpos_trajectory",
    "rgb_qpos_trajectory_camera",
    "rgb_rough",
    "rgb_single_level",
    "rgbd",
]
