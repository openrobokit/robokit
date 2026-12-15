from copy import deepcopy
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
import torch
import warp as wp
import yourdfpy

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.motion_plan.gradient_trajectory_optimizer import (
    GradientTrajectoryOptimizer,
    GradientTrajectoryOptimizerConfig,
    MotionPlanContext,
)
from robokit.robo import Robot


pytestmark = pytest.mark.torch


class TestCostConfig:
    def test_pose_task_keeps_its_residual_mode(self) -> None:
        xml = '<robot name="toy"><link name="base"/><link name="tip"/><joint name="q" type="prismatic"><parent link="base"/><child link="tip"/><axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="2"/></joint></robot>'
        robot = Robot.load(yourdfpy.URDF.load(StringIO(xml)))
        source = TrajectoryCost(
            FrameCost(
                frame_index=MotionPlanContext.TARGET_LINKS,
                T_world_target=MotionPlanContext.TARGET,
                position_weight=2.0,
                orientation_weight=3.0,
                residual_mode="distance",
            ),
            frame_indices=[-1],
            name="target",
        )
        config = GradientTrajectoryOptimizerConfig(terms=[source])
        config.solver.stages[0] = replace(config.solver.stages[0], iters=0)
        stage = GradientTrajectoryOptimizer(config, robot, "tip", 3, 0.25, use_cuda_graph=False, device="cpu")
        var = stage.make_var(
            wp.from_numpy(np.array([[[0.0], [1.0], [2.0]]], np.float32), dtype=wp.float32, device="cpu")
        )
        stage.warmup(var)
        actual = stage._tasks[0].compute_weighted_residual(var).numpy()
        torch.testing.assert_close(torch.from_numpy(actual), torch.tensor([[4.0, 0.0]]))

    def test_copying_a_task_preserves_the_original(self) -> None:
        source = TrajectoryCost(ConfigurationCost(weight=2.0, rest_q=np.array([0.5], np.float32)), name="rest")
        changed = deepcopy(source)
        changed.dense_term.weight = 3.0
        assert source.dense_term.weight == 2.0
        assert changed.dense_term.weight == 3.0
        assert changed.name == "rest"
        torch.testing.assert_close(torch.as_tensor(changed.dense_term.rest_q_arg), torch.tensor([0.5]))
