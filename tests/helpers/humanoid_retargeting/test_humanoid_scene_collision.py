"""Caller-owned scene collision in online humanoid retargeting."""

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.geom import WarpScene
from robokit.helpers.humanoid_retargeting import (
    HumanoidRetargeterOnline,
    HumanoidRetargeterOnlineConfig,
    LinkMapping,
)
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.var_values import VarValues


def _scene_collision(helper):
    return [task for stage in helper._solver.terms for task in stage if isinstance(task, SceneCollisionCost)]


_DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
_ZERO3 = np.zeros(3, dtype=np.float32)


def _config(weight: float) -> HumanoidRetargeterOnlineConfig:
    config = HumanoidRetargeterOnlineConfig(
        human_root_name="root",
        link_mapping={"panda_link0": LinkMapping("root", _ZERO3, _IDENTITY)},
        velocity_clamp_scale=0.0,
        solver=PopulationSolverConfig(
            stages=[Stage(1, optimizer=LMOptimizerConfig(lm_lambda=1.0))], cuda_graph_mode="none"
        ),
    )
    config.term("collision").weight = weight
    config.term("collision").margin = 0.0
    config.term("position_limit").weight = 0.0
    config.term("smoothness").weight = 0.0
    config.term("smoothness").base_weight = 0.0
    config.term("velocity_limit").weight = 0.0
    config.term("target").position_weight = {"panda_link0": 100.0}
    config.term("target").orientation_weight = {"panda_link0": 100.0}
    return config


class TestHumanoidSceneCollision:
    def test_caller_update_reaches_built_task(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        far = np.eye(4, dtype=np.float32)
        far[:3, 3] = [10.0, 0.0, 0.0]
        scene = WarpScene(1, _DEVICE).add(
            "box", [[0.02, 0.02, 0.02]], poses=wp.from_numpy(far[None], dtype=wp.mat44, device=_DEVICE)
        )
        helper = HumanoidRetargeterOnline(_config(10.0), robot=robot, scene=scene, device=_DEVICE)
        helper.warmup(1)
        task = _scene_collision(helper)[0]
        assert task.scene is scene

        state = robot.state(q=wp.from_numpy(robot.spec.zero_q[None], dtype=wp.float32, device=_DEVICE))
        far_residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        near = np.eye(4, dtype=np.float32)
        near[:3, 3] = state.collision_sphere_centers_world.numpy()[0, 0]
        scene.update(0, poses=wp.from_numpy(near[None], dtype=wp.mat44, device=_DEVICE))
        near_residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()

        np.testing.assert_array_equal(far_residual, np.zeros_like(far_residual))
        assert np.max(near_residual) > 0.0
