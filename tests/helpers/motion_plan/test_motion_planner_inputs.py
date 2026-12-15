from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from test_waypoints import build_planner  # pytest puts this directory on the path

from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.geom import WarpScene
from robokit.helpers.motion_plan import (
    ColoredGaussianSamplerConfig,
    MotionPlanContext,
    MotionPlannerConfig,
    MppiTrajectoryOptimizerConfig,
    PlanState,
    Segment,
    SegmentMotionPlanner,
)
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.utils.warp_utils import wp_vec7


pytestmark = pytest.mark.torch
START, GOAL = np.array([-1.0, 0.3], np.float32), np.array([1.0, 0.5], np.float32)


def _goal_task() -> TrajectoryCost:
    return TrajectoryCost(ConfigurationCost(rest_q=MotionPlanContext.GOAL_Q, weight=1.0), frame_indices=[-1])


def _mppi_stage() -> MppiTrajectoryOptimizerConfig:
    sampler = ColoredGaussianSamplerConfig(num_draws=8, init_std=0.3)
    return MppiTrajectoryOptimizerConfig(
        terms=[_goal_task()], solver=PopulationSolverConfig(stages=[Stage(3)], samplers=[sampler]), lock_frames=(0,)
    )


def _sphere_file(tmp_path: Path) -> Path:
    spheres = tmp_path / "spheres.yaml"
    spheres.write_text("collision_spheres:\n  tool:\n    - center: [0, 0, 0]\n      radius: 0.05\n")
    return spheres


class TestFixedBaseMount:
    BASE = np.array([0.5, 0, 0, 1, 0, 0, 0], np.float32)  # the arm's base, mounted at world x = 0.5

    @pytest.mark.regression("#495")
    def test_world_poses_plan_from_the_mount(self):
        """World pose waypoints and goals plan from the mount: joints reach each pose less it, cold and warm."""
        planner = build_planner()
        mid, goal = (np.array([x, y, 0, 1, 0, 0, 0], np.float32) for x, y in ((0.3, 0.6), (0.7, 0.2)))
        segments = [Segment({"tool": mid}), Segment({"tool": goal})]
        result = planner.solve_numpy(START, segments, start_T_world_base=self.BASE)
        assert result.waypoint_indices is not None
        q = result.q_traj[0, list(result.waypoint_indices[1:])]
        np.testing.assert_allclose(q, [[-0.2, 0.6], [0.2, 0.2]], atol=0.005)
        segment = build_planner(planner_class=SegmentMotionPlanner)
        start_q, base = wp.array(START[None], device="cpu"), wp.array(self.BASE[None], dtype=wp_vec7, device="cpu")
        goal_wp = wp.array(goal[None], dtype=wp_vec7, device="cpu")
        result = segment.solve(start_q, start_T_world_base=base, T_world_target=goal_wp, state=PlanState())
        np.testing.assert_allclose(result.q_traj.numpy()[0, -1], [0.2, 0.2], atol=0.005)
        np.testing.assert_array_equal(result.T_world_base_traj.numpy()[0], np.tile(self.BASE, (13, 1)))  # every frame

    @pytest.mark.regression("#495")
    def test_mppi_rolls_out_on_the_mount(self):
        """MPPI's draws stand on the mount too, so its plan's every frame does."""
        config = MotionPlannerConfig(num_timesteps=5, cuda_graph="none", stages=(_mppi_stage(),), max_retries=0)
        config.goal_ik = build_planner().config.goal_ik
        planner = SegmentMotionPlanner(config, build_planner().robot, "tool", device="cpu")
        start_q, base = wp.array(START[None], device="cpu"), wp.array(self.BASE[None], dtype=wp_vec7, device="cpu")
        result = planner.solve(start_q, start_T_world_base=base, target_q=wp.array(GOAL[None], device="cpu"))
        np.testing.assert_array_equal(result.T_world_base_traj.numpy()[0], np.tile(self.BASE, (6, 1)))

    @pytest.mark.regression("#495")
    def test_collision_checks_the_mounted_arm(self, tmp_path: Path):
        """A box at world x = 0.5 blocks the line only for the arm mounted there, which then goes around it."""
        T_world_box = np.eye(4, dtype=np.float32)
        T_world_box[:2, 3] = (0.5, -0.03)  # just off the line, so its push has a side
        scene = WarpScene(1, "cpu").add(
            "box", np.full((1, 3), 0.1), poses=wp.array(T_world_box[None], wp.mat44, device="cpu")
        )
        planner = build_planner(
            spheres=_sphere_file(tmp_path), scene=scene, collision=1e3, planner_class=SegmentMotionPlanner
        )
        start, goal = np.array([-0.3, 0.0], np.float32), np.array([0.3, 0.0], np.float32)
        q = planner.solve_numpy(start, target_q=goal, start_T_world_base=self.BASE).q_traj[0]
        assert np.abs(q[len(q) // 2, 1]) > 0.1  # the tool sphere (radius 0.05) clears the box's 0.1 half extent

    @pytest.mark.regression("#495")
    def test_results_carry_the_mount(self):
        """A mounted plan returns its mount at every frame, cold and warm; others return no base or reject it."""
        planner = build_planner(planner_class=SegmentMotionPlanner)
        goal = np.array([0.7, 0.2, 0, 1, 0, 0, 0], np.float32)
        cold = planner.solve_numpy(START, T_world_target=goal, start_T_world_base=self.BASE)
        np.testing.assert_array_equal(cold.T_world_base_traj, np.tile(self.BASE, (1, 13, 1)))
        warm = planner.solve_numpy(START, start_T_world_base=self.BASE, T_world_target=goal, state=PlanState())
        np.testing.assert_array_equal(warm.T_world_base_traj, np.tile(self.BASE, (1, 13, 1)))
        assert planner.solve_numpy(START, target_q=GOAL).T_world_base_traj is None
        bases = wp.array(np.tile(self.BASE, (2, 1)), dtype=wp_vec7, device="cpu")  # two mounts for one query
        with pytest.raises(ValueError, match=r"start_T_world_base must be a \(1,\) wp_vec7 array"):
            planner.solve(wp.array(START[None], device="cpu"), start_T_world_base=bases)
        sequence = build_planner()
        segments = [Segment({"tool": wp.array(goal[None], dtype=wp_vec7, device="cpu")})]
        with pytest.raises(ValueError, match=r"start_T_world_base must be a \(1,\) wp_vec7 array"):
            sequence.solve(wp.array(START[None], device="cpu"), segments, start_T_world_base=bases)

    @pytest.mark.regression("#495")
    def test_metrics_stand_on_the_mount(self, tmp_path: Path):
        """Metrics stand the plan on its mount and skip the base sphere sunk in the table under it, as planning does."""
        spheres = tmp_path / "spheres.yaml"
        spheres.write_text(
            "collision_spheres:\n  base:\n    - center: [0, 0, 0]\n      radius: 0.1\n"
            "  tool:\n    - center: [0, 0, 0]\n      radius: 0.05\n"
        )
        T_world_table = np.eye(4, dtype=np.float32)
        T_world_table[0, 3] = 0.5  # around the base
        table = WarpScene(1, "cpu").add(
            "box", np.full((1, 3), 0.1), poses=wp.array(T_world_table[None], wp.mat44, device="cpu")
        )
        planner = build_planner(spheres=spheres, scene=table, planner_class=SegmentMotionPlanner)
        goal = np.array([0.7, 0.2, 0, 1, 0, 0, 0], np.float32)
        result = planner.solve_numpy(START, T_world_target=goal, start_T_world_base=self.BASE)
        metrics = planner.compute_metrics_numpy(
            result.q_traj, T_world_base_traj=result.T_world_base_traj, T_world_target=goal
        )
        assert metrics.success is not None
        assert metrics.success[0]
        assert metrics.penetration_mm.max() == 0.0


class TestGoalScore:
    @pytest.mark.skipif(
        tuple(int(x) for x in wp.__version__.split(".")[:2]) < (1, 10), reason="Warp 1.10 or newer fuses"
    )
    def test_fused_goal_score_without_movable_spheres(self, tmp_path: Path):
        """Fused goal IK on a robot with only base spheres near a box: its score's collision has no spheres to read."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        spheres = tmp_path / "spheres.yaml"
        spheres.write_text("collision_spheres:\n  base:\n    - center: [0, 0, 0]\n      radius: 0.05\n")
        T_world_box = np.eye(4, dtype=np.float32)
        T_world_box[:2, 3] = (0.5, 0.5)
        poses = wp.array(T_world_box[None], wp.mat44, device=device)
        scene = WarpScene(1, device).add("box", np.full((1, 3), 0.1), poses=poses)
        base = build_planner(device, spheres=spheres, scene=scene, planner_class=SegmentMotionPlanner)
        config = replace(base.config, goal_ik=replace(base.config.goal_ik, fused=True))
        planner = SegmentMotionPlanner(config, base.robot, "tool", device=device, scene=scene)
        goal = np.array([0.7, 0.2, 0, 1, 0, 0, 0], np.float32)
        q = planner.solve_numpy(START, T_world_target=goal).q_traj[0, -1]
        assert all(o.fused for o in planner.ik._solver._optimizers)
        np.testing.assert_allclose(q, [0.7, 0.2], atol=0.005)
