"""Self-collision term in online and offline retargeting: both wrists target one point, only it keeps them clear."""

from dataclasses import replace

import numpy as np
import warp as wp

from robokit.helpers.humanoid_retargeting import (
    HumanoidRetargeterOffline,
    HumanoidRetargeterOfflineConfig,
    HumanoidRetargeterOnline,
    HumanoidRetargeterOnlineConfig,
    LinkMapping,
)
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7


_DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
_IDENT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
_ZERO3 = np.zeros(3, dtype=np.float32)


def _config(weight: float) -> HumanoidRetargeterOnlineConfig:
    mapping = {
        "pelvis": LinkMapping("pelvis", _ZERO3, _IDENT),
        "left_wrist_yaw_link": LinkMapping("left_wrist", _ZERO3, _IDENT),
        "right_wrist_yaw_link": LinkMapping("right_wrist", _ZERO3, _IDENT),
    }
    config = HumanoidRetargeterOnlineConfig(
        link_mapping=mapping,
        velocity_clamp_scale=0.0,
        solver=PopulationSolverConfig(
            stages=[Stage(10, 4, LMOptimizerConfig(lm_lambda=1.0)), Stage(5, 1)],
            cuda_graph_mode="none",
        ),
    )
    config.term("position_limit").warmup_frames = 0
    config.term("smoothness").weight = 0.0
    config.term("smoothness").base_weight = 0.0
    config.term("velocity_limit").weight = 0.0
    config.term("position_limit").weight = 10.0
    config.term("self_collision").weight = weight
    config.term("self_collision").margin = 0.01
    config.term("target").position_weight = {"pelvis": 200.0, "left_wrist_yaw_link": 50.0, "right_wrist_yaw_link": 50.0}
    config.term("target").orientation_weight = {"pelvis": 50.0, "left_wrist_yaw_link": 0.0, "right_wrist_yaw_link": 0.0}
    return config


def _left_right_min_dist(robot: Robot, qpos: np.ndarray) -> float:
    """Min surface distance over left-arm <-> right-arm collision sphere pairs."""
    from robokit.costs.dense.self_collision_cost import compute_active_collision_pairs

    pairs = compute_active_collision_pairs(robot.spec)
    sphere_link = robot.spec.collision_spheres_link_indices
    left = np.array(["left_" in robot.spec.link_names[sphere_link[i]] for i in range(len(sphere_link))])
    right = np.array(["right_" in robot.spec.link_names[sphere_link[i]] for i in range(len(sphere_link))])
    lr = (left[pairs[:, 0]] & right[pairs[:, 1]]) | (right[pairs[:, 0]] & left[pairs[:, 1]])
    pairs = pairs[lr]

    base = wp.from_numpy(qpos[:7].reshape(1, 7).astype(np.float32), dtype=wp_vec7, device=_DEVICE)
    q = wp.from_numpy(qpos[7:].reshape(1, -1).astype(np.float32), dtype=wp.float32, device=_DEVICE)
    state = robot.state(q=q, T_world_base=base)
    robot.forward_kinematics(state)
    robot.transform_collision_spheres(state)
    centers = state.collision_sphere_centers_world.numpy()[0]
    radii = robot.spec.collision_sphere_radii
    d = np.linalg.norm(centers[pairs[:, 0]] - centers[pairs[:, 1]], axis=1)
    return float((d - radii[pairs[:, 0]] - radii[pairs[:, 1]]).min())


class TestRetargetingSelfCollision:
    def _solve(self, robot: Robot, weight: float) -> float:
        helper = HumanoidRetargeterOnline(_config(weight), device=_DEVICE, robot=robot)
        frame = np.zeros((3, 7), dtype=np.float32)
        frame[:, 3] = 1.0
        frame[:, :3] = [[0.0, 0.0, 0.8], [0.25, 0.0, 0.9], [0.25, 0.0, 0.9]]
        data = np.repeat(frame[None], 10, axis=0)
        helper.warmup(1)
        helper.reset()
        for human_frame in data:
            qpos = helper.solve_numpy(human_frame[None])[0]
        return _left_right_min_dist(robot, qpos)

    def test_term_prevents_arm_interpenetration(self, g1_robot: Robot):
        # Synthetic wrist spheres: this tests the solver, not a downloaded collision model.
        robot = Robot(
            replace(
                g1_robot.spec,
                local_collision_sphere_centers=np.zeros((2, 3), dtype=np.float32),
                collision_sphere_radii=np.full(2, 0.04, dtype=np.float32),
                collision_spheres_link_indices=np.array(
                    [g1_robot.link_names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")],
                    dtype=np.int32,
                ),
            )
        )

        dist_off = self._solve(robot, weight=0.0)
        dist_on = self._solve(robot, weight=100.0)

        assert dist_off < -0.02, f"scenario should force interpenetration without the term, got {dist_off}"
        assert dist_on > -0.002, f"self-collision term should keep the spheres apart, got {dist_on}"

    def test_offline_rerooted_follows_moved_spheres(self, g1_robot: Robot):
        """Solved rooted at the left ankle, wrist spheres grown on the robot after its construction keep them clear."""
        wrists = [g1_robot.link_names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")]
        robot = Robot(
            replace(
                g1_robot.spec,
                local_collision_sphere_centers=np.zeros((2, 3), dtype=np.float32),
                collision_sphere_radii=np.full(2, 0.005, dtype=np.float32),
                collision_spheres_link_indices=np.array(wrists, dtype=np.int32),
            )
        )
        names = ["left_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
        config = HumanoidRetargeterOfflineConfig(
            human_root_name=names[0],
            scale_table=dict.fromkeys(names, 1.0),
            link_mapping={name: LinkMapping(name, _ZERO3, _IDENT) for name in names},
            foot_links=[],
            solver=LMOptimizerConfig(linear_solver="cg", lm_lambda=0.5, max_iter=20),
        )
        config.term("positions").weight = dict.fromkeys(names, 10.0)
        config.term("self_collision").weight = 100.0
        helper = HumanoidRetargeterOffline(config, robot=robot, device=_DEVICE)  # (it solves on a rerooted copy)
        robot.spec.set_collision_spheres(np.zeros((2, 3)), np.full(2, 0.25))
        T_world_link = robot.forward_kinematics_numpy(robot.spec.midrange_q, device="cpu")
        human = T_world_link[[robot.link_names.index(name) for name in names]].astype(np.float32)
        human[1:, :3] = [0.25, 0.0, 0.1]  # both wrists at one point, in front of the pelvis
        for qpos in helper.solve_numpy(np.repeat(human[None, None], 2, axis=1))[0]:
            assert _left_right_min_dist(robot, qpos) > -0.005
