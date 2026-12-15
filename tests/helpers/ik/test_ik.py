"""Tests for the IK API (helpers/ik)."""

import dataclasses
from typing import List, Literal, Optional

import numpy as np
import pytest
import torch
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.costs.composite_cost import CompositeCost
from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.costs.dense.velocity_limit_cost import VelocityLimitCost
from robokit.geom import WarpScene
from robokit.helpers.ik import IKContext, IKSolver, IKSolverConfig, presets
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.sampler import RobertsSamplerConfig
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import pose7_to_tf_mat, tf_mat_to_pose7


pytestmark = pytest.mark.torch


# === Shared config builders ===


def basic_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig()
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
        .add(PositionLimit(weight=50.0))
    )


def advanced_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig()
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
        .add(PositionLimit(weight=50.0))
        .add(
            ConfigurationCost(
                rest_q=IKContext.REST_Q, T_world_base_rest=IKContext.REST_BASE, weight=0.1, base_weight=0.0
            )
        )
        .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.3))
        .add(VelocityLimitCost(prev_state_var=IKContext.PREVIOUS_STATE, dt=0.1, weight=1.0))
    )


def bimanual_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig()
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.0))
        .add(PositionLimit(weight=50.0))
        .add(
            ConfigurationCost(
                rest_q=IKContext.REST_Q, T_world_base_rest=IKContext.REST_BASE, weight=0.01, base_weight=0.0
            )
        )
        .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=1.0))
        .add(VelocityLimitCost(prev_state_var=IKContext.PREVIOUS_STATE, dt=0.1, weight=1.0))
    )


def humanoid_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig(optimize_base=True)
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.5))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=0.3))
        .add(PositionLimit(weight=50.0))
        .add(
            ConfigurationCost(
                rest_q=IKContext.REST_Q,
                T_world_base_rest=IKContext.REST_BASE,
                weight=0.01,
                base_weight=[0.01, 0.01, 100.0, 100.0, 100.0, 0.01],
            )
        )
        .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=1.0, base_weight=0.5))
        .add(VelocityLimitCost(prev_state_var=IKContext.PREVIOUS_STATE, dt=0.1, weight=1.0))
    )


def mobile_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig(
            optimize_base=True, sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, seed=42, scale=0.1)
        )
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=5.0))
        .add(PositionLimit(weight=50.0))
        .add(
            ConfigurationCost(
                rest_q=IKContext.REST_Q,
                T_world_base_rest=IKContext.REST_BASE,
                weight=0.01,
                base_weight=[0.01, 0.01, 100.0, 100.0, 100.0, 0.01],
            )
        )
    )


def mimic_joints_config(robot: Robot, links) -> IKSolverConfig:
    del robot, links
    return (
        IKSolverConfig()
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.0))
        .add(PositionLimit(weight=50.0))
        .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=1.0))
        .add(VelocityLimitCost(prev_state_var=IKContext.PREVIOUS_STATE, dt=0.1, weight=1.0))
    )


# === Helpers ===

_robot_cache: dict = {}


def _get_robot(desc_name: str) -> Robot:
    if desc_name not in _robot_cache:
        _robot_cache[desc_name] = Robot.load(load_robot_description(desc_name))
    return _robot_cache[desc_name]


def _close(actual, expected, atol: float):
    torch.testing.assert_close(
        torch.as_tensor(np.asarray(actual, np.float32)),
        torch.as_tensor(np.asarray(expected, np.float32)),
        atol=atol,
        rtol=0,
    )


def get_initial_target_poses(robot: Robot, target_link_names: List[str], batch_size: int, device: str) -> wp.array:
    q_init = wp.from_numpy(robot.spec.zero_q, dtype=wp.float32)
    state = robot.state(q=q_init)
    state = robot.forward_kinematics(state)
    targets = []
    for link_name in target_link_names:
        link_idx = robot.link_names.index(link_name)
        T_world_link = state.get_T_world_link(link_idx)
        pose_np = T_world_link.numpy()[0].astype(np.float32)
        pose_np = np.tile(pose_np.reshape(1, 7), (batch_size, 1))
        targets.append(pose_np)
    return wp.from_numpy(np.stack(targets, axis=1), dtype=wp_vec7, device=device)


# === Parametrized GPU tests ===


CONFIG_BUILDERS = {
    "basic": basic_config,
    "advanced": advanced_config,
    "bimanual": bimanual_config,
    "humanoid": humanoid_config,
    "mobile": mobile_config,
    "mimic_joints": mimic_joints_config,
}


class TestIKMetrics:
    def test_matches_numpy_and_reuses_buffers(self):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        links = ["panda_hand"]
        ik = IKSolver(CONFIG_BUILDERS["basic"](robot, links), robot=robot, target_links=links, device=device)

        targets = get_initial_target_poses(robot, links, batch_size=4, device=device)
        metrics = ik.compute_metrics(ik.solve(targets), targets)
        assert metrics.position_error_m.shape == (4, 1)
        assert np.all(metrics.success.numpy())
        assert np.all(metrics.position_error_m.numpy() < 0.005)

        # a 5 cm target offset shows up as 5 cm of error, and out= writes in place
        offset = targets.numpy().copy()
        offset[:, :, 0] += 0.05
        shifted = wp.from_numpy(offset, dtype=wp_vec7, device=device)
        same = ik.compute_metrics(ik.solve(targets), shifted, out=metrics)
        assert same.success is metrics.success
        torch.testing.assert_close(
            torch.from_numpy(metrics.position_error_m.numpy()[:, 0]),
            torch.full((4,), 0.05),
            atol=2e-3,
            rtol=0,
        )
        assert not np.any(metrics.success.numpy())

        # the numpy path agrees with the warp path on the same solve and targets
        state = ik.solve(targets)
        numpy_metrics = ik.compute_metrics_numpy(state, offset)
        np.testing.assert_allclose(
            numpy_metrics.position_error_m, ik.compute_metrics(state, shifted).position_error_m.numpy()
        )
        assert not np.any(numpy_metrics.success)
        assert np.all(ik.compute_metrics_numpy(state, targets.numpy()).success)


# === Score term test ===


# === Multi-step continuity test ===


# === Batch Torch interface test ===


class TestIKInterfaces:
    def test_ik_returns_multiple_final_solutions(self):
        robot = _get_robot("panda_description")
        config = (
            IKSolverConfig(
                solver=PopulationSolverConfig(
                    stages=[
                        Stage(2, 8, LMOptimizerConfig(lm_lambda=10.0)),
                        Stage(0, 2, LMOptimizerConfig(lm_lambda=1.0)),
                    ],
                    cuda_graph_mode="none",
                )
            )
            .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
            .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
            .add(PositionLimit(weight=50.0))
        )
        ik = IKSolver(config, robot=robot, target_links="panda_hand", device="cpu")
        target = get_initial_target_poses(robot, ["panda_hand"], 2, "cpu")

        state = ik.solve(target)

        assert ik.num_solutions == 2
        assert state.q.shape == (4, robot.num_actuated_joints)
        prev_state = robot.state(q=wp.zeros((2, robot.num_actuated_joints), dtype=wp.float32, device="cpu"))
        with pytest.raises(ValueError, match="prev_state requires"):
            ik.solve(target, prev_state=prev_state)

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_two_scores_count_as_unfused(self, device: str):
        """Two scores (one composite wraps them) each count their own valid solutions, fused as unfused."""
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        robot = _get_robot("panda_description")
        target = get_initial_target_poses(robot, ["panda_hand"], 2, device)
        solver = PopulationSolverConfig(
            stages=[Stage(2, 8, LMOptimizerConfig(lm_lambda=10.0)), Stage(0, 2, LMOptimizerConfig(lm_lambda=1.0))],
            cuda_graph_mode="none",
        )
        counts = []
        for fused in (False, True):
            n = IKContext.NUM_SOLUTIONS
            far = CompositeCost([ConfigurationCost(rest_q="midrange")], thresholds=[0.0], num_candidates=n)  # (none)
            limits = CompositeCost([PositionLimit()], thresholds=[1.0], num_candidates=n)  # (every one)
            config = dataclasses.replace(basic_config(robot, None), solver=solver, fused=fused)
            ik = IKSolver(
                config.add_score(far).add_score(limits), robot=robot, target_links="panda_hand", device=device
            )
            ik.solve(target)
            warp = tuple(int(x) for x in wp.__version__.split(".")[:2])
            assert ik._solver._score_scorers[-1].fused == (fused and warp >= ((1, 13) if "cuda" in device else (1, 10)))
            counts.append([ik._built[t][0].valid_count.numpy()[:2].tolist() for t in (far, limits)])  # (its targets')
        assert counts[1] == counts[0]
        assert not any(counts[0][0])  # (the first invalid, the second valid: their own bits)
        assert all(counts[0][1])

    @pytest.mark.parametrize("fused", [False, True])
    def test_solve_numpy_replay_takes_a_replaced_target(self, fused: bool):
        """A prebuilt term's shared rest replaced by one row a query after `solve_numpy` recorded reaches its replay."""
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        robot = _get_robot("panda_description")
        mid = robot.spec.midrange_q.astype(np.float32)
        rest = ConfigurationCost(robot=robot, rest_q=mid[None], weight=100.0)
        solver = dataclasses.replace(IKSolverConfig().solver, cuda_graph_mode="full")
        ik = IKSolver(IKSolverConfig(solver=solver, fused=fused).add(rest), robot, "panda_hand", device="cuda:0")
        T = np.tile(np.array([0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], np.float32), (2, 1))
        for _ in range(2):  # (the second records its replay)
            ik.solve_numpy(T)
        rows = mid + np.array([[0.0], [0.01]], np.float32)
        rest.set_target(wp.from_numpy(rows, dtype=wp.float32, device="cuda:0"))
        _close(ik.solve_numpy(T).q.numpy(), rows, atol=1e-3)

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_floating_base_scores_a_joints_only_prev_on_the_identity(self, device: str):
        """`optimize_base` scores a joints-only prev (fused, uncaptured) as the solver's state, on the identity."""
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        robot = _get_robot("panda_description")
        solver = dataclasses.replace(IKSolverConfig().solver, cuda_graph_mode="none")
        config = dataclasses.replace(basic_config(robot, None), optimize_base=True, solver=solver)
        rest = ConfigurationCost(rest_q=IKContext.REST_Q, T_world_base_rest=IKContext.REST_BASE, base_weight=1.0)
        ik = IKSolver(config.add_score(rest), robot=robot, target_links="panda_hand", device=device)
        T = np.tile(np.array([0.5, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0], np.float32), (2, 1))
        zero = np.tile(robot.spec.zero_q.astype(np.float32), (2, 1))
        shifted = np.tile(np.array([0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], np.float32), (2, 1))
        floating = robot.state(wp.array(zero, device=device), wp.array(shifted, dtype=wp_vec7, device=device))
        for prev in (zero, floating, zero):  # (joints alone first, the first args built; last: not on the floating's)
            state = ik.solve_numpy(T, prev_state=prev)  # (the rest itself scores 0, so it is kept)
        _close(state.q.numpy(), zero, atol=1e-6)
        _close(state.T_world_base.numpy(), np.tile(np.array([0, 0, 0, 1, 0, 0, 0], np.float32), (2, 1)), atol=1e-6)

    # === solve_numpy interface test ===


# === Mobile base output tests ===


# === Continuous tracking test ===


class TestIKMovedSpheres:
    @pytest.mark.parametrize("fused", [False, True])
    @pytest.mark.parametrize("representation", ["sphere", "link_sphere"])
    def test_grown_spheres_collide_in_the_next_solve(
        self, representation: Literal["sphere", "link_sphere"], fused: bool
    ):
        """Two links' spheres 15 cm apart grown 5 -> 10 cm after recorded solves: the next solves see them 5 cm deep."""
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        spec, device = _get_robot("panda_description").spec, "cuda:0"
        links = [spec.link_names.index(x) for x in ("panda_link0", "panda_link5")]
        q = spec.midrange_q.astype(np.float32)
        T = pose7_to_tf_mat(Robot(spec).forward_kinematics_numpy(q[None], device=device)[0])[links]
        off = np.linalg.inv(T[1]) @ np.r_[T[0][:3, 3] + [0.15, 0.0, 0.0], 1.0]  # on link 5, 15 cm off link 0's
        spec = dataclasses.replace(  # one sphere each (its link's bound), 5 cm wide
            spec,
            local_collision_sphere_centers=np.array([[0.0, 0.0, 0.0], off[:3]], np.float32),
            collision_sphere_radii=np.full(2, 0.05, np.float32),
            collision_spheres_link_indices=np.array(links, np.int32),
        )
        solver = PopulationSolverConfig(stages=[Stage(2, 1, LMOptimizerConfig(lm_lambda=1e9))], cuda_graph_mode="full")
        sampler = RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=0.0)  # (lm_lambda: q stays)
        config = IKSolverConfig(solver=solver, fused=fused, sampler=sampler)
        config.add(SelfCollisionCost(margin=0.0, representation=representation))
        ik = IKSolver(config, Robot(spec), "panda_hand", device=device)
        target = np.array([[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], np.float32)
        costs = []
        for i in range(6):  # (the second call records its replay; the fifth again)
            if i == 3:
                spec.set_collision_spheres(spec.local_collision_sphere_centers, np.full(2, 0.10), device)
            ik.solve_numpy(target, init_state=q[None])
            costs.append(float(ik._solver.best_costs.numpy()[0]))
        assert all(o.fused == (fused and representation == "sphere") for o in ik._solver._optimizers)
        np.testing.assert_allclose(costs, [0.0] * 3 + [0.5 * 0.05**2] * 3, rtol=1e-3, atol=1e-9)


# === Joint freezing tests ===


class TestIKJointFreezing:
    """Tests that joints not in any active target chain remain frozen."""

    def test_frozen_joints_g1_right_hand_only(self):
        """When only right hand has nonzero weight, left arm joints must not change."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("g1_description")
        target_link_names = ["left_rubber_hand", "right_rubber_hand"]
        left_link_idx = robot.link_names.index("left_rubber_hand")
        right_link_idx = robot.link_names.index("right_rubber_hand")

        ancestor_actuated = (
            robot.spec.link_ancestor_joints_mask.astype(np.float32) @ np.abs(robot.spec.joints_to_actuated_mapping)
        ) > 0
        left_only_actuated = np.where(ancestor_actuated[left_link_idx] & ~ancestor_actuated[right_link_idx])[0]
        assert len(left_only_actuated) > 0, "Expected left-arm-only joints"

        config = (
            IKSolverConfig(
                solver=PopulationSolverConfig(
                    stages=[
                        Stage(10, 64, LMOptimizerConfig(lm_lambda=10.0)),
                        Stage(15, 4, LMOptimizerConfig(lm_lambda=1.0)),
                        Stage(0, 1),
                    ],
                    cuda_graph_mode="none",
                ),
            )
            .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.5))
            .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=0.3))
            .add(PositionLimit(weight=50.0))
            .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.03))
        )
        ik = IKSolver(config, robot=robot, target_links=target_link_names, device=device)
        ik.set_weight("position_cost_0", [0.0, 1.5])
        ik.set_weight("rotation_cost_0", [0.0, 1.5])

        active_mask = np.zeros(robot.spec.num_actuated_joints, dtype=np.float32)
        active_mask[ancestor_actuated[right_link_idx]] = 1.0
        ik.set_active_joint_mask(active_mask.tolist())

        init_q_np = robot.spec.zero_q.reshape(1, -1).astype(np.float32)
        init_q = wp.from_numpy(init_q_np, dtype=wp.float32, device=device)
        init_state = robot.state(q=init_q)
        robot.forward_kinematics(init_state)

        T_world_left = init_state.get_T_world_link(left_link_idx).numpy().astype(np.float32)
        T_world_right = init_state.get_T_world_link(right_link_idx).numpy().copy().astype(np.float32)
        T_world_right[0, 0] += 0.05
        targets = wp.from_numpy(np.stack([T_world_left, T_world_right], axis=1), dtype=wp_vec7, device=device)

        for _ in range(3):
            state = ik.solve(targets, init_state=init_state, prev_state=init_state)
            solved_q = state.q.numpy()[0]
            for act_idx in left_only_actuated:
                assert solved_q[act_idx] == init_q_np[0, act_idx], (
                    f"Joint {robot.spec.actuated_joint_names[act_idx]} (idx={act_idx}) "
                    f"changed from {init_q_np[0, act_idx]} to {solved_q[act_idx]}"
                )


# === Base mask: world-frame translation lock ===


class TestIKBaseMask:
    def test_ik_set_active_base_mask_locks_world_xy(self):
        """Masking base xy holds a floating Panda's base in place on an unreachable target that moves it unmasked."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        link = "panda_hand"

        def _solve(set_mask):
            config = (
                IKSolverConfig(
                    optimize_base=True,
                    base_init_sample_range=(0.0, 0.0, 0.0),
                    solver=PopulationSolverConfig(
                        stages=[
                            Stage(16, 64, LMOptimizerConfig(lm_lambda=10.0)),
                            Stage(16, 4, LMOptimizerConfig(lm_lambda=1.0)),
                            Stage(0, 1),
                        ],
                        cuda_graph_mode="none",
                    ),
                    sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=0.3),
                )
                .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.5))
                .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=0.3))
                .add(PositionLimit(weight=50.0))
            )
            ik = IKSolver(config, robot=robot, target_links=link, device=device)
            ik.warmup(batch_size=1)
            if set_mask:
                ik.set_active_base_mask([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
            ref_xyz_wxyz = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            target_np = np.array([[1.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            target = wp.from_numpy(target_np[:, None], dtype=wp_vec7, device=device)
            init_state = robot.state(
                q=wp.from_numpy(
                    np.zeros((1, robot.num_actuated_joints), dtype=np.float32), dtype=wp.float32, device=device
                ),
                T_world_base=wp.from_numpy(ref_xyz_wxyz, dtype=wp_vec7, device=device),
            )
            init_state.has_floating_base = True
            solved = ik.solve(target, init_state=init_state, rest_state=init_state)
            solved_fk = robot.forward_kinematics(solved)
            link_idx = robot.link_names.index(link)
            solved_xyz = solved_fk.get_T_world_link(link_idx).numpy()[0, :3]
            pos_err = float(np.linalg.norm(solved_xyz - target_np[0, :3]))
            solved_base_xy = solved.T_world_base.numpy()[0, :2]
            xy_drift = float(np.linalg.norm(solved_base_xy))
            return xy_drift, pos_err

        free_drift, free_pos_err = _solve(set_mask=False)
        assert free_drift > 0.3, f"baseline (no mask) should drift to reach target, got drift={free_drift:.4f}"
        assert free_pos_err < 0.05, f"baseline (no mask) should reach target, got pos_err={free_pos_err:.4f}"

        locked_drift, locked_pos_err = _solve(set_mask=True)
        assert locked_drift < 1e-3, f"base xy mask should hard-lock world xy, got drift={locked_drift:.6f}"
        assert locked_pos_err > 0.2, (
            f"locked IK should fail to reach target (proving the lock held), got pos_err={locked_pos_err:.4f}"
        )


class TestIKNearPreset:
    """`presets.near` from random Panda starts: exact as `basic` on far targets, near as `smooth` on close ones."""

    def _trials(self, config: IKSolverConfig, far: bool) -> tuple:
        robot = _get_robot("panda_description")
        ik = IKSolver(config, robot=robot, target_links="panda_hand", device="cpu")
        rng, (lo, hi) = np.random.default_rng(0), robot.spec.actuated_joint_limits.T
        reached, moves = [], []
        for _ in range(20):
            q0 = rng.uniform(lo, hi).astype(np.float32)
            qt = rng.uniform(lo, hi) if far else np.clip(q0 + rng.normal(0, 0.05, q0.shape), lo, hi)
            T = robot.forward_kinematics_numpy(qt.astype(np.float32))[robot.link_names.index("panda_hand")]
            start = robot.state(wp.from_numpy(q0[None], dtype=wp.float32, device="cpu"))
            state = ik.solve_numpy(T, init_state=start, prev_state=start)
            reached.append(bool(ik.compute_metrics_numpy(state, T, 1e-3, 0.01).success[0]))
            moves.append(float(np.abs(state.q.numpy()[0, :7] - q0[:7]).max()))
        return np.mean(reached), np.median(moves)

    def test_reaches_like_basic_and_stays_near_like_smooth(self):
        far = {name: self._trials(getattr(presets, name), far=True)[0] for name in ("near", "smooth", "basic")}
        assert far["near"] >= far["basic"] - 0.05
        assert far["near"] > far["smooth"]
        close = {name: self._trials(getattr(presets, name), far=False) for name in ("near", "basic")}
        assert close["near"][0] == 1.0
        assert close["near"][1] < 0.2 < close["basic"][1]


class TestIKFixedBase:
    """A Panda placed at `T_world_base` (yaw 0.6 rad, off the origin), solving world targets."""

    T_WORLD_BASE = np.array([0.4, -0.2, 0.8, np.cos(0.3), 0.0, 0.0, np.sin(0.3)], np.float32)
    T_BASE_TARGET = np.array([[0.45, 0.1, 0.4, 0.0, 1.0, 0.0, 0.0], [0.35, -0.15, 0.5, 0.0, 1.0, 0.0, 0.0]], np.float32)
    IDENTITY = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], np.float32), (2, 1))

    def _setup(self, config: IKSolverConfig):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        T_world_target = tf_mat_to_pose7(pose7_to_tf_mat(self.T_WORLD_BASE) @ pose7_to_tf_mat(self.T_BASE_TARGET))
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (2, 1))
        init = robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device))
        return robot, IKSolver(config, robot=robot, target_links="panda_hand", device=device), T_world_target, init

    def test_matches_the_base_frame_solve_and_resets(self):
        """The placed solve matches the origin solve; a later one without the base resets, reusing both states."""
        _, ik, T_world_target, init = self._setup(presets.single_candidate)
        _, origin_ik, _, _ = self._setup(presets.single_candidate)
        q_origin = origin_ik.solve_numpy(self.T_BASE_TARGET, init_state=init, prev_state=init).q.numpy()
        out = ik.robot.state(q=wp.clone(init.q))
        placed = ik.solve_numpy(
            T_world_target, init_state=init, prev_state=init, out_state=out, T_world_base=self.T_WORLD_BASE
        )
        _close(placed.q.numpy(), q_origin, 1e-3)  # float32 rounding of the world targets
        _close(out.T_world_base.numpy(), np.tile(self.T_WORLD_BASE, (2, 1)), 1e-6)
        prev = ik.robot.state(q=wp.clone(placed.q))
        wp.copy(prev.T_world_base, placed.T_world_base)  # a placed result, not a floating base
        back = ik.solve_numpy(self.T_BASE_TARGET, init_state=init, prev_state=prev, out_state=out)
        assert np.all(ik.compute_metrics_numpy(back, self.T_BASE_TARGET, 1e-3, 0.01).success)
        _close(out.T_world_base.numpy(), self.IDENTITY, 1e-7)

    def test_numpy_joints_and_matrices_solve_as_states_and_poses(self):
        """Numpy joints, one row for the batch, and 4x4 target and base give the `RobotState` and 7D solve's answer."""
        _, ik, T_world_target, init = self._setup(presets.single_candidate)
        _, ref_ik, _, _ = self._setup(presets.single_candidate)
        T_world_target, T_world_base = pose7_to_tf_mat(T_world_target), pose7_to_tf_mat(self.T_WORLD_BASE)
        want = ref_ik.solve_numpy(
            tf_mat_to_pose7(T_world_target),
            init_state=init,
            prev_state=init,
            T_world_base=tf_mat_to_pose7(T_world_base),
        )
        q = init.q.numpy()
        got = ik.solve_numpy(T_world_target, init_state=q[0], prev_state=q, T_world_base=T_world_base)
        _close(got.q.numpy(), want.q.numpy(), 0.0)
        assert np.all(ik.compute_metrics_numpy(got, T_world_target, 1e-3, 0.01).success)

    def test_floating_base_rejects_it(self):
        _, ik, T_world_target, _ = self._setup(dataclasses.replace(presets.basic, optimize_base=True))
        with pytest.raises(ValueError, match="T_world_base fixes the base"):
            ik.solve_numpy(T_world_target, T_world_base=self.T_WORLD_BASE)


# === Validation behavior ===


class TestIKConfigValidation:
    def test_unknown_link_raises(self):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        with pytest.raises(ValueError, match=r"not in robot\.link_names"):
            IKSolver(presets.basic, robot=robot, target_links="definitely_not_a_link", device=device)


class TestIKTargetValidation:
    def test_warp_contract(self):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        ik = IKSolver(presets.basic, robot=robot, target_links="panda_hand", device=device)

        with pytest.raises(TypeError, match="wp_vec7"):
            ik.solve(wp.zeros((1, 1), dtype=wp.float32, device=device))
        with pytest.raises(ValueError, match="logical shape"):
            ik.solve(wp.from_numpy(np.zeros((1, 7), dtype=np.float32), dtype=wp_vec7, device=device))
        with pytest.raises(ValueError, match="target count"):
            ik.solve(wp.from_numpy(np.zeros((1, 2, 7), dtype=np.float32), dtype=wp_vec7, device=device))

    def test_device_contract(self):
        if not wp.is_cuda_available():
            pytest.skip("requires distinct CPU and CUDA devices")
        robot = _get_robot("panda_description")
        ik = IKSolver(presets.basic, robot=robot, target_links="panda_hand", device="cuda:0")
        target = wp.from_numpy(np.zeros((1, 1, 7), dtype=np.float32), dtype=wp_vec7, device="cpu")
        with pytest.raises(ValueError, match="must be on"):
            ik.solve(target)

    def test_adapter_shapes(self):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        ik = IKSolver(presets.basic, robot=robot, target_links="panda_hand", device=device)

        with pytest.raises(ValueError, match=r"shape \(\.\.\., 7\)"):
            ik.solve_numpy(np.zeros((1, 6), dtype=np.float32))
        with pytest.raises(ValueError, match=r"shape \(\.\.\., 4, 4\)"):
            ik.solve_torch(torch.zeros((1, 3, 3), dtype=torch.float32))  # shape is checked before device

    def test_compute_costs_uses_warp_contract(self):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _get_robot("panda_description")
        ik = IKSolver(presets.basic, robot=robot, target_links="panda_hand", device=device)
        state = robot.state(q=wp.zeros((1, robot.num_actuated_joints), dtype=wp.float32, device=device))
        with pytest.raises(TypeError, match="wp_vec7"):
            ik.compute_costs(state, wp.zeros((1, 1), dtype=wp.float32, device=device))


# === Heterogeneous multi-scene collision IK (slow; local only) ===

from pathlib import Path as _Path  # noqa: E402

from robokit.costs.dense.rotation_cost import RotationCost as _RotationCost  # noqa: E402
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost  # noqa: E402
from tests.helpers.motion_plan.hetero_scenes import (  # noqa: E402
    EE_LINK,
    SCENE_IDS,
    build_multi_scene,
    build_single_scene,
    sample_targets,
)


def _collision_robot() -> Robot:
    if "panda_collision" not in _robot_cache:
        _robot_cache["panda_collision"] = Robot.load(
            load_robot_description("panda_description"),
            load_collision_spheres=True,
            collision_spheres_path=_Path(__file__).resolve().parents[2] / "fixtures/franka_collision_spheres.yaml",
        )
    return _robot_cache["panda_collision"]


def _collision_config(
    robot: Robot,
    scene: WarpScene,
    scene_indices: Optional[wp.array],
    solver: PopulationSolverConfig,
    init_sample_range: float,
) -> IKSolverConfig:
    return (
        IKSolverConfig(
            solver=solver, sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=init_sample_range)
        )
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
        .add(_RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
        .add(PositionLimit(weight=50.0))
        .add(SceneCollisionCost(robot, scene=scene, scene_indices=scene_indices, weight=100.0, margin=0.02))
    )


class TestHeterogeneousCollisionIK:
    @pytest.mark.slow
    def test_matches_single_scene(self):
        """num_candidates=1 batched heterogeneous IK equals solving each query alone against its own scene."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _collision_robot()
        start_q, target_pos, target_wxyz = sample_targets(robot, device)
        solver = PopulationSolverConfig(stages=[Stage(40, 1, LMOptimizerConfig(lm_lambda=1.0))], cuda_graph_mode="none")

        multi = build_multi_scene(device)
        scene_indices = wp.from_numpy(np.asarray(SCENE_IDS, np.int32), dtype=wp.int32, device=device)
        ik = IKSolver(
            _collision_config(robot, multi, scene_indices, solver, 0.0),
            robot=robot,
            target_links=EE_LINK,
            device=device,
        )
        init = robot.forward_kinematics(robot.state(q=wp.from_numpy(start_q, dtype=wp.float32, device=device)))
        target = wp.from_numpy(
            np.concatenate([target_pos, target_wxyz], axis=-1)[:, None], dtype=wp_vec7, device=device
        )
        batched_q = ik.solve(target, init_state=init, scene_indices=scene_indices).q.numpy()

        for i, sid in enumerate(SCENE_IDS):
            single = build_single_scene(sid, device)
            ik_i = IKSolver(
                _collision_config(robot, single, None, solver, 0.0), robot=robot, target_links=EE_LINK, device=device
            )
            init_i = robot.forward_kinematics(
                robot.state(q=wp.from_numpy(start_q[i : i + 1], dtype=wp.float32, device=device))
            )
            target_i = wp.from_numpy(
                np.concatenate([target_pos[i : i + 1], target_wxyz[i : i + 1]], axis=-1)[:, None],
                dtype=wp_vec7,
                device=device,
            )
            q_i = ik_i.solve(target_i, init_state=init_i).q.numpy()
            np.testing.assert_allclose(batched_q[i], q_i[0], atol=1e-4)


class TestIKPreviousStateWithSceneCollision:
    @pytest.mark.regression("#430")
    @pytest.mark.parametrize("mode", ["none", "iter", "full"])
    def test_prev_state_does_not_shrink_the_candidate_collision_term(self, mode):
        """Scoring prev_state, one row per target, runs before the multi-candidate solve and must not size its terms."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        robot = _collision_robot()
        far = np.eye(4, dtype=np.float32)[None]
        far[0, :3, 3] = 2.0
        scene = WarpScene(1, device).add("sphere", [0.05], poses=wp.from_numpy(far, dtype=wp.mat44, device=device))
        solver = dataclasses.replace(IKSolverConfig().solver, cuda_graph_mode=mode)
        config = (
            IKSolverConfig(solver=solver)
            .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
            .add(_RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
            .add(SceneCollisionCost(scene=IKContext.SCENE, scene_indices=IKContext.SCENE_INDICES, weight=100.0))
        )
        ik = IKSolver(config, robot, EE_LINK, device=device, scene=scene)
        q = wp.from_numpy(robot.spec.midrange_q.astype(np.float32)[None], dtype=wp.float32, device=device)
        state = robot.forward_kinematics(robot.state(q=q))
        pose = state.T_world_link.numpy()[:, robot.link_names.index(EE_LINK)]
        target = wp.from_numpy(pose[:, None], dtype=wp_vec7, device=device)

        solved = ik.solve(target, prev_state=state, init_state=state).q.numpy()

        np.testing.assert_allclose(solved, q.numpy(), atol=1e-4)  # prev_state already reaches the target
