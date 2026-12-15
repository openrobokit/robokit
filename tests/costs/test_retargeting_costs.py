"""Unit tests for Warp trajectory terms with Jacobian vs autodiff validation."""

import numpy as np
import pytest
import warp as wp

from robokit.costs.autodiff import autodiff_weighted_jacobian
from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
from robokit.costs.sparse.trajectory_retargeting_cost import TrajectoryRetargetingCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.opt.optimizer import sparse_cost_and_gradient
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7
from tests.conftest import dense_jacobian


def random_trajectory(robot, batch_size, num_frames, seed=42):
    """Generate random joint trajectory within limits."""
    rng = np.random.default_rng(seed)
    limits = robot.spec.actuated_joint_limits
    return rng.uniform(limits[:, 0], limits[:, 1], (batch_size, num_frames, robot.spec.num_actuated_joints))


def make_var(robot, q_traj_wp, _device, T_world_base=None):
    """Create trajectory robot variables."""
    return VarValues({VarKey.ROBOT: robot.state(q=q_traj_wp, T_world_base=T_world_base)})


def generate_random_se3_poses(batch_size, num_frames, seed=42):
    """Generate random SE(3) poses with normalized quaternions."""
    rng = np.random.default_rng(seed)
    base_poses = np.zeros((batch_size, num_frames, 7), dtype=np.float32)
    for frame in range(num_frames):
        base_poses[0, frame, :3] = rng.uniform(-0.5, 0.5, 3)
        quat = rng.standard_normal(4)
        quat = quat / np.linalg.norm(quat)
        if quat[0] < 0:
            quat = -quat
        base_poses[0, frame, 3:] = quat
    return base_poses


def generate_all_pairs(num_selected):
    """Generate all pair indices for retargeting."""
    pair_range = np.arange(num_selected, dtype=np.int32)
    pair_rows = np.repeat(pair_range, num_selected)
    pair_cols = np.tile(pair_range, num_selected)
    return np.stack([pair_rows, pair_cols], axis=1)


class TestWarpTrajectorySmoothnessCost:
    """Test TrajectorySmoothnessCost Jacobian validation."""

    def test_jacobian_autodiff_consistency(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        batch_size = 1
        num_frames = 5

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)

        var = make_var(robot, q_traj_wp, device)

        task = TrajectorySmoothnessCost(
            robot=robot,
            num_frames=num_frames,
            weight=1.0,
        )

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)

        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-5)


class TestFrameMaskMultiSeedSizing:
    """Reproduce #108: constructor-sized `frame_mask` reads OOB with multi-candidate batches."""

    @pytest.mark.regression("#108")
    def test_multiseed_cost_rows_match(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        num_frames = 5
        num_candidates = 4
        joint_limits = robot.spec.actuated_joint_limits

        # one limit-violating trajectory (nonzero cost), tiled across candidates
        q_single = random_trajectory(robot, 1, num_frames)
        q_single[0, 0, :5] = joint_limits[:5, 1] + 0.1
        q_traj = np.repeat(q_single, num_candidates, axis=0)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device)

        # Mask is allocated here at batch_size=1 (the base batch).
        task = TrajectoryCost(PositionLimit(robot=robot, weight=2.0), num_frames=num_frames)
        task.init_buffers(wp.get_device(device))

        # Solver runs at the seeded batch (num_candidates) via compute_weighted_cost_and_gradient.
        var = make_var(robot, q_traj_wp, device)
        out_cost = wp.zeros(num_candidates, dtype=wp.float32, device=wp.get_device(device))
        task.compute_weighted_cost_and_gradient(var, out_cost=out_cost)
        cost = out_cost.numpy()

        assert cost[0] != 0.0, "candidate 0 cost should be nonzero"
        assert np.allclose(cost[1:], cost[0]), (
            "extra candidates differ from candidate 0 -> frame_mask out-of-bounds read"
        )


class TestWarpTrajectoryJointPositionLimitCost:
    """Joint limits through the trajectory adapter."""

    def test_jacobian_autodiff_consistency(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        batch_size = 1
        num_frames = 5
        joint_limits = robot.spec.actuated_joint_limits

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj[0, 0, :5] = joint_limits[:5, 1] + 0.1
        q_traj[0, 1, 5:10] = joint_limits[5:10, 0] - 0.1
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)

        var = make_var(robot, q_traj_wp, device)

        task = TrajectoryCost(PositionLimit(robot=robot, weight=2.0), num_frames=num_frames)

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)

        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-5)


class TestWarpTrajectoryPositionCost:
    """Test TrajectoryPositionCost Jacobian validation."""

    def test_jacobian_autodiff_consistency(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        batch_size = 1
        num_frames = 4

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)

        var = make_var(robot, q_traj_wp, device)
        robot_state = var.get(VarKey.ROBOT)
        robot.forward_kinematics(robot_state)
        robot.compute_motion_subspace(robot_state)

        frame_index = robot.spec.link_names.index("fftip")
        T_world_link = robot_state.T_world_link.numpy()
        target_positions = T_world_link[0, :, frame_index, :3].copy()
        rng = np.random.default_rng(seed=42)
        target_positions += rng.uniform(-0.01, 0.01, target_positions.shape)
        target_positions = target_positions[np.newaxis, :, :]
        target_positions_wp = wp.from_numpy(target_positions.astype(np.float32), dtype=wp.float32, device=device)

        task = TrajectoryPositionCost(
            robot=robot,
            frame_index=frame_index,
            target_positions=target_positions_wp,
            weight=2.0,
        )

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)

        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-5)

    def test_multi_link_jacobian_autodiff_consistency(self, shadow_hand_robot, device):
        """One term tracking several links must match autodiff, including the ragged per-link nnz layout."""
        robot = shadow_hand_robot
        batch_size, num_frames = 1, 4

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)
        var = make_var(robot, q_traj_wp, device)
        robot_state = var.get(VarKey.ROBOT)
        robot.forward_kinematics(robot_state)
        robot.compute_motion_subspace(robot_state)

        # deliberately uneven ancestor-dof counts: palm has far fewer than a fingertip
        names = ["palm", "fftip", "mftip", "thtip"]
        link_indices = [robot.spec.link_names.index(name) for name in names]
        assert len({len(np.where(robot.spec.link_ancestor_joints_mask[i])[0]) for i in link_indices}) > 1

        rng = np.random.default_rng(seed=7)
        targets = robot_state.T_world_link.numpy()[0][:, link_indices, :3].copy()[None]
        targets += rng.uniform(-0.01, 0.01, targets.shape)
        targets_wp = wp.from_numpy(targets.astype(np.float32), dtype=wp.float32, device=device)

        task = TrajectoryPositionCost(
            robot=robot,
            frame_index=link_indices,
            target_positions=targets_wp,
            weight=2.0,
        )
        assert task.residual_dim == len(names) * num_frames * 3

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)
        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-5)

    def test_multi_link_matches_per_link_tasks(self, shadow_hand_robot, device):
        """A multi-link term's residual must equal the concatenation of one term per link."""
        robot = shadow_hand_robot
        batch_size, num_frames = 1, 4

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)
        var = make_var(robot, q_traj_wp, device)
        robot.forward_kinematics(var.get(VarKey.ROBOT))

        names = ["palm", "fftip", "thtip"]
        link_indices = [robot.spec.link_names.index(name) for name in names]
        rng = np.random.default_rng(seed=11)
        targets = rng.uniform(-0.1, 0.1, (batch_size, num_frames, len(names), 3)).astype(np.float32)

        combined = TrajectoryPositionCost(
            robot=robot,
            frame_index=link_indices,
            target_positions=wp.from_numpy(targets, dtype=wp.float32, device=device),
            weight=2.0,
        )
        combined_residual = combined.compute_weighted_residual(var).numpy()

        per_link = [
            TrajectoryPositionCost(
                robot=robot,
                frame_index=link_idx,
                target_positions=wp.from_numpy(np.ascontiguousarray(targets[:, :, i]), dtype=wp.float32, device=device),
                weight=2.0,
            )
            .compute_weighted_residual(var)
            .numpy()
            for i, link_idx in enumerate(link_indices)
        ]
        np.testing.assert_allclose(combined_residual, np.concatenate(per_link, axis=1), atol=1e-6)

    def test_indexed_targets_match_gathered_targets(self, shadow_hand_robot, device):
        """Indexed canonical points must match a physically gathered target array."""
        robot = shadow_hand_robot
        batch_size, num_frames = 1, 4
        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device)
        var = make_var(robot, q_traj_wp, device)
        robot.forward_kinematics(var.get(VarKey.ROBOT))

        link_indices = [robot.spec.link_names.index(name) for name in ("palm", "fftip", "thtip")]
        target_point_indices = [4, 1, 3]
        canonical_targets = (
            np.random.default_rng(13).uniform(-0.1, 0.1, (batch_size, num_frames, 5, 3)).astype(np.float32)
        )
        gathered_targets = np.ascontiguousarray(canonical_targets[:, :, target_point_indices])

        indexed = TrajectoryPositionCost(
            robot=robot,
            frame_index=link_indices,
            target_positions=wp.from_numpy(canonical_targets, dtype=wp.float32, device=device),
            weight=[1.0, 2.0, 3.0],
            target_point_indices=target_point_indices,
        )
        gathered = TrajectoryPositionCost(
            robot=robot,
            frame_index=link_indices,
            target_positions=wp.from_numpy(gathered_targets, dtype=wp.float32, device=device),
            weight=[1.0, 2.0, 3.0],
        )

        np.testing.assert_array_equal(
            indexed.compute_weighted_residual(var).numpy(),
            gathered.compute_weighted_residual(var).numpy(),
        )

        with pytest.raises(ValueError, match="expected 3 target point indices"):
            TrajectoryPositionCost(
                robot=robot,
                frame_index=link_indices,
                target_positions=canonical_targets,
                target_point_indices=[0, 1],
            )
        with pytest.raises(ValueError, match="less than 5"):
            TrajectoryPositionCost(
                robot=robot,
                frame_index=link_indices,
                target_positions=canonical_targets,
                target_point_indices=[0, 1, 5],
            ).init_buffers(device)


class TestWarpTrajectoryBaseSmoothnessCost:
    """Test floating-base smoothness in TrajectorySmoothnessCost."""

    @pytest.mark.parametrize("order", [1, 2])
    def test_jacobian_autodiff_consistency_floating_base(self, shadow_hand_robot, device, order):
        robot = shadow_hand_robot
        batch_size = 1
        num_frames = 4

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device, requires_grad=True)

        T_world_base_np = generate_random_se3_poses(batch_size, num_frames)
        T_world_base = wp.from_numpy(T_world_base_np, dtype=wp_vec7, device=device, requires_grad=True)

        var = make_var(robot, q_traj_wp, device, T_world_base=T_world_base)

        task = TrajectorySmoothnessCost(
            robot=robot,
            num_frames=num_frames,
            weight=1.0,
            order=order,
            base_weight=[1.0, 0.5, 2.0, 1.5, 0.7, 1.2],
        )

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)

        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-5)

    def test_base_smoothness_is_first_or_second_order(self, shadow_hand_robot):
        with pytest.raises(ValueError, match="order=2"):
            TrajectorySmoothnessCost(shadow_hand_robot, num_frames=5, order=3, base_weight=1.0)


class TestWarpTrajectoryRetargetingCost:
    """Test TrajectoryRetargetingCost Jacobian validation."""

    def test_jacobian_autodiff_consistency(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        batch_size = 1
        num_frames = 5

        fingertip_names = ["thtip", "fftip", "mftip", "rftip", "lftip"]
        robot_link_indices = [i for i, name in enumerate(robot.spec.link_names) if name in fingertip_names]
        target_joint_indices = [4, 8, 12, 16, 20]
        num_selected = len(robot_link_indices)

        q_traj = random_trajectory(robot, batch_size, num_frames)
        q_traj_wp = wp.from_numpy(q_traj.astype(np.float32), dtype=wp.float32, device=device)

        var = make_var(robot, q_traj_wp, device)
        robot_state = var.get(VarKey.ROBOT)
        robot.forward_kinematics(robot_state)
        robot.compute_motion_subspace(robot_state)

        rng = np.random.default_rng(seed=42)
        num_keypoints = 21
        target_keypoints = rng.uniform(-0.1, 0.1, (batch_size, num_frames, num_keypoints, 3)).astype(np.float32)

        pair_indices = generate_all_pairs(num_selected)

        task = TrajectoryRetargetingCost(
            robot=robot,
            target_keypoints=target_keypoints,
            robot_link_indices=robot_link_indices,
            target_joint_indices=target_joint_indices,
            pair_indices=pair_indices,
            position_weight=10.0,
            angle_weight=1.0,
        )

        jacobian_sparse = dense_jacobian(task, var)
        jacobian_autodiff = autodiff_weighted_jacobian(task, var)

        assert np.allclose(jacobian_sparse, jacobian_autodiff.numpy(), atol=1e-4)

    @pytest.mark.parametrize("per_instance", [False, True])
    def test_target_scale_matches_pre_scaled_points(self, shadow_hand_robot, device, per_instance):
        """Match residuals and Jacobians from the legacy pre-scaled targets."""
        robot = shadow_hand_robot
        batch_size = 2 if per_instance else 1
        num_frames = 3
        scales = np.array([1.7, 0.6], dtype=np.float32) if per_instance else np.array([1.7], dtype=np.float32)
        target_scale = wp.from_numpy(scales, dtype=wp.float32, device=device) if per_instance else 1.7
        fingertip_names = ["thtip", "fftip", "mftip", "rftip", "lftip"]
        robot_link_indices = [i for i, name in enumerate(robot.spec.link_names) if name in fingertip_names]
        target_joint_indices = [4, 8, 12, 16, 20]
        num_selected = len(robot_link_indices)
        q = wp.from_numpy(
            random_trajectory(robot, batch_size, num_frames).astype(np.float32), dtype=wp.float32, device=device
        )
        var = make_var(robot, q, device)

        rng = np.random.default_rng(7)
        points = rng.uniform(-0.1, 0.1, (batch_size, num_frames, 21, 3)).astype(np.float32)
        root = points[:, :, :1]
        scaled_points = root + scales[:, None, None, None] * (points - root)
        pair_indices = generate_all_pairs(num_selected)
        scaled_task = TrajectoryRetargetingCost(
            robot=robot,
            target_keypoints=points,
            robot_link_indices=robot_link_indices,
            target_joint_indices=target_joint_indices,
            pair_indices=pair_indices,
            position_weight=3.0,
            angle_weight=2.0,
            target_scale=target_scale,
        )
        legacy_task = TrajectoryRetargetingCost(
            robot=robot,
            target_keypoints=scaled_points,
            robot_link_indices=robot_link_indices,
            target_joint_indices=target_joint_indices,
            pair_indices=pair_indices,
            position_weight=3.0,
            angle_weight=2.0,
        )

        scaled_residual = scaled_task.compute_weighted_residual(var).numpy()
        legacy_residual = legacy_task.compute_weighted_residual(var).numpy()
        np.testing.assert_allclose(scaled_residual, legacy_residual, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(
            dense_jacobian(scaled_task, var),
            dense_jacobian(legacy_task, var),
            rtol=2e-5,
            atol=2e-6,
        )


class TestFrameValidityMask:
    """A per-frame validity mask must zero padded frames'/pairs' residuals, leaving the valid rows byte-identical."""

    def test_retargeting_masks_residual_and_jacobian(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        links = [i for i, name in enumerate(robot.spec.link_names) if name in {"thtip", "fftip"}]
        q = wp.from_numpy(random_trajectory(robot, 2, 5).astype(np.float32), dtype=wp.float32, device=device)
        var = make_var(robot, q, device)
        points = np.random.default_rng(3).uniform(-0.1, 0.1, (2, 5, 21, 3)).astype(np.float32)
        task = TrajectoryRetargetingCost(robot, points, links, [4, 8], [[0, 1]])
        residual = task.compute_weighted_residual(var).numpy().copy()
        jacobian = task.compute_weighted_sparse_jacobian_values(var).numpy().copy()
        task.set_valid_lengths(np.array([3, 4]))
        masked_residual = task.compute_weighted_residual(var).numpy()
        masked_jacobian = task.compute_weighted_sparse_jacobian_values(var).numpy()
        for batch, length in enumerate((3, 4)):
            np.testing.assert_array_equal(masked_residual[batch, : length * 4], residual[batch, : length * 4])
            np.testing.assert_array_equal(
                masked_jacobian[batch, : length * jacobian.shape[1] // 5],
                jacobian[batch, : length * jacobian.shape[1] // 5],
            )
            assert not masked_residual[batch, length * 4 :].any()
            assert not masked_jacobian[batch, length * jacobian.shape[1] // 5 :].any()

    def test_single_frame_mask_zeros_padded_frames(self, shadow_hand_robot, device):
        robot = shadow_hand_robot
        num_dofs = robot.spec.num_actuated_joints
        q = wp.from_numpy(random_trajectory(robot, 2, 5).astype(np.float32), dtype=wp.float32, device=device)
        dense = ConfigurationCost(robot=robot, rest_q=robot.spec.midrange_q, weight=0.1)
        task = TrajectoryCost(dense, num_frames=5)
        task.init_buffers(device)
        unmasked = task.compute_weighted_residual(make_var(robot, q, device)).numpy().copy()
        task.set_valid_lengths(np.array([3, 4]))
        masked = task.compute_weighted_residual(make_var(robot, q, device)).numpy()
        np.testing.assert_array_equal(masked[0, : 3 * num_dofs], unmasked[0, : 3 * num_dofs])
        assert (masked[0, 3 * num_dofs :] == 0).all()
        np.testing.assert_array_equal(masked[1, : 4 * num_dofs], unmasked[1, : 4 * num_dofs])
        assert (masked[1, 4 * num_dofs :] == 0).all()


class TestFusedTrajectoryPositionCost:
    @pytest.mark.parametrize(
        ("name", "frames", "floating", "valid"),
        [
            ("ur5e", 4, False, None),  # one warp
            ("ur5e", 31, True, [31, 20, 25]),  # eight warps of a block, a floating base, invalid frames
            ("panda", 4, False, None),  # a finger link moved by a mimic joint
        ],
    )
    def test_matches_unfused(self, name: str, frames: int, floating: bool, valid, device):
        # two links' positions per frame vs indexed targets: the fused cost and Jᵀr, FusedGD's and FusedLBFGS's steps
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robot_descriptions.loaders.yourdfpy import load_robot_description

        from robokit.assets.robots.arms import ur5e
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.robo import Robot
        from tests.fused_optimizers import FusedGD, FusedLBFGS

        robot = Robot.load(str(ur5e.URDF_PATH) if name == "ur5e" else load_robot_description("panda_description"))
        rng, lim, B = np.random.default_rng(3), robot.spec.actuated_joint_limits, 3
        q = (lim.mean(1) + 0.2 * rng.normal(size=(B, frames, len(lim)))).astype(np.float32)
        base = np.tile(np.array([0.1, 0, 0.2, 0.96, 0.0, 0.28, 0.0], np.float32), (B, frames, 1)) if floating else None
        names = ["panda_hand", "panda_rightfinger"] if name == "panda" else robot.spec.link_names[-2:]
        links = [robot.spec.link_names.index(n) for n in names]
        q_t = (q + 0.2 * rng.normal(size=q.shape)).reshape(B * frames, -1).astype(np.float32)
        points = robot.forward_kinematics_numpy(q_t)[:, links, :3].reshape(B, frames, 2, 3)[:, :, ::-1]

        def terms() -> list:
            t = TrajectoryPositionCost(robot, links, points.copy(), weight=[3.0, 1.5], target_point_indices=[1, 0])
            t.init_buffers(device)
            if valid is not None:
                t.set_valid_lengths(np.array(valid, np.int32))
            return [t]

        def var(x: np.ndarray) -> VarValues:
            T = None if base is None else wp.from_numpy(base, dtype=wp_vec7, device=device)
            state = robot.state(q=wp.from_numpy(x, dtype=wp.float32, device=device), T_world_base=T)
            return VarValues({VarKey.ROBOT: state})

        D = var(q).tangent_dim

        def cost_and_gradient(x: np.ndarray) -> tuple:
            v, (c, g) = var(x), (wp.zeros(B, device=device), wp.zeros((B, D), device=device))
            for t in terms():
                sparse_cost_and_gradient(t, v, out_cost=c, out_gradient=g)
            return c.numpy(), g.numpy()

        # the fused cost and Jᵀr at q
        gd = FusedGD(terms(), GDOptimizerConfig(fused=True, max_iter=8, early_stopping_interval=0))
        gd.reset_fused(var(q))
        assert gd.fused
        c_fu, g_fu = wp.zeros(B, device=device), wp.zeros((B, D), device=device)
        gd._fused.evaluate(var(q), c_fu, g_fu)
        c0, g0 = cost_and_gradient(q)
        np.testing.assert_allclose(c_fu.numpy(), c0, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(g_fu.numpy(), g0, rtol=1e-3, atol=1e-4 * np.abs(g0).max())
        # FusedGD's steps as GDOptimizer's, the joints and the base
        out = []
        for cls in (GDOptimizer, FusedGD):
            v = var(q)
            opt = cls(
                terms(), GDOptimizerConfig(fused=False, max_iter=8, learning_rate=1e-2, early_stopping_interval=0)
            )
            state = v.get(VarKey.ROBOT)
            out.append((opt.solve(v)[1].numpy(), state.q.numpy(), state.T_world_base.numpy()))
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-4)
        np.testing.assert_allclose(out[1][2], out[0][2], atol=1e-4)
        if floating:  # (the Armijo reference below steps the joints alone)
            return
        # FusedLBFGS's first step: Armijo's largest passing trial on -g
        cfg = LBFGSOptimizerConfig(fused=True, max_iter=1, early_stopping_interval=0)
        v = var(q)
        lbfgs = FusedLBFGS(terms(), cfg)
        lbfgs.solve(v)
        assert lbfgs.fused
        g = g0.reshape(q.shape)
        for b in range(B):
            passing = [a for a in sorted(cfg.line_search_alphas, reverse=True)
                       if cost_and_gradient(q - a * g)[0][b] <= c0[b] - cfg.wolfe_c1 * a * float((g[b] ** 2).sum())]  # fmt: skip
            np.testing.assert_allclose(v.get(VarKey.ROBOT).q.numpy()[b], q[b] - passing[0] * g[b], atol=1e-4)
