# pyright: reportArgumentType=false
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
import warp as wp

import robokit.costs.sparse.trajectory_self_collision_cost as self_collision_module
from robokit.costs.cost import VarKey
from robokit.costs.sparse.trajectory_self_collision_cost import (
    _CULL_THREADS,
    _PAIR_THREADS,
    TrajectorySelfCollisionCost,
    _culled_deepest_pair_kernel,
    _deepest_pair_kernel,
    _max_residual_kernel,
)
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import pose7_to_tf_mat


class TestTrajectorySelfCollisionCost:
    @pytest.mark.parametrize("max_linear", [False, True])
    def test_streamed_max_ignores_trailing_nan(self, device: str, max_linear: bool):
        torch = pytest.importorskip("torch")
        centers = np.array([[[[0, 0, 0], [0.5, 0, 0], [np.nan, 0, 0], [3, 0, 0]]]], dtype=np.float32)
        pairs = np.tile(np.array([0, 3], dtype=np.int32), (_PAIR_THREADS + 1, 1))
        pairs[0], pairs[-1] = [0, 1], [0, 2]  # the same CUDA lane first sees a collision, then a NaN
        maximum = wp.zeros(1, dtype=wp.float32, device=device)
        wp.launch_tiled(
            _max_residual_kernel,
            dim=[1],
            inputs=[
                wp.array(centers, dtype=wp.vec3, device=device),
                wp.full(4, 0.5, dtype=wp.float32, device=device),
                wp.array(pairs, dtype=wp.int32, device=device),
                0.0,
                1,
                3.0,
                False,
                wp.zeros((1, 1), dtype=wp.uint8, device=device),
                wp.ones((1, 4), dtype=wp.int32, device=device),
                wp.ones(len(pairs), dtype=wp.int32, device=device),
                max_linear,
            ],
            outputs=[maximum],
            block_dim=_PAIR_THREADS,
            device=device,
        )
        expected = np.sqrt(np.float32(3.0)) if max_linear else np.float32(1.5)
        torch.testing.assert_close(maximum.numpy(), np.array([expected]), rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("penalty", ["squared", "max_linear"])
    @pytest.mark.parametrize("weight", [3.0, -2.0, 0.0, np.nan, np.inf])
    def test_streamed_max_matches_dense_residuals(
        self, panda_robot_with_collision: Robot, device: str, penalty: Literal["squared", "max_linear"], weight: float
    ):
        torch = pytest.importorskip("torch")
        robot = panda_robot_with_collision
        q = wp.array(np.tile(robot.spec.midrange_q.astype(np.float32), (2, 4, 1)), device=device)
        state = robot.state(q=q)
        robot.transform_collision_spheres(state)
        centers = state.collision_sphere_centers_world.numpy()
        centers[0, 1, 0] = np.nan
        centers[1, 0] = np.nan
        state.collision_sphere_centers_world.assign(centers)
        task = TrajectorySelfCollisionCost(robot, 4, weight=weight, margin=1.0, penalty=penalty)
        task.init_buffers(device)
        task.use_mask = True
        task.frame_mask = wp.array(
            np.array([[1, 2, 0, 255], [1, 1, 0, 1]], dtype=np.uint8), dtype=wp.uint8, device=device
        )
        initial = np.array([0.25, 0.5], dtype=np.float32)
        maximum = wp.array(initial, device=device)
        var = VarValues({VarKey.ROBOT: state})
        task._accumulate_max_residual(var, maximum)
        assert task._argmax is None  # scoring needs neither a pair-index buffer nor dense residual storage
        dense = task.compute_weighted_residual(var).numpy()
        expected = np.maximum(initial, np.where(dense > 0.0, dense, 0.0).max(axis=1))
        torch.testing.assert_close(maximum.numpy(), expected, rtol=0.0, atol=0.0)

    def test_deepest_pair_culls_by_current_radii(
        self, panda_robot_with_collision: Robot, device: str, monkeypatch: pytest.MonkeyPatch
    ):
        """The culled deepest-pair scan finds far links once a sphere grows into one and its bound is reassigned."""
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(self_collision_module, "_CULL_PAIRS", 0)  # culled though one Panda has few pairs
        robot = panda_robot_with_collision
        state = robot.state(q=wp.array(np.tile(robot.spec.midrange_q.astype(np.float32), (1, 2, 1)), device=device))
        robot.transform_collision_spheres(state)
        var = VarValues({VarKey.ROBOT: state})
        task = TrajectorySelfCollisionCost(robot, 2, weight=1.0, margin=0.0, penalty="max_linear")
        task.init_buffers(device)
        centers, pairs = state.collision_sphere_centers_world.numpy()[0, 0], task._active_pairs_np
        far = int(np.argmax(np.linalg.norm(centers[pairs[:, 0]] - centers[pairs[:, 1]], axis=1)))  # only this pair
        mask = np.zeros(task.num_pairs, np.int32)
        mask[far] = 1
        task.pair_mask.assign(mask)
        i, j = pairs[far]
        task._radii_np[i] = np.linalg.norm(centers[i] - centers[j])  # sphere i reaches sphere j's centre
        task._radii_wp.assign(task._radii_np)
        assert not task.compute_weighted_residual(var).numpy().any()  # the stale bound culls the pair
        task._link_radius_wp.assign(task._link_radius())
        maximum = wp.zeros(1, dtype=wp.float32, device=device)
        task._accumulate_max_residual(var, maximum)  # every pair, unculled
        residual = task.compute_weighted_residual(var).numpy()
        expected = np.sqrt(2.0 * task._radii_np[j]).astype(np.float32)
        torch.testing.assert_close(residual, np.full_like(residual, expected), rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(maximum.numpy(), expected[None], rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("mode", ["unfused", "fused", "full", "iter"])
    def test_reused_term_takes_moved_spheres(self, panda_robot_with_collision: Robot, device: str, mode: str):
        """Spheres moved by `set_collision_spheres` after a solve collide in a reused term's next solve, same state."""
        if mode != "unfused" and device == "cpu":
            pytest.skip("trajectories fuse and graphs record on CUDA only")
        spec = panda_robot_with_collision.spec
        links = [spec.link_names.index(x) for x in ("panda_link0", "panda_link5")]
        q = spec.midrange_q.astype(np.float32)
        T = pose7_to_tf_mat(panda_robot_with_collision.forward_kinematics_numpy(q[None], device=device)[0])[links]
        off = [np.linalg.inv(T[1]) @ np.r_[T[0][:3, 3] + [x, 0.0, 0.0], 1.0] for x in (0.15, 0.10)]  # on link 5
        spec = replace(  # a sphere 5 cm wide at link 0's origin, one 15 cm off it on link 5: 5 cm apart
            spec,
            local_collision_sphere_centers=np.array([[0.0, 0.0, 0.0], off[0][:3]], np.float32),
            collision_sphere_radii=np.full(2, 0.05, np.float32),
            collision_spheres_link_indices=np.array(links, np.int32),
            self_collision_link_buffers={},
        )
        robot = Robot(spec)
        task = TrajectorySelfCollisionCost(robot, 2, weight=1.0, margin=0.0)
        q = np.tile(q, (1, 2, 1))
        T_world_base = None
        if mode in ("full", "iter"):  # LM's graph replayed on a floating base: fused="auto" runs it unfused (declined)
            config = LMOptimizerConfig(
                max_iter=1, lm_lambda=1e9, linear_solver="cg", fused="auto", cuda_graph_mode=mode
            )
            opt = LMOptimizer([task], config)  # (lm_lambda: no step taken)
            base = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], np.float32), (1, 2, 1))
            T_world_base = wp.array(base, dtype=wp_vec7, device=device)
        else:
            opt = GDOptimizer([task], GDOptimizerConfig(max_iter=1, learning_rate=1e-6, fused=mode == "fused"))
        var = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, device=device), T_world_base=T_world_base)})
        held = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        costs = []
        for moved in (False, True):
            if moved:  # 10 cm off and 10 cm wide: 5 cm into the other
                spec.set_collision_spheres(np.array([[0.0, 0.0, 0.0], off[1][:3]]), np.array([0.05, 0.10]), device)
            cost = float(opt.solve(var)[1].numpy()[0])  # (the same variable: a graph recorded on it replays)
            residual = task.compute_weighted_residual(held).numpy()  # (the held state's world spheres posed anew)
            costs.append([0.5 * float(np.square(residual).sum()), cost])
        assert opt.fused == (mode == "fused")
        assert costs[0] == [0.0, 0.0]
        np.testing.assert_allclose(costs[1], [0.05**2] * 2, rtol=1e-3)  # (both frames' 0.5 (5 cm)^2)

    @pytest.mark.parametrize("floating", [False, True])
    def test_masked_fill_preserves_shared_offsets(self, panda_robot_with_collision: Robot, device: str, floating: bool):
        torch = pytest.importorskip("torch")
        robot, batch, frames = panda_robot_with_collision, 2, 4
        q = robot.spec.midrange_q + np.random.default_rng(3).normal(
            0.0, 0.05, (batch, frames, robot.num_actuated_joints)
        )
        q_wp = wp.array(q.astype(np.float32), device=device)
        T_world_base = None
        if floating:
            T_world_base = wp.array(
                np.tile(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32), (batch, frames, 1)),
                dtype=wp_vec7,
                device=device,
            )
        task = TrajectorySelfCollisionCost(robot, frames, weight=3.0, margin=1.0, penalty="max_linear")
        task.init_buffers(device)
        task.set_valid_lengths(np.array([3, 1]))
        var = VarValues({VarKey.ROBOT: robot.state(q=q_wp, T_world_base=T_world_base)})
        expected_residual = task.compute_weighted_residual(var).numpy()
        expected_values = task.compute_weighted_sparse_jacobian_values(var).numpy()
        residual = wp.full((batch, frames + 4), -123.0, dtype=wp.float32, device=device)
        values = wp.full((batch, expected_values.shape[1] + 6), -123.0, dtype=wp.float32, device=device)
        task.fill_residual_and_jacobian(
            VarValues({VarKey.ROBOT: robot.state(q=q_wp, T_world_base=T_world_base)}),
            residual,
            2,
            out_jacobian=values,
            nnz_offset=3,
        )
        actual_residual, actual_values = residual.numpy(), values.numpy()
        torch.testing.assert_close(actual_residual[:, 2:-2], expected_residual, rtol=0.0, atol=0.0)
        torch.testing.assert_close(actual_values[:, 3:-3], expected_values, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(actual_residual[:, [0, 1, -2, -1]], -123.0)
        np.testing.assert_array_equal(actual_values[:, [0, 1, 2, -3, -2, -1]], -123.0)
        for b, length in enumerate([3, 1]):
            np.testing.assert_array_equal(expected_residual[b, length:], 0.0)
            np.testing.assert_array_equal(expected_values.reshape(batch, frames, -1)[b, length:], 0.0)
        assert (expected_residual > 0.0).any()

    @pytest.mark.parametrize("cull", [0, 1])
    @pytest.mark.parametrize("use_mask", [False, True])
    def test_deepest_pair_ties_masks_and_nan(self, device: str, use_mask: bool, cull: int):
        threads = _CULL_THREADS if cull else _PAIR_THREADS
        centers = np.tile(np.array([[0, 0, 0], [0.5, 0, 0], [3, 0, 0]], dtype=np.float32), (1, 4, 1, 1))
        centers[0, 1, 0] = np.nan  # NaN distances never win.
        centers[0, 3, 1, 0] = 3.0  # No penetrating pair.
        pairs = np.tile(np.array([0, 2], dtype=np.int32), (threads + 1, 1))
        pairs[1] = pairs[threads] = [0, 1]
        residual = wp.full((1, 8), -123.0, dtype=wp.float32, device=device)
        argmax = wp.full((1, 4), -123, dtype=wp.int32, device=device)
        groups = [
            wp.array([0, len(pairs)], dtype=wp.int32, device=device),  # one link pair holding every pair
            wp.array([[0, 1]], dtype=wp.int32, device=device),
            wp.array([[0, 1]], dtype=wp.int32, device=device),  # a sphere a link, its anchor
            wp.full(3, 1.0e30, dtype=wp.float32, device=device),  # bounds that never skip the link pair
        ]
        wp.launch_tiled(
            _culled_deepest_pair_kernel if cull else _deepest_pair_kernel,
            dim=[4],
            inputs=[
                wp.array(centers, dtype=wp.vec3, device=device),
                wp.full(3, 0.5, dtype=wp.float32, device=device),
                wp.array(pairs, dtype=wp.int32, device=device),
                *(groups if cull else []),
                0.0,
                4,
                4.0,
                2,
                use_mask,
                wp.array(np.array([[1, 1, 0, 1]], dtype=np.uint8), dtype=wp.uint8, device=device)
                if use_mask
                else None,  # an unused mask must never be read
                wp.ones((4, 3), dtype=wp.int32, device=device),
                wp.ones(len(pairs), dtype=wp.int32, device=device),
            ],
            outputs=[residual, argmax],
            block_dim=threads,
            device=device,
        )
        winner = threads if not cull and wp.get_device(device).is_cuda else 1
        np.testing.assert_array_equal(argmax.numpy(), [[winner, -1, -1 if use_mask else winner, -1]])
        np.testing.assert_array_equal(residual.numpy(), [[-123, -123, 2, 0, 0 if use_mask else 2, 0, -123, -123]])
