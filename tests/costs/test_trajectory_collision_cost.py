from typing import Any, List, Optional

import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.geom import SdfVolume, WarpScene
from robokit.opt import VarValues
from robokit.opt.optimizer import sparse_cost_and_gradient
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.conftest import box_mesh


class TestTrajectoryCollisionCostMargin:
    def test_per_sphere_margin(self, panda_robot_with_collision):
        """A sphere 1 cm above a floor is penalized with a 3 cm margin but not with its own margin of 0."""
        robot, device = panda_robot_with_collision, "cpu"
        q = np.zeros((1, 2, robot.num_actuated_joints), np.float32)
        pose = robot.state(q=wp.array(q[0, :1], dtype=wp.float32, device=device))
        robot.forward_kinematics(pose)
        robot.transform_collision_spheres(pose)
        centers, radii = pose.collision_sphere_centers_world.numpy()[0], robot.spec.collision_sphere_radii
        lowest = int(np.argmin(centers[:, 2] - radii))
        floor = np.eye(4, dtype=np.float32)
        floor[:3, 3] = [*centers[lowest, :2], centers[lowest, 2] - radii[lowest] - 0.02]  # top 1 cm below the sphere
        scene = WarpScene(1, device).add(
            "box", [[1.0, 1.0, 0.01]], poses=wp.array(floor[None], dtype=wp.mat44, device=device)
        )
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        rows = lowest + len(radii) * np.arange(2)
        for margin, penalized in ((0.03, True), (np.where(np.arange(len(radii)) == lowest, 0.0, 0.03), False)):
            task = TrajectoryCollisionCost(robot, scene, 2, weight=1.0, margin=margin)
            residual = task.compute_weighted_residual(values).numpy()[0, rows]
            np.testing.assert_allclose(residual, 0.02 if penalized else 0.0, atol=1e-4)

        # every sphere clear of the floor by more than a 0.1 mm margin: exactly zero, not a culled miss's rounding
        for kw in ({}, {"sweep_steps": 4, "penalty": "smooth"}):
            task = TrajectoryCollisionCost(robot, scene, 2, weight=1.0, margin=1.0e-4, **kw)
            assert not task.compute_weighted_residual(values).numpy().any()
            assert not task.compute_weighted_sparse_jacobian_values(values).numpy().any()
            penetration = wp.zeros(1, dtype=wp.float32, device=device)
            task.accumulate_max_penetration(penetration)
            assert penetration.numpy()[0] == 0.0

        frame_mask = np.array([[[True], [False]]])
        compact = TrajectoryCollisionCost(robot, scene, 2, weight=1.0, margin=0.03, frame_sphere_mask=frame_mask)
        expanded = TrajectoryCollisionCost(
            robot, scene, 2, weight=1.0, margin=0.03, frame_sphere_mask=np.repeat(frame_mask, len(radii), axis=2)
        )
        np.testing.assert_array_equal(
            compact.compute_weighted_residual(values).numpy(), expanded.compute_weighted_residual(values).numpy()
        )
        np.testing.assert_array_equal(
            compact.compute_weighted_sparse_jacobian_values(values).numpy(),
            expanded.compute_weighted_sparse_jacobian_values(values).numpy(),
        )


class TestTrajectoryCollisionCostScene:
    def test_box_and_volume_sweep(self, panda_robot_with_collision):
        """A box and a volume both take the swept speed-metric cost: one row per frame; fused matches sparse."""
        if not wp.is_cuda_available():
            pytest.skip("SDF volumes require CUDA (NanoVDB)")
        torch = pytest.importorskip("torch")
        robot, device, frames = panda_robot_with_collision, "cuda:0", 3
        q = np.broadcast_to(robot.spec.midrange_q, (1, frames, robot.num_actuated_joints)).copy()
        q[:, :, 0] += np.linspace(-0.4, 0.4, frames, dtype=np.float32)
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        state = values.get(VarKey.ROBOT)
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        centers = state.collision_sphere_centers_world.numpy()[0, 1]
        T_world_box = np.eye(4, dtype=np.float32)
        T_world_box[:3, 3] = centers[-1]  # around the hand, which the joints move
        poses = wp.array(T_world_box[None], dtype=wp.mat44, device=device)
        scene = WarpScene(1, device).add("box", np.full((1, 3), 0.1), poses=poses)
        box = trimesh.creation.box(extents=(0.24, 0.24, 0.24)).apply_translation(centers.mean(axis=0))
        volume = SdfVolume.from_mesh(box, voxel_size=0.01, padding=0.1, device=device)
        scene.add("volume", [volume])
        speed_dt = wp.array([0.1], dtype=wp.float32, device=device)
        whole = TrajectoryCollisionCost(
            robot, scene, frames, weight=1.0, margin=0.05, sweep_steps=4, penalty="smooth", speed_dt=speed_dt
        )
        assert whole.residual_dim == frames  # one swept row per frame for the whole scene
        for method in ("compute_weighted_residual", "compute_weighted_sparse_jacobian_values"):
            assert getattr(whole, method)(values).numpy().any()
        cost, ref_cost = wp.zeros(1, dtype=wp.float32, device=device), wp.zeros(1, dtype=wp.float32, device=device)
        gradient = wp.zeros((1, values.tangent_dim), dtype=wp.float32, device=device)
        ref_gradient = wp.zeros_like(gradient)
        whole.compute_weighted_cost_and_gradient(values, out_cost=cost, out_gradient=gradient)
        sparse_cost_and_gradient(whole, values, out_cost=ref_cost, out_gradient=ref_gradient)
        for actual, expected in ((cost, ref_cost), (gradient, ref_gradient)):
            torch.testing.assert_close(torch.from_numpy(actual.numpy()), torch.from_numpy(expected.numpy()))


class TestTrajectoryCollisionCostSwept:
    @pytest.mark.parametrize("floating", [False, True])
    def test_subset_columns_and_geometry_updates(self, panda_robot_with_collision: Robot, device: str, floating: bool):
        """Noncontiguous actuators and body-base columns survive in-place updates and warmed CUDA capture."""
        torch = pytest.importorskip("torch")
        robot, frames = panda_robot_with_collision, 3
        q = np.broadcast_to(robot.spec.midrange_q, (1, frames, robot.num_actuated_joints)).copy()
        base = np.array([0.2, -0.3, 0.1, 0.93, 0.13, -0.17, 0.29], np.float32)
        base[3:] /= np.linalg.norm(base[3:])
        state = robot.state(
            q=wp.array(q, dtype=wp.float32, device=device),
            T_world_base=wp.array(np.tile(base, (1, frames, 1)), dtype=wp_vec7, device=device) if floating else None,
        )
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        sphere = len(robot.spec.collision_sphere_radii) - 1
        center = state.collision_sphere_centers_world.numpy()[0, 0, sphere]
        cy, sy, cp, sp = np.cos(0.5), np.sin(0.5), np.cos(0.35), np.sin(0.35)
        T_world_box = np.eye(4, dtype=np.float32)
        T_world_box[:3, :3] = [[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]]
        T_world_box[:3, 3] = center - T_world_box[:3, :3] @ [0.145, 0.025, -0.04]
        scene = WarpScene(1, device).add(
            "box",
            [[0.10, 0.13, 0.16]],
            poses=wp.array(T_world_box[None], dtype=wp.mat44, device=device),
            scales=wp.array([1.1], dtype=wp.float32, device=device),
            capacity=2,
        )
        active = np.array([6, 2, 4], np.int32)
        tasks = [
            TrajectoryCollisionCost(
                robot,
                scene,
                frames,
                weight=1.0,
                margin=0.15,
                sphere_indices=[sphere],
                active_actuated_indices=indices,
                sweep_steps=4,
                speed_dt=wp.array(np.full(1, 0.1, np.float32), device=device),
            )
            for indices in (None, active)
        ]
        values = VarValues({VarKey.ROBOT: state})
        pattern = tasks[0].compute_sparse_jacobian_pattern(values)
        residuals = [wp.zeros((1, frames), dtype=wp.float32, device=device) for _ in tasks]
        jacobians = [wp.zeros((1, len(pattern.row_indices)), dtype=wp.float32, device=device) for _ in tasks]
        selected = (
            np.concatenate((active, np.arange(robot.num_actuated_joints, robot.num_actuated_joints + 6)))
            if floating
            else active
        )
        graph = None
        original_residual = None
        buffer_names = ("size", "inv_pose", "scale", "offsets")
        pointers, revision = [getattr(scene.data, name).ptr for name in buffer_names], scene.graph_revision
        for updated in (False, True):
            if updated:
                poses = np.tile(T_world_box, (2, 1, 1))
                poses[0, :3, 3] += 0.018 * T_world_box[:3, 0]
                poses[1, :3, 3] += 10.0
                scene.update(
                    0,
                    np.array([[0.12, 0.13, 0.16], [0.1, 0.1, 0.1]], np.float32),
                    np.array([0, 2], np.int32),
                    poses=wp.array(poses, dtype=wp.mat44, device=device),
                    scales=wp.array([1.2, 1.0], dtype=wp.float32, device=device),
                )
                assert [getattr(scene.data, name).ptr for name in buffer_names] == pointers
                assert scene.graph_revision == revision
            for index, task in enumerate(tasks):
                if updated and graph is not None and index == 1:
                    wp.capture_launch(graph)
                else:
                    task.fill_residual_and_jacobian(values, residuals[index], 0, out_jacobian=jacobians[index])
            actual, expected = (jac.numpy().reshape(frames, -1)[:, selected] for jac in (jacobians[1], jacobians[0]))
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(residuals[1].numpy(), residuals[0].numpy(), rtol=1e-5, atol=1e-6)
            assert np.all(residuals[1].numpy() > 0.0)
            assert np.linalg.norm(actual) > 0.0
            if updated:
                assert original_residual is not None
                assert not np.allclose(residuals[1].numpy(), original_residual)
                continue
            original_residual = residuals[1].numpy().copy()
            dense = np.zeros((frames, values.tangent_dim), np.float32)
            np.add.at(dense, (pattern.row_indices.numpy(), pattern.col_indices.numpy()), jacobians[1].numpy()[0])
            # A stationary path disables the CHOMP speed adjustment, so finite differences check point derivatives.
            base_dim = 6 if floating else 0
            columns = np.concatenate((np.arange(base_dim), active + base_dim))
            eps = 1e-3
            for column in columns + robot.num_actuated_joints + base_dim:
                delta = np.zeros((1, values.tangent_dim), np.float32)
                delta[0, column] = eps
                plus = tasks[1].compute_weighted_residual(values.integrate(wp.array(delta, device=device))).numpy()
                minus = tasks[1].compute_weighted_residual(values.integrate(wp.array(-delta, device=device))).numpy()
                torch.testing.assert_close(dense[:, column], ((plus - minus) / (2 * eps))[0], rtol=0.02, atol=5e-4)
            if state.device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    tasks[1].fill_residual_and_jacobian(values, residuals[1], 0, out_jacobian=jacobians[1])
                graph = capture.graph

    @pytest.mark.parametrize("num_spheres", [3, 65])
    def test_masks_and_zero_weights(self, panda_robot_with_collision: Robot, device: str, num_spheres: int):
        """Masked and zero-weight spheres match removing them, including a partial CUDA sphere group."""
        torch = pytest.importorskip("torch")
        robot, frames, batch = panda_robot_with_collision, 4, 4
        scene = WarpScene(1, device).add("box", [[1.0, 1.0, 1.0]])
        q = np.broadcast_to(robot.spec.midrange_q, (batch, frames, robot.num_actuated_joints)).copy()
        q[:, :, 0] += np.linspace(-0.4, 0.4, frames, dtype=np.float32)
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        spheres = np.resize(np.arange(len(robot.spec.collision_sphere_radii) - 1, -1, -1, dtype=np.int32), num_spheres)
        weight = np.where(np.arange(num_spheres) % 3 == 1, 0.0, 2.0).astype(np.float32)
        sphere_mask = np.arange(num_spheres) % 3 != 2
        frame_mask = np.array([[[True], [False], [True], [True]], [[False], [True], [True], [False]]])
        full = TrajectoryCollisionCost(
            robot,
            scene,
            frames,
            weight=weight.tolist(),
            margin=0.05,
            sphere_indices=spheres,
            frame_sphere_mask=frame_mask & sphere_mask,
            sweep_steps=4,
            speed_dt=wp.array(np.full(2, 0.1, np.float32), device=device),
        )
        live = sphere_mask & (weight != 0.0)
        reduced = TrajectoryCollisionCost(
            robot,
            scene,
            frames,
            weight=weight[live].tolist(),
            margin=0.05,
            sphere_indices=spheres[live],
            frame_sphere_mask=frame_mask,
            sweep_steps=4,
            speed_dt=wp.array(np.full(2, 0.1, np.float32), device=device),
        )
        for method in ("compute_weighted_residual", "compute_weighted_sparse_jacobian_values"):
            actual, expected = (getattr(task, method)(values).numpy() for task in (full, reduced))
            assert np.isfinite(actual).all()
            assert np.any(actual != 0.0)
            torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected), rtol=1e-4, atol=1e-5)
            assert np.all(
                actual[np.repeat(~frame_mask[:, :, 0], 2, axis=0).repeat(actual.shape[1] // frames, axis=1)] == 0.0
            )

    def test_gradient_leaves_penetration_for_scoring(self, panda_robot_with_collision: Robot, device: str):
        """The speed-metric gradient ignores stale penetration; a public Jacobian query refreshes it for scoring."""
        torch = pytest.importorskip("torch")
        robot, frames = panda_robot_with_collision, 4
        scene = WarpScene(1, device).add("box", [[1.0, 1.0, 1.0]])
        q = np.broadcast_to(robot.spec.midrange_q, (2, frames, robot.num_actuated_joints)).copy()
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        task = TrajectoryCollisionCost(
            robot,
            scene,
            frames,
            weight=2.0,
            margin=0.05,
            sweep_steps=4,
            speed_dt=wp.array(np.full(2, 0.1, np.float32), device=device),
        )
        task.compute_weighted_sparse_jacobian_values(values)  # allocate the full runtime cache
        task._jac_cache_signed_dist_normal.fill_(wp.vec4(wp.float32(123)))
        cost = wp.zeros(2, dtype=wp.float32, device=device)
        gradient = wp.zeros((2, values.tangent_dim), dtype=wp.float32, device=device)
        task.compute_weighted_cost_and_gradient(values, out_cost=cost, out_gradient=gradient)
        np.testing.assert_array_equal(task._jac_cache_signed_dist_normal.numpy(), 123.0)
        ref_cost = wp.zeros_like(cost)
        ref_gradient = wp.zeros_like(gradient)
        sparse_cost_and_gradient(task, values, out_cost=ref_cost, out_gradient=ref_gradient)
        for actual, expected in ((cost, ref_cost), (gradient, ref_gradient)):
            torch.testing.assert_close(
                torch.from_numpy(actual.numpy()), torch.from_numpy(expected.numpy()), rtol=1e-5, atol=1e-6
            )
        task._query_collision_distances(values)  # scoring refreshes this cache without computing a Jacobian
        penetration = wp.zeros(2, dtype=wp.float32, device=device)
        task.accumulate_max_penetration(penetration)
        assert np.all(penetration.numpy() > 0.0)

    @pytest.mark.parametrize("sweep_steps", [0, 4])
    @pytest.mark.parametrize("columns", [None, [6, 1, 3]])
    def test_direct_gradient_matches_the_jacobian(
        self, panda_robot_with_collision: Robot, device: str, sweep_steps: int, columns: Optional[List[int]]
    ):
        """`direct_gradient`'s pushes per link give the residuals and Jᵀr of the Jacobian, with an empty pattern."""
        torch = pytest.importorskip("torch")
        robot, frames = panda_robot_with_collision, 5
        scene = WarpScene(1, device).add("box", [[0.4, 0.4, 0.4]])
        q = np.broadcast_to(robot.spec.midrange_q, (2, frames, robot.num_actuated_joints)).copy()
        q[:, :, 1] += np.linspace(-0.4, 0.4, frames, dtype=np.float32)
        q[1, :, 3] += 0.3
        values = VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))})
        tasks = [
            TrajectoryCollisionCost(robot, scene, frames, sweep_steps=sweep_steps, active_actuated_indices=columns)
            for _ in range(2)
        ]
        tasks[1].direct_gradient = True
        assert len(tasks[1].compute_sparse_jacobian_pattern(values).row_indices) == 0
        pattern = tasks[0].compute_sparse_jacobian_pattern(values)
        rows, cols = pattern.row_indices.numpy(), pattern.col_indices.numpy()
        residual = wp.zeros((2, tasks[0].residual_dim), dtype=wp.float32, device=device)
        jacobian = wp.zeros((2, len(rows)), dtype=wp.float32, device=device)
        tasks[0].fill_residual_and_jacobian(values, residual, 0, out_jacobian=jacobian)
        r, j = residual.numpy(), jacobian.numpy()
        expected = np.zeros((2, values.tangent_dim), np.float32)
        for b in range(2):
            np.add.at(expected[b], cols, j[b] * r[b, rows])
        direct = wp.zeros((2, tasks[1].residual_dim + 3), dtype=wp.float32, device=device)
        gradient = wp.zeros((2, values.tangent_dim), dtype=wp.float32, device=device)
        tasks[1].fill_residual_and_jacobian(values, direct, 3)
        tasks[1].add_weighted_gradient(values, direct, 3, gradient)
        assert np.any(r != 0.0)
        assert np.any(expected != 0.0)
        torch.testing.assert_close(torch.from_numpy(direct.numpy()[:, 3:]), torch.from_numpy(r), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.from_numpy(gradient.numpy()), torch.from_numpy(expected), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("sweep_steps", [0, 4])
    @pytest.mark.parametrize("speed_metric", [False, True])
    def test_distance_query_matches_jacobian_cache(
        self, panda_robot_with_collision: Robot, device: str, sweep_steps: int, speed_metric: bool
    ):
        """Query-only scoring grows and fills the same caches as the public Jacobian path."""
        torch = pytest.importorskip("torch")
        robot, frames = panda_robot_with_collision, 4
        scene = WarpScene(1, device).add("box", [[0.4, 0.4, 0.4]])
        q = np.broadcast_to(robot.spec.midrange_q, (2, frames, robot.num_actuated_joints)).copy()
        q[:, :, 1] += np.linspace(-0.4, 0.4, frames, dtype=np.float32)
        state = robot.state(q=wp.array(q, dtype=wp.float32, device=device))
        values = VarValues({VarKey.ROBOT: state})
        task = TrajectoryCollisionCost(
            robot,
            scene,
            frames,
            sweep_steps=sweep_steps,
            speed_dt=wp.array(np.full(2, 0.1, np.float32), device=device) if speed_metric else None,
        )
        cache_names = ("_jac_cache_world_center", "_jac_cache_signed_dist_normal", "_jac_cache_sweep_fraction")
        task.compute_weighted_residual(values)
        assert all(getattr(task, name) is None for name in cache_names)
        if speed_metric:
            task.compute_weighted_sparse_jacobian_values(values, query_penetration=False)
            assert all(getattr(task, name) is None for name in cache_names)
        task._query_collision_distances(values)
        caches = [getattr(task, name).numpy() for name in cache_names]
        cache_ptrs = [getattr(task, name).ptr for name in cache_names]
        assert caches[0].shape[0] == 2 * frames * task.num_spheres
        task.compute_weighted_sparse_jacobian_values(values)
        assert [getattr(task, name).ptr for name in cache_names] == cache_ptrs
        for name, expected in zip(cache_names, caches):
            torch.testing.assert_close(
                torch.from_numpy(getattr(task, name).numpy()), torch.from_numpy(expected), rtol=0.0, atol=0.0
            )
        if state.q.device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                task._query_collision_distances(values)
            assert capture.graph is not None
            wp.capture_launch(capture.graph)
            assert [getattr(task, name).ptr for name in cache_names] == cache_ptrs
        task.init_buffers(device)
        assert all(getattr(task, name) is None for name in cache_names)


class TestFusedTrajectoryCollision:
    @pytest.mark.parametrize(
        ("kind", "frames", "floating"),
        [  # 2 frames: a warp's 32 threads; 4: a block of two warps; 56 (in 48 KiB): its joint poses cached
            ("speed", 2, False),
            ("speed", 4, True),
            ("speed", 56, True),
            ("negative", 2, False),  # the speed cost at weight -1: its square's gradient, though r < 0
            ("sweep", 4, False),
            ("sweep", 4, True),
            ("sweep", 56, False),
            ("waypoint", 2, False),
            ("mesh", 2, False),  # the boxes as a plain mesh geometry (unswept)
            ("mesh", 4, True),
            ("self", 2, False),
            ("self", 4, True),
            ("self_max", 4, False),
            ("self_max", 2, True),
            ("both", 31, False),  # the world's and the self spheres past 48 KiB: windows
        ],
    )
    def test_matches_unfused(
        self, panda_robot_with_collision: Robot, kind: str, frames: int, floating: bool, monkeypatch: pytest.MonkeyPatch
    ):
        # the fused cost and Jᵀr (a frame's spheres in its slot, the swept cost's neighbors in theirs), then the solves
        if not wp.is_cuda_available():
            pytest.skip("the fused functions run on CUDA")
        from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
        from robokit.helpers.motion_plan.constant_step import TimingVar
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from tests.fused_optimizers import FusedGD, FusedLBFGS

        robot, device, B = panda_robot_with_collision, "cuda:0", 3
        monkeypatch.setattr(wp.get_device(device), "max_shared_memory_per_block", 48 * 1024)  # (any device's budget)
        rng, lim = np.random.default_rng(2), robot.spec.actuated_joint_limits
        mid = robot.spec.midrange_q.astype(np.float32)
        q = (mid + rng.normal(0, 0.15, (B, frames, len(mid))) * np.linspace(1, 3, frames)[:, None]).astype(np.float32)
        q = np.clip(q, lim[:, 0], lim[:, 1]).astype(np.float32)
        if kind.startswith("self") or kind == "both":  # elbow folded: the hand near the base
            q[..., 3] = lim[3, 0] + 0.05
        base = np.tile(np.array([0.05, -0.1, 0.02, 0.98, 0.0, 0.0, 0.2], np.float32), (B, frames, 1))
        base[..., 3:] /= np.linalg.norm(base[..., 3:], axis=-1, keepdims=True)
        base[..., 0] += np.linspace(0, 0.1, frames)  # a moving base

        def robot_state(x: np.ndarray) -> Any:
            T = wp.array(base, dtype=wp_vec7, device=device) if floating else None
            return robot.state(q=wp.array(x, dtype=wp.float32, device=device), T_world_base=T)

        state = robot_state(q)
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        centers = state.collision_sphere_centers_world.numpy()[0, frames // 2]
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[:, :3, 3] = centers[[-3, len(centers) // 2]] + [0.03, -0.02, 0.01]  # off center: one closest face
        scene = WarpScene(1, device).add(
            "box", np.full((2, 3), 0.06), poses=wp.array(poses, dtype=wp.mat44, device=device)
        )
        if kind == "mesh":
            scene = WarpScene(1, device).add("mesh", [box_mesh(0.06, c) for c in poses[:, :3, 3]])
        timing = TimingVar.full(B, 0.1, device)

        def terms() -> list:
            if kind == "both":
                return [
                    TrajectoryCollisionCost(
                        robot, scene, frames, 2.0, 0.03, sweep_steps=4, penalty="smooth", speed_dt=timing.dt
                    ),
                    TrajectorySelfCollisionCost(robot, frames, 30.0, 0.05, "max_linear"),
                ]
            if kind in ("speed", "negative"):
                weight = -1.0 if kind == "negative" else 2.0
                return [
                    TrajectoryCollisionCost(
                        robot, scene, frames, weight, 0.03, sweep_steps=4, penalty="smooth", speed_dt=timing.dt
                    )
                ]
            if kind in ("sweep", "waypoint", "mesh"):
                steps, penalty = (4, "smooth") if kind == "sweep" else (0, "plain")
                return [TrajectoryCollisionCost(robot, scene, frames, 2.0, 0.03, sweep_steps=steps, penalty=penalty)]
            return [
                TrajectorySelfCollisionCost(
                    robot, frames, 30.0, 0.05, "max_linear" if kind == "self_max" else "squared"
                )
            ]

        def var(x: np.ndarray) -> VarValues:
            return VarValues({VarKey.ROBOT: robot_state(x), VarKey.TIMING: timing})

        D = var(q).tangent_dim

        def cost_and_gradient(x: np.ndarray) -> tuple:
            v, c, g = var(x), wp.zeros(B, device=device), wp.zeros((B, D), device=device)
            for t in terms():
                t.init_buffers(device)
                t.compute_weighted_cost_and_gradient(v, out_cost=c, out_gradient=g)
            return c.numpy(), g.numpy()

        cfg = GDOptimizerConfig(fused=False, max_iter=6, learning_rate=1e-3, early_stopping_interval=0)
        tol = 1e-3 if frames > 8 else 1e-4  # (long and steep: rounding moves a few steps' joints that far)
        fused, v = FusedGD(terms(), cfg), var(q)
        fused.reset_fused(v)
        assert fused.fused
        assert fused._fused._problem_threads <= 1024
        assert fused._fused._window[2] > 1 or kind != "both"
        cost, gradient = wp.zeros(B, device=device), wp.zeros((B, D), device=device)
        fused._fused.evaluate(v, cost, gradient)
        c0, g0 = cost_and_gradient(q)
        assert c0.min() > 0.0  # every problem collides
        np.testing.assert_allclose(cost.numpy(), c0, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(gradient.numpy(), g0, rtol=1e-3, atol=1e-4 * np.abs(g0).max())
        # GD steps as GDOptimizer; L-BFGS's first step is Armijo's largest passing trial on -g
        out = []
        for cls in (GDOptimizer, FusedGD):
            v = var(q)
            _, costs = cls(terms(), cfg).solve(v)
            out.append((costs.numpy(), v.get(VarKey.ROBOT).q.numpy(), v.get(VarKey.ROBOT).T_world_base.numpy()))
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=tol)
        np.testing.assert_allclose(out[1][2], out[0][2], atol=1e-4)
        if floating:  # (the base steps on SE(3): the additive reference below is the joints')
            return
        lbfgs_cfg = LBFGSOptimizerConfig(fused=True, max_iter=1, early_stopping_interval=0)
        lbfgs, v = FusedLBFGS(terms(), lbfgs_cfg), var(q)
        lbfgs.solve(v)
        assert lbfgs.fused
        for b in range(B):
            for alpha in sorted(lbfgs_cfg.line_search_alphas, reverse=True):
                c1, _ = cost_and_gradient(q - alpha * g0.reshape(q.shape))
                if c1[b] <= c0[b] - lbfgs_cfg.wolfe_c1 * alpha * float((g0[b] * g0[b]).sum()):
                    break
            expected = q[b] - alpha * g0[b].reshape(q[b].shape)
            np.testing.assert_allclose(v.get(VarKey.ROBOT).q.numpy()[b], expected, rtol=1e-4, atol=tol)

    @pytest.mark.parametrize("sweep_steps", [0, 4])
    def test_added_obstacle(self, panda_robot_with_collision: Robot, sweep_steps: int):
        # an obstacle added after a solve: the next solve of the same fused optimizer sees it, as the unfused one's
        if not wp.is_cuda_available():
            pytest.skip("the fused functions run on CUDA")
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from tests.fused_optimizers import FusedGD

        robot, device, B, frames = panda_robot_with_collision, "cuda:0", 2, 4
        mid = robot.spec.midrange_q.astype(np.float32)
        q = (mid + np.random.default_rng(3).normal(0, 0.1, (B, frames, len(mid)))).astype(np.float32)
        state = robot.state(q=wp.array(q, dtype=wp.float32, device=device))
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[0, :3, 3] = 5.0  # far: no rows
        poses[1, :3, 3] = state.collision_sphere_centers_world.numpy()[0, frames // 2, -3] + [0.03, -0.02, 0.01]
        scene = WarpScene(1, device).add("box", [[0.06] * 3], poses=wp.array(poses[:1], dtype=wp.mat44, device=device))
        cfg = GDOptimizerConfig(max_iter=4, learning_rate=1e-3, early_stopping_interval=0)
        opts = [
            cls([TrajectoryCollisionCost(robot, scene, frames, 2.0, 0.03, sweep_steps=sweep_steps)], cfg)
            for cls in (GDOptimizer, FusedGD)
        ]
        out = []
        for added in (False, True):
            if added:
                scene.add("sphere", [0.06], poses=wp.array(poses[1:], dtype=wp.mat44, device=device))
            v = [VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))}) for _ in opts]
            out.append([opt.solve(x)[1].numpy() for opt, x in zip(opts, v)])
        assert opts[1].fused
        np.testing.assert_array_equal(out[0][1], out[0][0])
        assert out[0][0].max() == 0.0
        assert out[1][0].min() > 0.0  # (the sphere's rows)
        np.testing.assert_allclose(out[1][1], out[1][0], rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize(
        ("kind", "frames"),
        [(k, 31) for k in ("speed", "waypoint", "mesh", "self_max", "self", "position")] + [("plan", 7)],
    )
    def test_lm_matches_unfused(self, panda_robot_with_collision: Robot, kind: str, frames: int):
        # one LM step as LMOptimizer's (JᵀJ's frame blocks) with a goal pose and limits; "plan": pose_lm's terms
        if not wp.is_cuda_available():
            pytest.skip("the fused functions run on CUDA")
        from robokit.costs.dense.frame_cost import FrameCost
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
        from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
        from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
        from robokit.costs.trajectory_cost import TrajectoryCost
        from robokit.helpers.motion_plan.constant_step import TimingVar
        from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
        from tests.fused_optimizers import FusedLM

        robot, device, B = panda_robot_with_collision, "cuda:0", 2
        rng, lim = np.random.default_rng(2), robot.spec.actuated_joint_limits
        mid = robot.spec.midrange_q.astype(np.float32)
        q = (mid + rng.normal(0, 0.15, (B, frames, len(mid))) * np.linspace(1, 3, frames)[:, None]).astype(np.float32)
        q[..., 3] = lim[3, 0] + 0.05  # elbow folded: the hand near the base
        q = np.clip(q, lim[:, 0], lim[:, 1]).astype(np.float32)
        state = robot.state(q=wp.array(q, dtype=wp.float32, device=device))
        robot.forward_kinematics(state)
        robot.transform_collision_spheres(state)
        centers = state.collision_sphere_centers_world.numpy()[0, frames // 2]
        poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        poses[:, :3, 3] = centers[[-3, len(centers) // 2]] + [0.03, -0.02, 0.01]  # off center: one closest face
        scene = WarpScene(1, device).add(
            "box", np.full((2, 3), 0.06), poses=wp.array(poses, dtype=wp.mat44, device=device)
        )
        timing = TimingVar.full(B, 0.1, device)
        if kind == "mesh":  # the boxes as a plain mesh geometry (unswept)
            scene = WarpScene(1, device).add("mesh", [box_mesh(0.06, c) for c in poses[:, :3, 3]])
        hand = robot.spec.link_names.index("panda_hand")
        target = wp.array(robot.forward_kinematics_numpy(q[:, -1] + 0.2)[:, hand], dtype=wp_vec7, device=device)
        points = robot.forward_kinematics_numpy(q.reshape(B * frames, -1) + 0.1)[:, hand, :3].reshape(B, frames, 1, 3)

        def terms() -> list:
            ts = [
                TrajectoryCost(
                    FrameCost(robot, hand, target, position_weight=110.0, orientation_weight=9.5),
                    frames,
                    frame_indices=[-1],
                ),
                TrajectoryCost(PositionLimit(robot, weight=3.0, activation=0.05), frames),
            ]
            if kind in ("speed", "plan"):
                ts.append(
                    TrajectoryCollisionCost(
                        robot, scene, frames, 5.0, 0.01, sweep_steps=4, penalty="smooth", speed_dt=timing.dt
                    )
                )
            if kind in ("waypoint", "mesh"):
                ts.append(TrajectoryCollisionCost(robot, scene, frames, 5.0, 0.03, penalty="plain"))
            if kind in ("self_max", "self", "plan"):
                ts.append(
                    TrajectorySelfCollisionCost(
                        robot, frames, 50.0, 0.05, "squared" if kind == "self" else "max_linear"
                    )
                )
            if kind in ("position", "plan"):
                ts.append(TrajectoryPositionCost(robot, hand, points.astype(np.float32), weight=2.0))
            if kind == "plan":  # the derivative bounds and the acceleration and jerk penalties
                bound = np.array([[0.5], [1.0], [2.0]], np.float32)
                ts.append(
                    TrajectoryLimitCost(
                        robot, frames, (1, 2, 3), -bound, bound, weight=np.array([[3.0], [1.0], [0.03]]), dt=0.5
                    )
                )
                ts.append(
                    TrajectoryLimitCost(
                        robot, frames, (2, 3), 0.0, 0.0, weight=np.array([[3.0], [0.05]]), dt=0.5, dt_power=(1.0, 1.5)
                    )
                )
            for t in ts:
                t.init_buffers(device)
            return ts

        for t in terms()[2:]:  # its rows active
            r = t.compute_weighted_residual(VarValues({VarKey.ROBOT: state, VarKey.TIMING: timing})).numpy()
            assert (r * r).sum(1).min() > 0.0
        out = []
        for cls in (LMOptimizer, FusedLM):
            v = VarValues(
                {VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device)), VarKey.TIMING: timing}
            )
            cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=1, lm_lambda=1.0, early_stopping_interval=0)
            opt = cls(terms(), cfg)
            out.append((opt.solve(v)[1].numpy(), v.get(VarKey.ROBOT).q.numpy() - q))
            assert cls is LMOptimizer or opt.fused
        (c, dq), (c_fu, dq_fu) = out
        assert np.abs(dq).max() > 0.05  # a step taken
        np.testing.assert_allclose(dq_fu, dq, atol=3e-4 * np.abs(dq).max())
        np.testing.assert_allclose(c_fu, c, rtol=2e-4, atol=1e-6)  # (copies: its sums in another order)
