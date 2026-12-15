from dataclasses import replace
from typing import Any, Optional, Sequence

import numpy as np
import pytest
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.costs import FrameCost
from robokit.costs.cost import VarKey
from robokit.costs.dense.position_cost import PositionCost
from robokit.opt import VectorVar
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.optimizer import SparseCost, SparsityPattern
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot
from robokit.utils.warp_utils import wp_device_type, wp_vec7


_robot_cache: dict = {}


def _target_pose(
    values: Sequence[float] = (0.5, 0.3, 0.4, 1.0, 0.0, 0.0, 0.0),
    batch_size: int = 1,
    device: Optional[wp_device_type] = None,
) -> wp.array:
    target = np.tile(np.asarray(values, dtype=np.float32), (batch_size, 1))
    return wp.from_numpy(target[:, None], dtype=wp_vec7, device=device)


def _get_robot(desc_name: str) -> Robot:
    if desc_name not in _robot_cache:
        _robot_cache[desc_name] = Robot.load(load_robot_description(desc_name))
    return _robot_cache[desc_name]


class _MutableResidualSparseCost(SparseCost):
    var_key = VarKey.ROBOT

    def __init__(self, residual_dim: int):
        self._residual_dim = residual_dim
        self.gain = 1.0
        self.residual_weight = None

    @property
    def residual_dim(self) -> int:
        return self._residual_dim

    def compute_weighted_residual(self, var, *args, out_residual=None, row_offset=0, **kwargs):
        del args, kwargs
        del row_offset
        if out_residual is not None:
            return out_residual
        return wp.zeros((var.batch_size, self.residual_dim), dtype=wp.float32, device=var.device)

    def compute_weighted_jacobian_analytic(self, var, *args, out_jacobian=None, row_offset=0, col_offset=0, **kwargs):
        del args, kwargs
        del row_offset, col_offset
        if out_jacobian is not None:
            return out_jacobian
        return wp.zeros((var.batch_size, self.residual_dim, var.tangent_dim), dtype=wp.float32, device=var.device)

    def compute_sparse_jacobian_pattern(self, var, offset=0, **kwargs):
        del kwargs
        row_indices = np.arange(self.residual_dim, dtype=np.int32) + int(offset)
        col_indices = np.zeros((self.residual_dim,), dtype=np.int32)
        pattern = SparsityPattern()
        pattern.row_indices = wp.from_numpy(row_indices, dtype=wp.int32, device=var.device)
        pattern.col_indices = wp.from_numpy(col_indices, dtype=wp.int32, device=var.device)
        return pattern

    def compute_weighted_sparse_jacobian_values(self, var, jacobian_values_buffer=None, offset=0, **kwargs):
        del offset, kwargs
        if jacobian_values_buffer is not None:
            return jacobian_values_buffer
        return wp.zeros((var.batch_size, self.residual_dim), dtype=wp.float32, device=var.device)


class TestLMOptimizer:
    @pytest.mark.parametrize("linear_solver", ["cholesky", "torch_cholesky"])
    def test_wide_dense_configuration(self, device: str, linear_solver: str):
        """A 204-DOF prior must solve without a full shared-memory normal tile."""
        from robokit.costs.dense.configuration_cost import ConfigurationCost
        from robokit.opt.var_values import VectorVar

        initial = np.linspace(-0.3, 0.3, 408, dtype=np.float32).reshape(2, 204)
        values = VarValues.from_var(VectorVar(wp.array(initial, device=device)), VarKey.ROBOT)
        task = ConfigurationCost(rest_q=np.zeros(204, dtype=np.float32))
        if linear_solver == "torch_cholesky":
            pytest.importorskip("torch")
        solved, costs = LMOptimizer(
            [task], LMOptimizerConfig(max_iter=3, linear_solver=linear_solver), device=device
        ).solve(values)
        np.testing.assert_allclose(solved.get(VarKey.ROBOT).x.numpy(), 0, atol=1e-5)
        assert np.max(costs.numpy()) < 1e-8

    @pytest.mark.torch
    def test_torch_cholesky_coupled_step_matches_numpy(self, device: str):
        torch = pytest.importorskip("torch")
        from robokit.opt.optimizer import ResidualCost
        from robokit.opt.var_values import VectorVar

        rng = np.random.default_rng(19)
        matrix = rng.normal(size=(2, 63, 63)).astype(np.float32)
        target = rng.normal(size=(2, 63)).astype(np.float32)
        a = torch.as_tensor(matrix, device=str(device))
        b = torch.as_tensor(target, device=str(device))

        class LinearCost(ResidualCost):
            residual_weight = None

            @property
            def residual_dim(self) -> int:
                return 63

            def compute_weighted_residual(
                self, var: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
            ) -> wp.array:
                result = (a @ wp.to_torch(var.get(VarKey.ROBOT).x)[..., None])[..., 0] - b
                if out_residual is None:
                    return wp.from_torch(result)
                wp.to_torch(out_residual)[:, row_offset : row_offset + 63].copy_(result)
                return out_residual

            def compute_weighted_jacobian_analytic(
                self, var: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0, col_offset: int = 0
            ) -> wp.array:
                if out_jacobian is None:
                    return wp.from_torch(a)
                wp.to_torch(out_jacobian)[:, row_offset : row_offset + 63, col_offset : col_offset + 63].copy_(a)
                return out_jacobian

        values = VarValues.from_var(VectorVar(wp.zeros((2, 63), device=device)), VarKey.ROBOT)
        config = LMOptimizerConfig(max_iter=1, lm_lambda=0.7, linear_solver="torch_cholesky")
        solved, _ = config.build([LinearCost()], device).solve(values)
        expected = np.linalg.solve(
            matrix.transpose(0, 2, 1).astype(np.float64) @ matrix + 0.7 * np.eye(63),
            (matrix.transpose(0, 2, 1) @ target[..., None]).astype(np.float64),
        )[..., 0]
        np.testing.assert_allclose(solved.get(VarKey.ROBOT).x.numpy(), expected, rtol=2e-4, atol=2e-5)


class TestActiveDofMask:
    def test_lm_optimizer_rejects_active_dof_mask_shape(self):
        robot = _get_robot("panda_description")
        q = wp.zeros((1, robot.num_actuated_joints), dtype=wp.float32)
        state = robot.state(q=q)
        active_dof_mask = wp.ones((state.tangent_dim + 1,), dtype=wp.float32, device=state.device)

        optimizer = LMOptimizer(_MutableResidualSparseCost(1), device=state.device, active_dof_mask=active_dof_mask)
        with pytest.raises(ValueError, match="active_dof_mask"):
            optimizer.reset(VarValues({VarKey.ROBOT: state}))  # buffers are sized on first use, so the check runs here

    def test_active_dof_mask_matches_reduced_problem(self):
        """active_dof_mask must zero frozen Jacobian columns before solving, not zero delta afterward."""
        robot = _get_robot("ur10_description")
        target = _target_pose()
        frame_index = robot.link_names.index("ee_link")
        frame_term = FrameCost(
            robot=robot,
            frame_index=frame_index,
            T_world_target=target,
            position_weight=10.0,
            orientation_weight=2.0,
        )

        q_init = wp.from_numpy(robot.spec.midrange_q, dtype=wp.float32)
        placeholder_state = robot.state(q=q_init)
        tangent_dim = placeholder_state.tangent_dim
        device = placeholder_state.device

        # Freeze a joint that genuinely couples with the term (joint 1 = shoulder).
        frozen_idx = 1
        mask_np = np.ones((tangent_dim,), dtype=np.float32)
        mask_np[frozen_idx] = 0.0
        active_mask = wp.from_numpy(mask_np, dtype=wp.float32, device=device)

        lm_lambda = 1e-2
        cfg = LMOptimizerConfig(
            max_iter=1,
            lm_lambda=lm_lambda,
            early_stopping_interval=0,
        )
        opt = LMOptimizer(terms=[frame_term], config=cfg, device=device, active_dof_mask=active_mask)
        state = robot.state(q=q_init)
        opt.solve(VarValues({VarKey.ROBOT: state}))[0].get(VarKey.ROBOT)

        # Expected: build J, r at q_init, apply mask, solve reduced system.
        R = frame_term.residual_dim
        state_ref = robot.state(q=wp.from_numpy(robot.spec.midrange_q, dtype=wp.float32, device=device))
        r_buf = wp.zeros((1, R), dtype=wp.float32, device=device)
        j_buf = wp.zeros((1, R, tangent_dim), dtype=wp.float32, device=device)
        vals_ref = VarValues({VarKey.ROBOT: state_ref})
        frame_term.compute_weighted_residual(vals_ref, out_residual=r_buf, row_offset=0)
        frame_term.compute_weighted_jacobian(vals_ref, out_jacobian=j_buf, row_offset=0)
        J = j_buf.numpy()[0]  # (R, D)
        r = r_buf.numpy()[0]  # (R,)
        # Mask Jacobian columns for frozen DOFs (the correct pre-mask behavior).
        J_masked = J * mask_np.reshape(1, -1)
        JtJ = J_masked.T @ J_masked
        Jtr = J_masked.T @ r
        A = JtJ + lm_lambda * np.eye(tangent_dim, dtype=np.float32)
        # The frozen rows/cols of A are [λ on diag, 0 elsewhere]; solve restricts δ[frozen] = 0 automatically.
        expected_delta = np.linalg.solve(A, -Jtr).astype(np.float32)

        got_delta = opt.delta.numpy()[0]
        # Frozen entry must be zero in both.
        assert abs(got_delta[frozen_idx]) < 1e-6, f"δ[frozen] = {got_delta[frozen_idx]} (should be 0)"
        # Active entries must match the reduced-problem solution.
        active_mask_np = mask_np.astype(bool)
        diff = got_delta[active_mask_np] - expected_delta[active_mask_np]
        err = float(np.max(np.abs(diff)))
        assert err < 1e-4, (
            f"active-DOF δ doesn't match reduced problem; max-abs diff = {err:.3e}\n"
            f"got:      {got_delta[active_mask_np]}\n"
            f"expected: {expected_delta[active_mask_np]}"
        )

    def test_active_dof_mask_freezes_world_base_translation(self):
        """LM active_dof_mask must hard-lock masked world base translation, not just zero the twist delta."""
        robot = _get_robot("panda_description")
        target = _target_pose((1.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0))
        frame_index = robot.link_names.index("panda_hand")
        frame_term = PositionCost(robot=robot, frame_index=frame_index, T_world_target=target, weight=1.5)

        ref_base_np = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        q_init = wp.from_numpy(robot.spec.midrange_q.reshape(1, -1).astype(np.float32), dtype=wp.float32)
        base_init = wp.from_numpy(ref_base_np, dtype=wp_vec7)
        placeholder_state = robot.state(q=q_init, T_world_base=base_init)
        placeholder_state.has_floating_base = True
        tangent_dim = placeholder_state.tangent_dim
        device = placeholder_state.device

        # Freeze world-frame translation x and y (tangent indices 0, 1).
        mask_np = np.ones((tangent_dim,), dtype=np.float32)
        mask_np[0] = 0.0
        mask_np[1] = 0.0
        active_mask = wp.from_numpy(mask_np, dtype=wp.float32, device=device)

        cfg = LMOptimizerConfig(
            max_iter=20,
            lm_lambda=1.0,
            early_stopping_interval=0,
        )
        opt = LMOptimizer(terms=[frame_term], config=cfg, device=device, active_dof_mask=active_mask)
        state = robot.state(q=q_init, T_world_base=wp.from_numpy(ref_base_np.copy(), dtype=wp_vec7))
        state.has_floating_base = True
        opt.solve(VarValues({VarKey.ROBOT: state}))[0].get(VarKey.ROBOT)

        solved_xy = state.T_world_base.numpy()[0, :2]
        assert np.linalg.norm(solved_xy) < 1e-4, f"base xy should be locked at (0, 0), got {solved_xy}"

        # Projection must preserve masked coordinates even when their initial q exceeds joint limits.
        for device_name in ("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",):
            for floating in (False, True):
                upper = robot.spec.get_tensors(device_name).actuated_joint_limits.numpy()[:, 1]
                initial_q = np.tile(upper + 0.2, (2, 3, 1))
                state = robot.state(q=wp.array(initial_q, dtype=wp.float32, device=device_name))
                state.has_floating_base = floating
                state.clamp_q_on_integrate = True
                offset = 6 if floating else 0
                stride = offset + robot.num_actuated_joints
                mask = np.ones((3, stride), dtype=np.float32)
                mask[[0, 2]] = 0.0
                mask[1, offset] = 0.0
                mask_wp = wp.array(mask.reshape(-1), dtype=wp.float32, device=device_name)
                result = state.integrate(
                    wp.full((2, state.tangent_dim), 0.1, dtype=wp.float32, device=device_name), tangent_mask=mask_wp
                )
                # integrate's own projection clamps every coordinate; only an explicit mask spares the frozen ones
                np.testing.assert_array_equal(result.q.numpy(), np.broadcast_to(upper, initial_q.shape))
                result.q.assign(
                    wp.array(
                        np.where(mask[None, :, offset:] == 0.0, initial_q, upper[None, None, :]).astype(np.float32),
                        device=device_name,
                    )
                )
                result.clamp_q(tangent_mask=mask_wp)
                np.testing.assert_array_equal(
                    result.q.numpy(), np.where(mask[None, :, offset:] == 0.0, initial_q, upper[None, None, :])
                )
                state.clamp_q()
                np.testing.assert_array_equal(state.q.numpy(), np.broadcast_to(upper, initial_q.shape))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")
class TestChunkedAccumSolve:
    @pytest.mark.parametrize(("rows", "dofs"), [(6, 204), (77, 204), (230, 70)])
    def test_wide_accumulation_under_capture(self, rows: int, dofs: int):
        """Large normal blocks remain additive and match independent dense products."""
        from robokit.opt.lm.optimizer import TILE_THREADS, _accum_kernel

        rng, dev = np.random.default_rng(27), wp.get_device("cuda:0")
        j = (rng.normal(size=(2, rows, dofs)) * 0.2).astype(np.float32)
        r = rng.normal(size=(2, rows, 1)).astype(np.float32)
        matrix = wp.zeros((2, dofs, dofs), device=dev)
        vector = wp.zeros((2, dofs, 1), device=dev)
        costs = wp.zeros(2, device=dev)
        args = [wp.array(j, device=dev), wp.array(r, device=dev), matrix, vector, costs]
        kernel = _accum_kernel(rows, dofs)
        wp.launch_tiled(kernel, dim=[2], inputs=args, block_dim=TILE_THREADS, device=dev)
        matrix.zero_()
        vector.zero_()
        costs.zero_()
        with wp.ScopedCapture(device=dev) as capture:
            wp.launch_tiled(kernel, dim=[2], inputs=args, block_dim=TILE_THREADS, device=dev)
        wp.capture_launch(capture.graph)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(matrix.numpy(), 2 * (j.transpose(0, 2, 1) @ j), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(vector.numpy(), 2 * (j.transpose(0, 2, 1) @ r), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(costs.numpy(), np.sum(r * r, axis=(1, 2)), atol=2e-5, rtol=2e-5)

    def test_chunked_accum_solve_matches_dense_normal_equations(self):
        """For R x D above _LM_FUSED_MAX_ENTRIES, streamed JtJ steps must match dense NumPy solves."""
        from robokit.opt.lm.optimizer import (
            _LM_FUSED_MAX_ENTRIES,
            _LM_SOLVE_CHUNK,
            TILE_THREADS,
            _accum_kernel_chunked,
            _cholesky_kernel,
        )

        dev = wp.get_device("cuda:0")
        R, D, lam = _LM_FUSED_MAX_ENTRIES // 35 + 400, 35, 0.7  # > threshold forces the chunked path
        C = _LM_SOLVE_CHUNK
        RP = -(-R // C) * C  # pad rows to a multiple of the chunk size
        NC = RP // C
        rng = np.random.default_rng(0)
        Jr = rng.standard_normal((R, D)).astype(np.float32)
        rr = rng.standard_normal(R).astype(np.float32)
        Jp = np.zeros((RP, D), np.float32)
        Jp[:R] = Jr
        rp = np.zeros((RP, 1), np.float32)
        rp[:R, 0] = rr
        J = wp.from_numpy(Jp.reshape(1, NC, C, D), dtype=wp.float32, device=dev)
        rc = wp.from_numpy(rp.reshape(1, NC, C, 1), dtype=wp.float32, device=dev)
        H = wp.zeros((1, D, D), dtype=wp.float32, device=dev)
        g = wp.zeros((1, D, 1), dtype=wp.float32, device=dev)
        costs = wp.zeros((1,), dtype=wp.float32, device=dev)
        lm = wp.from_numpy(np.array([lam], np.float32), dtype=wp.float32, device=dev)
        delta = wp.zeros((1, D), dtype=wp.float32, device=dev)
        pred = wp.zeros((1,), dtype=wp.float32, device=dev)
        wp.launch_tiled(
            _accum_kernel_chunked(D, C),
            dim=[1],
            inputs=[J, rc, NC],
            outputs=[H, g, costs],
            block_dim=TILE_THREADS,
            device=dev,
        )
        wp.launch_tiled(
            _cholesky_kernel(D, D - 1),
            dim=[1],
            inputs=[H, g, lm],
            outputs=[delta, pred],
            block_dim=TILE_THREADS,
            device=dev,
        )
        delta_ref = np.linalg.solve(Jr.T @ Jr + lam * np.eye(D, dtype=np.float32), -(Jr.T @ rr))
        np.testing.assert_allclose(delta.numpy()[0], delta_ref, rtol=0, atol=2e-3)
        assert abs(float(costs.numpy()[0]) - 0.5 * float(rr @ rr)) < 1e-1

        torch = pytest.importorskip("torch")
        # Direct solves must also handle banded long trajectories and incomplete final tiles.
        for D, bandwidth in ((17, 0), (63, 7), (119, 17), (231, 34), (231, 230)):
            matrix = rng.normal(size=(4, D, D)).astype(np.float32)
            matrix *= (np.abs(np.arange(D)[:, None] - np.arange(D)[None, :]) <= bandwidth // 2)[None]
            hessian = matrix @ matrix.transpose(0, 2, 1) + np.eye(D, dtype=np.float32)[None] * 0.3
            gradient = rng.normal(size=(4, D, 1)).astype(np.float32)
            damping = np.array([0.01, 1, 1000, 1e5], np.float32)
            expected = np.linalg.solve(hessian.astype(np.float64) + damping[:, None, None] * np.eye(D), -gradient)
            expected = expected[..., 0]
            delta = wp.zeros((4, D), dtype=wp.float32, device=dev)
            pred = wp.zeros(4, dtype=wp.float32, device=dev)
            wp.launch_tiled(
                _cholesky_kernel(D, bandwidth),
                dim=4,
                inputs=[wp.array(hessian, device=dev), wp.array(gradient, device=dev), wp.array(damping, device=dev)],
                outputs=[delta, pred],
                block_dim=TILE_THREADS,
                device=dev,
            )
            torch.testing.assert_close(delta.numpy(), expected, rtol=0.003, atol=5e-5, check_dtype=False)
            reduction = 0.5 * np.sum(expected * (damping[:, None] * expected - gradient[..., 0]), axis=1)
            torch.testing.assert_close(pred.numpy(), reduction, rtol=0.001, atol=1e-6, check_dtype=False)


class _OnesResidualCost(_MutableResidualSparseCost):
    def compute_weighted_residual(self, var, *args, out_residual=None, row_offset=0, **kwargs):
        del args, kwargs
        out_residual.numpy()[:, row_offset : row_offset + self.residual_dim] = 1.0
        return out_residual


class TestSizeIndependentKernels:
    @pytest.mark.parametrize("skip_zero", [0, 1])
    def test_sparse_jtr_skips_zero_rows_only_when_asked(self, skip_zero: int):
        """Jᵀr over CSC splits is the same either way; with `skip_zero` a zero row's stale value is never read."""
        from robokit.opt.optimizer import _sparse_jtr_split_kernel

        r = np.array([[1.0, 0.0, 2.0, 0.0]], np.float32)
        j = np.array([[3.0, np.nan if skip_zero else 5.0, 7.0, 0.5]], np.float32)  # values of rows 0, 1, 2, 3
        rows = np.array([0, 1, 2, 3], np.int32)  # columns 0, 0, 1, 1: two splits of two
        gradient = wp.zeros((1, 2), dtype=wp.float32, device="cpu")
        wp.launch(
            _sparse_jtr_split_kernel,
            dim=(1, 2),
            inputs=[
                wp.array(r, device="cpu"),
                wp.array(j, device="cpu"),
                wp.array(np.arange(4, dtype=np.int32), device="cpu"),
                wp.array(rows, device="cpu"),
                wp.array(np.array([0, 1], np.int32), device="cpu"),
                wp.array(np.array([0, 2, 4], np.int32), device="cpu"),
                0,
                1,
                skip_zero,
            ],
            outputs=[None, gradient],
            device="cpu",
        )
        np.testing.assert_array_equal(gradient.numpy(), [[3.0, 14.0]])

    def test_shrunk_task_ignores_stale_rows(self):
        """A term whose residual_dim shrinks gets a new buffer, so the wider buffer's rows stay out of its cost."""
        var = VarValues.from_var(VectorVar(wp.zeros((1, 2), dtype=wp.float32, device="cpu")), VarKey.ROBOT)
        task, costs = _OnesResidualCost(8), wp.zeros(1, dtype=wp.float32, device="cpu")
        task.accumulate_normal_equations(var, costs=costs)
        task._residual_dim = 2
        costs.zero_()
        task.accumulate_normal_equations(var, costs=costs)
        assert costs.numpy()[0] == 1.0

    def test_block_accumulation_shares_one_kernel_across_full_block_sizes(self):
        """Block accumulation reads its size from the arrays; only the row count of a sub-64-row problem still keys."""
        from robokit.opt.lm.optimizer import _accum_kernel

        assert _accum_kernel(1000, 200) is _accum_kernel(4000, 300)


@wp.kernel
def _linear_residual_kernel(
    x: wp.array2d(dtype=wp.float32),
    starts: wp.array1d(dtype=wp.int32),
    cols: wp.array1d(dtype=wp.int32),
    values: wp.array1d(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
    row_offset: int,
    out: wp.array2d(dtype=wp.float32),
):
    b, row = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    acc = -y[b, row]
    for a in range(starts[row], starts[row + 1]):
        acc += values[a] * x[b, cols[a]]
    out[b, row_offset + row] = acc


@wp.kernel
def _linear_values_kernel(values: wp.array1d(dtype=wp.float32), nnz_offset: int, out: wp.array2d(dtype=wp.float32)):
    b, a = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    out[b, nnz_offset + a] = values[a]


class _LinearSparseCost(SparseCost):
    """`r = J x - y` with a fixed CSR `J`, rows in order."""

    var_key = VarKey.ROBOT

    residual_weight = None

    def __init__(self, starts: np.ndarray, cols: np.ndarray, values: np.ndarray, y: np.ndarray, device: str):
        self.starts_np, self.cols_np, self.values_np = starts, cols, values
        self.starts, self.cols = (wp.array(a.astype(np.int32), dtype=wp.int32, device=device) for a in (starts, cols))
        self.values = wp.array(values.astype(np.float32), dtype=wp.float32, device=device)
        self.y = wp.array(y.astype(np.float32), dtype=wp.float32, device=device)

    @property
    def residual_dim(self) -> int:
        return len(self.starts_np) - 1

    def compute_weighted_residual(
        self, var: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0, **kwargs: Any
    ) -> wp.array:
        x = var.get(VarKey.ROBOT).x
        wp.launch(
            _linear_residual_kernel,
            (var.batch_size, self.residual_dim),
            inputs=[x, self.starts, self.cols, self.values, self.y, row_offset],
            outputs=[out_residual],
            device=x.device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var: VarValues,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
        col_offset: int = 0,
        **kwargs: Any,
    ) -> wp.array:
        raise NotImplementedError

    def compute_sparse_jacobian_pattern(self, var: VarValues, offset: int = 0, **kwargs: Any) -> SparsityPattern:
        pattern = SparsityPattern()
        rows = np.repeat(np.arange(self.residual_dim), np.diff(self.starts_np)) + offset
        pattern.row_indices = wp.array(rows.astype(np.int32), dtype=wp.int32, device=var.device)
        pattern.col_indices = wp.array(self.cols_np.astype(np.int32), dtype=wp.int32, device=var.device)
        return pattern

    def compute_weighted_sparse_jacobian_values(
        self, var: VarValues, out_jacobian_values: Optional[wp.array] = None, nnz_offset: int = 0, **kwargs: Any
    ) -> wp.array:
        wp.launch(
            _linear_values_kernel,
            (var.batch_size, len(self.cols_np)),
            inputs=[self.values, nnz_offset],
            outputs=[out_jacobian_values],
            device=var.device,
        )
        return out_jacobian_values


class TestFusedSparseCG:
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")
    @pytest.mark.parametrize("masked", [False, True])
    def test_matches_unfused_cg(self, masked: bool):
        """Fixed iterations: one-kernel CG on assembled JᵀJ matches the matrix-free CG (cg_tol=0) to float32."""
        rng = np.random.default_rng(7)
        D, starts, cols = 150, [0], []
        for k in range(0, D - 12, 10):
            for _ in range(8):
                cols += sorted(rng.choice(np.arange(k, k + 12), size=int(rng.integers(6, 13)), replace=False).tolist())
                starts.append(len(cols))
            for j in range(k, min(k + 10, D - 40)):
                cols += [j, j + 20, j + 40]
                starts.append(len(cols))
        for j in range(D):
            cols.append(j)
            starts.append(len(cols))
        starts, cols = np.array(starts), np.array(cols)
        values = rng.normal(size=len(cols)).astype(np.float32)
        values[starts[:-1][np.diff(starts) == 1]] = 4.0
        y = rng.normal(size=(2, len(starts) - 1)).astype(np.float32)
        mask = np.ones(D, np.float32)
        mask[::7] = 0.0
        out = []
        for interval in (0, 1):  # 0: fixed iterations, fused; 1: host checks, matrix-free
            task = _LinearSparseCost(starts, cols, values, y, "cuda:0")
            cfg = LMOptimizerConfig(max_iter=3, lm_lambda=1e-2, linear_solver="cg", cg_tol=0.0, cg_max_iter=12)
            mask_wp = wp.array(mask, dtype=wp.float32, device="cuda:0") if masked else None
            optimizer = LMOptimizer(
                [task], replace(cfg, early_stopping_interval=interval), device="cuda:0", active_dof_mask=mask_wp
            )
            var = VarValues.from_var(VectorVar(wp.zeros((2, D), dtype=wp.float32, device="cuda:0")), VarKey.ROBOT)
            out_var, costs = optimizer.solve(var)
            assert (optimizer._jtj_assembly is not None) == (interval == 0)
            out.append((out_var.get(VarKey.ROBOT).x.numpy(), costs.numpy()))
        np.testing.assert_allclose(out[0][0], out[1][0], rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(out[0][1], out[1][1], rtol=1e-4)
        if masked:
            assert not out[0][0][:, ::7].any()


class TestOldModulePaths:
    def test_old_paths_name_the_same_classes(self):
        # graspkit 0.1 imports the optimizers from their old modules
        from robokit.opt import gd_optimizer, lbfgs_optimizer, lm_optimizer
        from robokit.opt.gd.optimizer import AnnealedGDOptimizer
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig

        assert gd_optimizer.AnnealedGDOptimizer is AnnealedGDOptimizer
        assert lbfgs_optimizer.LBFGSOptimizerConfig is LBFGSOptimizerConfig
        assert lm_optimizer.LMOptimizerConfig is LMOptimizerConfig
