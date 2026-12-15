# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
from enum import Enum
from typing import Any, Mapping, Optional, Sequence, Union, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.lie.se3_kernels import (
    se3_adjoint_func,
    se3_compose_func,
    se3_inverse_func,
    se3_jlog_func,
    se3_log_map_func,
)
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost
from robokit.opt.var_values import VarValues
from robokit.robo.fused import base_entry
from robokit.robo.robot import Robot, RobotState
from robokit.utils.warp_utils import wp_device_type, wp_mat66, wp_vec6, wp_vec7


# --- term -------------------------------------------------------------------
class SmoothnessCost(FusedCost, GradientCost):
    """Penalize change from a previous joint and optional base state.

    Example:
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.costs.cost import VarKey
        >>> from robokit.robo.robot import Robot
        >>> robot = Robot.load(load_robot_description("panda_description"))
        >>> state_prev = robot.state(q=robot.spec.zero_q)
        >>> state_curr = robot.state(q=robot.spec.zero_q + 0.1)
        >>> smooth_task = SmoothnessCost(robot=robot, weight=0.5)
        >>> values = VarValues({VarKey.ROBOT: state_curr})
        >>> cost = wp.zeros(1, device=state_curr.q.device)
        >>> gradient = wp.zeros((1, state_curr.tangent_dim), device=state_curr.q.device)
        >>> smooth_task.compute_weighted_cost_and_gradient(values, state_prev, out_cost=cost, out_gradient=gradient)
        >>> np.allclose(gradient.numpy(), 0.025)
        True
    """

    var_key: Enum = VarKey.ROBOT

    max_width = 1024  # (its collectives past a warp: a block's)

    def __init__(
        self,
        robot: Optional[Robot] = None,
        prev_var: Optional[Union[RobotState, Context]] = None,
        weight: Union[float, Sequence[float]] = 1.0,
        base_weight: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        name: str = "",
        warmup_frames: int = 0,  # with `frame`, ramp the weights in over this many frames of a stream
        frame: Optional[Union[wp.array, Context]] = None,  # a helper's `(1,)` count of frames solved
    ):
        self.name = name
        self.warmup_frames, self.frame = warmup_frames, frame
        self.weight = weight
        # a placeholder until `resolve`
        self.prev_var = cast(Optional[RobotState], prev_var.clone() if isinstance(prev_var, RobotState) else prev_var)
        self.base_weight = base_weight
        self._include_base_residual = base_weight is not None or (
            isinstance(prev_var, RobotState) and prev_var.has_floating_base
        )
        self.robot: Optional[Robot] = None
        self.device = None
        self.residual_weight = None
        if robot is not None:
            self.set_robot(robot)

    @property
    def active(self) -> bool:
        # once built, its resolved weights (base rows' inherited ones too); a template's: its own
        if self.robot is not None and self._residual_weight_np is not None:
            return bool(np.any(self._residual_weight_np))
        return bool(np.any(self.weight) or (self.base_weight is not None and np.any(np.asarray(self.base_weight))))

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build from the robot; a previous state from the helper is its buffer, read directly."""
        super().resolve(var_values, context)
        # base residuals follow a floating base; a fixed-base robot ignores base_weight
        self._include_base_residual = isinstance(self.prev_var, RobotState) and self.prev_var.has_floating_base
        state = cast(RobotState, var_values.get(self.var_key))
        self.set_robot(state.robot)
        self.init_buffers(state.q.device)

    def set_robot(self, robot: Robot):
        self.robot = robot
        num_joints = robot.spec.num_actuated_joints

        residual_weight = np.ones(num_joints, dtype=np.float32)
        residual_weight[:] = self.weight

        self._joint_weight_np = residual_weight.copy()
        if self._include_base_residual:
            self._residual_dim = num_joints + 6
            residual_weight_full = np.ones(self._residual_dim, dtype=np.float32)
            residual_weight_full[:num_joints] = self._joint_weight_np
            if self.base_weight is not None:
                residual_weight_full[num_joints:] = self.base_weight
            else:
                residual_weight_full[num_joints:] = self._joint_weight_np[0] if len(self._joint_weight_np) > 0 else 1.0
            self._residual_weight_np = residual_weight_full
        else:
            self._residual_dim = num_joints
            self._residual_weight_np = residual_weight

    def set_weight(self, weight: Union[float, Sequence[float]]):
        """Update joint-block residual weights in-place. Base-block weights are preserved."""
        num_joints = self.robot.spec.num_actuated_joints
        self._joint_weight_np[:] = weight
        self._residual_weight_np[:num_joints] = weight
        self.weight = weight
        if self.residual_weight is not None:
            wp.copy(self.residual_weight, wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device="cpu"))

    def set_prev_state(self, prev_state: RobotState):
        if self.prev_var is None:
            self.prev_var, self._bumps = prev_state.clone(), self._bumps + 1
            return
        if self.prev_var.q.shape != prev_state.q.shape:
            self.prev_var, self._bumps = prev_state.clone(), self._bumps + 1
            return
        wp.copy(self.prev_var.q, prev_state.q)
        if self.prev_var.has_floating_base and prev_state.has_floating_base:
            wp.copy(self.prev_var.T_world_base, prev_state.T_world_base)

    def init_buffers(self, device: wp_device_type):
        self.device = device
        self.residual_weight = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        # a helper's frame counter ramps the weights in; without one the kernels read a zero count and no ramp
        ramp = isinstance(self.frame, wp.array) and self.warmup_frames > 0
        self._frame_wp = self.frame if ramp else wp.zeros(1, dtype=wp.int32, device=device)
        self._ramp_frames = float(self.warmup_frames) if ramp else 0.0

    @property
    def residual_dim(self) -> int:
        return self._residual_dim

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """The previous joints and base pose, weights and ramp (None: its base rows and the state's base differ)."""
        prev = self.prev_var
        if prev is not None and self._include_base_residual != state.has_floating_base:
            return None
        args = _SmoothnessArgs()
        if prev is not None:
            args.q_prev, args.T_prev, args.weight = prev.q, prev.T_world_base, self.residual_weight
            args.frame, args.frames = self._frame_wp, float(self._ramp_frames)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Whether it has a previous state (none: no rows)."""
        return (self.prev_var is not None,)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """r = w (q - q_prev) a joint's row on its thread, the floating base's six rows on all; none without prev."""
        (active,) = static
        accumulate = layout.accumulate
        NQ, FLOATING_BASE = layout.num_entries, layout.shared_dim > 0 and active
        own, add, OWNED = layout.own(), layout.add(), layout.owned

        def residuals(p: _SmoothnessArgs, k: Any, s: layout.Sums) -> layout.Sums:
            if wp.static(active):
                ramp = wp.where(p.frames > 0.0, wp.min(float(p.frame[0]) / p.frames, 1.0), 1.0)
                row = k.problem // wp.max(1, k.num_problems // p.q_prev.shape[0])
                for j in range(wp.static(OWNED)):  # (every entry on the CPU, its own on CUDA)
                    en, q = own(k, j)  # (not `e`: Warp hashes `e.index` as `wp.e`)
                    w = ramp * p.weight[en.index]
                    s = add(s, k, w * (q - p.q_prev[row, en.index]), w, en)
                if wp.static(FLOATING_BASE):
                    Tp = p.T_prev[k.problem // wp.max(1, k.num_problems // p.T_prev.shape[0])]
                    T_err = se3_compose_func(k.T_world_base, se3_inverse_func(Tp))
                    lg = se3_log_map_func(T_err, wp.float32(1e-4))
                    Ms = wp_mat66()
                    if wp.static(accumulate != "cost"):
                        Ms = se3_jlog_func(T_err, wp.float32(1e-4)) * se3_adjoint_func(Tp)  # pyright: ignore[reportOperatorIssue]  # (Warp 1.10's stubs)
                    for r in range(6):
                        wk = ramp * p.weight[NQ + r]
                        d = Ms[r, 0] * base_entry(k, 0)
                        for c in range(1, 6):
                            d = d + Ms[r, c] * base_entry(k, c)  # pyright: ignore[reportOperatorIssue]  # (Warp 1.10's stubs)
                        s = add(s, k, wk * lg[r], wk * d, -1, NQ + r)  # (logical row: after the joints')
            return s

        return residuals

    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        prev_var: Optional[RobotState] = None,
        *,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
    ):
        """Accumulate half the squared residual norm and its direct gradient."""
        var = var_values.get(self.var_key)
        if prev_var is None:
            prev_var = self.prev_var
        if prev_var is None:
            return
        if self._include_base_residual and (not var.has_floating_base or not prev_var.has_floating_base):
            raise ValueError("SmoothnessCost is configured with base residuals but var/prev_var has no floating base.")
        if self.device is None:
            self.init_buffers(var.q.device)
        wp.launch(
            compute_smoothness_task_cost_and_gradient_kernel,
            dim=var.batch_size,
            inputs=[
                var.q,
                prev_var.q,
                var.T_world_base,
                prev_var.T_world_base,
                self.residual_weight,
                self._frame_wp,
                self._ramp_frames,
                var.has_floating_base,
                self._include_base_residual,
                var_values.tangent_offset(self.var_key),
            ],
            outputs=[out_cost, out_gradient],
            device=out_cost.device,
        )

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        prev_var: Optional[RobotState] = None,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        if prev_var is None:
            prev_var = self.prev_var

        batch_size = var.batch_size
        if prev_var is None:
            if out_residual is None:
                return wp.zeros((batch_size, self.residual_dim), dtype=wp.float32, device=var.q.device)
            else:
                return out_residual
        if self._include_base_residual and (not var.has_floating_base or not prev_var.has_floating_base):
            raise ValueError("SmoothnessCost is configured with base residuals but var/prev_var has no floating base.")

        if self.device is None:
            self.init_buffers(var.q.device)

        kernel_device = out_residual.device if out_residual is not None else self.device
        if out_residual is None:
            out_residual = wp.empty((batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        wp.launch(
            kernel=compute_smoothness_task_weighted_residual_kernel,
            dim=(batch_size, self.robot.spec.num_actuated_joints),
            inputs=[
                var.q,
                prev_var.q,
                self.residual_weight,
                self._frame_wp,
                self._ramp_frames,
                row_offset,
            ],
            outputs=[out_residual],
            device=kernel_device,
        )
        if self._include_base_residual:
            wp.launch(
                kernel=compute_smoothness_task_weighted_base_residual_kernel,
                dim=batch_size,
                inputs=[
                    var.T_world_base,
                    prev_var.T_world_base,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    row_offset,
                    self.robot.spec.num_actuated_joints,
                ],
                outputs=[out_residual],
                device=kernel_device,
            )

        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        prev_var: Optional[RobotState] = None,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        col_offset = var_values.tangent_offset(self.var_key)
        if prev_var is None:
            prev_var = self.prev_var

        if self.device is None:
            self.init_buffers(var.q.device)

        kernel_device = out_jacobian.device if out_jacobian is not None else self.device
        total_dofs = var.tangent_dim

        batch_size = var.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros((batch_size, self.residual_dim, total_dofs), dtype=wp.float32, device=kernel_device)
            row_offset = 0
            col_offset = 0

        if prev_var is None:
            return out_jacobian
        if self._include_base_residual and (not var.has_floating_base or not prev_var.has_floating_base):
            raise ValueError("SmoothnessCost is configured with base residuals but var/prev_var has no floating base.")

        wp.launch(
            kernel=compute_smoothness_task_weighted_jacobian_kernel,
            dim=(batch_size, self.robot.spec.num_actuated_joints),
            inputs=[
                var.has_floating_base,
                self.residual_weight,
                self._frame_wp,
                self._ramp_frames,
                row_offset,
                col_offset,
            ],
            outputs=[out_jacobian],
            device=kernel_device,
        )
        if self._include_base_residual:
            wp.launch(
                kernel=compute_smoothness_task_weighted_base_jacobian_kernel,
                dim=(batch_size, 6),
                inputs=[
                    var.T_world_base,
                    prev_var.T_world_base,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    row_offset,
                    col_offset,
                    self.robot.spec.num_actuated_joints,
                ],
                outputs=[out_jacobian],
                device=kernel_device,
            )

        return out_jacobian


# --- kernels ----------------------------------------------------------------
@wp.kernel
def compute_smoothness_task_cost_and_gradient_kernel(
    q_curr: wp.array2d(dtype=wp.float32),
    q_prev: wp.array2d(dtype=wp.float32),
    T_world_base_curr: wp.array1d(dtype=wp_vec7),
    T_world_base_prev: wp.array1d(dtype=wp_vec7),
    residual_weight: wp.array1d(dtype=wp.float32),
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    has_floating_base: wp.bool,
    include_base: wp.bool,
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array2d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    num_joints = q_curr.shape[1]
    prev_idx = batch_idx // wp.max(1, q_curr.shape[0] // q_prev.shape[0])  # pyright: ignore[reportOperatorIssue]
    base_offset = 6 if has_floating_base else 0
    cost = wp.float32(0.0)
    for joint_idx in range(num_joints):
        residual = (ramp_scale * residual_weight[joint_idx]) * (
            q_curr[batch_idx, joint_idx] - q_prev[prev_idx, joint_idx]
        )
        cost += wp.float32(0.5) * residual * residual
        if out_gradient:
            wp.atomic_add(
                out_gradient,
                batch_idx,
                col_offset + base_offset + joint_idx,
                (ramp_scale * residual_weight[joint_idx]) * residual,
            )
    if include_base:
        T_prev = T_world_base_prev[prev_idx]
        T_error = se3_compose_func(T_world_base_curr[batch_idx], se3_inverse_func(T_prev))
        r_base = se3_log_map_func(T_error, wp.float32(1e-4))
        weighted_base = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for i in range(6):
            residual = (ramp_scale * residual_weight[num_joints + i]) * r_base[i]
            cost += wp.float32(0.5) * residual * residual
            weighted_base[i] = (ramp_scale * residual_weight[num_joints + i]) * residual
        if out_gradient:
            jlog = se3_jlog_func(T_error, wp.float32(1e-4))
            base_gradient = wp.transpose(se3_adjoint_func(T_prev)) * (wp.transpose(jlog) * weighted_base)
            for i in range(6):
                wp.atomic_add(out_gradient, batch_idx, col_offset + i, base_gradient[i])
    wp.atomic_add(out_cost, batch_idx, cost)


@wp.kernel
def compute_smoothness_task_weighted_residual_kernel(
    q_curr: wp.array2d(dtype=wp.float32),  # [batch, num_joints]
    q_prev: wp.array2d(dtype=wp.float32),  # [prev_batch, num_joints]
    residual_weight: wp.array1d(dtype=wp.float32),  # [num_joints]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),  # [batch, total_residual_dim]
):
    batch_idx, joint_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    n_repeat = wp.max(1, q_curr.shape[0] // q_prev.shape[0])
    prev_idx = batch_idx // n_repeat
    diff = q_curr[batch_idx, joint_idx] - q_prev[prev_idx, joint_idx]
    out_residual[batch_idx, row_offset + joint_idx] = (ramp_scale * residual_weight[joint_idx]) * diff


@wp.kernel
def compute_smoothness_task_weighted_base_residual_kernel(
    T_world_base_curr: wp.array1d(dtype=wp_vec7),  # [batch]
    T_world_base_prev: wp.array1d(dtype=wp_vec7),  # [prev_batch]
    residual_weight: wp.array1d(dtype=wp.float32),  # [num_joints + 6]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    row_offset: int,
    num_joints: int,
    out_residual: wp.array2d(dtype=wp.float32),  # [batch, total_residual_dim]
):
    batch_idx = wp.tid()
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    n_repeat = wp.max(1, T_world_base_curr.shape[0] // T_world_base_prev.shape[0])
    prev_idx = batch_idx // n_repeat  # pyright: ignore[reportOperatorIssue]
    T_prev_inv = se3_inverse_func(T_world_base_prev[prev_idx])
    T_error = se3_compose_func(T_world_base_curr[batch_idx], T_prev_inv)
    r_base = se3_log_map_func(T_error, wp.float32(1e-4))
    for i in range(6):
        w = ramp_scale * residual_weight[num_joints + i]
        out_residual[batch_idx, row_offset + num_joints + i] = w * r_base[i]


@wp.kernel
def compute_smoothness_task_weighted_jacobian_kernel(
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),  # [num_joints]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    row_offset: int,
    col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),  # [batch, total_residual_dim, total_dofs]
):
    batch_idx, joint_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0

    base_col_offset = 6 if has_floating_base else 0

    # joint identity block
    out_jacobian[batch_idx, row_offset + joint_idx, col_offset + base_col_offset + joint_idx] = (
        ramp_scale * residual_weight[joint_idx]
    )


@wp.kernel
def compute_smoothness_task_weighted_base_jacobian_kernel(
    T_world_base_curr: wp.array1d(dtype=wp_vec7),  # [batch]
    T_world_base_prev: wp.array1d(dtype=wp_vec7),  # [prev_batch]
    residual_weight: wp.array1d(dtype=wp.float32),  # [num_joints + 6]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    row_offset: int,
    col_offset: int,
    num_joints: int,
    out_jacobian: wp.array3d(dtype=wp.float32),  # [batch, total_residual_dim, total_dofs]
):
    """The base rows' Jacobian on the base columns: Jlog(T_error) Ad(T_prev)."""
    batch_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    n_repeat = wp.max(1, T_world_base_curr.shape[0] // T_world_base_prev.shape[0])
    prev_idx = batch_idx // n_repeat
    T_prev_inv = se3_inverse_func(T_world_base_prev[prev_idx])
    T_error = se3_compose_func(T_world_base_curr[batch_idx], T_prev_inv)
    jlog = se3_jlog_func(T_error, wp.float32(1e-4))
    unit_vec = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    unit_vec[col_idx] = 1.0
    result_col = wp.mul(jlog, se3_adjoint_func(T_world_base_prev[prev_idx]) * unit_vec)
    for i in range(6):
        out_jacobian[batch_idx, row_offset + num_joints + i, col_offset + col_idx] = (
            ramp_scale * residual_weight[num_joints + i]
        ) * result_col[i]


@wp.struct
class _SmoothnessArgs:
    q_prev: wp.array2d(dtype=wp.float32)
    T_prev: wp.array1d(dtype=wp_vec7)
    weight: wp.array1d(dtype=wp.float32)
    frame: wp.array1d(dtype=wp.int32)
    frames: float
