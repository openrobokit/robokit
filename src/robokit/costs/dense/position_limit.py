# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
from typing import Any, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.lie.se3_kernels import quaternion_to_matrix_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost, Packed
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot
from robokit.utils.warp_utils import wp_device_type, wp_vec7


_EXP_BARRIER_ACTIVATION = wp.constant(0.8)
_EXP_BARRIER_SCALE = wp.constant(5.0)
_EXP_BARRIER_POWER = wp.constant(4.0)


@wp.func
def _exp_barrier_func(q: float, lower: float, upper: float) -> wp.vec2:
    """The barrier (q - center) (1 - exp(-(5 v)⁴)), v past 0.8 of the half range, and its derivative in q."""
    half = (upper - lower) * wp.float32(0.5)
    offset = q - (lower + half)
    inv_half = wp.float32(1.0) / (half + wp.float32(1e-8))
    norm = offset * inv_half
    sign_norm = wp.where(norm >= wp.float32(0.0), wp.float32(1.0), wp.float32(-1.0))
    scaled_violation = wp.max(wp.float32(0.0), norm * sign_norm - _EXP_BARRIER_ACTIVATION) * _EXP_BARRIER_SCALE
    exp_term = wp.exp(-wp.pow(scaled_violation, _EXP_BARRIER_POWER))
    # d(1 - exp(-s⁴))/dq = 4 s³ exp(-s⁴) ds/dq, zero in the dead zone (s = 0)
    d_penalty = (
        exp_term * _EXP_BARRIER_POWER * scaled_violation * scaled_violation * scaled_violation * _EXP_BARRIER_SCALE
    ) * (sign_norm * inv_half)
    penalty = wp.float32(1.0) - exp_term
    return wp.vec2(offset * penalty, penalty + offset * d_penalty)


# --- base kernels -----------------------------------------------------------
@wp.kernel
def _base_position_limit_residual_kernel(
    T_world_base: wp.array1d(dtype=wp_vec7),
    axis: int,
    lo: float,
    hi: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    p = T_world_base[batch_idx][axis]
    error = wp.max(wp.float32(0.0), lo - p) + wp.max(wp.float32(0.0), p - hi)
    residual = error
    if use_sqrt and error > wp.float32(0.0):
        residual = wp.sqrt(error + eps)
    out_residual[batch_idx, row] = weight * residual


@wp.kernel
def _base_position_limit_jacobian_kernel(
    T_world_base: wp.array1d(dtype=wp_vec7),
    axis: int,
    lo: float,
    hi: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row: int,
    col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    p = T_world_base[batch_idx][axis]
    sign = wp.where(p > hi, wp.float32(1.0), wp.where(p < lo, wp.float32(-1.0), wp.float32(0.0)))
    error = wp.max(wp.float32(0.0), lo - p) + wp.max(wp.float32(0.0), p - hi)
    scale = wp.float32(1.0)
    if use_sqrt and sign != wp.float32(0.0):
        scale = wp.float32(0.5) / wp.sqrt(error + eps)
    T = T_world_base[batch_idx]
    R = quaternion_to_matrix_func(wp.vec4(T[3], T[4], T[5], T[6]))
    for col in range(3):
        out_jacobian[batch_idx, row, col_offset + col] = weight * sign * scale * R[axis, col]


@wp.kernel
def _base_position_limit_cost_and_gradient_kernel(
    T_world_base: wp.array1d(dtype=wp_vec7),
    axis: int,
    lo: float,
    hi: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array2d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    p = T_world_base[batch_idx][axis]
    sign = wp.where(p > hi, wp.float32(1.0), wp.where(p < lo, wp.float32(-1.0), wp.float32(0.0)))
    if sign == wp.float32(0.0):
        return
    error = wp.max(wp.float32(0.0), lo - p) + wp.max(wp.float32(0.0), p - hi)
    residual = weight * error
    jac_scale = weight * sign
    if use_sqrt:
        residual = weight * wp.sqrt(error + eps)
        jac_scale *= wp.float32(0.5) / wp.sqrt(error + eps)
    wp.atomic_add(out_cost, batch_idx, wp.float32(0.5) * residual * residual)
    if out_gradient:
        T = T_world_base[batch_idx]
        R = quaternion_to_matrix_func(wp.vec4(T[3], T[4], T[5], T[6]))
        for col in range(3):
            wp.atomic_add(out_gradient, batch_idx, col_offset + col, jac_scale * R[axis, col] * residual)


# --- joint barrier kernels --------------------------------------------------
@wp.kernel
def compute_position_limit_exp_barrier_residual_kernel(
    q: wp.array2d(dtype=wp.float32),  # [batch, n_dofs]
    joint_limits: wp.array2d(dtype=wp.float32),  # [n_dofs, 2]
    residual_weight: wp.array1d(dtype=wp.float32),  # [n_dofs]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    dof_mask: wp.array1d(dtype=wp.float32),  # [n_dofs]
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),  # [batch, total_dim]
):
    """Exponential barrier with a dead zone around the range center."""
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    barrier = _exp_barrier_func(q[batch_idx, dof_idx], joint_limits[dof_idx, 0], joint_limits[dof_idx, 1])
    out_residual[batch_idx, row_offset + dof_idx] = (
        barrier[0] * (ramp_scale * residual_weight[dof_idx]) * dof_mask[dof_idx]
    )


@wp.kernel
def compute_position_limit_exp_barrier_jacobian_kernel(
    q: wp.array2d(dtype=wp.float32),  # [batch, n_dofs]
    joint_limits: wp.array2d(dtype=wp.float32),  # [n_dofs, 2]
    residual_weight: wp.array1d(dtype=wp.float32),  # [n_dofs]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    dof_mask: wp.array1d(dtype=wp.float32),  # [n_dofs]
    row_offset: int,
    col_offset: int,
    base_col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),  # [batch, total_res, total_dofs]
):
    """Analytic diagonal Jacobian for the exponential barrier."""
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0
    barrier = _exp_barrier_func(q[batch_idx, dof_idx], joint_limits[dof_idx, 0], joint_limits[dof_idx, 1])
    diag = barrier[1] * (ramp_scale * residual_weight[dof_idx]) * dof_mask[dof_idx]
    out_jacobian[batch_idx, row_offset + dof_idx, col_offset + base_col_offset + dof_idx] = diag


# --- term -------------------------------------------------------------------
class PositionLimit(RobotCost, FusedCost, GradientCost):
    """Penalize joint and optional floating-base translation limit violations.

    Example:
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.costs.cost import VarKey
        >>> from robokit.opt.var_values import VarValues
        >>> from robokit.robo.robot import Robot
        >>> robot = Robot.load(load_robot_description("ur10_description"))
        >>> joint_var = robot.spec.actuated_joint_limits[:, 0] - 0.1
        >>> state = robot.state(q=wp.from_numpy(joint_var[None].astype(np.float32), dtype=wp.float32))
        >>> position_limit = PositionLimit(robot=robot)
        >>> weighted_residual = position_limit.compute_weighted_residual(VarValues({VarKey.ROBOT: state}))
        >>> np.allclose(weighted_residual.numpy()[0], np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32))
        True
        >>> weighted_jacobian = position_limit.compute_weighted_jacobian(VarValues({VarKey.ROBOT: state}))
        >>> np.allclose(
        ...     np.diag(weighted_jacobian.numpy()[0]), np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        ... )
        True
    """

    row_bounds = True  # (a score's bounds: its rows' logical ones)
    max_width = 1024  # (its collectives past a warp: a block's)

    residual_mode = Packed("abs", static=True)
    residual_eps = Packed(0.0)  # (the square-root residual's offset)

    def __init__(
        self,
        robot: Optional[Robot] = None,
        weight: Optional[Union[float, Sequence[float]]] = None,
        residual_mode: Literal["abs", "sqrt_abs", "exp_barrier"] = "abs",
        residual_eps: float = 1e-6,
        mask: Optional[Union[np.ndarray, Mapping[str, float]]] = None,  # per joint, or by name (others 1)
        base_axis: Optional[int] = None,
        base_bounds: Tuple[float, float] = (0.3, 0.76),
        base_weight: float = 50.0,
        include_joints: bool = True,
        joint_limits: Optional[Union[np.ndarray, Context]] = None,
        warmup_frames: int = 0,  # with `frame`, ramp the weights in over this many frames of a stream
        activation: float = 0.0,  # fraction of each joint range kept away from both limits
        name: str = "",
        frame: Optional[Union[wp.array, Context]] = None,  # a helper's `(1,)` count of frames solved
    ):
        self.name = name
        self.frame = frame
        if residual_mode not in {"abs", "sqrt_abs", "exp_barrier"}:
            raise ValueError(f"Unsupported residual_mode: {residual_mode}")
        self.joint_limits = joint_limits
        self.activation = activation
        self._joint_limits_np: Optional[np.ndarray] = None
        self._joint_limits_wp = None
        self.weight = weight
        self.residual_mode = residual_mode
        self.residual_eps = residual_eps
        self.mask = mask
        self.warmup_frames = warmup_frames
        self.base_axis = base_axis
        self.base_bounds = (float(base_bounds[0]), float(base_bounds[1]))
        self.base_weight = float(base_weight)
        self.include_joints = include_joints
        if base_axis is not None and base_axis not in {0, 1, 2}:
            raise ValueError("base_axis must be 0, 1, or 2.")
        if self.base_bounds[0] >= self.base_bounds[1]:
            raise ValueError("base_bounds must satisfy lo < hi.")
        if not include_joints and base_axis is None:
            raise ValueError("PositionLimit must include joints or a base bound.")
        self.robot: Optional[Robot] = None
        self.device = None
        self.dof_mask: Optional[wp.array] = None
        if robot is not None:
            self.set_robot(robot)

    @property
    def active(self) -> bool:
        """Whether it adds cost: its joints' weights, or its base bounds' own weight."""
        return bool(super().active or (self.base_axis is not None and self.base_weight != 0.0))

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build from the robot; a base bound needs a floating base, e.g. IK with `optimize_base=True`."""
        super().resolve(var_values, context)
        if self.base_axis is not None and not var_values.get(self.var_key).has_floating_base:
            raise ValueError("PositionLimit base bounds require a floating base (optimize_base=True)")

    def set_robot(self, robot: Robot):
        self.robot = robot
        self.n_dofs = robot.spec.num_actuated_joints
        self._joint_rows = self.n_dofs if self.include_joints else 0
        self._base_rows = 1 if self.base_axis is not None else 0
        self._residual_dim = self._joint_rows + self._base_rows

        residual_weight = np.zeros(self.n_dofs, dtype=np.float32)
        residual_weight[:] = self.weight if self.weight is not None else 1.0
        self._residual_weight_np = residual_weight
        self.residual_weight = wp.from_numpy(residual_weight, dtype=wp.float32)

        self._dof_mask_np = np.ones(self.n_dofs, dtype=np.float32)
        if isinstance(self.mask, Mapping):
            names = robot.spec.actuated_joint_names
            for name, value in self.mask.items():
                self._dof_mask_np[names.index(name)] = value
        elif self.mask is not None:
            self._dof_mask_np[:] = self.mask
        limits = self.joint_limits
        if self.activation:
            limits = np.asarray(robot.spec.actuated_joint_limits if limits is None else limits, dtype=np.float32)
            shrink = self.activation * (limits[:, 1] - limits[:, 0])
            limits = limits + np.stack((shrink, -shrink), axis=1)
        self._joint_limits_np = None if limits is None else np.asarray(limits, dtype=np.float32)

    def init_buffers(self, device: wp_device_type):
        self.device = device
        self.residual_weight = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        # a helper's frame counter ramps the weights in; without one the kernels read a zero count and no ramp
        ramp_in = isinstance(self.frame, wp.array) and self.warmup_frames > 0
        self._frame_wp = self.frame if ramp_in else wp.zeros(1, dtype=wp.int32, device=device)
        self._ramp_frames = float(self.warmup_frames) if ramp_in else 0.0
        self.dof_mask = wp.from_numpy(self._dof_mask_np, dtype=wp.float32, device=device)
        if self._joint_limits_np is not None:
            limits = self._joint_limits_np
            if limits.shape != (self.n_dofs, 2) or np.any(limits[:, 0] > limits[:, 1]):
                raise ValueError("joint_limits must have ordered bounds with shape (num_joints, 2)")
            self._joint_limits_wp = wp.from_numpy(limits, dtype=wp.float32, device=device)

    def set_weight(self, weight: Union[float, Sequence[float]]):
        """Update residual weights in-place. Accepts a scalar or per-joint sequence."""
        self._residual_weight_np[:] = weight
        self.weight = weight
        if self.device is not None:
            wp.copy(self.residual_weight, wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device="cpu"))

    @property
    def residual_dim(self) -> int:
        return self._residual_dim

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Its limits, weights, mask and ramp (None: no joints, or a base axis on a floating base)."""
        if not self.include_joints:
            return None
        if self.base_axis is not None and state.has_floating_base:
            return None
        args = _LimitArgs()
        args.limits = (
            self._joint_limits_wp if self._joint_limits_wp is not None else state.spec_tensors.actuated_joint_limits
        )
        args.weight, args.mask, args.frame = self.residual_weight, self.dof_mask, self._frame_wp
        args.frames, args.eps = float(self._ramp_frames), float(self.residual_eps)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its residual mode."""
        return (self.residual_mode,)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """A joint's row on its thread: r = w e (or w √(e + ε)), e past its limits, or a barrier; joints only."""
        (mode,) = static
        own, add, OWNED = layout.own(), layout.add(), layout.owned

        def residuals(p: _LimitArgs, k: Any, s: layout.Sums) -> layout.Sums:
            ramp = wp.where(p.frames > 0.0, wp.min(float(p.frame[0]) / p.frames, 1.0), 1.0)
            for j in range(wp.static(OWNED)):  # (every entry on the CPU, its own on CUDA)
                en, q = own(k, j)
                i = en.index
                w = ramp * p.weight[i] * p.mask[i]  # (a masked-out joint: no row, as unfused)
                lo = p.limits[i, 0]
                hi = p.limits[i, 1]
                e = wp.max(0.0, q - hi) + wp.max(0.0, lo - q)
                sg = wp.where(q > hi, 1.0, wp.where(q < lo, -1.0, 0.0))
                r = w * e
                d = w * sg
                if wp.static(mode == "sqrt_abs"):
                    r = wp.where(e > 0.0, w * wp.sqrt(e + p.eps), 0.0)
                    d = wp.where(sg != 0.0, d * 0.5 / wp.sqrt(e + p.eps), 0.0)
                if wp.static(mode == "exp_barrier"):
                    barrier = _exp_barrier_func(q, lo, hi) * w
                    r = barrier[0]
                    d = barrier[1]
                s = add(s, k, r, d, en)
            return s

        return residuals

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        out_residual: wp.array = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        if self.device is None:
            self.init_buffers(var.q.device)
        batch_size = var.q.shape[0]
        if out_residual is None:
            out_residual = wp.zeros((batch_size, self.residual_dim), dtype=wp.float32, device=self.device)
            row_offset = 0
        if self.include_joints and self.residual_mode == "exp_barrier":
            wp.launch(
                kernel=compute_position_limit_exp_barrier_residual_kernel,
                dim=(batch_size, self.n_dofs),
                inputs=[
                    var.q,
                    self._joint_limits_wp
                    if self._joint_limits_wp is not None
                    else var.spec_tensors.actuated_joint_limits,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    self.dof_mask,
                    row_offset,
                ],
                outputs=[out_residual],
                device=self.device,
            )
        elif self.include_joints:
            wp.launch(
                kernel=compute_position_limit_weighted_residual_kernel,
                dim=(batch_size, self.n_dofs),
                inputs=[
                    var.q,
                    self._joint_limits_wp
                    if self._joint_limits_wp is not None
                    else var.spec_tensors.actuated_joint_limits,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    self.dof_mask,
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    row_offset,
                ],
                outputs=[out_residual],
                device=self.device,
            )
        if self.base_axis is not None and var.has_floating_base:
            wp.launch(
                kernel=_base_position_limit_residual_kernel,
                dim=batch_size,
                inputs=[
                    var.T_world_base,
                    self.base_axis,
                    self.base_bounds[0],
                    self.base_bounds[1],
                    self.base_weight,
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    row_offset + self._joint_rows,
                ],
                outputs=[out_residual],
                device=self.device,
            )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        out_jacobian: wp.array = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        col_offset = var_values.tangent_offset(self.var_key)
        if self.device is None:
            self.init_buffers(var.q.device)
        total_dofs = var.tangent_dim
        base_col_offset = 6 if var.has_floating_base else 0
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (var.batch_size, self.residual_dim, total_dofs), dtype=wp.float32, device=self.device
            )
            row_offset = 0
            col_offset = 0
        if self.include_joints and self.residual_mode == "exp_barrier":
            wp.launch(
                kernel=compute_position_limit_exp_barrier_jacobian_kernel,
                dim=(var.batch_size, self.n_dofs),
                inputs=[
                    var.q,
                    self._joint_limits_wp
                    if self._joint_limits_wp is not None
                    else var.spec_tensors.actuated_joint_limits,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    self.dof_mask,
                    row_offset,
                    col_offset,
                    base_col_offset,
                ],
                outputs=[out_jacobian],
                device=self.device,
            )
        elif self.include_joints:
            wp.launch(
                kernel=compute_position_limit_weighted_jacobian_kernel,
                dim=(var.batch_size, self.n_dofs),
                inputs=[
                    var.q,
                    self._joint_limits_wp
                    if self._joint_limits_wp is not None
                    else var.spec_tensors.actuated_joint_limits,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    self.dof_mask,
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    row_offset,
                    col_offset,
                    base_col_offset,
                ],
                outputs=[out_jacobian],
                device=self.device,
            )
        if self.base_axis is not None and var.has_floating_base:
            wp.launch(
                kernel=_base_position_limit_jacobian_kernel,
                dim=var.batch_size,
                inputs=[
                    var.T_world_base,
                    self.base_axis,
                    self.base_bounds[0],
                    self.base_bounds[1],
                    self.base_weight,
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    row_offset + self._joint_rows,
                    col_offset,
                ],
                outputs=[out_jacobian],
                device=self.device,
            )
        return out_jacobian

    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
    ):
        col_offset = var_values.tangent_offset(self.var_key)
        var = var_values.get(self.var_key)
        if self.device is None:
            self.init_buffers(var.q.device)
        base_col_offset = 6 if var.has_floating_base else 0
        if self.include_joints:
            wp.launch(
                kernel=_compute_position_limit_cost_and_gradient_kernel,
                dim=(var.batch_size, self.n_dofs),
                inputs=[
                    var.q,
                    self._joint_limits_wp
                    if self._joint_limits_wp is not None
                    else var.spec_tensors.actuated_joint_limits,
                    self.residual_weight,
                    self._frame_wp,
                    self._ramp_frames,
                    self.dof_mask,
                    self.residual_mode == "exp_barrier",
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    col_offset,
                    base_col_offset,
                ],
                outputs=[out_cost, out_gradient],
                device=self.device,
            )
        if self.base_axis is not None and var.has_floating_base:
            wp.launch(
                kernel=_base_position_limit_cost_and_gradient_kernel,
                dim=var.batch_size,
                inputs=[
                    var.T_world_base,
                    self.base_axis,
                    self.base_bounds[0],
                    self.base_bounds[1],
                    self.base_weight,
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    col_offset,
                ],
                outputs=[out_cost, out_gradient],
                device=self.device,
            )


# --- joint limit kernels ----------------------------------------------------
@wp.kernel
def compute_position_limit_weighted_residual_kernel(
    q: wp.array2d(dtype=wp.float32),  # [batch, n_dofs]
    joint_limits: wp.array2d(dtype=wp.float32),  # [n_dofs, 2]
    residual_weight: wp.array1d(dtype=wp.float32),  # [n_dofs]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    dof_mask: wp.array1d(dtype=wp.float32),  # [n_dofs]
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),  # [batch, total_residual_dim]
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0

    joint_pos = q[batch_idx, dof_idx]
    lower_limit = joint_limits[dof_idx, 0]
    upper_limit = joint_limits[dof_idx, 1]

    error_upper = wp.max(0.0, joint_pos - upper_limit)
    error_lower = wp.max(0.0, lower_limit - joint_pos)

    error = error_upper + error_lower
    residual = error
    if use_sqrt:
        residual = wp.where(error > wp.float32(0.0), wp.sqrt(error + eps), wp.float32(0.0))
    out_residual[batch_idx, row_offset + dof_idx] = (
        ramp_scale * residual_weight[dof_idx] * dof_mask[dof_idx]
    ) * residual


@wp.kernel
def compute_position_limit_weighted_jacobian_kernel(
    q: wp.array2d(dtype=wp.float32),  # [batch, n_dofs]
    joint_limits: wp.array2d(dtype=wp.float32),  # [n_dofs, 2]
    residual_weight: wp.array1d(dtype=wp.float32),  # [n_dofs]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    dof_mask: wp.array1d(dtype=wp.float32),  # [n_dofs]
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    col_offset: int,
    base_col_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),  # [batch, total_residual_dim, total_dofs]
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0

    joint_pos = q[batch_idx, dof_idx]
    lower_limit = joint_limits[dof_idx, 0]
    upper_limit = joint_limits[dof_idx, 1]

    sign = 0.0
    if joint_pos > upper_limit:
        sign = 1.0
    elif joint_pos < lower_limit:
        sign = -1.0

    error_upper = wp.max(0.0, joint_pos - upper_limit)
    error_lower = wp.max(0.0, lower_limit - joint_pos)
    error = error_upper + error_lower
    scale = wp.float32(1.0)
    if use_sqrt and sign != 0.0:
        scale = wp.float32(0.5) / wp.sqrt(error + eps)

    out_jacobian[batch_idx, row_offset + dof_idx, col_offset + base_col_offset + dof_idx] = (
        (ramp_scale * residual_weight[dof_idx] * dof_mask[dof_idx]) * sign * scale
    )


@wp.kernel
def _compute_position_limit_cost_and_gradient_kernel(
    q: wp.array2d(dtype=wp.float32),  # [batch, n_dofs]
    joint_limits: wp.array2d(dtype=wp.float32),  # [n_dofs, 2]
    residual_weight: wp.array1d(dtype=wp.float32),  # [n_dofs]
    frame: wp.array1d(dtype=wp.int32),
    frames: float,
    dof_mask: wp.array1d(dtype=wp.float32),  # [n_dofs]
    use_exp_barrier: wp.bool,
    use_sqrt: wp.bool,
    eps: float,
    col_offset: int,
    base_col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),  # [batch]
    out_gradient: wp.array2d(dtype=wp.float32),  # [batch, total_dofs]
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ramp_scale = wp.min(float(frame[0]) / frames, 1.0) if frames > 0.0 else 1.0

    joint_pos = q[batch_idx, dof_idx]
    lower_limit = joint_limits[dof_idx, 0]
    upper_limit = joint_limits[dof_idx, 1]

    if use_exp_barrier:
        barrier = _exp_barrier_func(joint_pos, lower_limit, upper_limit)
        if barrier[0] == wp.float32(0.0):
            return
        w = (ramp_scale * residual_weight[dof_idx]) * dof_mask[dof_idx]
        residual = w * barrier[0]
        jdd = w * barrier[1]
        wp.atomic_add(out_cost, batch_idx, wp.float32(0.5) * residual * residual)
        if out_gradient:
            wp.atomic_add(out_gradient, batch_idx, col_offset + base_col_offset + dof_idx, jdd * residual)
        return

    sign = wp.float32(0.0)
    if joint_pos > upper_limit:
        sign = wp.float32(1.0)
    elif joint_pos < lower_limit:
        sign = wp.float32(-1.0)

    if sign == wp.float32(0.0):
        return

    error = wp.max(0.0, joint_pos - upper_limit) + wp.max(0.0, lower_limit - joint_pos)
    w = ramp_scale * residual_weight[dof_idx] * dof_mask[dof_idx]

    if use_sqrt:
        residual = w * wp.sqrt(error + eps)
        jdd = w * sign * (wp.float32(0.5) / wp.sqrt(error + eps))
    else:
        residual = w * error
        jdd = w * sign

    wp.atomic_add(out_cost, batch_idx, wp.float32(0.5) * residual * residual)
    if out_gradient:  # null on cost-only (line-search) calls
        wp.atomic_add(out_gradient, batch_idx, col_offset + base_col_offset + dof_idx, jdd * residual)


@wp.struct
class _LimitArgs:
    limits: wp.array2d(dtype=wp.float32)
    weight: wp.array1d(dtype=wp.float32)
    mask: wp.array1d(dtype=wp.float32)  # each joint's barrier scale ("exp_barrier")
    frame: wp.array1d(dtype=wp.int32)
    frames: float
    eps: float
