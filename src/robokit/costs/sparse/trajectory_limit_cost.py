# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportCallIssue=false
"""Sparse joint position and derivative bounds along a trajectory."""

from enum import Enum
from math import comb
from typing import TYPE_CHECKING, Any, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.opt.fused import RES, Entry, FusedCost, FusedLayout
from robokit.opt.optimizer import (
    Context,
    GradientCost,
    Packed,
    SparseCost,
    SparsityPattern,
    sparse_cost_and_gradient,
)
from robokit.robo.fused import CUDAFusedRobot
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import wp_device_type


# 5-point central stencils over frames f-2..f+2, ends held as the constant step's, per unit time step
_STENCILS = {
    0: np.array([1.0]),
    1: np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / 12.0,
    2: np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / 12.0,
    3: np.array([-0.5, 1.0, 0.0, -1.0, 0.5]),
}


# --- term -------------------------------------------------------------------
class TrajectoryLimitCost(SparseCost, GradientCost, FusedCost):
    """Penalize derivative bound violations with `weight * max(lower - derivative, derivative - upper, 0)`.

    Args:
        robot: The robot whose limits fill unset bounds when `resolve` builds the term.
        num_frames: Frames per plan.
        order: Derivative order, 0 (position) to 3 (jerk), or several orders sharing one central-stencil term.
        lower: Lower bounds over joints; defaults to the lower position limit, or `-upper` for derivatives.
        upper: Upper bounds over joints, one entry per order; defaults to the position and velocity limits.
        weight: Weights over joints, with a leading order axis when `order` is a sequence.
        dt: Step shared by all plans, or a Warp array with one per plan in instance-major order.
        stencil: "central" for the constant step's five-point derivatives with held ends, or "forward" for one order.
        dt_power: Per-order exponents of `dt` that divide each derivative; defaults to the order.
        activation: Fraction of each range kept away from both bounds, indexed by order.
        normalize: Divide the weights by the bounds.
        name: Optional name of the term.

    Example:
        >>> task = TrajectoryLimitCost(robot, 33, order=3, lower=-500.0, upper=500.0)  # doctest: +SKIP
    """

    var_key: Enum = VarKey.ROBOT
    dt = Packed(1.0)  # (its time step: float, Context, or the fused args' array; another array bumps its version)

    compute_weighted_cost_and_gradient = sparse_cost_and_gradient

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        num_frames: Optional[int] = None,
        order: Union[int, Sequence[int]] = 1,
        lower: Optional[Union[float, np.ndarray]] = None,
        upper: Optional[Union[float, np.ndarray, Tuple[Any, ...], Context]] = None,
        weight: Union[float, Sequence[float], np.ndarray] = 1.0,
        dt: Union[float, wp.array, Context] = 1.0,
        stencil: Literal["central", "forward"] = "central",
        dt_power: Optional[Sequence[float]] = None,
        # fraction of each range kept away from the position, velocity, acceleration and jerk limits
        activation: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        normalize: bool = False,  # divide weights by the bounds: penalize derivatives jointly at goal-derived timing
        name: str = "",
    ):
        self.name = name
        self.robot = robot
        self.order = order
        self.lower = lower
        self.upper = upper
        self.weight = weight
        self.stencil = stencil
        self.dt_power_arg = dt_power
        self.activation = activation
        self.normalize = normalize
        self.dt = dt
        self.device: Optional[wp_device_type] = None
        if robot is None or num_frames is None:
            return  # runtime bounds, horizon and robot come from the helper
        orders = [int(o) for o in np.atleast_1d(order)]
        if any(o not in _STENCILS for o in orders) or num_frames < 1:
            raise ValueError("order must be 0, 1, 2, or 3; num_frames must be positive")
        if stencil not in ("central", "forward") or (
            stencil == "forward" and (len(orders) > 1 or num_frames <= orders[0])
        ):
            raise ValueError("stencil must be central or forward, a forward stencil one order with enough frames")
        self.num_frames = num_frames
        self.orders = orders
        self._num_rows = num_frames - (orders[0] if stencil == "forward" else 0)
        self._offset = -2 if stencil == "central" and max(orders) > 0 else 0
        if stencil == "forward":
            stencils = [np.array([(-1) ** (orders[0] - k) * comb(orders[0], k) for k in range(orders[0] + 1)])]
        else:  # order 0 among higher orders: the position at the center of the five frames
            stencils = [
                _STENCILS[o] if o > 0 or self._offset == 0 else np.array([0.0, 0.0, 1.0, 0.0, 0.0]) for o in orders
            ]
        self._coefficients_np = np.stack(stencils).astype(np.float32)
        shape = (len(orders), robot.num_actuated_joints)
        self._bounds_np = np.broadcast_to(np.stack(np.broadcast_arrays(lower, upper), axis=-1), (*shape, 2)).astype(
            np.float32
        )
        if np.any(np.isnan(self._bounds_np)) or np.any(self._bounds_np[..., 0] > self._bounds_np[..., 1]):
            raise ValueError("lower and upper must be ordered, non-NaN bounds")
        self._weight_np = np.broadcast_to(np.asarray(weight, dtype=np.float32), shape).copy()
        self._dt_power_np = np.asarray(orders if dt_power is None else dt_power, dtype=np.float32)
        self.device: Optional[wp_device_type] = None
        self.bounds = None
        self.residual_weight = None
        self.coefficients = None
        self.dt_power = None
        self.set_dt(dt)

    def resolve(self, var_values: "VarValues", context: Mapping[Context, Any]):
        """Build a template's robot, horizon, step and bounds from the trajectory `var_values` holds."""
        super().resolve(var_values, context)
        state = var_values.get(self.var_key)
        robot, spec = state.robot, state.robot.spec
        orders = np.atleast_1d(self.order)
        shape = (len(orders), robot.num_actuated_joints)
        upper = self.upper
        if upper is None:
            upper = tuple(
                {0: spec.actuated_joint_limits[:, 1], 1: spec.actuated_joint_velocity_limits}[o] for o in orders
            )
        if isinstance(upper, tuple):
            upper = np.stack([np.broadcast_to(np.asarray(row), shape[1:]) for row in upper]).astype(np.float32)
        lower = self.lower
        if lower is None:
            bounds = np.broadcast_to(upper, shape)
            lower = np.stack([spec.actuated_joint_limits[:, 0] if o == 0 else -b for o, b in zip(orders, bounds)])
        lower = np.broadcast_to(lower, shape).copy()
        upper = np.broadcast_to(upper, shape).copy()
        shrink = np.asarray(self.activation)[orders, None] * (upper - lower)
        lower += shrink
        upper -= shrink
        weight = np.asarray(self.weight, dtype=np.float32)
        if len(orders) > 1 and weight.ndim == 1:
            weight = weight[:, None]
        if self.normalize:
            weight = weight / np.maximum(np.maximum(np.abs(lower), np.abs(upper)), 1e-8)
        TrajectoryLimitCost.__init__(
            self,
            robot,
            state.q.shape[1],
            self.order,
            lower,
            upper,
            weight=weight,
            dt=self.dt,
            stencil=self.stencil,
            dt_power=self.dt_power_arg,
            activation=self.activation,
            normalize=self.normalize,
            name=self.name,
        )

    @staticmethod
    def fuse(terms: Sequence[Any], dt: Any, keep: Sequence[Any] = ()) -> List[Any]:
        """Fuse central bounds at `dt` and all-frame `abs` position limits into one launch, skipping terms in `keep`."""
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.costs.trajectory_cost import TrajectoryCost

        terms, fusable = list(terms), []
        for index, term in enumerate(terms):
            if dt is None or any(term is kept for kept in keep):
                continue
            dense = term.dense_term
            if (
                isinstance(term, TrajectoryCost)
                and isinstance(dense, PositionLimit)
                and dense.residual_mode == "abs"
                and dense.base_axis is None
                and dense.mask is None
                and len(term.frames) == term.num_frames
            ):  # as a zeroth-order bound it joins the fused launch
                limits = dense._joint_limits_np
                if limits is None:
                    limits = dense.robot.spec.actuated_joint_limits.astype(np.float32)
                term = terms[index] = TrajectoryLimitCost(
                    dense.robot,
                    term.num_frames,
                    0,
                    limits[:, 0],
                    limits[:, 1],
                    weight=1.0 if dense.weight is None else dense.weight,  # PositionLimit weighs None as 1
                    dt=dt,
                    dt_power=(0.0,),
                    name=term.name,
                )
            if (
                isinstance(term, TrajectoryLimitCost)
                and term.stencil == "central"
                and term.dt is dt
                and not term.normalize
            ):
                fusable.append(term)
        if len(fusable) < 2:
            return terms
        fused = TrajectoryLimitCost(
            fusable[0].robot,
            fusable[0].num_frames,
            [order for term in fusable for order in term.orders],
            np.concatenate([term._bounds_np[..., 0] for term in fusable]),
            np.concatenate([term._bounds_np[..., 1] for term in fusable]),
            weight=np.concatenate([term._weight_np for term in fusable]),
            dt=dt,
            dt_power=np.concatenate([term._dt_power_np for term in fusable]),
            name="limits",
        )
        first = terms.index(fusable[0])
        terms = [term for term in terms if all(term is not other for other in fusable)]
        terms.insert(first, fused)
        return terms

    def init_buffers(self, device: wp_device_type):
        self.device = device
        self.bounds = wp.from_numpy(self._bounds_np, dtype=wp.float32, device=device)
        self.residual_weight = wp.from_numpy(self._weight_np, dtype=wp.float32, device=device)
        self.coefficients = wp.from_numpy(self._coefficients_np, dtype=wp.float32, device=device)
        self.dt_power = wp.from_numpy(self._dt_power_np, dtype=wp.float32, device=device)
        self.set_dt(self.dt)

    def set_dt(self, dt: Union[float, wp.array]):
        """Set a positive scalar time step or a float32 Warp vector with one entry per plan."""
        if isinstance(dt, wp.array):
            if dt.ndim != 1 or dt.shape[0] == 0 or dt.dtype != wp.float32:
                raise ValueError("dt must be a nonempty float32 vector")
            if self.device is not None and dt.device != wp.get_device(self.device):
                raise ValueError("dt must be on the term's device")
            self.dt = dt
        else:
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("dt must be positive and finite")
            self.dt = (
                wp.full(1, float(dt), dtype=wp.float32, device=self.device) if self.device is not None else float(dt)
            )

    def get_reach(self, layout: FusedLayout) -> int:
        """A row reads a joint's values over its stencil's frames."""
        return self._coefficients_np.shape[1] - 1

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Its stencils, bounds, time step and weights; a frame a block."""
        if layout.blocks != self.num_frames:
            return None
        if state.batch_size % self.dt.shape[0]:  # (its args are built again for each new batch)
            raise ValueError("the plan batch must be a multiple of the dt batch")
        args = _LimitArgs()
        args.coefficients, args.bounds, args.dt, args.dt_power = self.coefficients, self.bounds, self.dt, self.dt_power
        args.weight, args.frame_mask, args.use_mask = self.residual_weight, self._get_frame_mask(), int(self.use_mask)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its orders, rows an order, stencil length and first frame's offset."""
        return (len(self.orders), self._num_rows, self._coefficients_np.shape[1], self._offset)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """Frame f's joint j sums its rows' w max(below, above, 0), their Jᵀr (LM: and its JᵀJ band row)."""
        NO, R, S, OFF = static  # orders, rows an order, stencil length, its first frame's offset
        accumulate = layout.accumulate
        F, LM = layout.blocks, accumulate == "gauss_newton"
        prepare, frame_value, _ = CUDAFusedRobot.frames(layout)  # every frame's joint values
        own, aq, OWNED = layout.own(), layout.add_quadratic(), layout.owned  # (rows summed by hand, for speed)

        def func(
            p: _LimitArgs,
            k: RobotState.Fused,
            s: layout.Sums,
            shared_vec4: layout.shared_vec4,
            shared_int: layout.shared_int,
        ) -> layout.Sums:
            prepare(k)
            b = k.problem // F  # the plan
            dt = p.dt[b // wp.max(1, k.num_problems // F // p.dt.shape[0])]
            for o in range(wp.static(OWNED)):
                en, _q = own(k, o)
                f, j = en.frame, en.index
                rr, g = float(0.0), float(0.0)
                for t in range(NO * en.on):  # (an entry whose rows are another's: none)
                    scale = 1.0 / wp.pow(dt, p.dt_power[t])
                    w = p.weight[t, j]
                    for r in range(wp.max(0, f - OFF - S + 1), wp.min(R, f - OFF + 1)):  # the rows reading this frame
                        value, dv, mask = float(0.0), float(0.0), float(1.0)
                        for c in range(S):
                            fc = wp.clamp(r + c + OFF, 0, F - 1)
                            value += p.coefficients[t, c] * frame_value(k, fc, j)
                            dv += wp.where(fc == f, p.coefficients[t, c], 0.0)
                            if p.use_mask != 0 and p.coefficients[t, c] != 0.0:
                                mask *= float(
                                    p.frame_mask[b // wp.max(1, k.num_problems // F // p.frame_mask.shape[0]), fc]
                                )
                        value *= scale
                        below, above = p.bounds[t, j, 0] - value, value - p.bounds[t, j, 1]
                        res = w * wp.max(wp.max(below, above), 0.0) * mask
                        rr += wp.where(r == f, res * res, 0.0)  # a row's square on its own frame
                        a = (
                            wp.where(below > 0.0 or above > 0.0, wp.where(above > 0.0, 1.0, -1.0), 0.0)
                            * w
                            * scale
                            * mask
                        )
                        g += a * dv * res
                        if wp.static(LM):  # its JᵀJ: this frame's derivative times each frame's of the stencil
                            for c in range(S):
                                col = Entry(index=j, frame=wp.clamp(r + c + OFF, 0, F - 1), on=1, part=0, parts=1)
                                s = aq(s, k, en, col, a * dv * a * p.coefficients[t, c], shared_vec4)
                s = aq(s, k, RES, RES, rr)
                if wp.static(accumulate != "cost"):
                    s = aq(s, k, en, RES, g)
            return s

        return func

    @property
    def residual_dim(self) -> int:
        return len(self.orders) * self._num_rows * self.robot.spec.num_actuated_joints

    def compute_weighted_residual(
        self,
        var_values: "VarValues",
        *args: object,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        q = var_values.get(VarKey.ROBOT).q
        if self.device is None:
            self.init_buffers(q.device)
        if q.shape[0] % self.dt.shape[0]:
            raise ValueError("the plan batch must be a multiple of the dt batch")
        if out_residual is None:
            out_residual = wp.empty((q.shape[0], self.residual_dim), dtype=wp.float32, device=q.device)
            row_offset = 0
        wp.launch(
            _limit_kernel,
            dim=(q.shape[0], len(self.orders) * self._num_rows, q.shape[2]),
            inputs=[
                q,
                self.coefficients,
                self.bounds,
                self.dt,
                self.dt_power,
                self._num_rows,
                self.residual_weight,
                self._offset,
                self.use_mask,
                self._get_frame_mask(),
                row_offset,
                0,
                0,
            ],
            outputs=[out_residual, out_residual],
            device=q.device,
        )
        return out_residual

    def fill_residual_and_jacobian(
        self,
        var_values: "VarValues",
        out_residual: wp.array,
        row_offset: int,
        out_jacobian: Optional[wp.array] = None,
        nnz_offset: int = 0,
    ):
        """Write the residual and, when asked, the Jacobian values in one launch."""
        if out_jacobian is None:
            self.compute_weighted_residual(var_values, out_residual=out_residual, row_offset=row_offset)
            return
        if self.use_mask:
            self._build_frame_mask(var_values.device, var_values.batch_size)
        q = var_values.get(VarKey.ROBOT).q
        if self.device is None:
            self.init_buffers(q.device)
        if q.shape[0] % self.dt.shape[0]:
            raise ValueError("the plan batch must be a multiple of the dt batch")
        wp.launch(
            _limit_kernel,
            dim=(q.shape[0], len(self.orders) * self._num_rows, q.shape[2]),
            inputs=[
                q,
                self.coefficients,
                self.bounds,
                self.dt,
                self.dt_power,
                self._num_rows,
                self.residual_weight,
                self._offset,
                self.use_mask,
                self._get_frame_mask(),
                row_offset,
                nnz_offset,
                2,
            ],
            outputs=[out_residual, out_jacobian],
            device=q.device,
        )

    def compute_sparse_jacobian_pattern(
        self,
        var_values: "VarValues",
        *args: object,
        offset: int = 0,
        out_row_indices: Optional[wp.array] = None,
        out_col_indices: Optional[wp.array] = None,
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> SparsityPattern:
        state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(state.q.device)
        num_dofs = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(state.has_floating_base) else 0
        nnz = self.residual_dim * self._coefficients_np.shape[1]
        rows = wp.empty(nnz, dtype=wp.int32, device=state.q.device) if out_row_indices is None else out_row_indices
        cols = wp.empty(nnz, dtype=wp.int32, device=state.q.device) if out_col_indices is None else out_col_indices
        wp.launch(
            _limit_pattern_kernel,
            dim=(len(self.orders) * self._num_rows, num_dofs),
            inputs=[
                self.num_frames,
                self._num_rows,
                num_dofs,
                base_dim + num_dofs,
                base_dim,
                self._coefficients_np.shape[1],
                self._offset,
                offset,
                nnz_offset,
            ],
            outputs=[rows, cols],
            device=state.q.device,
        )
        pattern = SparsityPattern()
        pattern.row_indices = rows
        pattern.col_indices = cols
        return pattern

    def compute_weighted_sparse_jacobian_values(
        self,
        var_values: "VarValues",
        *args: object,
        out_jacobian_values: Optional[wp.array] = None,
        offset: int = 0,
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        q = var_values.get(VarKey.ROBOT).q
        if self.device is None:
            self.init_buffers(q.device)
        if q.shape[0] % self.dt.shape[0]:
            raise ValueError("the plan batch must be a multiple of the dt batch")
        if out_jacobian_values is None:
            nnz = self.residual_dim * self._coefficients_np.shape[1]
            out_jacobian_values = wp.empty((q.shape[0], nnz), dtype=wp.float32, device=q.device)
        wp.launch(
            _limit_kernel,
            dim=(q.shape[0], len(self.orders) * self._num_rows, q.shape[2]),
            inputs=[
                q,
                self.coefficients,
                self.bounds,
                self.dt,
                self.dt_power,
                self._num_rows,
                self.residual_weight,
                self._offset,
                self.use_mask,
                self._get_frame_mask(),
                0,
                nnz_offset,
                1,
            ],
            outputs=[out_jacobian_values, out_jacobian_values],
            device=q.device,
        )
        return out_jacobian_values


# --- kernels ----------------------------------------------------------------
@wp.kernel
def _limit_kernel(
    q: wp.array3d(dtype=wp.float32),
    coefficients: wp.array2d(dtype=wp.float32),  # (orders, stencil)
    bounds: wp.array3d(dtype=wp.float32),  # (orders, dofs, 2)
    dt: wp.array1d(dtype=wp.float32),
    dt_power: wp.array1d(dtype=wp.float32),  # (orders,)
    num_rows: int,  # frames per order
    weight: wp.array2d(dtype=wp.float32),  # (orders, dofs)
    frame_offset: int,
    use_mask: wp.bool,
    frame_mask: wp.array2d(dtype=wp.uint8),
    row_offset: int,
    nnz_offset: int,
    jacobian: int,  # 0: the residual, 1: the Jacobian values, 2: both
    out_residual: wp.array2d(dtype=wp.float32),
    out_jacobian: wp.array2d(dtype=wp.float32),
):
    b, r, d = wp.tid()  # pyright: ignore[reportAssignmentType]
    t, f = r // num_rows, r % num_rows
    n = q.shape[1]
    scale = 1.0 / wp.pow(dt[b // (q.shape[0] // dt.shape[0])], dt_power[t])
    stencil = coefficients.shape[1]
    value = float(0.0)
    mask = float(1.0)
    for k in range(coefficients.shape[1]):
        frame = wp.clamp(f + k + frame_offset, 0, n - 1)
        value += coefficients[t, k] * q[b, frame, d]
        if use_mask and coefficients[t, k] != 0.0:
            mask *= float(frame_mask[b // wp.max(1, q.shape[0] // frame_mask.shape[0]), frame])
    value *= scale
    below, above = bounds[t, d, 0] - value, value - bounds[t, d, 1]
    row = r * q.shape[2] + d
    if jacobian != 1:
        out_residual[b, row_offset + row] = weight[t, d] * wp.max(wp.max(below, above), 0.0) * mask
    if jacobian == 0:
        return
    sign = float(1.0) if above > 0.0 else float(-1.0)
    for k in range(stencil):
        entry = float(0.0)
        if below > 0.0 or above > 0.0:
            entry = weight[t, d] * sign * coefficients[t, k] * scale * mask
        out_jacobian[b, nnz_offset + row * stencil + k] = entry


@wp.kernel
def _limit_pattern_kernel(
    num_frames: int,
    num_rows: int,  # frames per order
    num_dofs: int,
    single_tangent_dim: int,
    base_dim: int,
    stencil_size: int,
    frame_offset: int,
    row_offset: int,
    nnz_offset: int,
    row_indices: wp.array1d(dtype=wp.int32),
    col_indices: wp.array1d(dtype=wp.int32),
):
    r, d = wp.tid()  # pyright: ignore[reportAssignmentType]
    f = r % num_rows
    row = r * num_dofs + d
    for k in range(stencil_size):
        row_indices[nnz_offset + row * stencil_size + k] = row_offset + row
        col_indices[nnz_offset + row * stencil_size + k] = (
            wp.clamp(f + k + frame_offset, 0, num_frames - 1) * single_tangent_dim + base_dim + d
        )


@wp.struct
class _LimitArgs:
    coefficients: wp.array2d(dtype=wp.float32)
    bounds: wp.array3d(dtype=wp.float32)
    dt: wp.array1d(dtype=wp.float32)
    dt_power: wp.array1d(dtype=wp.float32)
    weight: wp.array2d(dtype=wp.float32)
    frame_mask: wp.array2d(dtype=wp.uint8)
    use_mask: int


if TYPE_CHECKING:
    from robokit.opt.var_values import VarValues
    from robokit.robo import Robot
