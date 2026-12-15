# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
import abc
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Iterator, Literal, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.opt.var_values import Var, VarValues
from robokit.utils.warp_utils import warp_sum, wp_device_type


# Called with live buffers at iteration 0 and after each completed iteration.
IterationCallback = Callable[[int, VarValues, wp.array], None]


@wp.kernel
def aggregate_residuals_to_costs_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    costs: wp.array(dtype=wp.float32),
):
    """Aggregate squared residuals to compute cost per batch element."""
    batch_idx = wp.tid()

    cost = wp.float32(0.0)
    for i in range(residuals.shape[1]):
        r = residuals[batch_idx, i]
        cost += r * r

    costs[batch_idx] = wp.float32(0.5) * cost


def aggregate_residuals_to_costs(residuals: wp.array, costs: wp.array, batch_size: int, device: wp_device_type) -> None:
    """``costs[b] = ½‖residuals[b]‖²``, b < `batch_size`; long CUDA residuals take a block (MPPI: 2 us, not 0.2 ms)."""
    if wp.get_device(device).is_cuda and residuals.shape[1] >= 128:
        block = 64 if residuals.shape[1] < 2048 else 256
        wp.launch_tiled(
            _strided_cost_kernel,
            dim=[batch_size],
            inputs=[residuals, False],
            outputs=[costs],
            block_dim=block,
            device=device,
        )
    else:
        wp.launch(aggregate_residuals_to_costs_kernel, dim=batch_size, inputs=[residuals, costs], device=device)


@wp.kernel
def apply_dof_mask_kernel(vec: wp.array2d(dtype=wp.float32), mask: wp.array1d(dtype=wp.float32)):
    """Zero masked tangent dims of a (B, D) vector (gradient or search direction)."""
    batch_idx, dof_idx = wp.tid()  # type: ignore[misc]
    vec[batch_idx, dof_idx] = vec[batch_idx, dof_idx] * mask[dof_idx]


@wp.kernel
def _sparse_jtr_split_kernel(
    residuals: wp.array2d(dtype=wp.float32),  # (B, R) shared residual buffer (all terms)
    jac_values: wp.array2d(dtype=wp.float32),  # (B, NNZ) shared sparse-Jacobian values (all terms)
    value_perm: wp.array1d(dtype=wp.int32),  # column-sorted nnz order
    row_perm: wp.array1d(dtype=wp.int32),  # residual row per sorted nnz
    split_cols: wp.array1d(dtype=wp.int32),  # gradient column per split
    split_offsets: wp.array1d(dtype=wp.int32),  # sorted-nnz range per split
    rows_per_split: int,  # > 0: also add 0.5 |r|^2 into costs, this many residual rows per split
    lanes: int,  # threads per warp: a CUDA warp's 32, or 1 on CPU
    skip_zero: int,  # 1: a zero residual's Jacobian value is not read (_SKIP_ZERO_VALUES)
    costs: wp.array1d(dtype=wp.float32),  # (B,) accumulated with rows_per_split (caller zeroes)
    gradient: wp.array2d(dtype=wp.float32),  # (B, D) accumulated (caller zeroes)
):
    # Reduce merged Jᵀr once; split long CSC columns across atomics to avoid serial work.
    batch_idx, split_idx = wp.tid()  # type: ignore[misc]
    if rows_per_split > 0:  # launched over whole warps of splits, each warp adding its rows' cost once
        num_rows = residuals.shape[1]
        cost = float(0.0)
        for k in range(split_idx * rows_per_split, wp.min((split_idx + 1) * rows_per_split, num_rows)):
            cost += residuals[batch_idx, k] * residuals[batch_idx, k]
        cost = warp_sum(cost)
        if split_idx % lanes == 0:
            wp.atomic_add(costs, batch_idx, 0.5 * cost)
    if split_idx >= split_cols.shape[0]:
        return
    g = float(0.0)
    if skip_zero != 0:
        for i in range(split_offsets[split_idx], split_offsets[split_idx + 1]):
            r = residuals[batch_idx, row_perm[i]]
            if r != 0.0:
                g += jac_values[batch_idx, value_perm[i]] * r
    else:
        for i in range(split_offsets[split_idx], split_offsets[split_idx + 1]):
            g += jac_values[batch_idx, value_perm[i]] * residuals[batch_idx, row_perm[i]]
    if g != 0.0:
        wp.atomic_add(gradient, batch_idx, split_cols[split_idx], g)


@wp.kernel
def _frame_map_kernel(
    x: wp.array2d(dtype=wp.float32),  # (rows, cols): frame-major rows, the first `frames * width` mapped
    matrix: wp.array2d(dtype=wp.float32),  # (frames, frames)
    width: int,
    offset: int,
    out: wp.array2d(dtype=wp.float32),
):
    row, col = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    frames = matrix.shape[0]
    frame, dof = col // width, col % width - offset
    total = float(0.0)
    if frame >= frames:
        total = x[row, col]
    elif dof >= 0:
        for k in range(frames):
            total += matrix[frame, k] * x[row, k * width + offset + dof]
    out[row, col] = total


class FrameGradientMap:
    """Column `f * width + offset + d` of frame-major gradients to `sum_k matrix[f, k] x[k * width + offset + d]`.

    Example:
        >>> m = FrameGradientMap(wp.array(np.full((2, 2), 0.5, np.float32), device="cpu"), width=1, offset=0)
        >>> x = wp.array(np.array([[1.0, 3.0, 7.0]], np.float32), device="cpu")
        >>> m(x)
        >>> x.numpy().tolist()
        [[2.0, 2.0, 7.0]]
    """

    def __init__(self, matrix: wp.array, width: int, offset: int, scratch: Optional[wp.array] = None):
        """`scratch`, at least as large as any in-place call's rows, keeps those calls from allocating."""
        self.matrix, self.width, self.offset = matrix, int(width), int(offset)
        self._scratch = scratch

    def __call__(self, x: wp.array, out: Optional[wp.array] = None) -> None:
        """Map `(rows, >= frames * width)` gradients into `out`, or in place."""
        target = out
        if target is None:
            if self._scratch is None or self._scratch.shape[0] < x.shape[0] or self._scratch.shape[1] != x.shape[1]:
                self._scratch = wp.empty(x.shape, dtype=wp.float32, device=x.device)  # outside graph capture first
            target = self._scratch[: x.shape[0]]
        wp.launch(
            _frame_map_kernel,
            dim=x.shape,
            inputs=[x, self.matrix, self.width, self.offset],
            outputs=[target],
            device=x.device,
        )
        if out is None:
            wp.copy(x, target)


TILE_THREADS = 32
# the sparse Jᵀr skips zero residuals' values in Jacobians of at least this many per batch element; smaller read all
_SKIP_ZERO_VALUES = 1 << 16
_KERNEL_CACHE: Dict[tuple, object] = {}


@wp.kernel(enable_backward=False, module="unique")
def _strided_cost_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    add: bool,  # add to `costs`, else assign: zeroing them first would cost a captured memset per launch
    costs: wp.array1d(dtype=wp.float32),
):
    """Per-row `0.5‖r‖²`; block threads stride over the rows, so R stays out of the kernel."""
    batch_idx, lane = wp.tid()  # type: ignore[misc]
    cost = float(0.0)
    for k in range(lane, residuals.shape[1], wp.block_dim()):
        v = residuals[batch_idx, k]
        cost += v * v
    cost = 0.5 * wp.tile_sum(wp.tile(cost))[0]
    if lane == 0:
        costs[batch_idx] = wp.where(add, costs[batch_idx] + cost, cost)


@wp.kernel
def _accumulate_jtr_gradient_kernel(
    jacobian: wp.array3d(dtype=wp.float32),
    residuals: wp.array2d(dtype=wp.float32),
    row_offset: int,
    gradient: wp.array2d(dtype=wp.float32),
):
    """Add one term's `J^T r` into the gradient, for kernels the tape cannot differentiate."""
    instance, dof = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    acc = wp.float32(0.0)
    for k in range(jacobian.shape[1]):
        acc += jacobian[instance, k, dof] * residuals[instance, row_offset + k]
    gradient[instance, dof] = gradient[instance, dof] + acc


def _launch_strided_cost(residuals: wp.array, costs: wp.array, add: bool = False) -> None:
    wp.launch_tiled(
        _strided_cost_kernel,
        dim=[residuals.shape[0]],
        inputs=[residuals, add],
        outputs=[costs],
        block_dim=TILE_THREADS if residuals.shape[1] < 256 else 128,  # few rows leave most of a wide block idle
        device=residuals.device,
    )


def _jtr_kernel(R: int, D: int, jv: bool = False):
    """Tiled per-row `g = Jᵀ r` for a dense `(B, R, D)` Jacobian; `jv`: `J v` instead (LM's CG operator)."""
    key = ("jv" if jv else "jtr", R, D)
    if key not in _KERNEL_CACHE:
        residual_dim, tangent_dim = wp.constant(R), wp.constant(D)
        in_dim, out_dim = (tangent_dim, residual_dim) if jv else (residual_dim, tangent_dim)

        def jtr(  # pragma: no cover (a Warp kernel body)
            jacobians: wp.array3d(dtype=wp.float32),
            vec: wp.array2d(dtype=wp.float32),
            out: wp.array2d(dtype=wp.float32),
        ):
            batch_idx = wp.tid()
            J = wp.tile_load(jacobians[batch_idx], shape=(residual_dim, tangent_dim))
            v = wp.tile_reshape(wp.tile_load(vec[batch_idx], shape=(in_dim,)), shape=(in_dim, 1))
            # Warp's CPU matmul reads the accumulator even with beta=0; 0 * uninitialized NaN stays NaN.
            out_2d = wp.tile_zeros(shape=(out_dim, 1), dtype=wp.float32, storage="shared")
            if wp.static(jv):
                wp.tile_matmul(J, v, out_2d)
            else:
                wp.tile_matmul(wp.tile_transpose(J), v, out_2d)
            wp.tile_store(out[batch_idx], wp.tile_reshape(out_2d, shape=(out_dim,)))

        jtr.__name__ = jtr.__qualname__ = f"_jv_{R}x{D}" if jv else f"_jtr_{R}x{D}"
        _KERNEL_CACHE[key] = wp.kernel(enable_backward=False, module="unique")(jtr)
    return _KERNEL_CACHE[key]


# --- term protocols ---------------------------------------------------------
class Context(Enum):
    """Base of context keys that stand for helper values in term arguments; arrays are buffers refilled per query."""


class Packed:
    """A term's field its device functions hold (fused args pack it): a new value or array bumps `version`."""

    def __init__(self, default: Any, revised: bool = False, static: bool = False):
        self.default, self.revised = default, revised  # revised: its value's `graph_revision` bumps it too (a scene)
        self.static = static or revised  # what its fused kernels are built from (`static_version`); else args alone

    def __set_name__(self, owner: type, name: str):
        self.name = name
        if self.revised:
            owner._revised = (*owner._revised, name)

    def __get__(self, term: Any, owner: Optional[type] = None) -> Any:
        return self if term is None else term.__dict__.get(self.name, self.default)

    def __set__(self, term: Any, value: Any):
        old = term.__dict__.get(self.name, self.default)
        if value is not old and not (np.isscalar(value) and value == old):
            if self.static:
                term._bumps += 1
            else:
                term._arg_bumps += 1
        term.__dict__[self.name] = value


def term_versions(terms: Sequence["Cost"]) -> list:
    """Each term's `(version, static_version, active)`, as fused kernels built on them hold them (`stale`'s)."""
    return [(t.version, t.static_version, t.active) for t in terms]


def stale(terms: Sequence["Cost"], built: list) -> Optional[str]:
    """What changed in `terms` since `built` (`term_versions`'): None, "args" (runtime fields alone) or "build"."""
    same = True  # (each solve: versions alone, no `active`, in a plain loop)
    for t, (v, _, a) in zip(terms, built):
        if not a and t.active:  # (a dormant term turned on)
            return "build"
        same = same and t.version == v
    if same:
        return None
    now = term_versions(terms)
    # a static change, or one that turned a term off (a rebuild drops it), rebuilds
    return "build" if any(n[1:] != b[1:] for n, b in zip(now, built)) else "args"


class Cost(abc.ABC):
    """Base of every cost term: names its variable (`var_key`) and cost row (`cost_name`)."""

    SUPPORTS_CUDA_GRAPH: bool = True
    SUPPORTS_AUTODIFF: bool = True
    """False when the residual kernels have no usable tape adjoint; autodiff then folds in the analytic `JᵀR`."""

    var_key: Enum
    name: str = ""
    """Label a config gave this term, so `config.term(name)` finds it again."""
    weight: Any = 1.0
    _bumps: int = 0  # its replaced arrays and changed `Packed(static=True)` fields
    _arg_bumps: int = 0  # its changed runtime `Packed` fields (its fused args alone)
    _revised: Tuple[str, ...] = ()  # its `Packed(revised=True)` fields
    _revision: int = 0  # their `graph_revision`s last seen
    hard: bool = False
    """`QPOptimizer` keeps this term's weighted residuals `<= 0` (to first order) instead of minimizing them."""

    @property
    def static_version(self) -> int:
        """Bumped when the term replaces an array, changes a static field or a field's arrays are replaced."""
        if self._revised:  # (most terms have none)
            held = [getattr(self, name) for name in self._revised]
            revision = sum(v.graph_revision for v in held if v is not None and not isinstance(v, Context))  # (obstacle)
            if revision != self._revision:
                self._bumps, self._revision = self._bumps + 1, revision
        return self._bumps

    @property
    def version(self) -> int:
        """Bumped on any change its fused kernels or args hold (`static_version`'s, or a runtime field's)."""
        return self.static_version + self._arg_bumps

    @property
    def active(self) -> bool:
        """Whether the term adds cost; helpers skip templates whose weights are all zero (None weighs 1)."""
        return self.weight is None or bool(np.any(self.weight))

    @property
    def parallel_safe(self) -> bool:
        """Whether the term may run on its own CUDA stream; one that reads another term's results runs all in order."""
        return True

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Swap each `Context` placeholder, alone or in a tuple, for its value; subclasses then build for the variable.

        Example:
            >>> class Inputs(Context):
            ...     STEP = 0
            >>> class Step(Cost):
            ...     def __init__(self, dt):
            ...         self.dt = dt
            >>> task = Step(dt=(Inputs.STEP, 2.0))
            >>> task.resolve(None, {Inputs.STEP: 0.5})  # the base swaps placeholders only
            >>> task.dt
            (0.5, 2.0)
        """
        for key, value in list(vars(self).items()):
            members = value if isinstance(value, tuple) else (value,)
            if not any(isinstance(member, Context) for member in members):
                continue
            missing = [member for member in members if isinstance(member, Context) and member not in context]
            if missing:
                raise KeyError(f"{type(self).__name__}.{key} needs {missing[0]}, which its helper does not provide.")
            resolved = tuple(context[member] if isinstance(member, Context) else member for member in members)
            setattr(self, key, resolved if isinstance(value, tuple) else resolved[0])

    def initial_vars(self, num_candidates: int, device: Any) -> Dict[Enum, Var]:
        """Variables this term adds beside the helper's, at their nominal values; usually none."""
        return {}

    def needs(self) -> set:
        """Return the `Context` members a template reads, including those of the terms it wraps.

        Example:
            >>> class Inputs(Context):
            ...     STEP = 0
            >>> class Step(Cost):
            ...     def __init__(self, dt):
            ...         self.dt = dt
            >>> Step(dt=(Inputs.STEP, 2.0)).needs() == {Inputs.STEP}
            True
        """
        found = set()
        for value in vars(self).values():
            for member in value if isinstance(value, (tuple, list)) else (value,):
                found |= (
                    {member} if isinstance(member, Context) else member.needs() if isinstance(member, Cost) else set()
                )
        return found

    @property
    def cost_name(self) -> str:
        """Return the snake-case term name used in cost reports."""
        name = type(self).__name__
        return "".join("_" + c.lower() if c.isupper() else c for c in name).lstrip("_")

    @property
    def dense_term(self) -> "Cost":
        """Return the term this term applies to each element, which is the term itself unless it wraps one."""
        return self

    def precompute(self, var_values: VarValues, need_gradient: bool = False):  # noqa: B027
        """Prepare shared state before this term is evaluated."""

    def compute_weighted_cost(self, var_values: Optional[VarValues], *, out_cost: wp.array):
        """Add each row's weighted cost into `out_cost` for a term without residuals, such as a simulated rollout."""
        raise NotImplementedError(f"{type(self).__name__} has no cost-only evaluation")


class GradientCost(Cost):
    """Per-batch scalar cost and gradient, used by `GDOptimizer`/`LBFGSOptimizer` in analytic-gradient mode."""

    @abc.abstractmethod
    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        *args: Any,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
        **kwargs: Any,
    ):
        """Accumulate this term's weighted cost and optional direct gradient.

        Args:
            var_values: Optimization variables.
            *args: Additional term inputs.
            out_cost: Shared per-batch cost buffer.
            out_gradient: Optional shared gradient buffer. If omitted, only cost is accumulated.
            **kwargs: Additional term inputs.
        """
        ...


class ResidualCost(Cost):
    """Cost consumed as a weighted residual and optional Jacobian."""

    residual_weight: Optional[Union[float, Sequence[float], np.ndarray]]
    device: Any = None
    """Device of the term's Warp buffers; `None` before `init_buffers`."""

    def init_buffers(self, device: wp_device_type):
        """Allocate Warp buffers on `device`; a term without any keeps none."""

    @property
    @abc.abstractmethod
    def residual_dim(self) -> int:
        """Dimension of the residual vector."""
        ...

    @abc.abstractmethod
    def compute_weighted_residual(
        self,
        var_values: VarValues,
        *args: Any,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: Any,
    ) -> wp.array: ...

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        *args: Any,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: Any,
    ) -> wp.array:
        raise NotImplementedError("Analytic Jacobian not implemented for this term.")

    def compute_weighted_jacobian(self, var_values: VarValues, *args: Any, **kwargs: Any) -> wp.array:
        return self.compute_weighted_jacobian_analytic(var_values, *args, **kwargs)

    # --- normal equations: materialize the residual and Jacobian unless a streaming term overrides this ---
    _normal_equation_bufs: Optional[Dict[tuple, Any]] = None

    def accumulate_normal_equations(
        self, var_values: VarValues, *, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ):
        """Accumulate this term's cost, `JᵀJ` and `Jᵀr` into shared normal-equation buffers.

        Args:
            var_values: Optimization variables.
            costs: Shared per-batch cost buffer.
            JtJ: Optional shared normal matrix. Omit for a cost-only step.
            Jtr: Optional shared normal-vector buffer. Omit for a cost-only step.
        """
        from robokit.opt.lm.optimizer import TILE_THREADS, _accum64_kernel, _accum_kernel

        # --- prepare buffers ---
        self.precompute(var_values, need_gradient=JtJ is not None)
        batch_size, R = var_values.batch_size, self.residual_dim
        device = var_values.device

        # Cache buffers per batch width to avoid CUDA-graph capture of freed reallocations.
        if self._normal_equation_bufs is None:
            self._normal_equation_bufs = {}
        bufs = self._normal_equation_bufs
        # --- cost-only step ---
        if JtJ is None:
            if ("cost", batch_size, R) not in bufs:
                bufs["cost", batch_size, R] = wp.zeros((batch_size, R), dtype=wp.float32, device=device)
            residual = bufs["cost", batch_size, R]
            self.compute_weighted_residual(var_values, out_residual=residual, row_offset=0)
            _launch_strided_cost(residual, costs, add=True)
            return

        # --- normal-equation step ---
        D = JtJ.shape[1]
        if ("jac", batch_size, R, D) not in bufs:
            bufs["jac", batch_size, R, D] = (
                wp.zeros((batch_size, R), dtype=wp.float32, device=device),
                wp.zeros((batch_size, R, D), dtype=wp.float32, device=device),
            )
        residual, jacobian = bufs["jac", batch_size, R, D]

        jacobian.zero_()
        self.compute_weighted_residual(var_values, out_residual=residual, row_offset=0)
        self.compute_weighted_jacobian(var_values, out_jacobian=jacobian, row_offset=0)
        if JtJ.dtype == wp.float64:  # float64 normal equations (`linear_solver="cholesky64"`), 32 rows a thread
            rows = 32
            dim = (batch_size, (R + rows - 1) // rows, (D + 1) * (D + 2) // 2)
            outputs = [JtJ, Jtr, costs]
            wp.launch(_accum64_kernel, dim, inputs=[jacobian, residual, rows], outputs=outputs, device=JtJ.device)
            return
        wp.launch_tiled(
            _accum_kernel(R, D),
            dim=[batch_size],
            inputs=[jacobian, residual.reshape((batch_size, R, 1))],
            outputs=[JtJ, Jtr, costs],
            block_dim=TILE_THREADS,
            device=JtJ.device,
        )


class EagerCost(ResidualCost):
    """Cost with per-iteration work outside a captured CUDA graph."""

    def prepare(self, var_values: VarValues, proposed: bool, iter_idx: int):
        """Prepare eager state before a Warp reduction.

        Args:
            var_values: Current or proposed optimization variables.
            proposed: Whether this is a line-search proposal.
            iter_idx: Solver iteration.
        """

    def on_step(self, accept_mask: wp.array, iter_idx: int, costs: wp.array) -> bool:
        """Update eager state after accepting or rejecting a step.

        Args:
            accept_mask: Per-batch accepted-step mask.
            iter_idx: Solver iteration.
            costs: Per-batch costs.

        Returns:
            Whether the solver should stop early.
        """
        return False


# --- sparse kernels ---------------------------------------------------------
@wp.struct
class SparsityPattern:
    row_indices: wp.array(dtype=wp.int32)
    col_indices: wp.array(dtype=wp.int32)


@wp.kernel
def _sparse_cost_deterministic_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    out_cost: wp.array1d(dtype=wp.float32),
    residual_dim: int,
):
    batch_idx = wp.tid()
    c = float(0.0)
    for r in range(residual_dim):
        rv = residuals[batch_idx, r]
        c += 0.5 * rv * rv
    wp.atomic_add(out_cost, batch_idx, c)  # pyright: ignore[reportArgumentType]


@wp.kernel
def _sparse_gradient_csc_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    jac_values: wp.array2d(dtype=wp.float32),
    col_perm: wp.array1d(dtype=wp.int32),
    col_nnz_starts: wp.array1d(dtype=wp.int32),
    row_indices: wp.array1d(dtype=wp.int32),
    col_offset: int,
    out_gradient: wp.array2d(dtype=wp.float32),
):
    batch_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    start = col_nnz_starts[col_idx]
    end = col_nnz_starts[col_idx + 1]
    g = float(0.0)
    for i in range(start, end):
        nz_idx = col_perm[i]
        res_idx = row_indices[nz_idx]
        g += jac_values[batch_idx, nz_idx] * residuals[batch_idx, res_idx]
    wp.atomic_add(out_gradient, batch_idx, col_offset + col_idx, g)


@wp.kernel
def _set_frame_mask_kernel(
    valid_lengths: wp.array1d(dtype=wp.int32),
    frame_mask: wp.array2d(dtype=wp.uint8),
):
    batch_index, frame_index = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    frame_mask[batch_index, frame_index] = wp.uint8(frame_index < valid_lengths[batch_index])


# --- sparse term ------------------------------------------------------------
class SparseCost(ResidualCost):
    """Residual term with an explicitly stored sparse Jacobian."""

    _sparse_pattern: Optional[SparsityPattern] = None  # pyright: ignore[reportGeneralTypeIssues]
    _sparse_residual_buf: Optional[wp.array] = None
    # masking is off until `set_valid_lengths` gives real frames, a row per instance (repeats: row b // (batch // rows))
    use_mask = Packed(False)
    frame_mask = Packed(None)  # (another array, an instance count's, bumps its version)
    _dummy_mask: Optional[wp.array] = None
    _sparse_jac_buf: Optional[wp.array] = None
    _sparse_nnz_offsets: Optional[wp.array] = None
    _sparse_col_perm: Optional[wp.array] = None
    _sparse_col_nnz_starts: Optional[wp.array] = None
    _sparse_num_cols: int = 0
    direct_gradient: bool = False  # True: no Jacobian values; the term's `add_weighted_gradient` adds its Jᵀr

    @abc.abstractmethod
    def compute_sparse_jacobian_pattern(
        self, var_values: VarValues, *args: Any, offset: int = 0, **kwargs: Any
    ) -> SparsityPattern:  # pyright: ignore[reportGeneralTypeIssues]
        """Sparsity pattern of the Jacobian matrix."""
        ...

    @abc.abstractmethod
    def compute_weighted_sparse_jacobian_values(
        self,
        var_values: VarValues,
        *args: Any,
        out_jacobian_values: Optional[wp.array] = None,
        offset: int = 0,
        **kwargs: Any,
    ) -> wp.array:
        """Compute the non-zero values of the weighted Jacobian matrix according to the sparsity pattern."""
        ...

    def _build_sparse_gradient_buffers(self, var_values: VarValues):
        batch_size = var_values.batch_size
        if self._sparse_pattern is not None and self._sparse_residual_buf.shape[0] >= batch_size:
            return
        device = var_values.device
        if self._sparse_pattern is None:
            self._sparse_pattern = self.compute_sparse_jacobian_pattern(var_values, offset=0)
            row_np = self._sparse_pattern.row_indices.numpy()
            col_np = self._sparse_pattern.col_indices.numpy()
            offsets = np.searchsorted(row_np, np.arange(self.residual_dim + 1))
            self._sparse_nnz_offsets = wp.from_numpy(offsets.astype(np.int32), dtype=wp.int32, device=device)
            # build CSC ordering for deterministic gradient accumulation
            num_cols = int(col_np.max()) + 1 if col_np.size > 0 else 0
            self._sparse_num_cols = num_cols
            col_perm = np.argsort(col_np, kind="stable").astype(np.int32)
            col_nnz_starts = np.searchsorted(col_np[col_perm], np.arange(num_cols + 1)).astype(np.int32)
            self._sparse_col_perm = wp.from_numpy(col_perm, dtype=wp.int32, device=device)
            self._sparse_col_nnz_starts = wp.from_numpy(col_nnz_starts, dtype=wp.int32, device=device)
        nnz = self._sparse_pattern.row_indices.shape[0]
        self._sparse_residual_buf = wp.zeros((batch_size, self.residual_dim), dtype=wp.float32, device=device)
        self._sparse_jac_buf = wp.zeros((batch_size, nnz), dtype=wp.float32, device=device)

    def accumulate_normal_equations(
        self, var_values: VarValues, *, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ):
        """Accumulate normal equations directly from existing sparse rows."""
        if JtJ is None:
            return super().accumulate_normal_equations(var_values, costs=costs)
        assert Jtr is not None
        self.precompute(var_values, need_gradient=True)
        self._build_sparse_gradient_buffers(var_values)
        assert self._sparse_residual_buf is not None
        self.fill_residual_and_jacobian(
            var_values, self._sparse_residual_buf, 0, out_jacobian=self._sparse_jac_buf, nnz_offset=0
        )
        wp.launch(
            _sparse_normal_equations_kernel,
            dim=(var_values.batch_size, self.residual_dim),
            inputs=[
                self._sparse_residual_buf,
                self._sparse_jac_buf,
                self._sparse_nnz_offsets,
                self._sparse_pattern.col_indices,
                var_values.tangent_offset(self.var_key),
                costs,
                JtJ,
                Jtr,
            ],
            device=var_values.device,
        )

    def fill_residual_and_jacobian(
        self,
        var_values: VarValues,
        out_residual: wp.array,
        row_offset: int,
        out_jacobian: Optional[wp.array] = None,
        nnz_offset: int = 0,
    ):
        """Write residuals and optional sparse Jacobian values into shared buffers.

        Args:
            var_values: Optimization variables.
            out_residual: Shared residual buffer.
            row_offset: First residual row for this term.
            out_jacobian: Optional shared sparse-value buffer.
            nnz_offset: First sparse entry for this term.
        """
        if self.use_mask:
            self._build_frame_mask(var_values.device, var_values.batch_size)
        self.compute_weighted_residual(var_values, out_residual=out_residual, row_offset=row_offset)
        if out_jacobian is not None:
            self.compute_weighted_sparse_jacobian_values(
                var_values, out_jacobian_values=out_jacobian, nnz_offset=nnz_offset
            )

    def _build_frame_mask(self, device: Any, batch_size: int):
        """An all-valid mask when none is set (one serves every batch width)."""
        if self.frame_mask is None:
            self.frame_mask = wp.ones((batch_size, self.num_frames), dtype=wp.uint8, device=device)

    def _get_frame_mask(self) -> wp.array:
        """Get the validity mask or a dummy buffer when masking is disabled."""
        if self.frame_mask is not None:
            return self.frame_mask
        if self._dummy_mask is None:
            self._dummy_mask = wp.zeros((1, 1), dtype=wp.uint8, device=self.device)
        return self._dummy_mask

    def set_valid_lengths(self, lengths: Union[np.ndarray, wp.array]):
        """Set the valid trajectory length for each batch element.

        Args:
            lengths: Per-batch valid frame counts.
        """
        self.use_mask = True
        if isinstance(lengths, np.ndarray):
            lengths = wp.from_numpy(lengths.astype(np.int32, copy=False), dtype=wp.int32, device=self.device)
        if lengths.ndim != 1:
            raise ValueError("valid_lengths must be one-dimensional")
        if self.frame_mask is None or self.frame_mask.shape[0] != lengths.shape[0]:  # a row per instance
            self.frame_mask = wp.zeros((lengths.shape[0], self.num_frames), dtype=wp.uint8, device=self.device)
        wp.launch(
            _set_frame_mask_kernel,
            dim=(self.frame_mask.shape[0], self.num_frames),
            inputs=[lengths, self.frame_mask],
            device=self.device,
        )


@wp.kernel
def _sparse_normal_equations_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    offsets: wp.array1d(dtype=wp.int32),
    cols: wp.array1d(dtype=wp.int32),
    col_offset: int,
    costs: wp.array1d(dtype=wp.float32),
    H: wp.array3d(dtype=wp.float32),
    g: wp.array3d(dtype=wp.float32),
):
    batch, row = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    residual = residuals[batch, row]
    wp.atomic_add(costs, batch, 0.5 * residual * residual)
    for a in range(offsets[row], offsets[row + 1]):
        v = values[batch, a]
        col = cols[a] + col_offset
        wp.atomic_add(g, batch, col, 0, v * residual)
        for b in range(offsets[row], offsets[row + 1]):
            wp.atomic_add(H, batch, col, cols[b] + col_offset, v * values[batch, b])


def sparse_cost_and_gradient(
    self,
    var_values: VarValues,
    *args: Any,
    out_cost: wp.array,
    out_gradient: Optional[wp.array] = None,
    **kwargs: Any,
):
    """Compute the sparse residual cost and an optional `Jᵀr` gradient through reusable CSC buffers.

    Args:
        self: Sparse term instance.
        var_values: Optimization variables.
        *args: Additional term inputs.
        out_cost: Shared per-batch cost buffer.
        out_gradient: Optional shared gradient buffer.
        **kwargs: Additional term inputs.
    """
    # --- build buffers ---
    self._build_sparse_gradient_buffers(var_values)
    if self.use_mask:
        self._build_frame_mask(var_values.device, var_values.batch_size)
    self.compute_weighted_residual(var_values, out_residual=self._sparse_residual_buf, row_offset=0)
    if out_gradient is not None:
        self.compute_weighted_sparse_jacobian_values(var_values, out_jacobian_values=self._sparse_jac_buf, nnz_offset=0)
    # --- reduce cost ---
    wp.launch(
        kernel=_sparse_cost_deterministic_kernel,
        dim=var_values.batch_size,
        inputs=[self._sparse_residual_buf, out_cost, self.residual_dim],
        device=var_values.device,
    )
    if out_gradient is None:
        return  # cost-only line-search step
    # --- reduce gradient ---
    col_offset = var_values.tangent_offset(self.var_key)
    wp.launch(
        kernel=_sparse_gradient_csc_kernel,
        dim=(var_values.batch_size, self._sparse_num_cols),
        inputs=[
            self._sparse_residual_buf,
            self._sparse_jac_buf,
            self._sparse_col_perm,
            self._sparse_col_nnz_starts,
            self._sparse_pattern.row_indices,
            col_offset,
        ],
        outputs=[out_gradient],
        device=var_values.device,
    )


@dataclass(frozen=True)
class OptimizerConfig:
    max_iter: int = 100
    """Iterations per solve."""
    early_stopping_interval: int = 1
    """Check the stop rule every this many iterations; 0 never stops early (each check syncs the host)."""
    cost_tol: float = 1e-9
    """The solve stops once every batch element's cost is at most this."""
    cuda_graph_mode: Literal["none", "iter", "full"] = "none"
    """Capture per width: "iter" replays one step; "full" replays the solve without callbacks or early stopping."""
    fused: Union[bool, Literal["auto"]] = False
    """Fuse the terms into one kernel (GD, LM and L-BFGS); True raises if they can't, "auto" runs them unfused."""

    def build(
        self, terms: Sequence[Cost], device: wp_device_type, active_dof_mask: Optional[wp.array] = None
    ) -> "Optimizer":
        """The optimizer a `PopulationSolver` steps with this config."""
        raise ValueError(f"{type(self).__name__} is not supported by PopulationSolver; use its optimizer directly")


@contextmanager
def warming(optimizers: Sequence["Optimizer"]) -> Iterator[None]:
    """A capture's warmup (`Optimizer._warming`): their steps launched eagerly, no graph replayed, no epilogue run."""
    before = [o._warming for o in optimizers]
    for o in optimizers:
        o._warming = True
    try:
        yield
    finally:
        for o, w in zip(optimizers, before):
            o._warming = w


class Optimizer(abc.ABC):
    """Warp optimizer lifecycle with shared Jacobian machinery for gradient optimizers and LM's CG step.

    Solve sequence:
    1. `reset`: build once, slice to batch size, optionally capture a graph, then call `_start`.
    2. Repeat `step` `max_iter` times, replaying the iteration graph or running `_step_body`.

    Subclass hooks:
    - `_build(var)`: allocate all buffers at the first var's batch size (`max_batch_size`).
    - `_BATCH_BUFFERS`: identify batch-leading arrays and vars to slice per solve.
    - `_start(var)`: initialize per-solve damping/history/schedules and starting cost.
    - `_step_body(var)`: run one iteration in place using kernels only.
    """

    terms: Sequence[Cost]
    config: OptimizerConfig
    _BATCH_BUFFERS: Sequence[str] = ()
    _autodiff_masks = False  # autodiff: the tape's step keeps frozen entries (`active_dof_mask`) put
    _analytic_terms: Sequence[int] = ()  # autodiff: the terms the tape can't differentiate, and their Jacobians
    _analytic_jacobians: Sequence[Any] = ()
    gradient_projection: Optional[Callable[..., None]] = None
    """`(x, out=None)`: projects masked `(batch, tangent_dim)` gradients onto the variables' subspace, in place."""
    _config_type: type = OptimizerConfig
    _takes_hard_terms = False  # hard terms are constraints (`QPOptimizer`), not costs

    _accumulate: Optional[str] = (
        "gradient"  # its fused terms' sums: "gradient" -Jᵀr, "gauss_newton" also JᵀJ (None: no fusing)
    )
    _trials = False  # its fused cost launch scores each problem's line-search trials (L-BFGS)
    _warming = False  # in a capture's warmup (`warming`): steps eager, no graph replayed, no epilogue run (LM's)

    def __init__(
        self,
        terms: Union[Cost, Sequence[Cost]],
        config: Optional[OptimizerConfig] = None,
        device: Optional[wp_device_type] = None,
        active_dof_mask: Optional[wp.array] = None,
    ):
        """`active_dof_mask` is float32 `[tangent_dim]`: 0 freezes a tangent dim, 1 keeps it active."""
        self.terms = list(terms) if isinstance(terms, Sequence) else [terms]
        if not self._takes_hard_terms and any(t.hard for t in self.terms):
            raise ValueError(f"{type(self).__name__} takes no hard terms; use QPOptimizer")
        self.config = config if config is not None else self._config_type()
        self.device = wp.get_device(device) if device is None or isinstance(device, str) else device
        self._active_dof_mask = active_dof_mask
        self._fused: Any = None  # its terms' fused evaluator (`config.fused`), else None
        if self.config.fused and self._accumulate is not None:
            from robokit.opt.fused._evaluator import FusedEvaluator  # (that module builds on this one)

            scored = len(cast(Any, self.config).line_search_alphas) if self._trials else None
            auto, graphs = self.config.fused == "auto", self.config.cuda_graph_mode != "none"
            self._fused = FusedEvaluator(
                self.terms, self.device, self._accumulate, active_dof_mask, auto, graphs, scored
            )
        self._built = False
        self._graphs: Dict[tuple, object] = {}  # (batch size, mode) -> captured graph
        self._graph_vars: Dict[tuple, tuple] = {}  # ... -> the var it was recorded on and its settings (`_baked`)
        self._iter = 0
        self._task_stop = False  # a term asked to stop (see `EagerCost.on_step`)
        self._iteration_callback: Optional[IterationCallback] = None

    # --- lifecycle ---
    def solve(
        self, var: VarValues, iteration_callback: Optional[IterationCallback] = None
    ) -> Tuple[VarValues, wp.array]:
        """Optimize `var` in place; returns it with the final cost per batch element."""
        cfg = self.config
        capturing = self.device.is_cuda and wp.get_stream(self.device).is_capturing
        graph_solve = cfg.cuda_graph_mode == "full" and self.device.is_cuda and not capturing
        if cfg.cuda_graph_mode == "full" and self.device.is_cuda and iteration_callback is not None:
            raise ValueError("iteration_callback is incompatible with full-solve CUDA graph capture")
        self._iteration_callback = iteration_callback
        self.reset(var)
        if graph_solve:
            wp.capture_launch(self._graphs[(self.batch_size, "full")])
            return var, self.costs
        if iteration_callback is not None:
            iteration_callback(0, var, self.costs)
        interval = cfg.early_stopping_interval if not capturing else 0
        for i in range(cfg.max_iter):
            self.step(var)
            if iteration_callback is not None:
                iteration_callback(i + 1, var, self.costs)
            if interval > 0 and (i + 1) % interval == 0:
                if self._task_stop or bool(np.all(self.costs.numpy() <= cfg.cost_tol)):
                    break
        return var, self.costs

    @property
    def fused(self) -> bool:
        """Whether its terms run fused (built so)."""
        return self._fused is not None and self._fused.fused

    @property
    def _step_launches(self) -> bool:
        """Fused past one block: its own launches, its terms' outputs from one fused kernel."""
        return self._fused is not None and self._fused._step_launches

    def _build_fused(self, var: VarValues) -> None:
        """Its fused evaluator built; its own launches take the terms' outputs from it."""
        self._fused.build(var)
        self._fused.fused = self._fused._step_launches = True

    def refresh(self) -> None:
        """Its fused terms' runtime fields taken anew (`FusedEvaluator.refresh`), its graphs recaptured."""
        self._fused.refresh()
        self._graphs.clear()
        self._graph_vars.clear()

    def _ensure_built(self, var: VarValues, rebuild: bool = False) -> None:
        """Built (fused first; `fused="auto"`: unfused if it can't), again at its first capacity when a term changed."""
        f = self._fused
        changed = self._built and f is not None and f.fused and (rebuild or f.outdated())
        if changed == "args":
            self.refresh()
        elif changed:
            self.__dict__.pop("_max_size_buffers", None)
            self._graphs.clear()
            self._graph_vars.clear()
            self._built, var = False, self._build_var
        if not self._built:
            self._build_var = var
            if f is not None:
                from robokit.opt.fused.cost import FusionError  # (that module builds on this one)

                try:
                    self._build_fused(var)
                except FusionError:
                    if not f.auto:
                        raise
                    f.fused = f._step_launches = False
                f.snapshot()
            self._build(var)
            self._built = True

    def reset_fused(self, var: VarValues) -> None:
        """`reset` without graph capture: built, its buffers sized, its damping reset."""
        wp.init()
        self._ensure_built(var)
        self._slice_buffers_to_batch_size(var.batch_size)
        if self.fused:
            var.invalidate()
        self._iter, self._num_steps = 0, self.config.max_iter
        self._task_stop = False

    def reset(self, var: VarValues, num_steps: Optional[int] = None) -> None:
        """Prepare to iterate from `var`; `num_steps` (default `max_iter`) steps follow and L-BFGS finishes the last."""
        wp.init()
        self._num_steps = self.config.max_iter if num_steps is None else num_steps
        self._ensure_built(var)
        self._slice_buffers_to_batch_size(var.batch_size)
        mode = self.config.cuda_graph_mode
        capturing = self.device.is_cuda and wp.get_stream(self.device).is_capturing
        graph_solve = mode == "full" and self.device.is_cuda and not capturing
        # a graph bakes in its var, settings and terms' versions: any change records anew, its warmup uncaptured first
        baked = self._baked(var) if mode != "none" and self.device.is_cuda and not capturing else None
        if baked is not None and self._graph_vars.get((self.batch_size, mode)) != baked:
            self._capture(var, mode)
            self._graph_vars[(self.batch_size, mode)] = self._baked(var)  # (as recorded: a term its warmup set counts)
        if not graph_solve:  # a whole-solve graph replays `_start` itself
            self._start(var)
        self._iter = 0
        self._task_stop = False

    def _baked(self, var: VarValues) -> tuple:
        """What its graphs bake in: `var` (by identity), its settings, its terms' versions (LM: also its epilogue)."""
        return (var, var.settings_key(), [t.version for t in self.terms])  # (versions alone, as `stale` each solve)

    def step(self, var: VarValues) -> None:
        """One iteration in place; an outer capture records kernels instead of replaying a graph."""
        graph = self._graphs.get((self.batch_size, "iter"))
        if graph is not None and not wp.get_stream(self.device).is_capturing:
            wp.capture_launch(graph)
        else:
            self._step_body(var)
        self._iter += 1

    def step_many(self, var: VarValues, num_steps: int) -> None:
        """`num_steps` iterations in place, nothing read in between (fused LM: one launch)."""
        for _ in range(num_steps):
            self.step(var)

    def _capture(self, var: VarValues, mode: str) -> None:
        """Capture this width's graph of one iteration ("iter") or the whole solve including `_start` ("full")."""
        iters = 1 if mode == "iter" else self.config.max_iter
        initial_var = var.clone()
        var.invalidate()
        self._start(var)
        with warming([self]):  # (so the first solve's effects are a replay's alone)
            for _ in range(min(iters, 2)):
                self._step_body(var)
        wp.synchronize()
        var.accept(wp.ones(var.batch_size, dtype=wp.int32, device=self.device), initial_var)
        wp.synchronize()
        var.invalidate()
        self._start(var)
        self._iter = 0
        # Invalidate derived caches before recording so every graph replay recomputes FK, spheres, and active pairs.
        var.invalidate()
        with wp.ScopedCapture(device=self.device) as capture:
            if mode == "full":
                self._start(var)
            for _ in range(iters):
                self._step_body(var)
                self._iter += 1
        self._graphs[(self.batch_size, mode)] = capture.graph
        var.invalidate()

    def _build(self, var: VarValues) -> None:
        raise NotImplementedError

    def _start(self, var: VarValues) -> None:
        """Per-solve state from `var`; `costs` is valid afterwards unless the first step scores it (LM)."""
        raise NotImplementedError

    def _step_body(self, var: VarValues) -> None:
        raise NotImplementedError

    def _slice_buffers_to_batch_size(self, batch_size: int) -> None:
        """Slice the max-capacity buffers into batch views of the same storage, so CUDA capture allocates nothing."""
        if "_max_size_buffers" in self.__dict__ and batch_size == self.batch_size:  # (sliced so already: each solve)
            return
        if batch_size > self.max_batch_size:
            raise ValueError(f"batch size {batch_size} exceeds the {self.max_batch_size} this optimizer was built for")
        full = self.__dict__.setdefault("_max_size_buffers", {})
        for name in self._BATCH_BUFFERS:
            buf = full.setdefault(name, vars(self).get(name))  # None: this configuration has no such buffer
            if buf is None:
                continue
            full_size = buf.batch_size if isinstance(buf, Var) else buf.shape[0]
            size = batch_size * (full_size // self.max_batch_size)
            if size < full_size:
                buf = buf.view(size) if isinstance(buf, Var) else buf[:size]
            setattr(self, name, buf)
        self.batch_size = batch_size

    @property
    def is_all_sparse(self) -> bool:
        return all(isinstance(t, SparseCost) for t in self.terms)

    def _build_terms(self, var: VarValues, residuals_require_grad: bool = False):
        terms, device = self.terms, self.device
        self.max_batch_size = self.batch_size = var.batch_size
        self.total_tangent_dim = var.tangent_dim
        self.residual_dims = [term.residual_dim for term in terms]
        self.total_residual_dim = sum(self.residual_dims)

        # residual offsets
        offset = 0
        self.residual_offsets = []
        for term in terms:
            self.residual_offsets.append(offset)
            offset += term.residual_dim

        # common buffers
        self.residuals = wp.zeros(
            (self.max_batch_size, self.total_residual_dim),
            dtype=wp.float32,
            device=device,
            requires_grad=residuals_require_grad,
        )
        # Jacobian storage (dense buffer or sparse machinery) is allocated by `_build_jacobian`.
        self.jacobians: Optional[wp.array] = None
        self.costs = wp.zeros((self.max_batch_size,), dtype=wp.float32, device=device)

        # CUDA streams for parallel term evaluation
        if self.device is not None and self.device.is_cuda:
            self.term_streams = [wp.Stream(self.device) for _ in terms]
            self.sync_events = [wp.Event(self.device) for _ in terms]
        else:
            self.term_streams = [None] * len(terms)
            self.sync_events = [None] * len(terms)

        # Build residual and jacobian functions; each term routes its own leaf and Jacobian column block via `var_key`.
        self._residual_fns = [
            lambda offset, var, buf, _fn=t.compute_weighted_residual: _fn(var, out_residual=buf, row_offset=offset)
            for t in terms
        ]
        self._jacobian_fns = [
            lambda offset, var, buf, _fn=t.compute_weighted_jacobian: _fn(var, out_jacobian=buf, row_offset=offset)
            for t in terms
        ]

        # analytic_jacobian storage; _build_jacobian flips this to sparse when the terms allow it
        self._sparse_jac = False

    def _parallel_for_objectives(self, fns, *extra):
        """Run prebuilt fns across terms on parallel CUDA streams."""
        use_streams = all(t.parallel_safe for t in self.terms) and self.device is not None and self.device.is_cuda
        if use_streams:
            main = wp.get_stream(self.device)
            init_evt = main.record_event()
            for offset, fn, term_stream, sync_event in zip(
                self.residual_offsets, fns, self.term_streams, self.sync_events
            ):
                term_stream.wait_event(init_evt)
                with wp.ScopedStream(term_stream):
                    fn(offset, *extra)
                term_stream.record_event(sync_event)
            for sync_event in self.sync_events:
                main.wait_event(sync_event)
        else:
            for offset, fn in zip(self.residual_offsets, fns):
                fn(offset, *extra)

    def _precompute_terms(self, var: VarValues, need_gradient: bool):
        for term in self.terms:
            term.precompute(var, need_gradient=need_gradient)

    def _build_jacobian(self, var: VarValues, jac_rows: int) -> None:
        """Allocate the Jacobian once: a merged CSC if every term is a `SparseCost`, else a dense `(B, R, D)` buffer."""
        self._sparse_jac = self.is_all_sparse
        device = self.device
        if not self._sparse_jac:
            self.jacobians = wp.zeros(
                (self.max_batch_size, self.total_residual_dim, self.total_tangent_dim),
                dtype=wp.float32,
                device=device,
            )
            self._dense_jtr_kernel = _jtr_kernel(self.total_residual_dim, self.total_tangent_dim)
            return
        rows_list: list = []
        cols_list: list = []
        nnz_offsets: list = []
        nnz_total = 0
        for t, row_off in zip(self.terms, self.residual_offsets):
            pattern = t.compute_sparse_jacobian_pattern(var, offset=row_off)
            rows_np = pattern.row_indices.numpy()
            cols_np = pattern.col_indices.numpy().astype(np.int64) + var.tangent_offset(t.var_key)
            nnz_offsets.append(nnz_total)
            nnz_total += rows_np.shape[0]
            rows_list.append(rows_np)
            cols_list.append(cols_np)
        merged_cols = np.concatenate(cols_list)
        merged_rows = np.concatenate(rows_list)
        # Row-major view for J·v (LM's CG), valid when every term emits its rows in order.
        self._sparse_cols = wp.from_numpy(merged_cols.astype(np.int32), dtype=wp.int32, device=device)
        row_starts = np.searchsorted(merged_rows, np.arange(self.total_residual_dim + 1)).astype(np.int32)
        self._sparse_row_starts = wp.from_numpy(row_starts, dtype=wp.int32, device=device)
        self._sparse_rows_sorted = bool(np.all(np.diff(merged_rows) >= 0))
        # Column-sorted splits of at most `split_size` nonzeros, so long columns don't serialize on one atomic.
        split_size = 8
        order = np.argsort(merged_cols, kind="stable")
        cols_sorted = merged_cols[order]
        col_run_starts = np.flatnonzero(np.r_[True, cols_sorted[1:] != cols_sorted[:-1]])
        split_starts = np.concatenate(
            [np.arange(s, e, split_size) for s, e in zip(col_run_starts, np.r_[col_run_starts[1:], nnz_total])]
        )
        self._sparse_value_perm = wp.from_numpy(order.astype(np.int32), dtype=wp.int32, device=device)
        self._sparse_row_perm = wp.from_numpy(merged_rows[order].astype(np.int32), dtype=wp.int32, device=device)
        self._sparse_split_cols = wp.from_numpy(
            cols_sorted[split_starts].astype(np.int32), dtype=wp.int32, device=device
        )
        self._sparse_split_offsets = wp.from_numpy(
            np.append(split_starts, nnz_total).astype(np.int32), dtype=wp.int32, device=device
        )
        self._sparse_num_splits = int(split_starts.shape[0])
        self._sparse_jac_values = wp.zeros((jac_rows, nnz_total), dtype=wp.float32, device=device)
        self._sparse_fill_fns = [
            lambda offset, var, res, jac, _t=t, _n=nnz_off: _t.fill_residual_and_jacobian(
                var, res, offset, out_jacobian=jac, nnz_offset=_n
            )
            for t, nnz_off in zip(self.terms, nnz_offsets)
        ]

    def _fill_jacobian(self, var: VarValues, residuals: wp.array, need_jacobian: bool) -> None:
        """Fill the shared residual buffer and (optionally) the Jacobian storage, term by term."""
        if self._sparse_jac:
            self._parallel_for_objectives(
                self._sparse_fill_fns, var, residuals, self._sparse_jac_values if need_jacobian else None
            )
            return
        self._parallel_for_objectives(self._residual_fns, var, residuals)
        if need_jacobian:
            self.jacobians.zero_()
            self._parallel_for_objectives(self._jacobian_fns, var, self.jacobians)

    def _reduce_cost_gradient(
        self,
        residuals: wp.array,
        costs: wp.array,
        gradient: Optional[wp.array],
        accumulate: bool = False,
        var: Optional[VarValues] = None,
    ) -> None:
        """Reduce total cost and optional J^T r once; terms with `direct_gradient` then add their own J^T r at `var`."""
        batch_size = int(residuals.shape[0])
        if not self._sparse_jac:
            aggregate_residuals_to_costs(residuals, costs, batch_size, self.device)
            if gradient is not None:
                wp.launch_tiled(
                    self._dense_jtr_kernel,
                    dim=[batch_size],
                    inputs=[self.jacobians, residuals],
                    outputs=[gradient],
                    block_dim=TILE_THREADS,
                    device=self.device,
                )
            return
        if not accumulate:
            _launch_strided_cost(residuals, costs)
            if gradient is None:
                return
            gradient.zero_()
        self._sparse_jtr(residuals, gradient, costs if accumulate else None, 32 if self.device.is_cuda else 1)
        for term, offset in zip(self.terms, self.residual_offsets):
            if gradient is not None and isinstance(term, SparseCost) and term.direct_gradient:
                add = term.add_weighted_gradient  # pyright: ignore[reportAttributeAccessIssue]
                add(var, residuals, offset, gradient)

    def _sparse_jtr(self, residuals: wp.array, gradient: wp.array, costs: Optional[wp.array], lanes: int) -> None:
        """Add the merged sparse `Jᵀ residuals` into `gradient`, and `0.5‖residuals‖²` into `costs` when given."""
        splits = -(-self._sparse_num_splits // lanes) * lanes
        wp.launch(
            kernel=_sparse_jtr_split_kernel,
            dim=(int(residuals.shape[0]), splits),
            inputs=[
                residuals,
                self._sparse_jac_values,
                self._sparse_value_perm,
                self._sparse_row_perm,
                self._sparse_split_cols,
                self._sparse_split_offsets,
                -(-self.total_residual_dim // splits) if costs is not None else 0,
                lanes,
                int(self._sparse_jac_values.shape[1] >= _SKIP_ZERO_VALUES),
            ],
            outputs=[costs, gradient],
            device=self.device,
        )

    def _mask_gradient(self, gradient: wp.array, project: bool = False) -> None:
        # Zero locked tangent dims (reduced-DOF subset + lock_frames) so no term moves them; `project`: GD's, L-BFGS's.
        if self._active_dof_mask is not None:
            wp.launch(
                kernel=apply_dof_mask_kernel,
                dim=(int(gradient.shape[0]), self.total_tangent_dim),
                inputs=[gradient, self._active_dof_mask],
                device=self.device,
            )
        if project and self.gradient_projection is not None:
            self.gradient_projection(gradient)

    def _compute_cost_and_gradient(self, var: VarValues) -> None:
        """GD/L-BFGS: dispatch `gradient_mode` without storing `self` methods, whose cycles defer scene freeing."""
        if self._step_launches:  # the terms' cost and masked gradient in one fused kernel
            self._fused.evaluate(var, self.costs, self.gradient, zero=True)
            if self.gradient_projection is not None:
                self.gradient_projection(self.gradient)
            return
        if self.config.gradient_mode == "autodiff":
            self._compute_cost_and_gradient_autodiff(var)
        elif self.config.gradient_mode == "analytic_jacobian":
            self._compute_cost_and_gradient_jacobian(var)
        else:
            self._compute_cost_and_gradient_direct(var)

    def _compute_cost_and_gradient_autodiff(self, var: VarValues) -> None:
        """Autodiff mode: tape forward -> backward for the gradient (no Jacobian), then the analytic terms' Jᵀr."""
        self._autodiff_tape.reset()
        self._autodiff_tape.gradients = {}
        self._autodiff_velocity.zero_()
        with self._autodiff_tape:
            mask = self._active_dof_mask if self._autodiff_masks else None  # (L-BFGS: frozen entries stay put)
            proposed = var.integrate(self._autodiff_velocity, out=self._autodiff_proposed_var, tangent_mask=mask)
            self._precompute_terms(proposed, need_gradient=False)
            for offset, fn in zip(self.residual_offsets, self._residual_fns):
                fn(offset, proposed, self.residuals)
        wp.launch(
            aggregate_residuals_to_costs_kernel, self.batch_size, [self.residuals, self.costs], device=self.device
        )
        self._autodiff_tape.backward(grads={self.residuals: self.residuals})
        wp.copy(self.gradient, self._autodiff_velocity.grad)
        self._autodiff_tape.zero()
        for term_idx, jacobian in zip(self._analytic_terms, self._analytic_jacobians):  # (GD: terms the tape can't)
            jacobian = jacobian[: self.batch_size]
            jacobian.zero_()
            self.terms[term_idx].compute_weighted_jacobian_analytic(proposed, out_jacobian=jacobian)
            wp.launch(
                _accumulate_jtr_gradient_kernel,
                dim=(self.batch_size, self.total_tangent_dim),
                inputs=[jacobian, self.residuals, self.residual_offsets[term_idx]],
                outputs=[self.gradient],
                device=self.device,
            )

    def _compute_cost_and_gradient_jacobian(self, var: VarValues) -> None:
        """analytic_jacobian mode: fill J (sparse or dense) -> reduce cost + J^T r -> mask."""
        self._precompute_terms(var, need_gradient=True)
        self._fill_jacobian(var, self.residuals, need_jacobian=True)
        self._reduce_cost_gradient(self.residuals, self.costs, self.gradient, var=var)
        self._mask_gradient(self.gradient, project=True)

    def _compute_cost_and_gradient_direct(self, var: VarValues) -> None:
        """analytic_gradient mode: each term's kernel atomic-adds cost+gradient into shared buffers."""
        self._precompute_terms(var, need_gradient=True)
        self.gradient.zero_()
        self.costs.zero_()
        self._parallel_for_objectives(self._cost_grad_fns, var)
        # Masked, L-BFGS's curvature pairs stay in the active subspace and Adam's m/v stay zero on locked dims.
        self._mask_gradient(self.gradient, project=True)
