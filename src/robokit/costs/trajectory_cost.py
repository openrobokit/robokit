# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
"""Replay a per-pose dense term at every frame of a trajectory."""

import copy
import zlib
from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.relative_frame_cost import RelativeFrameCost
from robokit.costs.robot_cost import RobotCost
from robokit.opt.fused import FusedCost, FusedLayout, fused_func
from robokit.opt.optimizer import (
    Context,
    Cost,
    GradientCost,
    ResidualCost,
    SparseCost,
    SparsityPattern,
    sparse_cost_and_gradient,
)
from robokit.opt.var_values import VarValues
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import wp_device_type


# --- kernels ----------------------------------------------------------------
@wp.kernel
def _pattern_kernel(
    frames: wp.array1d(dtype=wp.int32),
    residual_dim: int,
    tangent_dim: int,
    row_offset: int,
    nnz_offset: int,
    row_indices: wp.array1d(dtype=wp.int32),
    col_indices: wp.array1d(dtype=wp.int32),
):
    slot, r, d = wp.tid()  # pyright: ignore[reportAssignmentType]
    row = slot * residual_dim + r
    row_indices[nnz_offset + row * tangent_dim + d] = row_offset + row
    col_indices[nnz_offset + row * tangent_dim + d] = frames[slot] * tangent_dim + d


@wp.kernel
def _select_kernel(
    src: wp.array2d(dtype=wp.float32),  # (poses, block)
    frames: wp.array1d(dtype=wp.int32),
    num_frames: int,
    repeats: int,
    col_offset: int,
    frame_mask: wp.array2d(dtype=wp.uint8),
    use_mask: wp.bool,
    dst: wp.array2d(dtype=wp.float32),
):
    batch_idx, slot, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    frame_idx = frames[slot]
    # poses (trajectory, frame), or a repeated batch's (instance, frame, repeat): see `_build_flat_var_values`
    value = src[(batch_idx // repeats * num_frames + frame_idx) * repeats + batch_idx % repeats, i]
    if use_mask:
        m = batch_idx // wp.max(1, src.shape[0] // num_frames // frame_mask.shape[0])  # a repeated batch's instance
        if frame_mask[m, frame_idx] == wp.uint8(0):
            value = 0.0
    dst[batch_idx, col_offset + slot * src.shape[1] + i] = value


# --- term -------------------------------------------------------------------
class TrajectoryCost(RobotCost, SparseCost, GradientCost, FusedCost):
    """Apply independent per-pose terms to trajectory frames, with one dense tangent block per selected frame.

    Args:
        dense_term: Per-pose residual term.
        num_frames: Number of trajectory frames, or omitted so the trajectory optimizer sets it.
        frame_indices: Frames to include. Defaults to all frames.
        name: Optional planner input name (start, goal, target, path_goal, or path_target).
    """

    compute_weighted_cost_and_gradient = sparse_cost_and_gradient
    # the wrapper owns the frames; these setters belong to the per-pose term and are forwarded to it
    _FORWARD = ("set_target", "set_weight", "set_frames")

    def __getattr__(self, name: str) -> Any:
        if name not in TrajectoryCost._FORWARD or "_dense_term" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._dense_term, name)

    @property
    def dense_term(self) -> ResidualCost:
        return self._dense_term

    def __init__(
        self,
        dense_term: ResidualCost,
        num_frames: Optional[int] = None,
        frame_indices: Optional[Union[Sequence[int], Context]] = None,
        name: str = "",
    ):
        self._dense_term = dense_term
        self.frames = frame_indices
        if num_frames is not None:
            self.num_frames = num_frames
            self.frames = list(range(num_frames)) if frame_indices is None else [f % num_frames for f in frame_indices]
        self.name = name
        self.var_key = dense_term.var_key
        self.robot = dense_term.robot
        self.precompute_collision_geometry = (
            dense_term.precompute_collision_geometry if isinstance(dense_term, RobotCost) else ""
        )
        self.device: Optional[wp_device_type] = None
        self._frames_wp: Optional[wp.array] = None
        # Cache per batch width; alternating stage sizes otherwise reallocate inside CUDA capture and break replay.
        self._residual_bufs: Dict[int, wp.array] = {}
        self._jacobian_bufs: Dict[int, wp.array] = {}
        self._pose_orders: Dict[tuple, Tuple[wp.array, RobotState]] = {}  # per (poses, repeats)

    @property
    def active(self) -> bool:
        return self._dense_term.active and self.frames != []

    @property
    def version(self) -> int:  # type: ignore[override]
        """Its own and its dense term's (its fused args hold that term's arrays)."""
        return super().version + self._dense_term.version

    @property
    def static_version(self) -> int:  # type: ignore[override]
        """Its own and its dense term's (its fused kernels are built from that term's)."""
        return super().static_version + self._dense_term.static_version

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build for the trajectory in `var_values`; a built per-pose term keeps its identity and live targets."""
        Cost.resolve(self, var_values, context)
        state = cast(RobotState, var_values.get(self.var_key))
        dense = self._dense_term
        if dense.robot is None:
            dense = copy.deepcopy(dense)
            dense.resolve(var_values, context)
        TrajectoryCost.__init__(self, dense, state.q.shape[1], self.frames, self.name)
        # a single-link pose cost on the last frame evaluates each trajectory's last frame only
        if isinstance(dense, FrameCost) and dense.num_frames == 1 and self.frames == [self.num_frames - 1]:
            dense.trajectory_frames = self.num_frames
        self.init_buffers(state.q.device)  # allocate now: per-query inputs may be written inside graph capture

    def init_buffers(self, device: wp_device_type):
        if self.device is not None:
            if wp.get_device(self.device) != wp.get_device(device):
                raise ValueError("A built trajectory term cannot move between devices.")
            return
        self.device = device
        self._frames_wp = wp.from_numpy(np.array(self.frames, dtype=np.int32), dtype=wp.int32, device=device)
        if self.dense_term.device is None:
            self.dense_term.init_buffers(device)

    @property
    def residual_dim(self) -> int:
        return len(self.frames) * self.dense_term.residual_dim

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Its per-pose term's, a frame its problem."""
        if not layout.blocks or not isinstance(self.dense_term, FusedCost):  # (frames: a trajectory state's)
            return 0, 0
        frame = replace(layout, problem_threads=layout.width, threads=layout.width)
        need = self.dense_term.get_shared_memory(state.flatten(), frame)
        copies = layout.problem_threads // layout.threads if layout.threads > 32 else 1  # (each its frames')
        return need[0] * copies, need[1] * copies

    def get_min_width(self, state: Any) -> int:
        """Its per-pose term's."""
        return self.dense_term.get_min_width(state) if isinstance(self.dense_term, FusedCost) else 1

    def compute_weighted_residual_and_jacobian_func(self, state: Any, layout: FusedLayout) -> Optional[Tuple[Any, Any]]:
        """Fused (a wrapper): the per-pose term's function on every frame's threads, kept on its valid frames."""
        dense = self.dense_term
        if not layout.blocks or not isinstance(dense, FusedCost):  # (frames: a trajectory state's)
            return None
        if self.frames is not None and len(set(self.frames)) < len(self.frames):  # (fused counts a frame once)
            return None
        if isinstance(dense, FrameCost) and dense.trajectory_frames != 1:  # a last-frame pose cost: per pose here
            dense = copy.copy(dense)
            dense.trajectory_frames = 1
        # a frame is the dense term's problem: its threads a frame's W, not the trajectory's copies
        frame = replace(layout, problem_threads=layout.width, threads=layout.width)  # (copies: the wrapper's)
        if layout.threads > 32:  # each copy its frames' shared memory (past a warp the terms' slots are copies' alike)
            frame.per_block = layout.per_block * layout.problem_threads // layout.threads
        inner = dense.compute_weighted_residual_and_jacobian_func(state.flatten(), frame)
        if not inner:  # (None: not here; (): no rows)
            return inner
        frames = tuple(range(layout.blocks) if self.frames is None else self.frames)
        cached = self.__dict__.get("_frame_on")
        if cached is None or cached[0] != (frames, layout.blocks):
            on = np.zeros(layout.blocks, np.int32)
            on[list(frames)] = 1
            cached = self._frame_on = ((frames, layout.blocks), wp.array(on, dtype=wp.int32, device=state.device))
        args = _get_trajectory_args(inner[1]._cls)()
        args.inner, args.frame_on, args.frame_mask = inner[1], cached[1], self._get_frame_mask()
        args.use_mask = int(self.use_mask)
        static = (inner[0],)
        return fused_func(layout, type(self).__qualname__, static, layout.key)(
            self.fused_residuals(layout, static)
        ), args

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """The per-pose term's function on every frame's threads, its sums kept on its (valid) frames only."""
        (inner,) = static
        Args = _get_trajectory_args(next(iter(inner.input_types.values())))  # (on its function's args)
        F = layout.blocks
        frame = FusedCost._get_block_func(layout)  # (one copy's: the dense term's layout has none)

        def residuals(
            p: Args,
            k: layout.thread_type,
            s: layout.Sums,
            shared_vec4: layout.shared_vec4,
            shared_int: layout.shared_int,
        ) -> layout.Sums:
            # every frame runs it (its shuffles stay converged), the frames past F and the others' sums dropped
            f, b = wp.min(k.block, F - 1), k.problem // F
            on = k.block < F and p.frame_on[f] != 0
            if p.use_mask != 0:
                m = b // wp.max(1, k.num_problems // F // p.frame_mask.shape[0])  # a repeated batch's instance
                on = on and p.frame_mask[m, f] != wp.uint8(0)
            # a repeated batch's poses ordered (instance, frame, repeat), so per-pose data reads its own rows
            pose = k
            pose.problem = (b // k.repeats * F + f) * k.repeats + b % k.repeats
            return frame(s, inner(p.inner, pose, s, shared_vec4, shared_int), on, k.thread)

        return residuals

    def _build_flat_var_values(self, state: Any, by_pose: bool = False) -> Tuple[VarValues, int]:
        """The poses and their repeats; `by_pose` orders repeats (instance, frame, repeat) for per-pose data."""
        if self.device is None:
            self.init_buffers(state.q.device)
        flat, repeats, F, dense = state.flatten(), state.repeats, self.num_frames, self.dense_term
        # a term reading its trajectory's other poses (relative frames, a last-frame pose) keeps (trajectory, frame)
        if isinstance(dense, RelativeFrameCost) or (isinstance(dense, FrameCost) and dense.trajectory_frames != 1):
            repeats = 1
        if by_pose and repeats > 1 and F > 1:
            key = (flat.batch_size, repeats)
            if key not in self._pose_orders:
                t = np.arange(flat.batch_size)  # (instance, frame, repeat) from (instance, repeat, frame)
                order = (t // (F * repeats) * repeats + t % repeats) * F + t // repeats % F
                index = wp.array(order.astype(np.int32), device=state.q.device)
                self._pose_orders[key] = (index, flat.gather(index, q_only=False))
            flat = flat.gather(self._pose_orders[key][0], out=self._pose_orders[key][1], q_only=False)
        return VarValues.from_var(flat, self.var_key), repeats

    def fill_residual_and_jacobian(
        self,
        var_values: VarValues,
        out_residual: wp.array,
        row_offset: int,
        out_jacobian: Optional[wp.array] = None,
        nnz_offset: int = 0,
    ):
        """A terminal cost whose dense term writes the trajectory layout itself (`fill_terminal`) takes one launch."""
        state, dense = var_values.get(self.var_key), self.dense_term
        terminal = (
            isinstance(dense, FrameCost)
            and dense.residual_mode != "distance"
            and dense.trajectory_frames == self.num_frames
            and self.frames == [self.num_frames - 1]
            and not self.use_mask
            and not state.has_floating_base
        )
        if not terminal:
            super().fill_residual_and_jacobian(
                var_values, out_residual, row_offset, out_jacobian=out_jacobian, nnz_offset=nnz_offset
            )
            return
        dense.fill_terminal(
            self._build_flat_var_values(state)[0],
            out_residual,
            row_offset,
            out_jacobian=out_jacobian,
            nnz_offset=nnz_offset,
        )

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        *args: Any,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: Any,
    ) -> wp.array:
        state = var_values.get(self.var_key)
        flat, repeats = self._build_flat_var_values(state, by_pose=True)
        batch_size, rows = state.batch_size, self.dense_term.residual_dim
        device = state.q.device

        if out_residual is None:
            out_residual = wp.empty((batch_size, self.residual_dim), dtype=wp.float32, device=device)
            row_offset = 0
        residual_buf = self._residual_bufs.get(flat.batch_size)
        if residual_buf is None:
            residual_buf = wp.zeros(
                (flat.batch_size, rows), dtype=wp.float32, device=device, requires_grad=state.q.requires_grad
            )
            self._residual_bufs[flat.batch_size] = residual_buf

        self.dense_term.compute_weighted_residual(flat, out_residual=residual_buf)
        wp.launch(
            _select_kernel,
            dim=(batch_size, len(self.frames), rows),
            inputs=[
                residual_buf,
                self._frames_wp,
                self.num_frames,
                repeats,
                row_offset,
                self._get_frame_mask(),
                self.use_mask,
            ],
            outputs=[out_residual],
            device=device,
        )
        return out_residual

    def compute_sparse_jacobian_pattern(
        self,
        var_values: VarValues,
        *args: Any,
        offset: int = 0,
        out_row_indices: Optional[wp.array] = None,
        out_col_indices: Optional[wp.array] = None,
        nnz_offset: int = 0,
        **kwargs: Any,
    ) -> SparsityPattern:
        state = var_values.get(self.var_key)
        if self.device is None:
            self.init_buffers(state.q.device)
        device = state.q.device
        rows = self.dense_term.residual_dim
        tangent_dim = (6 if state.has_floating_base else 0) + self.robot.spec.num_actuated_joints
        nnz = len(self.frames) * rows * tangent_dim

        pattern = SparsityPattern()
        pattern.row_indices = (
            wp.empty(nnz, dtype=wp.int32, device=device) if out_row_indices is None else out_row_indices
        )
        pattern.col_indices = (
            wp.empty(nnz, dtype=wp.int32, device=device) if out_col_indices is None else out_col_indices
        )
        wp.launch(
            _pattern_kernel,
            dim=(len(self.frames), rows, tangent_dim),
            inputs=[self._frames_wp, rows, tangent_dim, offset, nnz_offset],
            outputs=[pattern.row_indices, pattern.col_indices],
            device=device,
        )
        return pattern

    def compute_weighted_sparse_jacobian_values(
        self,
        var_values: VarValues,
        *args: Any,
        out_jacobian_values: Optional[wp.array] = None,
        offset: int = 0,
        nnz_offset: int = 0,
        **kwargs: Any,
    ) -> wp.array:
        state = var_values.get(self.var_key)
        flat, repeats = self._build_flat_var_values(state, by_pose=True)
        batch_size, rows = state.batch_size, self.dense_term.residual_dim
        tangent_dim = flat.tangent_dim
        block = rows * tangent_dim
        device = state.q.device

        if out_jacobian_values is None:
            out_jacobian_values = wp.empty((batch_size, len(self.frames) * block), dtype=wp.float32, device=device)
            nnz_offset = 0
        jacobian_buf = self._jacobian_bufs.get(flat.batch_size)
        if jacobian_buf is None:
            jacobian_buf = wp.zeros((flat.batch_size, rows, tangent_dim), dtype=wp.float32, device=device)
            self._jacobian_bufs[flat.batch_size] = jacobian_buf

        # dense kernels only write their nonzeros, so the block starts clean every call
        jacobian_buf.zero_()
        self.dense_term.compute_weighted_jacobian_analytic(flat, out_jacobian=jacobian_buf)
        wp.launch(
            _select_kernel,
            dim=(batch_size, len(self.frames), block),
            inputs=[
                jacobian_buf.reshape((flat.batch_size, block)),
                self._frames_wp,
                self.num_frames,
                repeats,
                nnz_offset,
                self._get_frame_mask(),
                self.use_mask,
            ],
            outputs=[out_jacobian_values],
            device=device,
        )
        return out_jacobian_values


# --- device functions -------------------------------------------------------
_KERNEL_CACHE: Dict[tuple, Any] = {}  # the fused args structs, by the per-pose term's


def _get_trajectory_args(Inner: Any) -> Any:
    """The fused args of a `TrajectoryCost` on a per-pose term's `Inner` args: its frames and the valid-frame mask."""
    if ("args", Inner.key) not in _KERNEL_CACHE:

        class TrajectoryArgs:
            inner: Inner  # pyright: ignore[reportInvalidTypeForm]
            frame_on: wp.array1d(dtype=wp.int32)  # 1: the term's frame
            frame_mask: wp.array2d(dtype=wp.uint8)  # (batch, frames), 0: an invalid frame (with use_mask)
            use_mask: int

        TrajectoryArgs.__name__ = TrajectoryArgs.__qualname__ = f"_TrajectoryArgs_{zlib.crc32(Inner.key.encode()):x}"
        _KERNEL_CACHE["args", Inner.key] = wp.struct(TrajectoryArgs)
    return _KERNEL_CACHE["args", Inner.key]


__all__ = ["TrajectoryCost"]
