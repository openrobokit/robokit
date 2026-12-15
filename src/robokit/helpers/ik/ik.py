# pyright: reportInvalidTypeForm=false, reportIndexIssue=false

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.composite_cost import CompositeCost
from robokit.costs.cost import VarKey
from robokit.geom import WarpScene
from robokit.helpers.ik.config import IKContext, IKSolverConfig
from robokit.lie.se3 import se3_from_matrix, se3_identity, se3_to_matrix
from robokit.lie.se3_kernels import se3_compose_func, se3_from_matrix_kernel, se3_inverse_func
from robokit.opt.fused import FusedBackend
from robokit.opt.optimizer import Context, ResidualCost, aggregate_residuals_to_costs_kernel
from robokit.opt.population_solver import PopulationSolver
from robokit.opt.sampler import RobertsSampler
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot, RobotState
from robokit.utils.warp_utils import gather, resolve_device, wp_device_type, wp_vec7
from robokit.xform.numpy.transforms import tf_mat_to_pose7


if TYPE_CHECKING:
    import torch


@wp.kernel
def _pin_inactive_q_kernel(
    inactive_q: wp.array2d(dtype=wp.float32),
    joint_mask: wp.array1d(dtype=wp.float32),
    num_candidates: wp.int32,
    out_q: wp.array2d(dtype=wp.float32),
):
    """Locked joints take the rest value instead of the candidate value; the batch is instance-major."""
    tid = wp.tid()
    batch_idx, joint = tid // out_q.shape[1], tid % out_q.shape[1]
    if joint_mask[joint] == 0.0:
        out_q[batch_idx, joint] = inactive_q[batch_idx // num_candidates, joint]


@wp.kernel
def select_better_score_kernel(
    prev_q: wp.array2d(dtype=wp.float32),
    prev_base: wp.array1d(dtype=wp_vec7),
    result_q: wp.array2d(dtype=wp.float32),
    result_base: wp.array1d(dtype=wp_vec7),
    prev_score: wp.array1d(dtype=wp.float32),
    result_score: wp.array1d(dtype=wp.float32),
    num_joints: int,
):
    bid = wp.tid()
    if prev_score[bid] <= result_score[bid] * 1.000001 + 1.0e-9:  # a tie within float32's noise keeps prev
        for j in range(num_joints):
            result_q[bid, j] = prev_q[bid, j]
        result_base[bid] = prev_base[bid]


@wp.kernel
def _ik_metrics_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    T_world_target: wp.array2d(dtype=wp_vec7),
    target_link_indices: wp.array1d(dtype=wp.int32),
    q: wp.array2d(dtype=wp.float32),
    joint_limits: wp.array2d(dtype=wp.float32),
    active_joint_mask: wp.array1d(dtype=wp.float32),
    position_threshold_m: float,
    orientation_threshold_rad: float,
    position_error_m: wp.array2d(dtype=wp.float32),
    orientation_error_rad: wp.array2d(dtype=wp.float32),
    joint_limit_margin: wp.array1d(dtype=wp.float32),
    success: wp.array1d(dtype=wp.bool),
):
    """Per-target FK error (m, rad), the active joints' limit margin, and success: every target and joint in bounds."""
    batch = wp.tid()
    margin = float(0.5)  # a share of the range: 0.5 mid-range, 0 on a limit; locked joints and infinite limits skip
    for j in range(q.shape[1]):
        lo, hi = joint_limits[j, 0], joint_limits[j, 1]
        if active_joint_mask[j] != 0.0 and wp.isfinite(lo) and wp.isfinite(hi) and hi > lo:
            margin = wp.min(margin, wp.min(q[batch, j] - lo, hi - q[batch, j]) / (hi - lo))
    joint_limit_margin[batch] = margin
    reached = int(1)
    if margin < -1.0e-5:  # a rounding error past a limit still counts as within it
        reached = int(0)
    for i in range(target_link_indices.shape[0]):
        link = T_world_link[batch, target_link_indices[i]]
        error = se3_compose_func(se3_inverse_func(link), T_world_target[batch, i])
        position = wp.sqrt(error[0] * error[0] + error[1] * error[1] + error[2] * error[2])  # pyright: ignore[reportOperatorIssue]
        angle = 2.0 * wp.asin(wp.min(wp.sqrt(error[4] * error[4] + error[5] * error[5] + error[6] * error[6]), 1.0))  # pyright: ignore[reportOperatorIssue]
        position_error_m[batch, i] = position
        orientation_error_rad[batch, i] = angle
        if position >= position_threshold_m or angle >= orientation_threshold_rad:
            reached = int(0)
    success[batch] = reached == 1


class IKMetrics(NamedTuple):
    """Weight-independent accuracy: errors per target, the joints' limit margin and success per batch element."""

    position_error_m: Union[wp.array, np.ndarray]  # `[batch, num_targets]` meters
    orientation_error_rad: Union[wp.array, np.ndarray]  # `[batch, num_targets]` radians
    success: Union[wp.array, np.ndarray]  # `[batch]` bool, every target under both thresholds, joints within limits
    joint_limit_margin: Union[wp.array, np.ndarray]  # `[batch]` active joints' least range share to a limit, < 0 past


class IKResultTorch(NamedTuple):
    q: "torch.Tensor"
    T_world_base: Optional["torch.Tensor"] = None


def _pose7_numpy(T: np.ndarray) -> np.ndarray:
    """float32 poses `[x, y, z, qw, qx, qy, qz]` from 7D poses or 4x4 matrices."""
    T = np.asarray(T)
    return np.asarray(tf_mat_to_pose7(T) if T.shape[-2:] == (4, 4) else T, np.float32)


class IKSolver:
    """IK solver accepting one target link or a sequence, using names or indices."""

    def __init__(
        self,
        config: IKSolverConfig,
        robot: Robot,
        target_links: Union[str, int, Sequence[Union[str, int]]],
        device: Optional[wp_device_type] = None,
        scene: Optional[WarpScene] = None,
    ):
        self.config = config
        self.robot: Robot = robot
        self.scene = scene
        self._wp_device = resolve_device(device)
        self.device = str(self._wp_device)

        if isinstance(target_links, (str, int)):
            self._link_names: List[Union[str, int]] = [target_links]
        else:
            self._link_names = list(target_links)

        self.target_link_indices: List[int] = []
        for frame in self._link_names:
            if isinstance(frame, str):
                if frame not in self.robot.link_names:
                    raise ValueError(f"link '{frame}' not in robot.link_names ({len(self.robot.link_names)} links)")
                self.target_link_indices.append(self.robot.link_names.index(frame))
            else:
                if frame < 0 or frame >= len(self.robot.link_names):
                    raise ValueError(f"link index {frame} out of range [0, {len(self.robot.link_names)})")
                self.target_link_indices.append(int(frame))
        self.num_joints = self.robot.spec.num_actuated_joints

        n_links = len(self._link_names)
        for term in [*config.terms, *config.score_terms]:
            w = term.weight  # a term on the target links may weigh each link
            if isinstance(w, (list, tuple)) and IKContext.TARGET_LINKS in term.needs() and len(w) != n_links:
                raise ValueError(
                    f"weight sequence length {len(w)} != {n_links} (term '{term.name}' targets {n_links} link(s))"
                )

        self._base_offset = 6 if config.optimize_base else 0
        tangent_dim = self._base_offset + self.num_joints
        self._sampler = RobertsSampler(
            config.solver.num_candidates[0],
            [0.0] * tangent_dim,
            config.sampler.seed,
            config.sampler.keep_first,
            self._wp_device,
            var_key=VarKey.ROBOT,
        )
        limits = self.robot.spec.actuated_joint_limits.astype(np.float32)
        self._joint_range_np = limits[:, 1] - limits[:, 0]
        self._active_dof_mask = wp.ones(tangent_dim, dtype=wp.float32, device=self._wp_device)
        # These views share _active_dof_mask; Warp <1.9 rejects the empty base slice on fixed-base robots.
        self._active_base_mask = (
            cast(wp.array, self._active_dof_mask[: self._base_offset])
            if self._base_offset
            else wp.zeros(0, dtype=wp.float32, device=self._wp_device)
        )
        self._active_joint_mask = cast(wp.array, self._active_dof_mask[self._base_offset :])
        self._joint_mask_staging_np = np.ones(self.num_joints, dtype=np.float32)
        self._base_mask_staging_np = np.asarray(config.base_active_mask, dtype=np.float32).copy()
        if config.optimize_base:
            wp.copy(self._active_base_mask, wp.from_numpy(self._base_mask_staging_np, dtype=wp.float32, device="cpu"))

        self._term_by_name: Dict[str, ResidualCost] = {t.name: t for t in [*config.terms, *config.score_terms]}
        self._built: Dict[ResidualCost, List[ResidualCost]] = {t: [] for t in [*config.terms, *config.score_terms]}

        self._initialized = False
        self._target_link_indices_wp: Optional[wp.array] = None
        self._joint_limits_wp: Optional[wp.array] = None
        self._fixed_base = False  # the candidates stand on a solve's `T_world_base`, not the identity
        # solve_numpy's inputs (name: array, its numpy view on the CPU, its state) and its recorded solve
        self._inputs: Dict[str, Tuple[wp.array, Optional[np.ndarray], Optional[RobotState]]] = {}
        self._last_call: Any = None  # the last solve_numpy call's key
        self._replay: Optional[Tuple[Any, Any, RobotState]] = None  # (its key, graph, result)

    # --- public mutation API ------------------------------------------------------
    @property
    def num_targets(self) -> int:
        return len(self.target_link_indices)

    @property
    def num_solutions(self) -> int:
        """Number of solutions returned per target instance."""
        return self.config.solver.num_candidates[-1]

    def set_weight(self, name: str, value: Union[float, Sequence[float]]):
        """Update a term's weight in-place: scalar for uniform, per-link sequence for terms on the target links."""
        if name not in self._term_by_name:
            raise KeyError(f"No term named '{name}'. Available: {list(self._term_by_name)}")
        term = self._term_by_name[name]

        if isinstance(value, (list, tuple, np.ndarray)):
            if IKContext.TARGET_LINKS not in term.needs():
                raise TypeError(f"per-link weights need a term on IKContext.TARGET_LINKS; '{name}' is not one")
            n_links = len(self._link_names)
            if len(value) != n_links:
                raise ValueError(
                    f"weight sequence length {len(value)} != {n_links} (term '{name}' targets {n_links} link(s))"
                )

        term.weight = value

        for w in self._built[term]:
            w.weight = value  # (its `active` too: a solve rebuilds the population if a dormant one turned on)
            w.set_weight(value)
        self._replay = None  # (a weight may be a recorded launch's argument)

    def set_active_joint_mask(self, joint_mask: Sequence[float]):
        """Set which actuated joints are active (1.0) or locked (0.0)."""
        np.copyto(self._joint_mask_staging_np, joint_mask)
        mask_wp = wp.from_numpy(self._joint_mask_staging_np, dtype=wp.float32, device="cpu")
        wp.copy(self._active_joint_mask, mask_wp)
        self._global_candidates = None  # locked joints get no candidate noise, so redraw
        self._replay = None

    def set_active_base_mask(self, base_mask: Sequence[float]):
        """Set active (1.0)/locked (0.0) base DOFs `[x,y,z,roll,pitch,yaw]`; needs `optimize_base=True`."""
        if self._base_offset != 6:
            raise ValueError("set_active_base_mask requires optimize_base=True")
        if len(base_mask) != 6:
            raise ValueError(f"base_mask length {len(base_mask)} != 6")
        np.copyto(self._base_mask_staging_np, base_mask)
        mask_wp = wp.from_numpy(self._base_mask_staging_np, dtype=wp.float32, device="cpu")
        wp.copy(self._active_base_mask, mask_wp)
        self._global_candidates = None
        self._replay = None

    def warmup(self, batch_size: int):
        """Eagerly build the multi-candidate solver for a given batch size."""
        self._build_solver(batch_size)

    # --- solve --------------------------------------------------------------------
    def solve(
        self,
        T_world_target: wp.array,
        prev_state: Optional[RobotState] = None,
        init_state: Optional[RobotState] = None,
        rest_state: Optional[RobotState] = None,
        out_state: Optional[RobotState] = None,
        init_sample_range: Optional[float] = None,
        base_init_sample_range: Optional[Sequence[float]] = None,
        scene_indices: Optional[wp.array] = None,
        T_world_base: Optional[wp.array] = None,
        keep_prev: bool = True,  # return prev_state where it scores no worse; False skips scoring it
    ) -> RobotState:
        """Solve IK for `T_world_target`; a `(batch,)` wp_vec7 `T_world_base` fixes the base, else it is the identity.

        Returns:
            Instance-major final-stage solutions `(batch * num_solutions, dofs)`, best first if `solver.rank_final`.
        """
        self._replay = None  # (a solve outside `solve_numpy`'s recording: its host-side state, as the noise, may move)
        batch_size = self._validate_target(T_world_target)
        if T_world_base is not None:
            if self.config.optimize_base:
                raise ValueError("T_world_base fixes the base; with optimize_base=True, start it from init_state")
            if T_world_base.dtype != wp_vec7 or T_world_base.shape != (batch_size,):
                raise ValueError(f"T_world_base must be a ({batch_size},) wp_vec7 array, got {T_world_base.shape}")
            if T_world_base.device != self._wp_device:
                raise ValueError(f"T_world_base must be on {self._wp_device}, got {T_world_base.device}")

        if not self._initialized:
            self._build_solver(batch_size)
        elif batch_size != self._batch_size:
            raise ValueError(f"Batch size mismatch: expected {self._batch_size}, got {batch_size}")
        if prev_state is not None and self.num_solutions != 1:
            raise ValueError("prev_state requires an IK final stage with num_candidates=1.")

        q_sample_range = init_sample_range if init_sample_range is not None else self.config.sampler.scale
        base_sample_range = (
            base_init_sample_range if base_init_sample_range is not None else self.config.base_init_sample_range
        )

        self._init_candidates(init_state, q_sample_range, base_sample_range, rest_state)
        if T_world_base is not None or self._fixed_base:  # stand every candidate and prev on the base, or the identity
            base = T_world_base if T_world_base is not None else self._identity_base
            gather(base, self._repeat_idx, cast(RobotState, self._initial_var.get(VarKey.ROBOT)).T_world_base)
            wp.copy(self._prev_placeholder.T_world_base, base)
            self._fixed_base = T_world_base is not None

        if prev_state is not None and prev_state.batch_size != self._batch_size:
            raise ValueError(
                f"prev_state batch size mismatch: expected {self._batch_size}, got {prev_state.batch_size}"
            )
        self._update_targets(T_world_target, prev_state, rest_state)
        self._update_scene_indices(scene_indices, batch_size)
        changed = self._solver.outdated()  # (its terms, as its population solver watches them)
        if changed == "build":  # its fused kernels, scorers, graphs afresh; its inputs, candidates and buffers kept
            self._build_population()
        elif changed:  # a runtime field: its fused args and graphs alone (before prev is scored on them)
            self._solver.refresh()

        # Score prev with the solver's ranking rule; keep it on a tie to avoid solution jitter.
        keep_prev = keep_prev and prev_state is not None
        if keep_prev and prev_state is not None:
            # prev, copied above, as the solver's state (its terms' layout): on the fixed base, or its own floating one
            prev_state = self._prev_placeholder
            prev_state.invalidate()
            prev = VarValues({VarKey.ROBOT: prev_state})
            if self._prev_fused is not None:  # (one kernel)
                self._prev_fused._fused.evaluate(prev, self._prev_score, None, zero=True)
            else:
                self._prev_ruler.compute_weighted_residual(prev, out_residual=self._prev_rbuf)
                wp.launch(
                    aggregate_residuals_to_costs_kernel,
                    dim=self._batch_size,
                    inputs=[self._prev_rbuf, self._prev_score],
                    device=self._solver.device,
                )
            wp.copy(self._prev_q_save, prev_state.q)  # type: ignore[reportArgumentType]
            wp.copy(self._prev_base_save, prev_state.T_world_base)  # type: ignore[reportArgumentType]

        best_var, best_costs = self._solver.solve(self._initial_var, prepared=True)  # (checked above)
        best_state = cast(RobotState, best_var.get(VarKey.ROBOT))

        if keep_prev:
            wp.launch(
                select_better_score_kernel,
                dim=self._batch_size,
                inputs=[
                    self._prev_q_save,
                    self._prev_base_save,
                    best_state.q,
                    best_state.T_world_base,
                    self._prev_score,
                    best_costs,
                    self.robot.num_actuated_joints,
                ],
                device=self._solver.device,
            )

        final_var = self._solver.final_var
        if self.config.solver.rank_final and self.num_solutions > 1:
            final_var = final_var.gather(
                self._solver.ranked_indices.reshape((final_var.batch_size,)), out=self._ranked_var
            )
        state = cast(RobotState, final_var.get(VarKey.ROBOT))

        if out_state is not None:
            wp.copy(out_state.q, state.q)
            if out_state.T_world_base is not None:  # the solve's base: optimized, fixed or the identity
                wp.copy(out_state.T_world_base, state.T_world_base)
            return out_state

        return state

    def solve_torch(
        self,
        T_world_target: "torch.Tensor",
        prev_state: Optional[RobotState] = None,
        init_q: Optional["torch.Tensor"] = None,
        init_T_world_base: Optional["torch.Tensor"] = None,
        rest_q: Optional["torch.Tensor"] = None,
        rest_T_world_base: Optional["torch.Tensor"] = None,
        init_sample_range: Optional[float] = None,
        base_init_sample_range: Optional[Sequence[float]] = None,
        T_world_base: Optional["torch.Tensor"] = None,
    ) -> IKResultTorch:
        """`solve` for torch 4x4 targets; `T_world_base` `(4, 4)` or `(batch, 4, 4)` places a fixed base."""
        if not 2 <= T_world_target.ndim <= 4 or T_world_target.shape[-2:] != (4, 4):
            raise ValueError(f"T_world_target must have shape (..., 4, 4), got {tuple(T_world_target.shape)}")
        T_world_target = T_world_target.reshape(-1, self.num_targets, 4, 4)
        T_world_target_wp = se3_from_matrix(wp.from_torch(T_world_target.contiguous(), dtype=wp.mat44))
        T_world_base_wp = None
        if T_world_base is not None:
            T_world_base = T_world_base.reshape(-1, 4, 4).expand(T_world_target.shape[0], 4, 4)
            T_world_base_wp = se3_from_matrix(wp.from_torch(T_world_base.contiguous(), dtype=wp.mat44))

        def to_state(q: Optional["torch.Tensor"], T_world_base: Optional["torch.Tensor"]) -> Optional[RobotState]:
            if q is None:
                return None
            base = (
                se3_from_matrix(wp.from_torch(T_world_base.contiguous(), dtype=wp.mat44))
                if T_world_base is not None and self.config.optimize_base
                else None
            )
            return self.robot.state(q=wp.from_torch(q.contiguous(), dtype=wp.float32), T_world_base=base)

        init_state = to_state(init_q, init_T_world_base)
        rest_state = to_state(rest_q, rest_T_world_base)

        state = self.solve(
            T_world_target_wp,
            prev_state=prev_state,
            init_state=init_state,
            rest_state=rest_state,
            init_sample_range=init_sample_range,
            base_init_sample_range=base_init_sample_range,
            T_world_base=T_world_base_wp,
        )
        q_torch = wp.to_torch(state.q).clone()
        T_world_base_torch = None
        if self.config.optimize_base:
            T_world_base_torch = wp.to_torch(se3_to_matrix(state.T_world_base)).clone()
        return IKResultTorch(q=q_torch, T_world_base=T_world_base_torch)

    def solve_numpy(
        self,
        T_world_target: np.ndarray,
        prev_state: Optional[Union[RobotState, np.ndarray]] = None,
        init_state: Optional[Union[RobotState, np.ndarray]] = None,
        rest_state: Optional[Union[RobotState, np.ndarray]] = None,
        out_state: Optional[RobotState] = None,
        init_sample_range: Optional[float] = None,
        base_init_sample_range: Optional[Sequence[float]] = None,
        T_world_base: Optional[np.ndarray] = None,
    ) -> RobotState:
        """`solve` for numpy 7D or 4x4 targets; states may be numpy joints, and `T_world_base` places a fixed base.

        Example:
            >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
            >>> from robokit.helpers.ik import presets
            >>> robot = Robot.load(load_robot_description("panda_description"))
            >>> ik = IKSolver(presets.near, robot=robot, target_links="panda_hand", device="cpu")
            >>> q, T = robot.spec.midrange_q, np.eye(4)
            >>> T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.5, 0.2, 0.5]
            >>> state = ik.solve_numpy(T, init_state=q, prev_state=q)
            >>> bool(ik.compute_metrics_numpy(state, T, 1e-3, 0.01).success[0])
            True
        """
        T = np.asarray(T_world_target, np.float32)
        matrix = T.shape[-2:] == (4, 4)  # converted to 7D poses by a kernel, in the recorded solve
        if not 1 <= T.ndim - matrix <= 3 or (not matrix and T.shape[-1] != 7):
            shape = (*T.shape[:-2], 7) if matrix else T.shape
            raise ValueError(f"T_world_target must have shape (..., 7) or (..., 4, 4), got {shape}")
        T = T.reshape(-1, self.num_targets, *T.shape[T.ndim - 1 - matrix :])
        batch = T.shape[0]

        def put(name: str, x: Optional[np.ndarray], dtype: Any, state: bool = False) -> Any:
            """`x` written into this solver's array `name` (kept across calls, so a recorded solve reads it)."""
            shape = (
                x.shape[: x.ndim - (2 if wp.types.type_is_matrix(dtype) else int(wp.types.type_is_vector(dtype)))]
                if x is not None
                else (batch, self.num_targets)
            )
            arr, view, st = self._inputs.get(name, (None, None, None))
            if arr is None or arr.shape != shape:
                arr = wp.empty(shape, dtype=dtype, device=self._wp_device)
                view, st = FusedBackend.of(arr.device).host_view(arr), (self.robot.state(arr) if state else None)
                self._inputs[name] = (arr, view, st)
                self._replay = None  # (recorded on the old array)
            if x is not None and view is not None:
                view[...] = x  # (a CPU array's own memory: no copy launched)
            elif x is not None:
                arr.assign(x)
            if st is not None:
                st.invalidate()
            return st if state else arr

        def to_state(name: str, s: Optional[Union[RobotState, np.ndarray]]) -> Optional[RobotState]:
            if not isinstance(s, np.ndarray):
                return s
            x = np.asarray(s, np.float32)
            if x.shape != (batch, x.shape[-1]):  # (one row for every instance)
                x = np.broadcast_to(x, (batch, x.shape[-1]))
            return put(name, x, wp.float32, state=True)

        matrices = put("T_world_target_matrix", T, wp.mat44) if matrix else None
        target = put("T_world_target", None if matrix else T, wp_vec7)
        base = None
        if T_world_base is not None:
            base = put("T_world_base", np.broadcast_to(_pose7_numpy(T_world_base), (batch, 7)), wp_vec7)
        states = [to_state(n, s) for n, s in (("prev", prev_state), ("init", init_state), ("rest", rest_state))]

        def run() -> RobotState:
            if matrices is not None:
                flat = [matrices.flatten()], [target.flatten()]
                wp.launch(se3_from_matrix_kernel, matrices.size, *flat, device=self._wp_device)
            return self.solve(
                target,
                prev_state=states[0],
                init_state=states[1],
                rest_state=states[2],
                out_state=out_state,
                init_sample_range=init_sample_range,
                base_init_sample_range=base_init_sample_range,
                T_world_base=base,
            )

        # The same call again (its inputs this solver's arrays) replays its recording: no launch from Python.
        inputs = (prev_state, init_state, rest_state)
        q_range = self.config.sampler.scale if init_sample_range is None else init_sample_range
        base_range = self.config.base_init_sample_range if base_init_sample_range is None else base_init_sample_range
        ranges = (
            float(cast(float, q_range)) if np.ndim(q_range) == 0 else tuple(cast(Sequence[float], q_range)),
            tuple(base_range),
        )
        key = (T.shape, *(s is None for s in inputs), base is None, *ranges)
        own = out_state is None and all(s is None or isinstance(s, np.ndarray) for s in inputs)
        # (its population solver's terms alone: nothing an IKSolver takes moves what else its graphs bake in)
        if own and self._replay is not None and self._replay[0] == key and not self._solver.outdated(settings=False):
            wp.capture_launch(self._replay[1])
            self._replay[2].invalidate()  # (its values moved under its cached kinematics)
            return self._replay[2]
        self._replay = None  # (another call between: host-side state, as the candidates' noise, may have changed)
        state = run()
        if own and key == self._last_call and self._solver._full_graph is not None:  # recorded on its second call
            with wp.ScopedCapture(device=self._wp_device) as capture:  # (records, runs nothing)
                result = run()
            self._replay = (key, capture.graph, result)
        self._last_call = key if own else None
        return state

    def compute_costs(
        self,
        state: RobotState,
        T_world_target: wp.array,
        prev_state: Optional[RobotState] = None,
        scene_indices: Optional[wp.array] = None,
    ) -> Dict[str, wp.array]:
        batch_size = self._validate_target(T_world_target)
        if batch_size != state.batch_size:
            raise ValueError(f"Target batch size ({batch_size}) must match state batch size ({state.batch_size})")
        self._update_targets(T_world_target, prev_state, None)
        self._update_scene_indices(scene_indices, batch_size)
        return self._solver.compute_costs(VarValues({VarKey.ROBOT: state}))

    def compute_metrics(
        self,
        state: RobotState,
        T_world_target: wp.array,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
        out: Optional[IKMetrics] = None,
    ) -> IKMetrics:
        """Task-space accuracy of `state` against `T_world_target` and its joints' limit margin, independent of weights.

        Args:
            state: Robot state to score; any solver's output works, not just this one's.
            T_world_target: `[batch, num_targets]` wp_vec7 targets on this solver's device.
            position_threshold_m: Success threshold on translation error.
            orientation_threshold_rad: Success threshold on rotation error.
            out: Buffers to write in place, from an earlier call; allocated when omitted.

        Returns:
            Errors per target, and per batch the active joints' limit margin and success, which needs them in limits.
        """
        batch_size = self._validate_target(T_world_target)
        if batch_size != state.batch_size:
            raise ValueError(f"Target batch size ({batch_size}) must match state batch size ({state.batch_size})")
        if self._target_link_indices_wp is None:
            self._target_link_indices_wp = wp.array(
                np.asarray(self.target_link_indices, dtype=np.int32), dtype=wp.int32, device=self._wp_device
            )
            limits = self.robot.spec.actuated_joint_limits.astype(np.float32)
            self._joint_limits_wp = wp.from_numpy(limits, dtype=wp.float32, device=self._wp_device)
        if out is None:
            shape = (batch_size, self.num_targets)
            out = IKMetrics(
                position_error_m=wp.empty(shape, dtype=wp.float32, device=self._wp_device),  # type: ignore[reportArgumentType]
                orientation_error_rad=wp.empty(shape, dtype=wp.float32, device=self._wp_device),  # type: ignore[reportArgumentType]
                success=wp.empty(batch_size, dtype=wp.bool, device=self._wp_device),  # type: ignore[reportArgumentType]
                joint_limit_margin=wp.empty(batch_size, dtype=wp.float32, device=self._wp_device),  # type: ignore[reportArgumentType]
            )
        state = self.robot.forward_kinematics(state)
        wp.launch(
            _ik_metrics_kernel,
            dim=batch_size,
            inputs=[
                state.T_world_link.reshape((state.num_elements, self.robot.spec.num_links)),
                T_world_target,
                self._target_link_indices_wp,
                state.q,
                self._joint_limits_wp,
                self._active_joint_mask,
                position_threshold_m,
                orientation_threshold_rad,
                out.position_error_m,
                out.orientation_error_rad,
                out.joint_limit_margin,
                out.success,
            ],
            device=self._wp_device,
        )
        return out

    def compute_metrics_numpy(
        self,
        state: RobotState,
        T_world_target: np.ndarray,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
    ) -> IKMetrics:
        """`compute_metrics` for numpy targets shaped `(7,)`, `(batch, 7)` or `(batch, num_targets, 7)`, or 4x4.

        Args:
            state: Robot state to score; any solver's output works, not just this one's.
            T_world_target: Targets as `[x, y, z, q_w, q_x, q_y, q_z]` or 4x4 matrices.
            position_threshold_m: Success threshold on translation error.
            orientation_threshold_rad: Success threshold on rotation error.

        Returns:
            `compute_metrics`' errors, joint-limit margin and success, as numpy arrays.
        """
        T_world_target = _pose7_numpy(T_world_target)
        if not 1 <= T_world_target.ndim <= 3 or T_world_target.shape[-1] != 7:
            raise ValueError(f"T_world_target must have shape (..., 7) or (..., 4, 4), got {T_world_target.shape}")
        T_world_target = T_world_target.reshape(-1, self.num_targets, 7)
        metrics = self.compute_metrics(
            state,
            wp.from_numpy(T_world_target, dtype=wp_vec7, device=self.device),
            position_threshold_m,
            orientation_threshold_rad,
        )
        return IKMetrics(*(m.numpy() for m in metrics))

    def _validate_target(self, T_world_target: wp.array) -> int:
        if T_world_target.dtype != wp_vec7:
            raise TypeError(f"T_world_target must have dtype wp_vec7, got {T_world_target.dtype}")
        if T_world_target.device != self._wp_device:
            raise ValueError(f"T_world_target must be on {self._wp_device}, got {T_world_target.device}")
        if T_world_target.ndim != 2:
            raise ValueError(f"T_world_target must have logical shape [batch, targets], got {T_world_target.shape}")
        if T_world_target.shape[1] != self.num_targets:
            raise ValueError(
                f"Target count ({T_world_target.shape[1]}) must match IK target count ({self.num_targets})"
            )
        return T_world_target.shape[0]

    # --- internal: solver build (lazy) -------------------------------------------
    def _init_candidates(
        self,
        init_state: Optional[RobotState],
        q_range: Union[float, Sequence[float]],
        base_range: Sequence[float],
        rest_state: Optional[RobotState],
    ):
        """Seed joints with Roberts noise around `init_state`, else across the joint limits, drawn once and reused."""
        initial_state = cast(RobotState, self._initial_var.get(VarKey.ROBOT))
        pin = rest_state is not None and np.any(self._joint_mask_staging_np == 0.0)
        if init_state is None and self._global_candidates is not None and not pin:
            wp.copy(initial_state.q, self._global_candidates[0])
            if self.config.optimize_base:
                wp.copy(initial_state.T_world_base, cast(wp.array, self._global_candidates[1]))
            return
        if init_state is not None and self.config.solver.num_candidates[0] == 1:  # one candidate sits on its centre
            wp.copy(initial_state.q, init_state.q)
            if self.config.optimize_base:
                wp.copy(initial_state.T_world_base, init_state.T_world_base)
        else:
            src, idx = (init_state, self._repeat_idx) if init_state is not None else (self._mid_state, self._zero_idx)
            gather(src.q, idx, initial_state.q)
            scale = (q_range if init_state is not None else 1.0) * self._joint_range_np * self._joint_mask_staging_np
            if self.config.optimize_base:
                gather(src.T_world_base, idx, initial_state.T_world_base)
                base_scale = np.zeros(6, dtype=np.float32)
                if init_state is not None:
                    base_scale[:3] = np.asarray(base_range, dtype=np.float32) * self._base_mask_staging_np[:3]
                scale = np.concatenate([base_scale, scale])
            scale = scale.astype(np.float32)
            if not np.array_equal(scale, self._candidate_scale_np):  # the spread rarely changes; the noise only then
                self._sampler.scale.assign(scale)
                self._candidate_scale_np = scale
                self._sampler.fill(self._candidate_tangent)
            initial_state.integrate(self._candidate_tangent, out=initial_state)
        initial_state.clamp_q()
        if init_state is None and not pin:
            self._global_candidates = (
                wp.clone(initial_state.q),
                wp.clone(initial_state.T_world_base) if self.config.optimize_base else None,
            )
        if pin:
            wp.launch(
                _pin_inactive_q_kernel,
                dim=initial_state.q.size,
                inputs=[rest_state.q, self._active_joint_mask, self.config.solver.num_candidates[0], initial_state.q],
                device=self._wp_device,
            )

    def _build_solver(self, batch_size: int):
        if self._initialized:
            return

        self._batch_size = batch_size
        num_candidates = self.config.solver.num_candidates[0]
        self._candidate_tangent = wp.zeros(
            (batch_size * num_candidates, self._sampler.tangent_dim), dtype=wp.float32, device=self._wp_device
        )
        self._repeat_idx = wp.from_numpy(
            np.repeat(np.arange(batch_size), num_candidates).astype(np.int32), device=self._wp_device
        )
        self._zero_idx = wp.zeros(batch_size * num_candidates, dtype=wp.int32, device=self._wp_device)
        self._candidate_scale_np = np.zeros(0, dtype=np.float32)
        self._global_candidates: Optional[Tuple[wp.array, Optional[wp.array]]] = None
        self._mid_state = self.robot.state(
            q=wp.from_numpy(
                self.robot.spec.midrange_q.astype(np.float32)[None], dtype=wp.float32, device=self._wp_device
            )
        )

        placeholder_q = wp.zeros((batch_size, self.num_joints), dtype=wp.float32, device=self._wp_device)  # type: ignore[reportArgumentType]
        if self.config.optimize_base:
            T_world_base = se3_identity(shape=(batch_size,), device=self._wp_device)
            placeholder_state = self.robot.state(q=placeholder_q, T_world_base=T_world_base)
        else:
            placeholder_state = self.robot.state(q=placeholder_q)

        # the terms read these buffers, which each solve refills; targets broadcast over the candidates
        device, floating = self._wp_device, self.config.optimize_base
        self._frame_placeholders = se3_identity(shape=(batch_size, self.num_targets), device=device)
        prev_q = wp.zeros((batch_size, self.num_joints), dtype=wp.float32, device=device)
        prev_base = se3_identity(shape=(batch_size,), device=device) if floating else None
        self._prev_placeholder = self.robot.state(q=prev_q, T_world_base=prev_base)
        zero_q = np.tile(self.robot.spec.zero_q.astype(np.float32), (batch_size, 1))
        self._rest_q = wp.from_numpy(zero_q, dtype=wp.float32, device=device)
        self._rest_base = se3_identity(shape=(batch_size,), device=device) if floating else None
        self._identity_base = se3_identity(shape=(batch_size,), device=device)
        self._scene_indices = wp.zeros(batch_size, dtype=wp.int32, device=device)
        ctx = IKContext
        self._context: Dict[Context, Any] = {
            ctx.TARGET_LINKS: self.target_link_indices,
            ctx.TARGET_LINK: self.target_link_indices[0],
            ctx.TARGET: self._frame_placeholders,
            ctx.PREVIOUS_STATE: self._prev_placeholder,
            ctx.REST_Q: self._rest_q,
            ctx.REST_BASE: self._rest_base,
            ctx.NUM_SOLUTIONS: self.num_solutions,
            ctx.SCENE: self.scene,
            ctx.SCENE_INDICES: self._scene_indices,
        }
        var = VarValues({VarKey.ROBOT: placeholder_state})
        terms = [task for t in self.config.terms for task in self._build(t, var)]
        self._optimization_terms = terms
        score_term: Optional[ResidualCost] = None
        self._context[ctx.OPTIMIZATION_TERMS] = terms
        if self.config.score_terms:
            scores = [task for t in self.config.score_terms for task in self._build(t, var)]
            score_term = scores[0] if len(scores) == 1 else CompositeCost(scores)
        # Score prev_state with score terms or total cost; ties retain it and suppress null-space jitter.
        self._prev_ruler: ResidualCost = score_term if score_term is not None else CompositeCost(list(terms))
        self._prev_rbuf = wp.empty(
            (batch_size, self._prev_ruler.residual_dim),
            dtype=wp.float32,  # type: ignore[reportArgumentType]
            device=self._wp_device,
        )

        self._population = (terms, score_term, placeholder_state)
        first_stage_batch = self._batch_size * self.config.solver.num_candidates[0]
        indices = wp.zeros((first_stage_batch,), dtype=wp.int32, device=self._wp_device)
        self._initial_var = VarValues({VarKey.ROBOT: placeholder_state.gather(indices)})  # (kept across rebuilds)
        indices = wp.zeros((self._batch_size * self.num_solutions,), dtype=wp.int32, device=self._wp_device)
        self._ranked_var = VarValues({VarKey.ROBOT: placeholder_state.gather(indices)})
        self._build_population()

        self._prev_score = wp.empty((batch_size,), dtype=wp.float32, device=self._wp_device)  # type: ignore[reportArgumentType]
        self._prev_q_save = wp.empty(
            (batch_size, self.robot.num_actuated_joints),
            dtype=wp.float32,  # type: ignore[reportArgumentType]
            device=self._wp_device,
        )
        self._prev_base_save = wp.empty((batch_size,), dtype=wp_vec7, device=self._wp_device)  # type: ignore[reportArgumentType]

        self._initialized = True

    def _build_population(self):
        """Its population solver for the terms active now, set up on its placeholder population."""
        terms, score_term, _ = self._population
        supports_cuda_graph = all(t.SUPPORTS_CUDA_GRAPH for t in terms) and (
            score_term is None or score_term.SUPPORTS_CUDA_GRAPH
        )
        solver_config = replace(
            self.config.solver,
            fused=self.config.solver.fused
            or ("auto" if self.config.fused else False),  # (a problem that can't fuse on its device runs unfused)
            cuda_graph_mode=self.config.solver.cuda_graph_mode if supports_cuda_graph else "none",
        )
        self._solver = PopulationSolver(
            terms=[terms],
            config=solver_config,
            device=self._wp_device,
            score_terms=score_term,
            active_dof_mask=self._active_dof_mask,
        )
        self._solver.setup(self._initial_var)
        # prev scored fused when the solve is: by the score terms' scorer, else the stage's optimizer
        ruler = self._solver._score_scorers[-1] if score_term is not None else self._solver._optimizers[-1]
        self._prev_fused = ruler if ruler is not None and ruler.fused else None

    # --- internal: term building --------------------------------------------------
    def _build(self, term: ResidualCost, var: VarValues) -> List[ResidualCost]:
        """Resolve a template copy against `IKContext`, dropping it if emptied; terms built with a robot pass as is."""
        built = term
        if term.robot is None:
            built = copy.copy(term)
            built.resolve(var, self._context)
            if term.active and not built.active:
                return []
        self._built[term].append(built)
        return [built]

    # --- internal: per-solve target updates --------------------------------------
    def _update_targets(
        self,
        T_world_target: wp.array,
        prev_state: Optional[RobotState],
        rest_state: Optional[RobotState],
    ):
        """Refill the buffers the built terms read."""
        wp.copy(self._frame_placeholders, T_world_target)
        if prev_state is not None:
            wp.copy(self._prev_placeholder.q, prev_state.q)
            if self._prev_placeholder.has_floating_base:  # (joints alone: on the identity, as init and rest states)
                wp.copy(self._prev_placeholder.T_world_base, prev_state.T_world_base)
        if rest_state is not None:
            wp.copy(self._rest_q, rest_state.q)
            if self._rest_base is not None and rest_state.T_world_base is not None:
                wp.copy(self._rest_base, rest_state.T_world_base)

    def _update_scene_indices(self, scene_indices: Optional[wp.array], batch_size: int):
        """Refill the scene-index buffer the built terms read."""
        if scene_indices is not None:
            if scene_indices.dtype != wp.int32 or scene_indices.ndim != 1:
                raise TypeError("scene_indices must be a 1D wp.int32 array.")
            if scene_indices.shape != (batch_size,):
                raise ValueError("scene_indices must have shape (batch_size,).")
            if scene_indices.device != self._wp_device:
                raise ValueError(f"scene_indices must be on {self._wp_device}, got {scene_indices.device}.")
            wp.copy(self._scene_indices, scene_indices)


__all__ = ["IKMetrics", "IKResultTorch", "IKSolver"]
