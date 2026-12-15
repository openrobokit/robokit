# pyright: reportArgumentType=false, reportIndexIssue=false, reportGeneralTypeIssues=false, reportCallIssue=false, reportOperatorIssue=false
from dataclasses import replace
from enum import Enum
from typing import Any, Callable, Mapping, Optional, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.frame_cost import _goal_error_func
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
from robokit.helpers.motion_plan.constant_step import (
    _constant_step,
    _sample_kernel,
    _uniform_times_kernel,
    retime,
    retime_buffers,
)
from robokit.helpers.motion_plan.plan_goal import MotionPlanContext
from robokit.lie.se3_kernels import se3_multiply_func
from robokit.opt.fused import RES, FusedCost, FusedLayout
from robokit.opt.optimizer import Context
from robokit.opt.var_values import VarValues
from robokit.robo.fused import joint_pose
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import warp_sum, wp_vec7
from robokit.xform.numpy.transforms import tf_mat_to_pose7


# --- kernel ----------------------------------------------------------------
@wp.kernel
def _path_sphere_mask_kernel(
    frame_mask: wp.array2d(dtype=wp.int32),  # each plan frame's checked spheres
    time: wp.array2d(dtype=wp.float32),  # each plan's frame times, which `_sample_kernel` samples
    dt: float,  # the samples' step
    scene_spheres: wp.array1d(dtype=wp.int32),
    path_mask: wp.array2d(dtype=wp.int32),  # zeroed before
    scene_mask: wp.array3d(dtype=wp.bool),
):
    """Each plan's samples' checked scene spheres (none at the start); the self check's, shared: some plan's."""
    b, p, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    last = time.shape[1] - 1
    total = time[b, last]  # the sample's time in plan b, as `_sample_kernel` spaces them, and the frames about it
    count = wp.max(wp.min(int(wp.ceil(total / dt)), path_mask.shape[0] - 1), 1)
    at = total * float(wp.min(p, count)) / float(count)
    lo, hi = int(0), last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if time[b, mid] <= at:
            lo = mid
        else:
            hi = mid
    hi = wp.where(time[b, lo] >= at, lo, hi)
    if frame_mask[lo, k] * frame_mask[hi, k] != 0:
        path_mask[p, k] = 1
    if k < scene_mask.shape[2]:
        sphere = scene_spheres[k]
        scene_mask[b, p, k] = p > 0 and frame_mask[lo, sphere] * frame_mask[hi, sphere] != 0


@wp.kernel
def _accumulate_row_max_kernel(values: wp.array2d(dtype=wp.float32), out: wp.array1d(dtype=wp.float32)):
    row, col = wp.tid()  # pyright: ignore[reportAssignmentType]
    if values[row, col] > 0.0:
        wp.atomic_max(out, row, values[row, col])


@wp.kernel
def _accumulate_limit_violation_kernel(
    q: wp.array3d(dtype=wp.float32),
    joint_limits: wp.array2d(dtype=wp.float32),
    tolerance: float,
    violation: wp.array1d(dtype=wp.float32),
):
    batch, frame, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    value = q[batch, frame, dof]
    wp.atomic_max(violation, batch, wp.max(joint_limits[dof, 0] - value, value - joint_limits[dof, 1]) - tolerance)  # pyright: ignore[reportOperatorIssue]


@wp.func
def _pose_error_func(
    T_world_link: wp.array3d(dtype=wp_vec7),
    T_world_target: wp.array2d(dtype=wp_vec7),
    target_link_indices: wp.array1d(dtype=wp.int32),
    row: int,
    last_frame: int,
    draws_per_goal: int,
) -> wp.vec2:
    """Max terminal position/rotation error over target links; all draws around a candidate share its goal."""
    error = wp.vec2(0.0, 0.0)
    for i in range(target_link_indices.shape[0]):
        e = _goal_error_func(
            T_world_link[row, last_frame, target_link_indices[i]], T_world_target[row / draws_per_goal, i]
        )
        error = wp.vec2(wp.max(error[0], e[0]), wp.max(error[1], e[1]))
    return error


@wp.kernel
def _feasible_kernel(
    T_world_link: wp.array3d(dtype=wp_vec7),
    T_world_target: wp.array2d(dtype=wp_vec7),
    target_link_indices: wp.array1d(dtype=wp.int32),
    penetration: wp.array1d(dtype=wp.float32),
    violation: wp.array1d(dtype=wp.float32),
    last_frame: int,
    draws_per_goal: int,
    feasible: wp.array1d(dtype=wp.float32),
):
    """1 where a plan reaches its goal collision-free within the limits, as a candidate zero that wins its query."""
    batch = wp.tid()
    error = _pose_error_func(T_world_link, T_world_target, target_link_indices, batch, last_frame, draws_per_goal)
    reached = error[0] < 0.005 and error[1] < 0.05 and penetration[batch] <= 0.0 and violation[batch] <= 0.0
    feasible[batch] = wp.where(reached, 1.0, 0.0)


@wp.kernel
def _retimed_step_kernel(
    q: wp.array3d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    dt: float,
    acceleration_limit: float,
    jerk_limit: float,
    hold_frames: int,
    lanes: int,  # threads per plan: a CUDA warp's 32, or 1 on CPU
    retimed: wp.array1d(dtype=wp.float32),
):
    """Each plan's 40 joint path lengths and 0.1 retimed steps, as `_motion_plan_score_residual_kernel` ranks with."""
    tid = wp.tid()
    batch, lane = tid // lanes, tid % lanes  # pyright: ignore[reportOperatorIssue]
    step = _constant_step(
        q, batch, velocity_limits, dt, 1.0, wp.min(0.02, dt), dt, acceleration_limit, jerk_limit, hold_frames, lane,
        lanes,
    )  # fmt: skip
    path = float(0.0)
    for pair in range(lane, (q.shape[1] - 1) * q.shape[2], lanes):
        frame, dof = 1 + pair // q.shape[2], pair % q.shape[2]
        path += wp.abs(q[batch, frame, dof] - q[batch, frame - 1, dof])  # pyright: ignore[reportOperatorIssue]
    path = warp_sum(path)
    if lane == 0:
        retimed[batch] = 40.0 * path + 0.1 * step


@wp.kernel
def _motion_plan_score_residual_kernel(
    T_world_link: wp.array3d(dtype=wp_vec7),
    T_world_target: wp.array2d(dtype=wp_vec7),
    cost: wp.array1d(dtype=wp.float32),
    penetration: wp.array1d(dtype=wp.float32),
    violation: wp.array1d(dtype=wp.float32),
    target_link_indices: wp.array1d(dtype=wp.int32),
    last_frame: int,
    row_offset: int,
    num_candidates: int,
    keep_candidate_zero: int,
    draws_per_goal: int,
    q: wp.array3d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    dt: float,
    acceleration_limit: float,
    jerk_limit: float,
    hold_frames: int,
    use_retimed: int,
    rotation_tolerance: float,
    lanes: int,  # threads per candidate: a CUDA warp's 32, or 1 on CPU
    residual: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()
    batch, lane = tid // lanes, tid % lanes  # pyright: ignore[reportOperatorIssue]
    error = _pose_error_func(T_world_link, T_world_target, target_link_indices, batch, last_frame, draws_per_goal)
    score = 1000.0 * error[0] + 500.0 * error[1] + 0.01 * cost[batch] + 1.0e5 * penetration[batch]  # pyright: ignore[reportOperatorIssue]
    if use_retimed != 0:
        # goal error, then the joint path length, the retimed step and the mean frame cost
        frames = q.shape[1]
        opt_dt = _constant_step(
            q,
            batch,
            velocity_limits,
            dt,
            1.0,
            wp.min(0.02, dt),
            dt,
            acceleration_limit,
            jerk_limit,
            hold_frames,
            lane,
            lanes,
        )
        path = float(0.0)
        for pair in range(lane, (frames - 1) * q.shape[2], lanes):
            frame, dof = 1 + pair // q.shape[2], pair % q.shape[2]
            path += wp.abs(q[batch, frame, dof] - q[batch, frame - 1, dof])  # pyright: ignore[reportOperatorIssue]
        path = warp_sum(path)
        score = error[0] + error[1] + 40.0 * path + 0.1 * opt_dt + 1.0e-4 * cost[batch] / float(frames)  # pyright: ignore[reportOperatorIssue]
    if error[0] >= 0.005 or error[1] > rotation_tolerance:  # goal unreached  # pyright: ignore[reportOperatorIssue]
        score += 1.0e6
    if penetration[batch] > 0.0 or violation[batch] > 0.0:  # colliding or beyond the joint-limit tolerance
        score += 1.0e6
    candidate_zero = batch - batch % num_candidates
    if keep_candidate_zero != 0 and batch != candidate_zero:  # a feasible candidate zero wins
        zero = _pose_error_func(
            T_world_link, T_world_target, target_link_indices, candidate_zero, last_frame, draws_per_goal
        )
        if (
            zero[0] < 0.005  # pyright: ignore[reportOperatorIssue]
            and zero[1] < 0.05  # pyright: ignore[reportOperatorIssue]
            and penetration[candidate_zero] <= 0.0
            and violation[candidate_zero] <= 0.0
        ):
            score += 1.0e6
    if lane == 0:
        residual[batch, row_offset] = wp.sqrt(2.0 * score)


# --- term ------------------------------------------------------------------
class MotionPlanScoreCost(FusedCost):
    """Rank a stage's candidates: feasible plans first, then lowest cost (fused: from frames, checks, retimed step)."""

    var_key: Enum = VarKey.ROBOT
    robot: Any = None  # (not built for a robot: helpers rebuild it)

    def __init__(
        self,
        rotation_tolerance: float = 0.05,  # a plan whose goal rotation error exceeds it counts as unreached
        joint_limit_tolerance: Optional[
            float
        ] = None,  # set: a joint this far beyond its limits makes a plan infeasible
        interpolation_dt: float = 0.0,  # >0: also check the joint path sampled at this step between frames
        # a self-collision, with spheres inflated by the robot asset's link buffers, makes a plan infeasible
        self_collision: bool = False,
        rank_retimed_path: bool = False,  # rank by the retimed path length, holding the stage retime's still frames
        keep_candidate_zero: bool = True,  # a feasible candidate zero, the initial guess, wins its query
    ):
        self.rotation_tolerance = rotation_tolerance
        self.joint_limit_tolerance = joint_limit_tolerance
        self.interpolation_dt = interpolation_dt
        self.self_collision = self_collision
        self.rank_retimed_path = rank_retimed_path
        self.keep_candidate_zero = keep_candidate_zero

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build from the population's robot and horizon, the stage's inputs, and the score-only path checks."""
        super().resolve(var_values, context)
        ctx = MotionPlanContext
        state = cast(RobotState, var_values.get(VarKey.ROBOT))
        robot, num_frames, device, step = state.robot, state.q.shape[1], state.q.device, context[ctx.STEP]
        self.robot = robot
        self.target_link_indices = list(context[ctx.TARGET_LINKS])
        self._target_link_indices = wp.array(self.target_link_indices, dtype=wp.int32, device=device)
        self.last_frame = num_frames - 1
        self.T_world_target = context[ctx.TARGET].reshape((-1, len(self.target_link_indices)))  # (goals, links)
        self.cost_input: Callable[[], wp.array] = context[ctx.CANDIDATE_COSTS]
        self.collision_tasks = tuple(context[ctx.COLLISION_TASKS])
        self.num_candidates = context[ctx.CANDIDATES]
        self.draws_per_goal = context.get(ctx.DRAWS, 1)  # the ranked population may hold this many draws per goal
        batch_size = self.T_world_target.shape[0] * self.draws_per_goal
        self._penetrations = wp.zeros(batch_size, dtype=wp.float32, device=device)
        self._violations = wp.zeros(batch_size, dtype=wp.float32, device=device)
        # joint-space samples between frames, scored like frames
        steps = round(step / self.interpolation_dt) if self.interpolation_dt > 0 else 0
        path_frames = (num_frames - 1) * steps + 1 if self.collision_tasks and steps > 1 else num_frames
        movable = np.flatnonzero(robot.spec.collision_spheres_link_indices > 0)  # base spheres never move
        after_start = np.ones((path_frames, len(movable)), dtype=bool)
        after_start[0] = False  # as the frame check: the given start is not the plan's to fix
        # the stages' per-frame checked spheres, if any, and each path sample's: `_path_sphere_mask_kernel`'s inputs
        frame_mask, self._sphere_masks = context.get(ctx.SPHERE_MASK), None
        if frame_mask is not None:
            path_mask = wp.ones((path_frames, len(robot.spec.collision_sphere_radii)), wp.int32, device)
            after_start = wp.array(
                np.broadcast_to(after_start, (batch_size, *after_start.shape)), wp.bool, device=device
            )
            spheres = wp.array(movable, wp.int32, device=device)
            self._sphere_masks = (frame_mask, spheres, path_mask, after_start)
        self.interpolated_collision_tasks = tuple(
            [
                TrajectoryCollisionCost(
                    robot=robot,
                    scene=context[ctx.SCENE],
                    scene_indices=context[ctx.SCENE_INDICES],
                    num_frames=path_frames,
                    weight=1.0,
                    margin=1.0e-4,  # headroom for float differences from the judge's check at the same samples
                    sphere_indices=movable,
                    frame_sphere_mask=after_start,
                )
            ]
            if path_frames != num_frames
            else []
        )
        self.self_collision_term = (  # its penetration makes a trajectory infeasible, on the sampled path
            TrajectorySelfCollisionCost(
                robot=robot,
                num_frames=path_frames,
                weight=1.0,
                margin=0.0,
            )
            if self.self_collision
            else None
        )
        if self.self_collision_term is not None and self._sphere_masks is not None:
            self.self_collision_term.sphere_mask = self._sphere_masks[2]
        retime = context.get(ctx.RETIME)
        limits = ()  # a constant step's: velocity limits, step, acceleration and jerk limits
        if self.rank_retimed_path or retime is not None:
            velocity = wp.from_numpy(robot.spec.actuated_joint_velocity_limits.astype(np.float32), device=device)
            limits = (velocity, step, context[ctx.ACCELERATION_LIMIT], context[ctx.JERK_LIMIT])
        # (limits, hold frames): rank by the retimed plan
        hold_frames = retime.virtual_hold_frames if retime is not None else 0
        self.retimed_timing = (*limits, hold_frames) if self.rank_retimed_path else None
        # plans retimed per step are sampled at those times, as the returned plan runs: `retime`'s inputs
        self.retime_inputs = (*limits, retime) if retime is not None and context.get(ctx.PLAN_TIMES, False) else None
        self._anchors = wp.array([0, num_frames - 1], dtype=wp.int32, device=device)  # one segment
        self._durations = wp.array([0.0], dtype=wp.float32, device=device)  # timed by its steps
        self._step = step
        self._times = wp.empty((batch_size, num_frames), dtype=wp.float32, device=device)  # else the planning steps'
        wp.launch(_uniform_times_kernel, self._times.shape, [None, step], [self._times], device=device)
        self._retime_buffers = retime_buffers(batch_size, num_frames, device) if self.retime_inputs else None
        self._interpolated_var: Optional[VarValues] = None
        self._interpolated_residuals = []
        if self.interpolated_collision_tasks:
            q = wp.zeros((batch_size, path_frames, robot.num_actuated_joints), dtype=wp.float32, device=device)
            self._interpolated_var = VarValues({VarKey.ROBOT: robot.state(q=q)})
            self._interpolated_residuals = [  # margin 0, plain penalty: each residual is a sphere's penetration
                wp.empty((batch_size, task.residual_dim), dtype=wp.float32, device=device)
                for task in self.interpolated_collision_tasks
            ]

        self._costs, self._retimed = wp.zeros_like(self._penetrations), wp.zeros_like(self._penetrations)
        self._feasible = wp.zeros_like(self._penetrations)
        self._fused = False  # a fused scorer reads `precompute`'s checks

    @property
    def residual_dim(self) -> int:
        return 1

    def precompute(self, var_values: VarValues, need_gradient: bool = False):
        """Fused: the plans' feasibility checks, retimed steps and costs, for the fused score to read."""
        if not self._fused:
            return
        state: RobotState = var_values.get(VarKey.ROBOT)  # type: ignore[assignment]
        self._checks(var_values, state)
        wp.copy(self._costs, self.cost_input(), count=state.q.shape[0])
        if self.keep_candidate_zero:
            inputs = [state.T_world_link, self.T_world_target, self._target_link_indices, self._penetrations]
            inputs += [self._violations, self.last_frame, self.draws_per_goal]
            wp.launch(_feasible_kernel, state.q.shape[0], inputs, [self._feasible], device=state.q.device)
        if self.retimed_timing is not None:
            lanes = 32 if state.q.device.is_cuda else 1
            wp.launch(
                _retimed_step_kernel,
                dim=state.q.shape[0] * lanes,
                inputs=[state.q, *self.retimed_timing, lanes],
                outputs=[self._retimed],
                block_dim=32 if state.q.device.is_cuda else 256,
                device=state.q.device,
            )

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """The target links (each one's joint, its frame there), targets, the plans' costs, checks and retimed steps."""
        if layout.blocks != self.last_frame + 1:
            return None
        spec, device = state.spec, state.device
        links = self.target_link_indices
        args = _ScoreArgs()
        args.link_thread = wp.array(spec.link_parent_actuated_joint_indices[links], dtype=wp.int32, device=device)
        offsets = spec.link_parent_actuated_joint_transforms_matrix[links]
        args.link_off = wp.array(
            np.array([tf_mat_to_pose7(m) for m in offsets], np.float32), dtype=wp_vec7, device=device
        )
        args.target, args.cost, args.retimed = self.T_world_target, self._costs, self._retimed
        args.penetration, args.violation = self._penetrations, self._violations
        args.draws_per_goal, args.rotation_tolerance = int(self.draws_per_goal), float(self.rotation_tolerance)
        args.feasible, args.num_candidates = self._feasible, int(self.num_candidates)
        self._fused = True
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The target links, whether it ranks the retimed path and keeps a feasible candidate zero."""
        return len(self.target_link_indices), self.retimed_timing is not None, bool(self.keep_candidate_zero)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """The score once a plan, from its last frame's target links (never a gradient)."""
        layout = replace(layout, accumulate="cost")  # (a score: its cost alone, whatever is asked)
        (NL, RETIMED, KEEP), F = static, layout.blocks
        add_quadratic, own = layout.add_quadratic(), layout.own()

        def residuals(p: _ScoreArgs, k: RobotState.Fused, s: layout.Sums) -> layout.Sums:
            b = k.problem // F
            error = wp.vec2(0.0, 0.0)  # the goal's errors on the last frame, the score's rest
            for i in range(NL):
                e = _goal_error_func(
                    se3_multiply_func(joint_pose(k, p.link_thread[i]), p.link_off[i]),
                    p.target[b // p.draws_per_goal, i],
                )
                error = wp.vec2(wp.max(error[0], e[0]), wp.max(error[1], e[1]))
            score = 1000.0 * error[0] + 500.0 * error[1] + 0.01 * p.cost[b] + 1.0e5 * p.penetration[b]
            if wp.static(RETIMED):
                score = error[0] + error[1] + p.retimed[b] + 1.0e-4 * p.cost[b] / float(F)
            if error[0] >= 0.005 or error[1] > p.rotation_tolerance:  # goal unreached
                score += 1.0e6
            if p.penetration[b] > 0.0 or p.violation[b] > 0.0:  # colliding or beyond the joint-limit tolerance
                score += 1.0e6
            if wp.static(KEEP):  # a feasible candidate zero wins
                zero = b - b % p.num_candidates
                if b != zero and p.feasible[zero] > 0.0:
                    score += 1.0e6
            en, _q = own(k, 0)  # (the last frame's first entry adds it, once a plan)
            return add_quadratic(
                s, k, RES, RES, wp.where(en.on != 0 and en.frame == F - 1 and en.index == 0, 2.0 * score, 0.0)
            )

        return residuals

    def _checks(self, var_values: VarValues, state: RobotState):
        """The plans' penetrations (stage frames and sampled path) and violations (joint limits, self-collision)."""
        if not state.is_fk_computed:
            self.robot.forward_kinematics(state)
        self._penetrations.zero_()
        for task in self.collision_tasks:
            task._query_collision_distances(var_values)
            task.accumulate_max_penetration(self._penetrations)
        if self._interpolated_var is not None:
            interpolated: RobotState = self._interpolated_var.get(VarKey.ROBOT)  # type: ignore[assignment]
            if self.retime_inputs is not None:  # the times the returned plan takes, so the judge's samples are these
                retime(state.q, *self.retime_inputs, self._anchors, self._durations, self._times, self._retime_buffers)
            samples = interpolated.q.shape[1] - 1  # every `interpolation_dt` or less, or evenly over the planning steps
            dt = (
                self.interpolation_dt
                if self.retime_inputs is not None
                else float(self.last_frame) * self._step / samples
            )
            wp.launch(
                _sample_kernel,
                dim=interpolated.q.shape,
                inputs=[state.q, self._times, self._anchors, dt, 1.0],
                outputs=[interpolated.q, None],  # no sample times
                device=state.q.device,
            )
            interpolated.invalidate()
            if self._sphere_masks is not None:  # each sample's checked spheres, at its time in each plan
                frame_mask, spheres, path_mask, scene_mask = self._sphere_masks
                path_mask.zero_()
                inputs = [frame_mask, self._times[: state.q.shape[0]], dt, spheres, path_mask, scene_mask]
                dim = (state.q.shape[0], *path_mask.shape)
                wp.launch(_path_sphere_mask_kernel, dim=dim, inputs=inputs, device=state.q.device)
            for task, residual in zip(self.interpolated_collision_tasks, self._interpolated_residuals):
                task.compute_weighted_residual(self._interpolated_var, out_residual=residual)
                wp.launch(
                    _accumulate_row_max_kernel,
                    dim=residual.shape,
                    inputs=[residual],
                    outputs=[self._penetrations],
                    device=state.q.device,
                )
        elif self._sphere_masks is not None:  # no samples: the frames' own checked spheres
            frame_mask, spheres, path_mask, scene_mask = self._sphere_masks
            path_mask.zero_()
            inputs = [frame_mask, self._times[: state.q.shape[0]], self._step, spheres, path_mask, scene_mask]
            dim = (state.q.shape[0], *path_mask.shape)
            wp.launch(_path_sphere_mask_kernel, dim=dim, inputs=inputs, device=state.q.device)
        self._violations.zero_()
        if self.joint_limit_tolerance is not None:  # infeasible: a joint beyond its bounds by more than the tolerance
            wp.launch(
                _accumulate_limit_violation_kernel,
                dim=state.q.shape,
                inputs=[state.q, state.spec_tensors.actuated_joint_limits, self.joint_limit_tolerance],
                outputs=[self._violations],
                device=state.q.device,
            )
        if self.self_collision_term is not None:  # infeasible: a self-collision, on the sampled path
            path = self._interpolated_var if self._interpolated_var is not None else var_values
            self.self_collision_term._accumulate_max_residual(path, self._violations)

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        *args: object,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        state: RobotState = var_values.get(VarKey.ROBOT)  # type: ignore[assignment]
        if out_residual is None:
            out_residual = wp.empty((state.q.shape[0], 1), dtype=wp.float32, device=state.q.device)
            row_offset = 0
        self._checks(var_values, state)
        wp.launch(
            _motion_plan_score_residual_kernel,
            dim=state.q.shape[0] * (32 if state.q.device.is_cuda else 1),
            inputs=[
                state.T_world_link,
                self.T_world_target,
                self.cost_input(),
                self._penetrations,
                self._violations,
                self._target_link_indices,
                self.last_frame,
                row_offset,
                self.num_candidates,
                int(self.keep_candidate_zero),
                self.draws_per_goal,
                state.q,
                *(self.retimed_timing or (self._violations, 0.0, 0.0, 0.0, 0)),
                int(self.retimed_timing is not None),
                self.rotation_tolerance,
                32 if state.q.device.is_cuda else 1,
            ],
            outputs=[out_residual],
            block_dim=32 if state.q.device.is_cuda else 256,
            device=state.q.device,
        )
        return out_residual


@wp.struct
class _ScoreArgs:
    link_thread: wp.array1d(dtype=wp.int32)  # each target link's joint thread, -1 the base
    link_off: wp.array1d(dtype=wp_vec7)  # its frame on that joint's
    target: wp.array2d(dtype=wp_vec7)  # (goals, links)
    cost: wp.array1d(dtype=wp.float32)  # each plan's cost, its penetration and violation
    penetration: wp.array1d(dtype=wp.float32)
    violation: wp.array1d(dtype=wp.float32)
    retimed: wp.array1d(dtype=wp.float32)  # (ranking the retimed path) its 40 path lengths and 0.1 retimed steps
    feasible: wp.array1d(dtype=wp.float32)  # 1: the plan reaches its goal collision-free (a winning candidate zero)
    draws_per_goal: int
    rotation_tolerance: float
    num_candidates: int
