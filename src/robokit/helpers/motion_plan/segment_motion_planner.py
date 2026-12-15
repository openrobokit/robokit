# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
import copy
import dataclasses
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import warp as wp

from robokit.costs.composite_cost import CompositeCost
from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.relative_frame_cost import RelativeFrameCost
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.geom import WarpScene
from robokit.helpers.ik import IKContext, IKSolver, IKSolverConfig
from robokit.helpers.motion_plan.constant_step import (
    RetimeConfig,
    TimingVar,
    _sample_kernel,
    _step_need_kernel,
    _uniform_times_kernel,
    constant_step,
    retime,
    retime_buffers,
)
from robokit.helpers.motion_plan.evaluator import MotionPlanEvaluator, MotionPlanMetrics
from robokit.helpers.motion_plan.gradient_trajectory_optimizer import (
    GradientTrajectoryOptimizer,
    GradientTrajectoryOptimizerConfig,
    _dof_links,
    build_default_gradient_trajectory_optimizer_config,
)
from robokit.helpers.motion_plan.motion_plan_score_cost import _accumulate_row_max_kernel
from robokit.helpers.motion_plan.motion_planner_kernels import (
    _append_q_history_kernel,
    _collision_mask_kernel,
    _expand_ik_goal_candidates_kernel,
    _fallback_kernel,
    _frame_flags_kernel,
    _held_radii_kernel,
    _hold_kernel,
    _keep_timed_kernel,
    _line_frames_kernel,
    _line_reseed_kernel,
    _min_distance_kernel,
    _pick_ik_kernel,
    _pin_inactive_joints_kernel,
    _resample_base_kernel,
    _resample_kernel,
    _resplit_kernel,
    _score_condition_kernel,
    _seed_base_kernel,
    _seed_kernel,
    _select_fastest_kernel,
    _set_best_retry_result_kernel,
    _set_detour_seed_kernel,
    _track_step_kernel,
    _track_targets_kernel,
    _unpack_replay_kernel,
    _waypoint_rows_kernel,
)
from robokit.helpers.motion_plan.mppi_trajectory_optimizer import (
    MppiTrajectoryOptimizer,
    MppiTrajectoryOptimizerConfig,
)
from robokit.helpers.motion_plan.plan_goal import PlanGoal
from robokit.helpers.motion_plan.spline_time_optimizer import SplineTimeOptimizer
from robokit.lie.se3 import se3_from_matrix, se3_to_matrix
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot
from robokit.robo.robot_state import RobotState
from robokit.utils import warp_utils
from robokit.utils.warp_utils import resolve_device, wp_device_type, wp_vec7
from robokit.xform.numpy.rotation_conversions import normalize_quaternion
from robokit.xform.numpy.transforms import tf_mat_to_pose7


def _pose7(T: np.ndarray) -> np.ndarray:
    """float32 poses `[x, y, z, qw, qx, qy, qz]`, unit quaternions, from 4x4 matrices or 7-vectors."""
    T = np.asarray(T, np.float32)
    T = tf_mat_to_pose7(T) if T.shape[-2:] == (4, 4) else T
    return np.concatenate([T[..., :3], normalize_quaternion(T[..., 3:])], axis=-1)


_SEED_QUERY_POINTS = 1 << 20  # detour spheres queried at once: every frame up to this many, else a frame at a time


if TYPE_CHECKING:
    import torch


# --- results ---------------------------------------------------------------
ArrayT = TypeVar("ArrayT")


@dataclass
class PlanState:
    """What a solve leaves the next from where its plan was followed: MPPI's distribution, else the goal and history."""

    prev_q_traj: Optional[wp.array] = None
    prev_goal_q: Optional[wp.array] = None
    prev_start_q: Optional[wp.array] = None
    mean_action: Optional[wp.array] = None
    q_history: Optional[wp.array] = None
    history_count: int = 0
    epoch: int = 0  # MPPI updates so far, when each draws fresh noise


@dataclass
class MotionPlanResult(Generic[ArrayT]):
    """Planner output: joint trajectories and each frame's time.

    Attributes:
        q_traj: Joint trajectories `(batch, frames, dofs)`, with `frames = num_timesteps + 1` (time-optimal: samples).
        time_traj: Each frame's time `(batch, frames)` in seconds: the retimed plan's, else its planning steps'.
        T_world_base_traj: Base poses per frame: a floating base's path, or a fixed base's given mount; else None.
        waypoint_indices: Each waypoint's frame in `q_traj`, 0 first and the same for every row; None: start and goal.
        segment_frames: A sequence's segments' first and last frames (their holds' too), by name.
        success: Whether each plan reached every pose `track` asked of it `(batch,)`; None from `solve`.
    """

    q_traj: ArrayT
    time_traj: ArrayT
    T_world_base_traj: Optional[ArrayT] = None
    waypoint_indices: Optional[Tuple[int, ...]] = None
    segment_frames: Optional[Dict[str, Tuple[int, int]]] = None
    success: Optional[ArrayT] = None

    @property
    def motion_time(self) -> ArrayT:
        """Each plan's motion time `(batch,)` in seconds: its last frame's time."""
        return cast(Any, self.time_traj)[:, -1]

    def interpolate(self, dt: float, speed_scale: float = 1.0) -> ArrayT:
        """`interpolate_timed` without the times: joint trajectories sampled every `dt` (s) or slightly less.

        Example:
            >>> import numpy as np
            >>> q_traj = np.array([[[0.0], [1.0], [2.0]]], np.float32)
            >>> MotionPlanResult(q_traj, np.array([[0.0, 0.5, 1.0]], np.float32)).interpolate(0.25)[0, :, 0]
            array([0. , 0.5, 1. , 1.5, 2. ], dtype=float32)
        """
        return self.interpolate_timed(dt, speed_scale)[0]

    def interpolate_timed(self, dt: float, speed_scale: float = 1.0) -> Tuple[ArrayT, ArrayT]:
        """Joint trajectories sampled every `dt` (s) or slightly less in time, linear between frames, with their times.

        Args:
            dt: Control step (s); each segment spreads `ceil(its time / dt)` steps, so every waypoint is a sample.
            speed_scale: Fraction of the plan's speed; 0.5 plays it over twice its time.

        Returns:
            Joint positions `(batch, samples, dofs)` and their times `(batch, samples)` (s), NumPy or Torch as `q_traj`.

        Example:
            >>> import numpy as np
            >>> q_traj = np.array([[[0.0], [1.0], [2.0], [3.0], [4.0]]], np.float32)
            >>> time_traj = np.array([[0.0, 0.15, 0.3, 0.65, 1.0]], np.float32)
            >>> q, t = MotionPlanResult(q_traj, time_traj, waypoint_indices=(0, 2, 4)).interpolate_timed(0.25)
            >>> q[0, :, 0].astype(float).round(3).tolist(), t[0].astype(float).round(3).tolist()
            ([0.0, 1.0, 2.0, 2.667, 3.333, 4.0], [0.0, 0.15, 0.3, 0.533, 0.767, 1.0])
        """
        q_traj, time_traj = cast(Any, self.q_traj), cast(Any, self.time_traj)
        is_numpy = isinstance(q_traj, np.ndarray)
        convert = (
            (lambda x: wp.from_numpy(np.ascontiguousarray(x, np.float32), dtype=wp.float32, device="cpu"))
            if is_numpy
            else (lambda x: wp.from_torch(x.float().contiguous(), dtype=wp.float32))
        )
        anchors = np.asarray(self.waypoint_indices or (0, q_traj.shape[1] - 1), np.int32)
        spans = np.diff(np.asarray(time_traj[:, anchors].tolist(), np.float32), axis=1) / np.float32(speed_scale)
        samples = int(np.ceil(spans / np.float32(dt)).sum(1).max()) + 1  # the longest plan's
        q, time = convert(q_traj), convert(time_traj)
        out = wp.empty((q.shape[0], samples, q.shape[2]), dtype=wp.float32, device=q.device)
        times = wp.empty((q.shape[0], samples), dtype=wp.float32, device=q.device)
        wp.launch(
            _sample_kernel,
            dim=out.shape,
            inputs=[q, time, wp.array(anchors, dtype=wp.int32, device=q.device), dt, speed_scale],
            outputs=[out, times],
            device=q.device,
        )
        if is_numpy:
            return cast(ArrayT, out.numpy()), cast(ArrayT, times.numpy())
        return cast(ArrayT, wp.to_torch(out)), cast(ArrayT, wp.to_torch(times))


# --- configuration ---------------------------------------------------------
def build_goal_score(goal_tolerance: Tuple[float, float] = (0.005, 0.05)) -> CompositeCost:
    """Goal IK's score: valid goals rank first, then those nearest the rest configuration.

    Args:
        goal_tolerance: Position and rotation tolerance (m, rad) of a valid, in-limit and collision-free goal.
    """
    return CompositeCost(
        [
            FrameCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, residual_mode="distance"),
            PositionLimit(weight=1.0),
            SceneCollisionCost(
                scene=IKContext.SCENE,
                scene_indices=IKContext.SCENE_INDICES,
                weight=1.0,
                margin=0.0,
                penalty="plain",
                movable_only=True,
            ),
            ConfigurationCost(rest_q=IKContext.REST_Q, weight=1.0),
        ],
        # thresholds are inclusive: the strict tolerance's next float below
        thresholds=[np.nextafter(np.array(goal_tolerance, np.float32), np.float32(-np.inf)), 0.0, 0.0, None],
        num_candidates=IKContext.NUM_SOLUTIONS,
    )


def build_default_motion_plan_ik_config() -> IKSolverConfig:
    """Build the default goal-IK configuration for motion planning."""
    return (
        IKSolverConfig(
            solver=PopulationSolverConfig(
                stages=[
                    Stage(6, 64, LMOptimizerConfig(lm_lambda=10.0)),
                    Stage(10, 4, LMOptimizerConfig(lm_lambda=1.0)),
                    Stage(0, 1, LMOptimizerConfig(lm_lambda=1.0)),
                ],
                cuda_graph_mode="full",
            )
        )
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
        .add(PositionLimit(weight=50.0))
        .add(
            SceneCollisionCost(
                scene=IKContext.SCENE,
                scene_indices=IKContext.SCENE_INDICES,
                weight=20.0,
                margin=0.01,
            ),
            name="ik_collision",
        )
        .add_score(build_goal_score(), name="goal_score")
    )


_FULL_LAST_ROUNDS = 5  # retry rounds at the end that always run every stage


@dataclass
class StageTimingConfig:
    """Each stage's step, set from the plans before it, and the last stage's retries at a growing step."""

    initial_dt_scale: float = 0.0
    """>0: the first stage starts at this multiple of its seeds' fastest retimed step instead of `dt`."""
    dt_scale: float = 0.0
    """>0: each later stage optimizes at this multiple of the previous stage's fastest feasible retimed step."""
    retries: int = 0
    """Reruns of a failed last stage after a passing one, each step 2.5% longer; each query keeps its better plan."""
    retry_iters: int = 0
    """Iterations of each retry."""


@dataclass
class MotionPlannerConfig:
    """Motion planner configuration; attached objects and relative poses are `SequenceMotionPlanner`'s."""

    # --- plan ---
    num_timesteps: int = 32
    """Steps per plan; a plan has one more frame."""
    dt: float = 0.25
    """Planning step (s)."""
    max_attached_spheres: int = 0
    """Collision spheres reserved on each target link for the objects segments `carry`, which every solve places."""
    max_fixed_relative_poses: int = 0
    """Link pairs reserved for `rigid` segments, which every solve sets."""
    line_weight: float = 0.0
    """>0: the first stage times lines (this weight per m off them), later stages hold them so; 0: evenly."""
    acceleration_limit: float = 15.0
    """Joint acceleration limit (rad/s²): the stages' bounds and ranking, MPPI rollouts, retimes and resplits."""
    jerk_limit: float = 500.0
    """Joint jerk limit (rad/s³): the stages' bounds and ranking, retimes and resplits."""

    # --- goal ---
    goal_ik: IKSolverConfig = field(default_factory=build_default_motion_plan_ik_config)
    """Goal IK, which turns pose goals into joint goals; fewer goals than trajectory candidates repeat across them."""
    lock_goal: bool = True
    """Hold a joint goal's frame exactly; False only pulls the plan there, as a short horizon may not reach it."""

    # --- seeding ---
    init_sample_range: float = 0.2
    """Spread of the sampled seed candidates, as a fraction of each joint range; MPPI stages sample their own."""
    init_detour_samples: Tuple[int, int] = (16, 64)
    """Random-midpoint detours per candidate (first round, retries), the shortest clear one its seed; 0 keeps seeds."""

    # --- stages ---
    stages: Tuple[Union[GradientTrajectoryOptimizerConfig, MppiTrajectoryOptimizerConfig], ...] = field(
        default_factory=lambda: (build_default_gradient_trajectory_optimizer_config(),)
    )
    """Optimizer stages, run in order on the candidate population every planning round."""
    stage_retime: Optional[RetimeConfig] = None
    """Retime between stages (`stage_timing.dt_scale`); its `minimum_dt` floors the later stages' steps."""
    stage_timing: StageTimingConfig = field(default_factory=StageTimingConfig)
    """Each stage's step, set from the plans before it, and the last stage's retries."""

    # --- retry rounds ---
    max_retries: int = 1
    """Rounds retrying failed plans with new goals and seeds; needs a gradient first stage with several candidates."""

    # --- output ---
    retime: Optional[RetimeConfig] = None
    """Retime of the returned plan; None keeps the planning step."""
    time_optimal_scale: float = 0.0
    """>0, after a spline last stage: return its time-optimal timing at this fraction of the derivative limits."""
    torque_limits: bool = False
    """Time-optimal plans also keep joint torques within the robot's effort limits, from its link inertias."""
    resplit_waypoints: bool = True
    """Resplit a waypoint plan's frames by the time each segment needs, so short ones get fewer; False splits evenly."""
    cuda_graph: Literal["none", "stages", "solve"] = "stages"
    """CUDA graphs: none, each stage's and goal IK's solve, or the whole NumPy solve; capture slows the first solve."""


class WaypointLayout(NamedTuple):
    """A waypoint plan's waypoints, where they sit and how its segments behave, as the solve reads them."""

    q: Optional[wp.array]  # each query's waypoint joints before the goal, `(batch, >= waypoints - 1, dofs)`
    frames: wp.array  # each waypoint's frame
    locked: wp.array  # each segment: 1 keeps it on the straight line between its waypoints
    known_base: wp.array  # each waypoint: 1 when its base pose is known; the base between them is interpolated
    ik_picks: list  # `_solve_waypoint_ik`'s picks, each with its answers
    check_collision: Optional[wp.array]  # each segment: 1 checks world collision
    lock_goal: int  # 1 holds the goal frame: a joint goal's, or a locked last segment's
    resplit: Optional[Tuple[wp.array, wp.array]]  # with a resplit: the fixed segments, and the new frames
    # each segment's checked spheres and relative poses' reference waypoints, and each waypoint's named links as bits
    segment_items: Optional[Tuple[wp.array, wp.array, wp.array]] = None  # None: start and goal only, never split
    first_locked: Optional[wp.array] = None  # the first stage's `locked`: lines free on the line term, else `locked`


# --- planner ---------------------------------------------------------------
class SegmentMotionPlanner:
    """Batched start-to-goal motion planning with goal IK, trajectory optimization stages, and retry.

    Lifecycle:
        1. `__init__` copies configuration and constructs goal IK, the optimizer stages, and their retiming.
        2. `warmup(batch_size)` fixes the batch size and allocates all batch-shaped state.
        3. `solve(...)`, which `solve_numpy` and `solve_torch` wrap, solves goal IK, builds candidates, solves and
           retries trajectories, then retimes them with the last stage's `retime`. A `PlanState` warm-starts the next
           solve: MPPI from its distribution, gradient stages from the executed history and the last goal.

    Args:
        config: Planner configuration.
        robot: Robot model.
        target_links: One target link or a sequence, using names or indices.
        scene: Optional collision scene.
        device: Warp device.
    """

    # --- setup ---
    def __init__(
        self,
        config: MotionPlannerConfig,
        robot: Robot,
        target_links: Union[str, int, Sequence[Union[str, int]]],
        *,
        scene: Optional[WarpScene] = None,
        device: Optional[wp_device_type] = None,
    ):
        # copies the planner mutates; completed preset terms hold device arrays, so they are shared, not deep-copied
        self.config = copy.copy(config)
        self.config.stages = tuple(dataclasses.replace(c, terms=list(c.terms)) for c in config.stages)
        self.device = resolve_device(device)
        links = [target_links] if isinstance(target_links, (str, int)) else list(target_links)
        self.target_link_indices = [robot.link_names.index(x) if isinstance(x, str) else int(x) for x in links]
        # `max_attached_spheres` spheres on a link welded to each target link, after the robot's own links and spheres
        slots, spec, targets = config.max_attached_spheres, robot.spec, self.target_link_indices
        self._num_robot_links, self._num_robot_spheres = spec.num_links, len(spec.collision_sphere_radii)
        if slots:
            count = len(targets)
            spec = dataclasses.replace(
                spec,
                link_names=[*robot.link_names, *(f"{robot.link_names[t]} attached" for t in targets)],
                link_parent_joint_indices=np.r_[
                    spec.link_parent_joint_indices, spec.link_parent_joint_indices[targets]
                ],
                link_masses=np.r_[spec.link_masses, np.zeros(count)],
                link_local_com_positions=np.r_[spec.link_local_com_positions, np.zeros((count, 3))],
                link_inertias=np.r_[spec.link_inertias, np.zeros((count, 3, 3))],
                local_collision_sphere_centers=np.r_[spec.local_collision_sphere_centers, np.zeros((count * slots, 3))],
                # disabled (radius -1e9) until a solve places an attached object there
                collision_sphere_radii=np.r_[spec.collision_sphere_radii, np.full(count * slots, -1.0e9)],
                collision_spheres_link_indices=np.r_[
                    spec.collision_spheres_link_indices, np.repeat(spec.num_links + np.arange(count), slots)
                ].astype(np.int32),
            )
            robot = Robot(spec)
        self.robot = robot
        # the gradient stages hold `max_fixed_relative_poses` link pairs' relative poses at each frame's reference
        poses = config.max_fixed_relative_poses
        self._reference_frames = wp.full((config.num_timesteps + 1, max(1, poses)), -1, wp.int32, self.device)
        self._relative: Optional[RelativeFrameCost] = None
        if poses:
            # position and rotation weights, per m and per rad of drift
            relative = RelativeFrameCost(robot, [(0, 0)] * poses, self._reference_frames, 3000.0, 1000.0)
            self._relative, term = relative, TrajectoryCost(relative, config.num_timesteps + 1, name="relative")
            term.init_buffers(self.device)
            self.config.stages = tuple(
                c if c.method == "mppi" else dataclasses.replace(c, terms=[*c.terms, term]) for c in self.config.stages
            )
        # the gradient stages keep "line" segments' frames on their lines, which every split sets
        self._line: Optional[TrajectoryPositionCost] = None
        self._line_segments: Optional[Tuple[wp.array, wp.array]] = None  # each segment's lines, which a solve sets
        self._line_bufs: Dict[int, Tuple[wp.array, wp.array]] = {}  # those buffers, by segment count
        if config.line_weight > 0.0:
            links, frames = self.target_link_indices, config.num_timesteps + 1
            targets = np.zeros((1, frames, len(links), 3), np.float32)
            self._line = TrajectoryPositionCost(robot, links, targets, config.line_weight, name="line")
            self._line.init_buffers(self.device)
            first = self.config.stages[0]
            if first.method != "mppi":
                self.config.stages = (
                    dataclasses.replace(first, terms=[*first.terms, self._line]),
                    *self.config.stages[1:],
                )
        # each frame's checked spheres: all but attached objects outside their segments; the score's path checks too
        num_spheres = max(1, len(robot.spec.collision_sphere_radii))
        self._sphere_active = wp.ones((config.num_timesteps + 1, num_spheres), wp.int32, self.device)
        # a floating base plans its pose along with the joints, from goal IK that places it
        self._floating = self.config.goal_ik.optimize_base

        self._num_frames = self.config.num_timesteps + 1
        self._solve_graph: Optional[tuple] = None  # the whole solve's CUDA graph key, inputs and graph
        self._plain_replay: Optional[tuple] = (
            None  # the graph a plain start-to-pose plan replays, its queries and `_graph_revision`
        )
        self._steady_record: Optional[list] = None  # warm MPPI updates' graph: its shapes, buffers and graph
        self._held_goal: Optional[Tuple[bool, bool]] = None  # (joint goal held, one-shot) as the last solve set locks
        self._batch_size: Optional[int] = None
        self._ik_batch_size: Optional[int] = None  # the goal IK's, which `track` fixes alone
        # geometries must not change after construction; update them in place with `scene.update(i, ...)`
        self._scene = scene if scene is not None else WarpScene(1, self.device)
        self._active_joint_mask_np = np.ones(robot.num_actuated_joints, dtype=np.float32)
        self._collision_cols = np.arange(robot.num_actuated_joints, dtype=np.int32)  # the collision Jacobians' joints
        self._active_joint_mask_wp = wp.ones(robot.num_actuated_joints, dtype=wp.float32, device=self.device)
        self._joint_limits_wp = wp.from_numpy(
            robot.spec.actuated_joint_limits.astype(np.float32), dtype=wp.float32, device=self.device
        )
        self._velocity_limits_wp = wp.from_numpy(
            robot.spec.actuated_joint_velocity_limits.astype(np.float32), dtype=wp.float32, device=self.device
        )
        self._joint_links = _dof_links(robot, self.target_link_indices, 0, str(self.device))  # each joint's, as bits
        # each stage's retime: `stage_retime` between stages, `retime` for the returned plan
        last = len(self.config.stages) - 1
        self._retimes = [self.config.stage_retime] * last + [self.config.retime]
        limits, timing = (self.config.acceleration_limit, self.config.jerk_limit), self.config.stage_timing
        self._step_limits = (self._velocity_limits_wp, self.config.dt, *limits)  # `constant_step`'s, before a retime
        if timing.dt_scale > 0.0 and last > 0 and self.config.stage_retime is None:
            raise ValueError("stage_timing.dt_scale needs a retime between stages (stage_retime).")
        self._time_optimizer = self._rank_time_optimizer = self._fallback = None
        if self.config.time_optimal_scale > 0.0:
            last_stage = self.config.stages[-1]
            steps = last_stage.spline_steps if isinstance(last_stage, GradientTrajectoryOptimizerConfig) else 0
            if steps <= 0:
                raise ValueError("time_optimal_scale needs a spline last stage (spline_steps > 0).")
            if timing.retries > 0 or self._floating:  # (its ranking: the last stage's candidates' joints)
                raise ValueError("time_optimal_scale takes no stage_timing.retries and a fixed base.")
            self._time_optimizer, self._rank_time_optimizer = (
                SplineTimeOptimizer(
                    self._num_frames,
                    steps,
                    robot.spec.actuated_joint_velocity_limits,
                    *limits,
                    limit_scale=self.config.time_optimal_scale,
                    robot_spec=robot.spec if self.config.torque_limits else None,
                    device=self.device,
                )
                for _ in range(2)  # the returned plan's, and the ranking's
            )
        if timing.retries > 0 and (
            timing.dt_scale <= 0.0 or timing.retry_iters < 1 or any(c.method == "mppi" for c in self.config.stages[1:])
        ):
            raise ValueError("stage_timing.retries needs dt_scale > 0, retry_iters >= 1 and gradient stages.")

        def build(
            config: Union[GradientTrajectoryOptimizerConfig, MppiTrajectoryOptimizerConfig], index: int
        ) -> Union[GradientTrajectoryOptimizer, MppiTrajectoryOptimizer]:
            args = (config, robot, self.target_link_indices, self._num_frames, self.config.dt)
            options = {
                "optimize_base": self._floating,
                "scene": self._scene,
                "use_cuda_graph": self.config.cuda_graph != "none",
                "acceleration_limit": self.config.acceleration_limit,
                "sphere_mask": self._sphere_active if slots else None,
                "device": self.device,
            }
            if config.method == "mppi":
                return MppiTrajectoryOptimizer(*args, **options)
            plan_times = self.config.time_optimal_scale <= 0.0  # (else time-optimal samples, checked on their own)
            return GradientTrajectoryOptimizer(
                *args, **options, jerk_limit=self.config.jerk_limit, retime=self._retimes[index], plan_times=plan_times
            )

        self._optimizers = [build(config, index) for index, config in enumerate(self.config.stages)]
        retry = self.config.stages[last]  # the last stage's retry: no later stage reads the population it rewrites
        self._retry_optimizers = (
            {
                last: build(
                    dataclasses.replace(
                        retry,
                        solver=dataclasses.replace(  # the last solver stage runs what the earlier ones leave of the retry
                            retry.solver,
                            stages=[
                                *retry.solver.stages[:-1],
                                dataclasses.replace(
                                    retry.solver.stages[-1],
                                    iters=timing.retry_iters - sum(s.iters for s in retry.solver.stages[:-1]),
                                ),
                            ],
                        ),
                    ),
                    last,
                )
            }
            if timing.retries > 0 and last > 0
            else {}
        )
        self._trajectory_optimizer = self._optimizers[0]

        # Retry ranks a gradient stage's candidates by their scores, so it needs several pose-goal candidates.
        cfg = self.config.stages[0]
        num_trajectory_candidates = self._trajectory_optimizer.num_candidates
        self._retry_enabled = self.config.max_retries > 0 and num_trajectory_candidates > 1 and cfg.method != "mppi"

        # Goal IK gives at most one goal per trajectory candidate, repeated across them; retries reserve more groups.
        goal_ik = self.config.goal_ik
        self._num_ik_goal_candidates = min(goal_ik.solver.num_candidates[-1], num_trajectory_candidates)
        if num_trajectory_candidates % self._num_ik_goal_candidates != 0:
            raise ValueError("Trajectory candidate count must be divisible by IK goal candidate count.")
        self._num_ik_goal_candidates_total = self._num_ik_goal_candidates * (
            1 + self.config.max_retries if self._retry_enabled else 1
        )
        total = self._num_ik_goal_candidates_total
        candidates = [max(c, total) for c in goal_ik.solver.num_candidates[:-1]] + [total]  # a beam never grows
        # several goals rank by the config's goal score: feasible first, then the nearest the start
        self._goal_score = goal_ik.term("goal_score") if total > 1 else None
        ik_config = dataclasses.replace(
            goal_ik,
            score_terms=[self._goal_score] if total > 1 else [],
            solver=dataclasses.replace(
                goal_ik.solver,
                stages=[dataclasses.replace(s, num_candidates=c) for s, c in zip(goal_ik.solver.stages, candidates)],
                rank_final=total > 1,
            ),
        )
        # the goal IK, public for IK alone: the planner's scene, and with several answers per query, best first
        self.ik = IKSolver(
            ik_config, robot=robot, target_links=self.target_link_indices, device=self.device, scene=self._scene
        )
        # the sphere radii and a copy, where each IK solve disables the attached objects its waypoint does not hold
        radii = robot.spec.get_tensors(str(self.device)).collision_sphere_radii
        self._radii = (radii, wp.clone(radii)) if slots else None
        self._ik_goal_q: Optional[wp.array] = None
        self._ik_goal_state: Optional[RobotState] = None
        self._evaluator: Optional[MotionPlanEvaluator] = None

    def warmup(self, batch_size: int):
        """Fix the planner batch size and allocate its batch-shaped buffers.

        Args:
            batch_size: Number of queries solved together.

        """
        if self._batch_size is not None:
            if batch_size != self._batch_size:
                raise ValueError(f"Batch size mismatch: expected {self._batch_size}, got {batch_size}")
            return

        num_dofs = self.robot.num_actuated_joints
        n_total = batch_size * self._trajectory_optimizer.num_candidates
        self._default_scene_indices = wp.zeros(batch_size, dtype=wp.int32, device=self.device)
        if self._line is not None:  # each query's lines at each frame, none until a split sets them
            shape = (batch_size, self._line.num_frames, self._line.num_links)
            self._line.target_positions = wp.zeros((*shape, 3), dtype=wp.float32, device=self.device)
            self._line.axes = wp.zeros((*shape, 4), dtype=wp.float32, device=self.device)
        self._target_q_per_candidate_buf = wp.empty((n_total, num_dofs), dtype=wp.float32, device=self.device)
        self._target_base_per_candidate_buf = wp.empty(n_total, dtype=wp_vec7, device=self.device)
        self._no_valid_count = wp.zeros(batch_size, dtype=wp.int32, device=self.device)
        self._warmup_ik(batch_size)

        def trajectories(rows: int) -> RobotState:  # joints, and base poses when the base floats
            base = np.tile(np.float32([0, 0, 0, 1, 0, 0, 0]), (rows, self._num_frames, 1))
            return self.robot.state(
                q=wp.zeros((rows, self._num_frames, num_dofs), dtype=wp.float32, device=self.device),
                T_world_base=wp.array(base, dtype=wp_vec7, device=self.device) if self._floating else None,
            )

        self._traj_init = trajectories(n_total)
        # each guess's waypoints by waypoint count, and a start-goal layout
        self._waypoint_bufs = {
            2: (
                wp.empty((n_total, 2, num_dofs), dtype=wp.float32, device=self.device),
                wp.empty((n_total, 2), dtype=wp_vec7, device=self.device),
            )
        }
        self._start_goal_layout = WaypointLayout(
            q=None,  # each solve's starts
            frames=wp.array([0, self._num_frames - 1], dtype=wp.int32, device=self.device),
            locked=wp.zeros(1, dtype=wp.int32, device=self.device),
            known_base=wp.ones(2, dtype=wp.int32, device=self.device),
            ik_picks=[],
            check_collision=None,
            lock_goal=1,
            resplit=None,
        )
        self._final_state = trajectories(batch_size)
        self._time_traj = wp.zeros((batch_size, self._num_frames), dtype=wp.float32, device=self.device)
        self._retime_buffers = retime_buffers(batch_size, self._num_frames, self.device)  # a solve's, in its graph
        self._no_seconds = wp.zeros(1, dtype=wp.float32, device=self.device)  # a plan's one free segment
        frames = self._num_frames
        if self.config.stages[0].method == "mppi":
            cast(MppiTrajectoryOptimizer, self._trajectory_optimizer).warmup(batch_size)
            optimizers = [self._trajectory_optimizer]
        else:
            self._timing = TimingVar.full(batch_size, self.config.dt, self.device)
            population = {VarKey.ROBOT: trajectories(n_total), VarKey.TIMING: self._timing}
            self._population = VarValues(population)
            optimizers = [*self._optimizers, *self._retry_optimizers.values()]
            for optimizer in optimizers:
                optimizer.warmup(self._population)
            self._fastest_step = wp.empty(batch_size, dtype=wp.float32, device=self.device)
            self._fallback = None
            # time-optimal: a candidate the last stage leaves infeasible keeps its feasible first-stage plan
            if self._rank_time_optimizer is not None and len(self._optimizers) > 1:
                self._fallback = (
                    wp.zeros((n_total, self._num_frames, num_dofs), dtype=wp.float32, device=self.device),
                    wp.zeros(n_total, dtype=wp.float32, device=self.device),
                    wp.zeros(n_total, dtype=wp.float32, device=self.device),  # the merged scores
                )
            if self._rank_time_optimizer is not None:  # each round's and the kept plans' time-optimal timing
                timed = (batch_size, self._rank_time_optimizer.num_samples, num_dofs)
                self._round_timed = (
                    wp.zeros(timed, dtype=wp.float32, device=self.device),
                    wp.zeros(batch_size, dtype=wp.float32, device=self.device),
                )
                # the kept plans' samples, then their durations, in one buffer: one download returns both
                count = int(np.prod(timed))
                self._final_flat = wp.zeros(count + batch_size, dtype=wp.float32, device=self.device)
                self._final_timed = (self._final_flat[:count].reshape(timed), self._final_flat[count:])
                self._timed_time = wp.zeros(timed[:2], dtype=wp.float32, device=self.device)  # its samples' times
                self._timed_missing = wp.zeros(1, dtype=wp.int32, device=self.device)
                cast(SplineTimeOptimizer, self._time_optimizer).allocate(batch_size)  # its branch may never run eagerly
                # timed samples checked as run; the margin covers a 15 rad/s^2 arc's chord between 10 ms samples
                samples, robot = timed[1], self.robot
                movable = np.flatnonzero(robot.spec.collision_spheres_link_indices > 0)
                after_start = np.ones((samples, len(movable)), dtype=bool)
                after_start[0] = False
                state = robot.state(q=wp.zeros((n_total, samples, num_dofs), dtype=wp.float32, device=self.device))
                check = (
                    TrajectoryCollisionCost(
                        robot=robot,
                        scene=self._scene,
                        scene_indices=cast(GradientTrajectoryOptimizer, self._optimizers[-1])._scene_indices_buf,
                        num_frames=samples,
                        weight=1.0,
                        margin=5.0e-4,
                        sweep_steps=4,  # and between them: a fast sphere moves centimeters per sample
                        sphere_indices=movable,
                        frame_sphere_mask=after_start,
                    )
                    if self._scene is not None
                    else None
                )
                self._timed_check = (
                    VarValues({VarKey.ROBOT: state}),
                    check,
                    wp.zeros(
                        (n_total, check.residual_dim if check is not None else 1), dtype=wp.float32, device=self.device
                    ),
                    wp.zeros(n_total, dtype=wp.float32, device=self.device),
                )
            self._unscored = wp.full(n_total, 1.0e6, dtype=wp.float32, device=self.device)  # every seed infeasible
            self._stage_condition = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._retry_condition_stage = wp.zeros(1, dtype=wp.int32, device=self.device)
            # set when a round's first stage plans some query, which the later stages then follow (retries only)
            several = self._retry_enabled and len(self._optimizers) > 1
            self._finish_condition = wp.zeros(1, dtype=wp.int32, device=self.device) if several else None
        self._resplit_bufs = (
            wp.empty((n_total, frames, num_dofs), dtype=wp.float32, device=self.device),  # paths held, then resampled
            wp.empty((1, frames), dtype=wp.float32, device=self.device),  # each frame's need over every plan
            *(wp.empty(frames, dtype=wp.float32, device=self.device) for _ in range(2)),  # elapsed, at
            wp.empty((n_total, frames), dtype=wp_vec7, device=self.device),  # resampled base poses
        )
        # each optimizer's collision masks, which a waypoint split rewrites per frame
        self._checked_frames = wp.empty(frames, dtype=wp.int32, device=self.device)
        self._frame_masks = {
            optimizer: [
                (task, wp.array(task._frame_sphere_mask_np, dtype=wp.bool, device=self.device))
                for task in optimizer._collision_tasks
                if isinstance(task, TrajectoryCollisionCost)
            ]
            for optimizer in optimizers
        }
        for task, _ in (m for masks in self._frame_masks.values() for m in masks):
            if task.frame_sphere_mask is None:  # built on first use, after a split first writes it
                task.init_buffers(self.device)
        spec = self.robot.spec
        self._world_collision = self._scene.num_groups > 0 and spec.has_collision_spheres
        num_spheres = len(spec.collision_sphere_radii)
        self._eff_radii = wp.empty(num_spheres, dtype=wp.float32, device=self.device)
        self._eff_radii_revision = -1  # the spec's `sphere_revision` it holds; `_obstacle_distance` takes it anew

        def distance_bufs(q: wp.array) -> Tuple[RobotState, wp.array, wp.array]:  # state, sphere dists, scenes
            return (
                self.robot.state(q=q),
                wp.empty(q.size // num_dofs * num_spheres, dtype=wp.float32, device=self.device),
                wp.empty(q.size // num_dofs * num_spheres, dtype=wp.int32, device=self.device),
            )

        self._seed_bufs = None
        self._start_bufs = None
        self._start_distance = wp.full(batch_size, 1.0e9, dtype=wp.float32, device=self.device)
        if self._retry_enabled:
            self._retry_condition = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._retry_best_score = wp.empty(batch_size, dtype=wp.float32, device=self.device)
            if self._world_collision:
                self._seed_bufs = {}  # each detour's trajectory, its state, sphere distances and scenes, least distance
                for per in [p for p in self.config.init_detour_samples if p > 0]:  # 0: that round keeps its seeds
                    seeds_q = wp.zeros(
                        (n_total * per, self._num_frames, num_dofs), dtype=wp.float32, device=self.device
                    )
                    whole = seeds_q.size // num_dofs * num_spheres <= _SEED_QUERY_POINTS  # the state is the detours
                    q = seeds_q if whole else wp.zeros((n_total * per, num_dofs), dtype=wp.float32, device=self.device)
                    distance = wp.empty(n_total * per, dtype=wp.float32, device=self.device)
                    self._seed_bufs[per] = (seeds_q, *distance_bufs(q), distance)
                for _, state, dists, scene_pp, distance in self._seed_bufs.values():  # allocates: never in a branch
                    self._obstacle_distance(state, self._default_scene_indices, dists, scene_pp, distance)
                self._start_bufs = distance_bufs(wp.zeros((batch_size, num_dofs), dtype=wp.float32, device=self.device))
        self._batch_size = batch_size

    def _warmup_ik(self, batch_size: int):
        """Fix the goal IK's batch size and allocate its buffers: all `track` needs, and the trajectory stages none."""
        if self._ik_batch_size is not None:
            if batch_size != self._ik_batch_size:
                raise ValueError(f"Batch size mismatch: expected {self._ik_batch_size}, got {batch_size}")
            return
        self._ik_best_indices = wp.array(
            np.arange(batch_size, dtype=np.int32) * self.ik.num_solutions, dtype=wp.int32, device=self.device
        )
        identity = np.tile(np.float32([0, 0, 0, 1, 0, 0, 0]), (batch_size, 1))
        self._identity_base = wp.array(identity, dtype=wp_vec7, device=self.device)  # an unmounted fixed base's
        if batch_size > 1 and self.ik.config.solver.cuda_graph_mode == "full":
            self.ik.config.solver.cuda_graph_mode = "iter"
        self.ik.warmup(batch_size)
        self._ik_batch_size = batch_size

    def set_active_joint_mask(self, joint_mask: Sequence[float]):
        """Set which actuated joints IK and trajectory optimization may change.

        Args:
            joint_mask: One value per actuated joint, zero pins it; masks after the first solve must stay within it.
        """
        joint_mask_np = np.asarray(joint_mask, dtype=np.float32)
        cols = np.flatnonzero(joint_mask_np).astype(np.int32)
        if self._batch_size is None:  # the stages' templates are still unbuilt: a copy of each with these columns
            self._collision_cols = cols
            for stage in self.config.stages:
                for index, term in enumerate(stage.terms):
                    if isinstance(term, TrajectoryCollisionCost) and term.robot is None:
                        stage.terms[index] = copy.copy(term)
                        stage.terms[index]._active_cols_np = cols
        elif not np.isin(cols, self._collision_cols).all():
            raise ValueError("The first solve built the collision terms for fewer joints; set the widest mask before.")
        self._solve_graph = None
        self._active_joint_mask_np = joint_mask_np.copy()
        self._active_joint_mask_wp.assign(joint_mask_np)
        self.ik.set_active_joint_mask(joint_mask_np.tolist())
        if self.config.stages[0].method == "mppi":
            cast(MppiTrajectoryOptimizer, self._trajectory_optimizer).set_active_joint_mask(joint_mask_np)

    # --- internals ---
    def _build_target_q_per_candidate(
        self,
        T_world_target: Optional[wp.array],
        target_q: Optional[wp.array],
        scene_indices: wp.array,
        start_state: RobotState,
        seed_q: Optional[wp.array] = None,
        rest_q: Optional[wp.array] = None,
    ) -> wp.array:
        """Build joint or pose IK goal candidates, storing floating-base goals in `_target_base_per_candidate_buf`."""
        num_candidates = self._trajectory_optimizer.num_candidates
        num_dofs = self.robot.num_actuated_joints
        batch_size = start_state.batch_size
        n_total = batch_size * num_candidates
        self._ik_goal_state = None
        if target_q is not None or T_world_target is None:  # repeat joint-space goals, or hold the start
            warp_utils.repeat(
                target_q if target_q is not None else start_state.q,
                num_candidates,
                out=self._target_q_per_candidate_buf,
            )
            if self._floating:
                warp_utils.repeat(start_state.T_world_base, num_candidates, out=self._target_base_per_candidate_buf)
        else:  # solve pose-goal IK: sampled everywhere, or around the seed, else the start for a floating base or pins
            base = start_state.T_world_base if self._floating else None
            init_state = None
            if seed_q is not None or self._floating or np.any(self._active_joint_mask_np == 0.0):
                init_q = wp.clone(start_state.q if seed_q is None else seed_q)
                init_state = self.robot.state(q=init_q, T_world_base=base)
                wp.launch(  # pinned joints stay where they start
                    _pin_inactive_joints_kernel,
                    dim=init_q.shape,
                    inputs=[start_state.q, self._active_joint_mask_wp, 1, init_q],
                    device=self.device,
                )
            follow = seed_q is not None and rest_q is seed_q  # warm: rest at, and stay near, the last goal
            rest_state = init_state if rest_q is seed_q else None
            if rest_state is None and rest_q is not None:
                rest_state = self.robot.state(q=rest_q, T_world_base=base)
            target = cast(wp.array, T_world_target).reshape((batch_size, len(self.target_link_indices)))
            result = self.ik.solve(
                T_world_target=target,
                prev_state=init_state if follow else None,
                init_state=init_state,
                rest_state=None if self._floating else rest_state,  # a floating-base preset holds its own posture
                scene_indices=scene_indices,
                T_world_base=None if self._floating else start_state.T_world_base,
            )
            self._ik_goal_state = result
            self._ik_goal_q = result.q  # ranked: feasible goals first, nearest the start configuration first
            self._ik_valid_count = cast(  # only valid IK goals seed trajectories while there are any
                wp.array,
                cast(CompositeCost, self.ik._built[self._goal_score][0]).valid_count
                if self._num_ik_goal_candidates_total > 1
                else self._no_valid_count,
            )[:batch_size]  # (a count shared with another batch may be longer)
            wp.launch(
                _expand_ik_goal_candidates_kernel,
                dim=(n_total, num_dofs),
                inputs=[
                    self._ik_goal_q,
                    0,
                    self._num_ik_goal_candidates,
                    self._num_ik_goal_candidates_total,
                    num_candidates,
                    0,
                    self._ik_valid_count,
                    result.T_world_base,
                    self._target_q_per_candidate_buf,
                    self._target_base_per_candidate_buf,
                ],
                device=self.device,
            )

        return self._target_q_per_candidate_buf

    def _build_initial_trajectories(
        self,
        start_state: RobotState,
        target_q_per_candidate: wp.array,
        waypoint_layout: Optional[WaypointLayout] = None,
        round_index: int = 0,
    ) -> RobotState:
        """Each guess's waypoints, its own goal last, joined by straight lines; retry rounds redraw the detours.

        Args:
            start_state: Starts, and base poses for a floating base.
            target_q_per_candidate: Each guess's goal.
            waypoint_layout: The waypoints and how their segments behave; None: the starts to the goals.
            round_index: The retry round, which seeds the detours.
        """
        start_q = start_state.q
        if waypoint_layout is None:
            waypoint_layout = self._start_goal_layout._replace(
                q=start_q.reshape((start_q.shape[0], 1, start_q.shape[1]))
            )
        frames, locked = waypoint_layout.frames, waypoint_layout.locked
        if waypoint_layout.first_locked is not None:  # the seeds are the first stage's: its locks
            locked = waypoint_layout.first_locked
        num_candidates = self._trajectory_optimizer.num_candidates
        rows_q, rows_base = self._waypoint_bufs[frames.shape[0]]
        wp.launch(
            _pin_inactive_joints_kernel,
            dim=target_q_per_candidate.shape,
            inputs=[start_q, self._active_joint_mask_wp, num_candidates, target_q_per_candidate],
            device=self.device,
        )
        wp.launch(
            _waypoint_rows_kernel,
            dim=rows_q.shape,
            inputs=[
                waypoint_layout.q,
                target_q_per_candidate,
                start_state.T_world_base,
                self._target_base_per_candidate_buf,
                num_candidates,
            ],
            outputs=[rows_q, rows_base],
            device=self.device,
        )
        for index, after, pool_q, pool_base, valid in waypoint_layout.ik_picks:  # in order: each follows the last
            wp.launch(
                _pick_ik_kernel,
                dim=rows_q.shape[0],
                inputs=[pool_q, pool_base, valid, index, after],
                outputs=[rows_q, rows_base],
                device=self.device,
            )
        if round_index == 0 and waypoint_layout.resplit is not None:  # resplit by the time each line needs
            seed_inputs = [
                rows_q,
                frames,
                locked,
                self._joint_links,
                0,
                self._active_joint_mask_wp,
                self._joint_limits_wp,
                0.0,
            ]
            wp.launch(
                _seed_kernel,
                dim=self._traj_init.q.shape,
                inputs=[*seed_inputs, num_candidates, num_candidates, 0],
                outputs=[self._traj_init.q],
                device=self.device,
            )
            fixed, new_frames = waypoint_layout.resplit
            self._resplit_frames(self._traj_init.q, frames, fixed, new_frames)
            wp.copy(frames, new_frames)
        wp.launch(
            _seed_kernel,
            dim=self._traj_init.q.shape,
            inputs=[
                rows_q,
                frames,
                locked,
                self._joint_links,
                round_index,
                self._active_joint_mask_wp,
                self._joint_limits_wp,
                self.config.init_sample_range,
                num_candidates,
                1 if round_index == 0 else num_candidates // 2,
                int(round_index > 0),
            ],
            outputs=[self._traj_init.q],
            device=self.device,
        )
        if self._floating:
            wp.launch(
                _seed_base_kernel,
                dim=self._traj_init.T_world_base.shape,
                inputs=[rows_base, frames, waypoint_layout.known_base],
                outputs=[self._traj_init.T_world_base],
                device=self.device,
            )
        else:  # a fixed base stands on its start pose, the mount, at every frame
            out = self._traj_init.T_world_base.flatten()
            warp_utils.repeat(start_state.T_world_base, num_candidates * self._num_frames, out=out)
        self._traj_init.invalidate()
        return self._traj_init

    def _obstacle_distance(
        self,
        state: RobotState,
        scene_indices: wp.array,
        dists: wp.array,
        scene_pp: wp.array,
        distance: wp.array,
        reset: bool = True,
    ):
        """Least obstacle distance per group, negative in collision; optionally accumulate into the existing minima."""
        state.invalidate()
        self.robot.forward_kinematics(state)
        if reset:
            distance.fill_(1.0e9)
        if not self._world_collision:
            return
        spec = self.robot.spec
        if self._eff_radii_revision != spec.sphere_revision:  # its spheres moved (`set_collision_spheres`)
            radii = np.where(spec.collision_spheres_link_indices > 0, spec.collision_sphere_radii, -1.0e9)
            self._eff_radii.assign(radii.astype(np.float32))
            self._eff_radii_revision = spec.sphere_revision
        if not state.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(state)
        warp_utils.repeat(scene_indices, scene_pp.shape[0] // scene_indices.shape[0], out=scene_pp)
        self._scene.query_sdf(
            state.collision_sphere_centers_world.reshape(dists.shape),
            scene_indices=scene_pp,
            distance_only=True,
            out_signed_dists=dists,
        )
        wp.launch_tiled(
            _min_distance_kernel,
            dim=[distance.shape[0]],
            inputs=[dists, self._eff_radii, dists.shape[0] // distance.shape[0]],
            outputs=[distance],
            block_dim=256,
            device=self.device,
        )

    # --- optimization stages ---
    def _optimize(
        self,
        goal: PlanGoal,
        traj_init: RobotState,
        dt: float,
        waypoint_layout: Optional[WaypointLayout] = None,
        round_index: int = 0,
        state: Optional[PlanState] = None,
    ) -> Tuple[RobotState, wp.array]:
        """Run the optimizer stages in order on the candidate population, giving each query's best plan and score."""
        if waypoint_layout is not None:  # every round starts on the first split
            self._apply_split(self._frame_masks, waypoint_layout.frames, waypoint_layout)
        elif self._line is not None:  # a plan without waypoints has no lines
            self._line.axes.zero_()
        if self.config.stages[0].method == "mppi":  # a warm update starts from the distribution `state` keeps
            warm = state is not None and state.prev_q_traj is not None
            return cast(MppiTrajectoryOptimizer, self._trajectory_optimizer).solve(
                start_q=goal.start_q,
                T_world_target=goal.T_world_target,
                target_q=goal.target_q,
                traj_q_init=None if warm else traj_init.q,
                target_q_per_candidate=goal.target_q_per_candidate,
                scene_indices=goal.scene_indices,
                state=state,
                start_T_world_base=goal.start_T_world_base,
            )
        var = self._population
        population = cast(RobotState, var.get(VarKey.ROBOT))
        wp.copy(population.q, traj_init.q)
        wp.copy(population.T_world_base, traj_init.T_world_base)
        population.invalidate()
        self._timing.fill(dt)  # every round starts at its step
        if self.config.stage_timing.initial_dt_scale > 0.0:  # or at a multiple of its fastest seed's retime
            stage = cast(GradientTrajectoryOptimizer, self._optimizers[0])
            stage.project(var)
            minimum_dt = self.config.stage_retime.minimum_dt if self.config.stage_retime is not None else 0.0
            constant_step(
                population.q,
                *self._step_limits,
                self._retimes[0],
                self._fastest_step,
                self._unscored,
                stage.num_candidates,
            )
            self._timing.scale(self._fastest_step, self.config.stage_timing.initial_dt_scale, minimum_dt)
        _, scores = self._optimizers[0].solve(var, goal)
        if self._fallback is not None:  # the first stage's candidates, which the last stage's failures fall back to
            wp.copy(self._fallback[0], cast(RobotState, var.get(VarKey.ROBOT)).q)
            wp.copy(self._fallback[1], self._optimizers[0].candidate_scores)
        late = round_index > self.config.max_retries - _FULL_LAST_ROUNDS
        if self._finish_condition is not None and wp.get_device(self.device).is_capturing and not late:
            # a first stage planning nothing is rarely rescued (one in ten): skip the rest, save late or eager rounds
            self._finish_condition.zero_()
            wp.launch(
                _score_condition_kernel,
                dim=scores.shape[0],
                inputs=[scores, 1],
                outputs=[self._finish_condition],
                device=self.device,
            )
            wp.capture_if(
                self._finish_condition,
                on_true=self._finish_round,
                on_false=self._skip_round,
                var=var,
                goal=goal,
                waypoint_layout=waypoint_layout,
                round_index=round_index,
            )
        else:
            self._finish_round(var, goal, waypoint_layout, round_index)
        return self._optimizers[-1].best

    def _skip_round(self, var: VarValues, goal: PlanGoal, waypoint_layout: Optional[WaypointLayout], round_index: int):
        """End a round at its first stage: the last stage's best plans become the first's, untimed and infeasible."""
        (state, scores), (last_state, last_scores) = self._optimizers[0].best, self._optimizers[-1].best
        wp.copy(last_state.q, state.q)
        if self._floating:
            wp.copy(last_state.T_world_base, state.T_world_base)
        wp.copy(last_scores, scores)
        if self._rank_time_optimizer is not None:
            self._round_timed[1].fill_(-1.0)
        last_state.invalidate()

    def _finish_round(
        self, var: VarValues, goal: PlanGoal, waypoint_layout: Optional[WaypointLayout], round_index: int
    ):
        """The stages after the first, then the time-optimal ranking, into the last stage's best plans."""
        best, scores = self._optimizers[0].best
        for index in range(1, len(self._optimizers)):
            previous, stage = self._optimizers[index - 1], self._optimizers[index]
            # resplit by the time the first stage's best paths need, and resample every candidate onto the new frames
            resplit = waypoint_layout.resplit if waypoint_layout is not None else None
            if index == 1 and resplit is not None and self.config.stages[1].method != "mppi":
                (fixed, new_frames), (resampled_q, _, _, at, resampled_base) = resplit, self._resplit_bufs
                # retry rounds reuse the first round's split, so every plan shares one
                if round_index == 0:
                    self._resplit_frames(previous.best[0].q, waypoint_layout.frames, fixed, new_frames)
                population = cast(RobotState, var.get(VarKey.ROBOT))
                wp.launch(
                    _resample_kernel,
                    dim=population.q.shape,
                    inputs=[population.q, at],
                    outputs=[resampled_q],
                    device=self.device,
                )
                wp.copy(population.q, resampled_q)
                if self._floating:
                    wp.launch(
                        _resample_base_kernel,
                        dim=resampled_base.shape,
                        inputs=[population.T_world_base, at],
                        outputs=[resampled_base],
                        device=self.device,
                    )
                    wp.copy(population.T_world_base, resampled_base)
                population.invalidate()
                optimizers = [*self._optimizers[1:], *self._retry_optimizers.values()]
                self._apply_split(optimizers, new_frames, waypoint_layout)
            # the later stages hold lines on their joint-space lines, each frame as far along as the first stage ran it
            if index == 1 and self._line is not None and waypoint_layout is not None:
                population = cast(RobotState, var.get(VarKey.ROBOT))
                population.invalidate()
                self.robot.forward_kinematics(population)
                split = resplit[1] if resplit is not None else waypoint_layout.frames
                line = self._line
                wp.launch(
                    _line_reseed_kernel,
                    dim=population.q.shape,
                    inputs=[population.T_world_link, split, line.axes, line.frame_indices, self._joint_links],
                    outputs=[population.q],
                    device=self.device,
                )
                population.invalidate()
            if self.config.stage_timing.dt_scale > 0.0:  # the previous stage's retime of its fastest feasible candidate
                constant_step(
                    cast(RobotState, var.get(VarKey.ROBOT)).q,
                    *self._step_limits,
                    self._retimes[index - 1],
                    self._fastest_step,
                    previous.candidate_scores,
                    stage.num_candidates,
                )
                minimum_dt = self.config.stage_retime.minimum_dt
                self._timing.scale(self._fastest_step, self.config.stage_timing.dt_scale, minimum_dt)
            previous_scores = previous.best[1]
            best, scores = stage.solve(var, goal)
            if index in self._retry_optimizers:  # retries only follow a stage that planned some query
                self._retry_optimizers[index].prepare(self._population, goal)  # a branch cannot set a solver up
                self._stage_condition.zero_()
                wp.launch(
                    _score_condition_kernel,
                    dim=previous_scores.shape[0],
                    inputs=[previous_scores, 1],
                    outputs=[self._stage_condition],
                    device=self.device,
                )
                wp.capture_if(self._stage_condition, self._retry_stage, index=index, goal=goal)
        if self._rank_time_optimizer is not None:  # rank the feasible candidates by their time-optimal duration
            stage, population_q = self._optimizers[-1], cast(RobotState, var.get(VarKey.ROBOT)).q
            candidate_scores = stage.candidate_scores
            if self._fallback is not None:
                first_q, first_scores, candidate_scores = self._fallback
                wp.launch(
                    _fallback_kernel,
                    dim=population_q.shape[:2],
                    inputs=[population_q, stage.candidate_scores, first_q, first_scores],
                    outputs=[candidate_scores],
                    device=self.device,
                )
            timed_q, span = self._rank_time_optimizer.solve(population_q)
            timed_var, check, residual, penetration = self._timed_check
            penetration.zero_()
            if check is not None:  # a candidate whose timed samples touch the scene is not feasible
                timed_state = cast(RobotState, timed_var.get(VarKey.ROBOT))
                wp.copy(timed_state.q, timed_q)
                timed_state.invalidate()
                check.compute_weighted_residual(timed_var, out_residual=residual)
                wp.launch(_accumulate_row_max_kernel, residual.shape, [residual], [penetration], device=self.device)
            # nor one whose samples' finite-difference derivatives pass a limit
            self._rank_time_optimizer.accumulate_limit_excess(penetration)
            wp.launch(
                _select_fastest_kernel,
                dim=(best.q.shape[0], max(timed_q.shape[1], best.q.shape[1])),
                inputs=[population_q, candidate_scores, timed_q, self._rank_time_optimizer.duration, span, penetration],
                outputs=[best.q, scores, *self._round_timed],
                device=self.device,
            )
            best.invalidate()

    def _time_final_plans(self):
        q, duration = cast(SplineTimeOptimizer, self._time_optimizer).solve(self._final_state.q)
        wp.copy(self._final_timed[0], q)
        wp.copy(self._final_timed[1], duration)

    def _keep_timed(self, scores: wp.array, best_score: wp.array, strict: bool):
        """Keep this round's time-optimal plans where its plans are kept: scores below `best_score` (or equal)."""
        if self._rank_time_optimizer is None:
            return
        timed_q, duration = self._round_timed
        wp.launch(
            _keep_timed_kernel,
            dim=timed_q.shape[:2],
            inputs=[scores, best_score, int(strict), timed_q, duration],
            outputs=[*self._final_timed, self._timed_missing],
            device=self.device,
        )

    def _resplit_frames(self, path: wp.array, frames: wp.array, fixed: wp.array, new_frames: wp.array):
        """Waypoint frames spread by the time each part of `path` needs under the limits, and each new frame's place."""
        held, need, elapsed, at, _ = self._resplit_bufs
        wp.launch(_hold_kernel, dim=path.shape, inputs=[path, frames, fixed], outputs=[held], device=self.device)
        need.zero_()
        wp.launch(
            _step_need_kernel,
            dim=path.shape[:2],
            inputs=[held, self._velocity_limits_wp, self.config.acceleration_limit, self.config.jerk_limit],
            outputs=[need],
            device=self.device,
        )
        wp.launch(
            _resplit_kernel, dim=1, inputs=[need, frames, fixed, elapsed], outputs=[new_frames, at], device=self.device
        )

    def _apply_split(self, optimizers: Iterable, frames: wp.array, waypoint_layout: WaypointLayout):
        """Hold a split's waypoints on `frames`, and check collision where its segments ask, in each optimizer."""
        check, lock_goal = waypoint_layout.check_collision, waypoint_layout.lock_goal
        for optimizer in optimizers:  # attached objects and relative poses follow their segments too
            locked = waypoint_layout.locked  # (the first stage's lines: free on the line term)
            if optimizer is self._optimizers[0] and waypoint_layout.first_locked is not None:
                locked = waypoint_layout.first_locked
            wp.launch(
                _frame_flags_kernel,
                dim=self._num_frames,
                inputs=[frames, locked, check, lock_goal, *cast(tuple, waypoint_layout.segment_items)],
                outputs=[
                    optimizer.locked_frames,
                    self._checked_frames,
                    self._sphere_active,
                    self._reference_frames,
                ],
                device=self.device,
            )
            for task, base in self._frame_masks[optimizer]:
                wp.launch(
                    _collision_mask_kernel,
                    dim=base.shape,
                    inputs=[base, self._checked_frames, self._sphere_active, task._sphere_indices_wp],
                    outputs=[task.frame_sphere_mask],
                    device=self.device,
                )
        line, lines = self._line, self._line_segments
        if line is not None and lines is not None and lines[0].shape[1] == frames.shape[0] - 1:  # this solve's lines
            dim = line.axes.shape[:3]
            wp.launch(
                _line_frames_kernel,
                dim=dim,
                inputs=[frames, *lines],
                outputs=[line.target_positions, line.axes],
                device=self.device,
            )
        elif line is not None:  # a plan without lines
            line.axes.zero_()

    def _retry_stage(self, index: int, goal: PlanGoal, attempt: int = 0):
        """Retry failed stage `index` with larger steps; nested branches skip remaining retries on success."""
        stage, retry = self._optimizers[index], self._retry_optimizers[index]
        if attempt > 0:
            scale = self.config.stage_timing.dt_scale * 1.025**attempt  # each retry's step 2.5% longer
            self._timing.scale(self._fastest_step, scale, self.config.stage_retime.minimum_dt)
            retry.solve(self._population, goal)
            (state, scores), (retry_state, retry_scores) = stage.best, retry.best
            self._retry_condition_stage.zero_()
            lanes = 32 if wp.get_device(self.device).is_cuda else 1
            wp.launch(  # each query keeps its better plan; the condition flags any still infeasible
                _set_best_retry_result_kernel,
                dim=(scores.shape[0], lanes),
                block_dim=lanes,
                inputs=[
                    retry_scores,
                    retry_state.q,
                    retry_state.T_world_base,
                    self._start_distance,
                    scores,
                    self._retry_condition_stage,
                ],
                outputs=[state.q, state.T_world_base],
                device=self.device,
            )
        else:
            self._retry_condition_stage.zero_()
            wp.launch(
                _score_condition_kernel,
                dim=stage.best[1].shape[0],
                inputs=[stage.best[1], 0],
                outputs=[self._retry_condition_stage],
                device=self.device,
            )
        if attempt < self.config.stage_timing.retries:
            wp.capture_if(self._retry_condition_stage, self._retry_stage, index=index, goal=goal, attempt=attempt + 1)

    # --- planning ---
    def _attempt(
        self,
        round_index: int,
        start_state: RobotState,
        T_world_target: Optional[wp.array],
        target_q: Optional[wp.array],
        scene_indices: wp.array,
        target_q_per_candidate: wp.array,
        waypoint_layout: Optional[WaypointLayout],
        retries: int,
        state: Optional[PlanState] = None,
    ):
        """One optimization round: retries reseed pose goals from the IK funnel and redraw every guess's detours."""
        start_q = start_state.q
        batch_size = start_q.shape[0]
        num_candidates = self._trajectory_optimizer.num_candidates
        num_dofs = self.robot.num_actuated_joints
        mppi = self.config.stages[0].method == "mppi"
        if round_index > 0 and T_world_target is not None:  # reseed: this round's slice of the refined IK pool
            wp.launch(
                _expand_ik_goal_candidates_kernel,
                dim=(batch_size * num_candidates, num_dofs),
                inputs=[
                    self._ik_goal_q,
                    round_index * self._num_ik_goal_candidates,
                    self._num_ik_goal_candidates,
                    self._num_ik_goal_candidates_total,
                    num_candidates,
                    round_index % 2,  # odd rounds detour to the best goals, even ones to this round's own
                    self._ik_valid_count,
                    self._ik_goal_state.T_world_base,
                    target_q_per_candidate,
                    self._target_base_per_candidate_buf,
                ],
                device=self.device,
            )
        if mppi and state is not None and state.prev_q_traj is not None:  # a warm MPPI update starts from its plan
            wp.launch(
                _pin_inactive_joints_kernel,
                dim=target_q_per_candidate.shape,
                inputs=[start_q, self._active_joint_mask_wp, num_candidates, target_q_per_candidate],
                device=self.device,
            )
        else:
            self._build_initial_trajectories(start_state, target_q_per_candidate, waypoint_layout, round_index)
        if state is not None and not mppi and round_index == 0:  # the goal the next IK starts at, and the history
            if state.prev_goal_q is None:
                state.prev_goal_q = wp.empty((batch_size, num_dofs), dtype=wp.float32, device=self.device)
            if state.q_history is None:
                state.q_history = wp.zeros((batch_size, 3, num_dofs), dtype=wp.float32, device=self.device)
                state.history_count = 0
            goals = target_q_per_candidate.reshape((batch_size, num_candidates, num_dofs))
            wp.copy(state.prev_goal_q, goals[:, 0])
            wp.launch(
                _append_q_history_kernel, dim=start_q.shape, inputs=[state.q_history, start_q], device=self.device
            )
            state.history_count = min(state.history_count + 1, 3)
        layout = waypoint_layout or self._start_goal_layout
        per = self.config.init_detour_samples[0 if round_index == 0 else 1]
        if (
            self._seed_bufs is not None and retries and per > 0
        ):  # detours: many paths of growing detour through the range
            seeds_q, seeds_state, sphere_dists, scene_pp, seed_distance = self._seed_bufs[per]
            wp.launch(
                _seed_kernel,
                dim=seeds_q.shape,
                inputs=[
                    self._waypoint_bufs[layout.frames.shape[0]][0],
                    layout.frames,
                    layout.locked if layout.first_locked is None else layout.first_locked,
                    self._joint_links,
                    round_index,
                    self._active_joint_mask_wp,
                    self._joint_limits_wp,
                    1.0,
                    num_candidates,
                    0,
                    1,
                ],
                outputs=[seeds_q],
                device=self.device,
            )
            seed_distance.fill_(1.0e9)
            whole = seeds_state.q.ptr == seeds_q.ptr  # every frame of every detour in one query
            for frame in [None] if whole else range(self._num_frames):  # a guess's detours share its base path
                if frame is not None:
                    wp.copy(seeds_state.q, seeds_q[:, frame, :])
                T = self._traj_init.T_world_base
                warp_utils.repeat(T if frame is None else T[:, frame], per, out=seeds_state.T_world_base)
                self._obstacle_distance(seeds_state, scene_indices, sphere_dists, scene_pp, seed_distance, reset=False)
            lanes = 32 if self.device.is_cuda else 1
            wp.launch(
                _set_detour_seed_kernel,
                dim=batch_size * num_candidates * lanes,
                inputs=[
                    seeds_q,
                    seed_distance,
                    per,
                    num_candidates,
                    num_candidates // 2,
                    target_q_per_candidate,
                    lanes,
                    self._traj_init.q,
                ],
                device=self.device,
            )
        goal = PlanGoal(
            start_q,
            T_world_target,
            target_q if round_index == 0 else None,
            target_q_per_candidate,
            scene_indices,
            None if state is None else state.q_history,
            0 if state is None else state.history_count,
            self._active_joint_mask_np,
            start_state.T_world_base,
        )
        best, scores = self._optimize(goal, self._traj_init, self.config.dt, waypoint_layout, round_index, state)
        if retries == 0:
            wp.copy(self._final_state.q, best.q)
            wp.copy(self._final_state.T_world_base, best.T_world_base)
            self._keep_timed(scores, scores, strict=False)
            return
        self._keep_timed(scores, self._retry_best_score, strict=True)  # (before the plans it keeps: strictly better)
        self._retry_condition.fill_(0)
        lanes = 32 if wp.get_device(self.device).is_cuda else 1
        wp.launch(  # a block per query
            _set_best_retry_result_kernel,
            dim=(batch_size, lanes),
            block_dim=lanes,
            inputs=[
                scores,
                best.q,
                best.T_world_base,
                self._start_distance,
                self._retry_best_score,
                self._retry_condition,
                self._final_state.q,
                self._final_state.T_world_base,
            ],
            device=self.device,
        )
        if round_index < retries:  # the next round nests in this one's branch: a plan found skips all the rest at once
            wp.capture_if(
                self._retry_condition,
                self._attempt,
                round_index=round_index + 1,
                start_state=start_state,
                T_world_target=T_world_target,
                target_q=target_q,
                scene_indices=scene_indices,
                target_q_per_candidate=target_q_per_candidate,
                waypoint_layout=waypoint_layout,
                retries=retries,
                state=state,
            )

    def _plan(
        self,
        start_state: RobotState,
        T_world_target: Optional[wp.array],
        target_q: Optional[wp.array],
        seed_q: Optional[wp.array],
        rest_q: Optional[wp.array],
        scene_indices: wp.array,
        state: Optional[PlanState] = None,
        waypoint_layout: Optional[WaypointLayout] = None,
    ):
        """Plan every query into the final state: goal IK, then each round's seeds and stages; `state` warm-starts."""
        radii = self._radii if waypoint_layout is not None else None
        if radii is not None:  # goal IK checks the spheres the last segment checks
            spheres = cast(tuple, cast(WaypointLayout, waypoint_layout).segment_items)[0]
            inputs = (radii[1], spheres, spheres.shape[0] - 1)
            wp.launch(_held_radii_kernel, radii[0].shape, inputs, [radii[0]], device=self.device)
        targets = self._build_target_q_per_candidate(
            T_world_target, target_q, scene_indices, start_state, seed_q=seed_q, rest_q=rest_q
        )
        if radii is not None:
            wp.copy(*radii)
        # retries draw new detours, and pose goals new goal IK candidates, over the full batch
        retries = self.config.max_retries if self._retry_enabled else 0
        if retries:
            self._retry_best_score.fill_(1.0e30)
            if self._start_bufs is not None:
                distance_state, dists, scene_pp = self._start_bufs
                wp.copy(distance_state.q, start_state.q)
                wp.copy(distance_state.T_world_base, start_state.T_world_base)
                self._obstacle_distance(distance_state, scene_indices, dists, scene_pp, self._start_distance)
        self._attempt(0, start_state, T_world_target, target_q, scene_indices, targets, waypoint_layout, retries, state)
        self._final_state.invalidate()

    @property
    def _graph_revision(self) -> Tuple[int, int]:
        """What a captured graph holds beyond its inputs: the scene's geometry resources and the robot's spheres."""
        return self._scene.graph_revision, self.robot.spec.sphere_revision

    def _capture(self, run: Callable, *args: Any) -> Any:
        """`run(*args)` recorded as one CUDA graph, set up outside it first: run once, then every stage's solver."""
        run(*args)
        # a solver set up anew syncs, so none may inside the capture: those in branches that run skipped too
        for stage in (*self._optimizers, *self._retry_optimizers.values()):
            if stage._solver is not None:
                stage._solver.prepare()
        with wp.ScopedCapture(device=self.device) as capture:
            run(*args)
        return capture.graph

    def _replay(self, key: tuple, inputs: Sequence[Optional[wp.array]], run: Callable, fresh: int) -> tuple:
        """Run `run(*inputs)` as one CUDA graph, recorded for each new `key`; a replay copies in the first `fresh`."""
        if self._solve_graph is None or self._solve_graph[0] != key:
            saved = tuple(None if x is None else wp.clone(x) for x in inputs)  # the buffers the graph reads
            self._solve_graph = (key, saved, self._capture(run, *saved))
        else:
            for destination, source in zip(self._solve_graph[1][:fresh], inputs[:fresh]):
                if source is not None:
                    wp.copy(destination, source)
        wp.capture_launch(self._solve_graph[2])
        return self._solve_graph[1]

    def _retime(self, q: wp.array, frames: wp.array, seconds: wp.array, fixed: Optional[wp.array], time: wp.array):
        """Set `time` to plans `q`'s frame times under the last retime; `fixed` segments (1) keep their `seconds`."""
        device = self.device
        if fixed is not None:  # held still through them, so their moves set no other step
            held = cast(wp.array, self._resplit_bufs[0][: q.shape[0]])
            wp.launch(_hold_kernel, q.shape, [q, frames, fixed], [held], device=device)
            q = held
        buffers = self.__dict__.get("_retime_buffers")
        fits = buffers is not None and buffers[0].shape[0] >= q.shape[0] and buffers[0].shape[1] == q.shape[1]
        buffers = buffers if fits else None  # (`track`'s plans: their own frame count)
        retime(q, *self._step_limits, self._retimes[-1], frames, seconds, time, buffers)

    # --- solve ---
    def solve(
        self,
        start_q: wp.array,
        *,
        start_T_world_base: Optional[wp.array] = None,
        T_world_target: Optional[wp.array] = None,
        target_q: Optional[wp.array] = None,
        seed_q: Optional[wp.array] = None,
        scene_indices: Optional[wp.array] = None,
        state: Optional[PlanState] = None,
    ) -> MotionPlanResult[wp.array]:
        """Plan batched Warp trajectories from the starts to their goals; the NumPy and Torch APIs wrap it.

        Args:
            start_q: Start joints `(batch, dofs)`.
            start_T_world_base: Base poses `wp_vec7` `(batch,)`: a floating base's start, or a fixed base's mount.
            T_world_target: Pose goals `wp_vec7`, `(batch,)` or `(batch, target links)`; goal IK turns them into joints.
            target_q: Joint goals `(batch, dofs)`, in place of a pose goal's IK; with neither goal, the start is held.
            seed_q: Optional goal IK initialization `(batch, dofs)`; else a pose goal's starts at `state`'s last goal.
            scene_indices: Optional scene index per query `(batch,)`; defaults to zero.
            state: Optional `PlanState` the solve updates for the next one, which starts where this plan was followed.

        Returns:
            The plan in borrowed buffers that the next solve overwrites; the first solve fixes the batch size.
        """
        device, queries = self.device, start_q.shape[0]
        mounted = start_T_world_base is not None  # a given base: a floating base's start, or a fixed base's mount
        if mounted and (start_T_world_base.dtype != wp_vec7 or start_T_world_base.shape != (queries,)):
            raise ValueError(
                f"start_T_world_base must be a ({queries},) wp_vec7 array, got {start_T_world_base.shape}."
            )
        batch = max(queries, self._batch_size or 0)
        if batch > queries:  # fewer queries than the batch: the last one repeats
            rows = wp.array(np.minimum(np.arange(batch), queries - 1), dtype=wp.int32, device=device)
            start_q = warp_utils.gather(start_q, rows)
            start_T_world_base, T_world_target, target_q, seed_q, scene_indices = (
                None if x is None else warp_utils.gather(x, rows)
                for x in (start_T_world_base, T_world_target, target_q, seed_q, scene_indices)
            )
        self.warmup(batch)
        base = start_T_world_base if mounted else self._identity_base  # an input, so a captured solve reads it
        scene_indices = self._default_scene_indices if scene_indices is None else scene_indices
        joint_goal = target_q is not None or T_world_target is None
        capturing = device.is_cuda and wp.get_stream(device).is_capturing
        # gradient stages hold the start and, per `lock_goal`, a joint goal; MPPI only one-shot (replanning shifts it)
        locks = (joint_goal and self.config.lock_goal, state is None)
        if locks != self._held_goal:
            if capturing:
                raise RuntimeError("A captured solve cannot change its goal type or `state` use: solve once first.")
            for optimizer in (*self._optimizers, *self._retry_optimizers.values()):
                held = isinstance(optimizer, GradientTrajectoryOptimizer) or state is None
                optimizer.set_lock_frames(((0,) + (-1,) * locks[0]) if held else ())
            self._held_goal = locks
        # a pose goal's IK starts (but for a given `seed_q`) and rests at the last goal a gradient plan in `state` hit
        previous = None if state is None or joint_goal else state.prev_goal_q
        seed = previous if seed_q is None else seed_q
        rest = previous if previous is not None and self.ik.num_solutions == 1 else start_q
        stage = self.config.stages[0]
        timed = self._time_optimizer is not None and state is None  # a one-shot spline plan's time-optimal timing

        def run(
            start_q: wp.array,
            base: wp.array,
            T_world_target: Optional[wp.array],
            target_q: Optional[wp.array],
            seed_q: Optional[wp.array],
            scene_indices: wp.array,
            rest_q: Optional[wp.array] = None,
        ):
            start_state = self.robot.state(q=start_q, T_world_base=base)
            rest_q = start_q if rest_q is None else rest_q
            if timed:
                self._timed_missing.zero_()
            self._plan(start_state, T_world_target, target_q, seed_q, rest_q, scene_indices, state)
            if timed:  # the kept plans' time-optimal timing; a plan the rounds could not time is timed now
                wp.capture_if(self._timed_missing, self._time_final_plans)
            elif state is None:  # each plan's frame times under the last retime
                self._retime(
                    self._final_state.q, self._start_goal_layout.frames, self._no_seconds, None, self._time_traj
                )

        # a warm MPPI update with a joint goal replays one graph reading planner-owned input copies; problems share it
        steady = (
            stage.method == "mppi"
            and state is not None
            and state.prev_q_traj is not None
            and joint_goal
            and device.is_cuda
            and not capturing
            and not cast(MppiTrajectoryOptimizerConfig, stage).fresh_noise
        )
        inputs = (start_q, base, T_world_target, target_q, seed, scene_indices)
        if steady:  # pragma: no cover (CUDA graphs)
            assert state is not None
            fields = ("prev_q_traj", "prev_start_q", "mean_action")
            inputs = (start_q, base, T_world_target, target_q, scene_indices)
            shapes = tuple(None if a is None else a.shape for a in inputs)
            shapes += tuple(None if getattr(state, f) is None else getattr(state, f).shape for f in fields)
            shapes += (self._graph_revision,)  # (swapped geometry resources or moved spheres: a graph afresh)
            rec = self._steady_record
            if rec is None or rec[0] != shapes:
                own = [None if a is None else wp.empty_like(a) for a in inputs]
                held = {f: getattr(state, f) for f in fields}
                own_state = PlanState(**{f: None if a is None else wp.empty_like(a) for f, a in held.items()})
                rec = [shapes, own, own_state, None, None]
                self._steady_record = rec
            _, own, own_state, graph, copies = rec
            # the copies in and out are recorded too, for the caller's buffers: a problem's ticks reuse them
            pairs_in = [(d, a) for d, a in zip(own, inputs) if a is not None]
            pairs_in += [(getattr(own_state, f), getattr(state, f)) for f in fields if getattr(state, f) is not None]
            pairs_out = [(getattr(state, f), getattr(own_state, f)) for f in fields if getattr(state, f) is not None]
            copy_key = tuple((d.ptr, a.ptr) for d, a in pairs_in)
            if copies is None or copies[0] != copy_key:
                graphs = []
                for pairs in (pairs_in, pairs_out):
                    with wp.ScopedCapture(device=device) as capture:
                        for d, a in pairs:
                            wp.copy(d, a)
                    graphs.append(capture.graph)
                rec[4] = copies = (copy_key, *graphs)
            wp.capture_launch(copies[1])
            if graph is None:
                start_own = self.robot.state(q=own[0], T_world_base=own[1])
                rec[3] = graph = self._capture(self._plan, start_own, own[2], own[3], None, own[0], own[4], own_state)
                wp.capture_launch(copies[1])  # (its inputs again: the run before the capture moved its state)
            wp.capture_launch(graph)
            wp.capture_launch(copies[2])
        elif self.config.cuda_graph == "solve" and device.is_cuda and not capturing and state is None:
            key = (self._graph_revision, tuple(None if x is None else x.shape for x in inputs))
            self._replay(key, inputs, run, len(inputs))
            # a plain start-to-pose plan: `solve_numpy` refreshes the next one's inputs of its shape and replays it
            plain = timed and T_world_target is not None and target_q is None and seed is None and not mounted
            self._plain_replay = (self._solve_graph, queries, self._graph_revision) if plain else None
        else:
            run(*inputs, rest_q=rest)
        self._final_state.invalidate()
        if timed:  # the plans' time-optimal samples, evenly over their span
            span = [self._final_timed[1], 0.0]
            wp.launch(_uniform_times_kernel, self._timed_time.shape, span, [self._timed_time], device=device)
        elif state is not None:  # a replanning tick executes its plan's next frame: no retime, its planning steps
            step = [None, self.config.dt]
            wp.launch(_uniform_times_kernel, self._time_traj.shape, step, [self._time_traj], device=device)

        def queried(x: wp.array) -> wp.array:  # the queries' rows: a padded batch's first, else the buffer itself
            return x if batch == queries else x[:queries]  # pyright: ignore[reportReturnType]  # a slice is an array

        if timed:
            return MotionPlanResult(q_traj=queried(self._final_timed[0]), time_traj=queried(self._timed_time))
        return MotionPlanResult(
            q_traj=queried(self._final_state.q),
            time_traj=queried(self._time_traj),
            T_world_base_traj=queried(self._final_state.T_world_base) if self._floating or mounted else None,
        )

    def solve_numpy(
        self,
        start_q: np.ndarray,
        *,
        start_T_world_base: Optional[np.ndarray] = None,
        T_world_target: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
        target_q: Optional[np.ndarray] = None,
        seed_q: Optional[np.ndarray] = None,
        scene_indices: Optional[np.ndarray] = None,
        state: Optional[PlanState] = None,
    ) -> MotionPlanResult[np.ndarray]:
        """NumPy wrapper for `solve`: 4x4 or 7D poses, per target link or by link name; unbatched values broadcast."""
        device, links = self.device, len(self.target_link_indices)
        T = None if T_world_target is None else self._poses_numpy(T_world_target)
        values = [
            np.atleast_2d(np.asarray(x, np.float32)) if x is not None else None for x in (start_q, target_q, seed_q)
        ]
        base = None if start_T_world_base is None else np.atleast_2d(np.asarray(start_T_world_base, np.float32))
        scenes = None if scene_indices is None else np.atleast_1d(np.asarray(scene_indices, np.int32))
        batch = max(len(a) for a in (*values, T, base, scenes) if a is not None)
        replay = cast(tuple, self._plain_replay)  # None, or a plain plan's graph, queries and `_graph_revision`
        plain = T is not None and values[1] is None and values[2] is None and base is None and state is None
        plain = plain and replay is not None and replay[0] is self._solve_graph and self._held_goal == (False, True)
        if plain and replay[2] == self._graph_revision and batch == replay[1] == self._batch_size:
            # the last plan's shape: refresh the start, goal and scenes the graph reads, and replay it
            inputs, graph = replay[0][1], replay[0][2]
            dofs, poses = values[0].shape[1], 7 * links
            stage = self.__dict__.get("_replay_stage")
            if stage is None or stage[0] is not replay[0]:  # pinned buffers: one upload in, one download out
                host = wp.empty((batch, dofs + poses + 1), dtype=wp.float32, device="cpu", pinned=True)
                staged = wp.empty_like(host, device=device)
                goal_floats = wp.array(ptr=inputs[2].ptr, shape=(batch, poses), dtype=wp.float32, device=device)
                unpack = wp.launch(
                    _unpack_replay_kernel,
                    batch,
                    [staged],
                    [inputs[0], goal_floats, inputs[5]],
                    device=device,
                    record_cmd=True,
                )
                download = wp.empty(self._final_flat.shape, dtype=wp.float32, device="cpu", pinned=True)
                flat, count = download.numpy(), self._final_timed[0].size
                views = (flat[:count].reshape(self._final_timed[0].shape), flat[count:], host.numpy())
                stage = self._replay_stage = (replay[0], host, staged, unpack, goal_floats, download, views)
            host_values = stage[6][2]
            host_values[:, :dofs] = values[0]
            host_values[:, dofs:-1] = cast(np.ndarray, T).reshape(-1, poses)
            host_values[:, -1] = 0 if scenes is None else scenes
            wp.copy(stage[2], stage[1])
            stage[3].launch()
            wp.capture_launch(graph)
            wp.copy(stage[5], self._final_flat)
            wp.synchronize_device(device)
            q_traj, span = stage[6][0][:batch].copy(), stage[6][1][:batch]
            return MotionPlanResult(q_traj, np.outer(span, np.linspace(0.0, 1.0, q_traj.shape[1], dtype=np.float32)))
        uploads = self.__dict__.setdefault("_numpy_uploads", {})  # device buffers reused across calls, by role

        def array(value: Optional[np.ndarray], dtype=wp.float32, role: str = "") -> Optional[wp.array]:
            if value is None:
                return None
            value = np.ascontiguousarray(  # unbatched values broadcast
                value if len(value) == batch else np.broadcast_to(value, (batch, *value.shape[1:]))
            )
            key = (role, value.shape, dtype)
            if key not in uploads:
                uploads[key] = wp.empty(value.shape[: value.ndim - (dtype == wp_vec7)], dtype=dtype, device=device)
            uploads[key].assign(value)
            return uploads[key]

        result = self.solve(
            cast(wp.array, array(values[0], role="start")),
            start_T_world_base=array(base, wp_vec7, "base"),
            T_world_target=array(None if T is None else T[:, 0] if links == 1 else T, wp_vec7, "goal"),
            target_q=array(values[1], role="target"),
            seed_q=array(values[2], role="seed"),
            scene_indices=array(scenes, wp.int32, "scenes"),
            state=state,
        )
        return MotionPlanResult(  # owned copies: a CPU array's `numpy()` is a view of a buffer the next solve reuses
            q_traj=cast(wp.array, result.q_traj).numpy().copy(),
            time_traj=cast(wp.array, result.time_traj).numpy().copy(),
            T_world_base_traj=None if result.T_world_base_traj is None else result.T_world_base_traj.numpy().copy(),
        )

    def _poses_numpy(self, T_world_target: Union[np.ndarray, Dict[str, np.ndarray]]) -> np.ndarray:
        """The target links' poses `(batch, links, 7)` from 4x4 or 7D poses, per target link or by link name."""
        if isinstance(T_world_target, dict):  # the target links' poses by name, in their order
            names = [self.robot.link_names[i] for i in self.target_link_indices]
            if set(names) - set(T_world_target):
                raise ValueError(f"A goal dict must name every target link: {names}.")
            T_world_target = np.stack(np.broadcast_arrays(*(_pose7(T_world_target[n]) for n in names)), axis=-2)
        return _pose7(T_world_target).reshape(-1, len(self.target_link_indices), 7)

    def solve_torch(
        self,
        start_q: "torch.Tensor",
        *,
        start_T_world_base: Optional["torch.Tensor"] = None,
        T_world_target: Optional[Union["torch.Tensor", Dict[str, "torch.Tensor"]]] = None,
        target_q: Optional["torch.Tensor"] = None,
        seed_q: Optional["torch.Tensor"] = None,
        scene_indices: Optional["torch.Tensor"] = None,
        state: Optional[PlanState] = None,
    ) -> MotionPlanResult["torch.Tensor"]:
        """Torch wrapper for `solve` with 4x4 pose matrices, per target link or by link name; it stays on device."""
        import torch

        links = len(self.target_link_indices)
        if isinstance(T_world_target, dict):  # the target links' poses by name, in their order
            names = [self.robot.link_names[i] for i in self.target_link_indices]
            if set(names) - set(T_world_target):
                raise ValueError(f"A goal dict must name every target link: {names}.")
            T_world_target = torch.stack(torch.broadcast_tensors(*(T_world_target[n] for n in names)), dim=-3)
        T = None if T_world_target is None else T_world_target.reshape(-1, links, 4, 4)
        batched = [(x, 2) for x in (start_q, target_q, seed_q) if x is not None]
        batched += [(x, ndim) for x, ndim in ((start_T_world_base, 3), (scene_indices, 1)) if x is not None]
        batch = max([x.shape[0] for x, ndim in batched if x.ndim == ndim] + [1 if T is None else T.shape[0]])

        def array(value: Optional["torch.Tensor"], dtype, ndim: int) -> Optional[wp.array]:
            if value is None:
                return None
            value = value[None] if value.ndim == ndim - 1 else value
            value = value.expand(batch, *value.shape[1:])  # an unbatched value broadcasts across queries
            if dtype is wp.mat44:
                matrices = wp.from_torch(value.reshape(-1, 4, 4).contiguous(), dtype=wp.mat44)
                return se3_from_matrix(matrices).reshape(value.shape[:-2])
            return wp.from_torch(value.contiguous(), dtype=dtype)

        result = self.solve(
            cast(wp.array, array(start_q, wp.float32, 2)),
            start_T_world_base=array(start_T_world_base, wp.mat44, 3),
            T_world_target=array(None if T is None else T[:, 0] if links == 1 else T, wp.mat44, 3 if links == 1 else 4),
            target_q=array(target_q, wp.float32, 2),
            seed_q=array(seed_q, wp.float32, 2),
            scene_indices=array(None if scene_indices is None else scene_indices.int(), wp.int32, 1),
            state=state,
        )
        return MotionPlanResult(
            q_traj=wp.to_torch(cast(wp.array, result.q_traj)).clone(),
            T_world_base_traj=None
            if result.T_world_base_traj is None
            else wp.to_torch(se3_to_matrix(cast(wp.array, result.T_world_base_traj))).clone(),
            time_traj=wp.to_torch(cast(wp.array, result.time_traj)).clone(),
        )

    # --- straight paths ---
    def track(
        self,
        start_q: wp.array,
        T_world_target: wp.array,
        *,
        start_T_world_base: Optional[wp.array] = None,
        max_joint_step: float = 0.5,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
    ) -> MotionPlanResult[wp.array]:
        """Straight paths of the target links to their goals: goal IK per frame, `solve`'s frames and retime.

        Args:
            start_q: Start joints `(batch, dofs)`.
            T_world_target: Goals `wp_vec7`, `(batch,)` or `(batch, target links)`; each link lerps and slerps there.
            start_T_world_base: A fixed base's mount `wp_vec7` `(batch,)`; else the identity.
            max_joint_step: A joint moving more than this (rad) between frames fails the plan: it changed posture.
            position_threshold_m: Each frame's position tolerance.
            orientation_threshold_rad: Each frame's rotation tolerance.

        Returns:
            Joints `(batch, frames, dofs)`, their retimed `time_traj` and `success`, in new arrays.
        """
        if self._floating:
            raise ValueError("track moves a fixed base's links; plan a floating base with solve.")
        device, queries, links = self.device, start_q.shape[0], len(self.target_link_indices)
        batch, num_frames = max(queries, self._ik_batch_size or 0), self.config.num_timesteps
        self._warmup_ik(batch)  # the goal IK alone: a robot without collision spheres tracks too
        rows = wp.array(np.minimum(np.arange(batch), queries - 1), dtype=wp.int32, device=device)  # pads to the batch
        goal = warp_utils.gather(T_world_target.reshape((queries, links)), rows)
        start_q = warp_utils.gather(start_q, rows)
        base = self._identity_base if start_T_world_base is None else warp_utils.gather(start_T_world_base, rows)
        prev = self.robot.state(q=wp.clone(start_q), T_world_base=base)
        start = self.robot.forward_kinematics(prev).T_world_link.numpy()[:, self.target_link_indices]
        start = wp.array(start, dtype=wp_vec7, device=device)
        target = wp.empty((batch, links), dtype=wp_vec7, device=device)
        q_traj = wp.empty((batch, num_frames + 1, self.robot.num_actuated_joints), dtype=wp.float32, device=device)
        success, reached = (wp.full(batch, True, dtype=wp.bool, device=device) for _ in range(2))
        step = [max_joint_step, 0]
        wp.launch(_track_step_kernel, batch, [start_q, start_q, reached, *step], [q_traj, success], device=device)
        for frame in range(1, num_frames + 1):
            wp.launch(_track_targets_kernel, (batch, links), [start, goal, frame / num_frames], [target], device=device)
            answer = self.ik.solve(T_world_target=target, init_state=prev, rest_state=prev, T_world_base=base)
            answer = answer if self.ik.num_solutions == 1 else answer.gather(self._ik_best_indices)
            reached = self.ik.compute_metrics(answer, target, position_threshold_m, orientation_threshold_rad).success
            step = [max_joint_step, frame]
            wp.launch(_track_step_kernel, batch, [prev.q, answer.q, reached, *step], [q_traj, success], device=device)
            prev = self.robot.state(q=wp.clone(answer.q), T_world_base=base)
        time_traj = wp.empty((batch, num_frames + 1), dtype=wp.float32, device=device)
        ends, free = wp.array([0, num_frames], dtype=wp.int32, device=device), wp.zeros(1, device=device)
        self._retime(q_traj, ends, free, None, time_traj)
        rows_of = lambda x: cast(wp.array, x[:queries])  # the queries' rows of the padded batch
        return MotionPlanResult(q_traj=rows_of(q_traj), time_traj=rows_of(time_traj), success=rows_of(success))

    def track_numpy(
        self,
        start_q: np.ndarray,
        T_world_target: Union[np.ndarray, Dict[str, np.ndarray]],
        *,
        start_T_world_base: Optional[np.ndarray] = None,
        max_joint_step: float = 0.5,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
    ) -> MotionPlanResult[np.ndarray]:
        """NumPy wrapper for `track`: 4x4 or 7D poses, per target link or by link name; unbatched values broadcast.

        Example:
            >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
            >>> from robokit.helpers.motion_plan import presets
            >>> robot = Robot.load(load_robot_description("panda_description"))  # no spheres: track needs none
            >>> planner = SegmentMotionPlanner(presets.pose_lbfgs, robot, "panda_hand", device="cpu")
            >>> q = robot.spec.midrange_q.astype(np.float32)
            >>> T = robot.forward_kinematics_numpy(q)[robot.link_names.index("panda_hand")]  # x, y, z, qw, qx, qy, qz
            >>> plan = planner.track_numpy(q, T - [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0])  # 10 cm down
            >>> plan.q_traj.shape[1] == planner.config.num_timesteps + 1, bool(plan.success[0])
            (True, True)
        """
        start = np.atleast_2d(np.asarray(start_q, np.float32))
        T = self._poses_numpy(T_world_target)
        base = None if start_T_world_base is None else _pose7(start_T_world_base).reshape(-1, 7)
        batch = max(len(x) for x in (start, T, base) if x is not None)

        def array(value: np.ndarray, dtype) -> wp.array:  # unbatched values broadcast
            value = np.ascontiguousarray(np.broadcast_to(value, (batch, *value.shape[1:])))
            return wp.array(value, dtype=dtype, device=self.device)

        result = self.track(
            array(start, wp.float32),
            array(T, wp_vec7),
            start_T_world_base=None if base is None else array(base, wp_vec7),
            max_joint_step=max_joint_step,
            position_threshold_m=position_threshold_m,
            orientation_threshold_rad=orientation_threshold_rad,
        )
        return MotionPlanResult(
            q_traj=cast(wp.array, result.q_traj).numpy().copy(),
            time_traj=cast(wp.array, result.time_traj).numpy().copy(),
            success=cast(wp.array, result.success).numpy().copy(),
        )

    def compute_metrics(
        self,
        state: RobotState,
        *,
        T_world_target: Optional[wp.array] = None,
        target_q: Optional[wp.array] = None,
        scene_indices: Optional[wp.array] = None,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
        q_threshold: float = 0.05,
        penetration_threshold_mm: float = 5.0,
        out: Optional[MotionPlanMetrics[wp.array]] = None,
    ) -> MotionPlanMetrics[wp.array]:
        """Endpoint accuracy of `state` against exactly one pose or joint goal, independent of term weights.

        Args:
            state: Trajectories with shape `(batch, frames, dofs)`; any planner's output works.
            T_world_target: Optional batched pose goals.
            target_q: Optional batched joint-space goals.
            scene_indices: Optional scene indices with shape `(batch,)`.
            position_threshold_m: Success threshold on translation error.
            orientation_threshold_rad: Success threshold on rotation error.
            q_threshold: Success threshold on joint error, for a joint goal.
            penetration_threshold_mm: Success threshold on scene penetration.
            out: Buffers to write in place, from an earlier call; allocated when omitted.

        Returns:
            Endpoint errors and success per batch element.
        """
        if self._evaluator is None:
            self._evaluator = MotionPlanEvaluator(
                self.robot,
                self.target_link_indices,
                self._num_frames,
                device=self.device,
                scene=self._scene,
            )
        return self._evaluator.compute_metrics(
            state,
            T_world_target=T_world_target,
            target_q=target_q,
            position_threshold_m=position_threshold_m,
            orientation_threshold_rad=orientation_threshold_rad,
            q_threshold=q_threshold,
            penetration_threshold_mm=penetration_threshold_mm,
            out=out,
            scene_indices=scene_indices,
        )

    def compute_metrics_numpy(
        self,
        q_traj: np.ndarray,
        *,
        T_world_base_traj: Optional[np.ndarray] = None,
        T_world_target: Optional[np.ndarray] = None,
        target_q: Optional[np.ndarray] = None,
        scene_indices: Optional[np.ndarray] = None,
        position_threshold_m: float = 0.005,
        orientation_threshold_rad: float = 0.05,
        q_threshold: float = 0.05,
        penetration_threshold_mm: float = 5.0,
    ) -> MotionPlanMetrics[np.ndarray]:
        """`compute_metrics` for numpy inputs, returning numpy arrays; a fixed base stands on `T_world_base_traj`."""

        def array(value: Optional[np.ndarray], dtype) -> Optional[wp.array]:
            return None if value is None else wp.array(value, dtype=dtype, device=self.device)

        targets = None if T_world_target is None else np.reshape(T_world_target, (len(q_traj), -1, 7))
        state = self.robot.state(q=array(q_traj, wp.float32), T_world_base=array(T_world_base_traj, wp_vec7))
        if not self._floating:  # a fixed base stands on its mount, but its base spheres still never move
            state.has_floating_base = False
        metrics = self.compute_metrics(
            state,
            T_world_target=array(targets, wp_vec7),
            target_q=array(None if target_q is None else np.atleast_2d(target_q), wp.float32),
            scene_indices=array(scene_indices, wp.int32),
            position_threshold_m=position_threshold_m,
            orientation_threshold_rad=orientation_threshold_rad,
            q_threshold=q_threshold,
            penetration_threshold_mm=penetration_threshold_mm,
        )
        return MotionPlanMetrics(**{k: None if v is None else v.numpy() for k, v in vars(metrics).items()})
