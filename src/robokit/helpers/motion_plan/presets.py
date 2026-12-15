"""Motion planner presets, which callers `dataclasses.replace` per run and `deepcopy` before mutating nested configs."""

import dataclasses
import math
from copy import deepcopy
from typing import List, Literal, Optional, Sequence, Tuple, cast

import numpy as np

from robokit.costs.dense.com_position_cost import ComPositionCost
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.ik import IKContext, IKSolverConfig
from robokit.helpers.motion_plan.constant_step import RetimeConfig
from robokit.helpers.motion_plan.gradient_trajectory_optimizer import (
    GradientTrajectoryOptimizerConfig,
    MotionPlanContext,
)
from robokit.helpers.motion_plan.motion_plan_score_cost import MotionPlanScoreCost
from robokit.helpers.motion_plan.mppi_trajectory_optimizer import (
    ColoredGaussianSamplerConfig,
    MppiTrajectoryOptimizerConfig,
)
from robokit.helpers.motion_plan.segment_motion_planner import MotionPlannerConfig, StageTimingConfig, build_goal_score
from robokit.opt.gd.optimizer import GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot


ctx = MotionPlanContext  # the stage values that templates read
_derivative_limits = (ctx.VELOCITY_LIMITS, ctx.ACCELERATION_LIMIT, ctx.JERK_LIMIT)
# trajectory updates: LM damping bounds and an L-BFGS line search suited to trajectories
_lm = LMOptimizerConfig(lambda_min=1e-6, lambda_max=1e6, rho_min=1e-4)
_lbfgs = LBFGSOptimizerConfig(
    line_search_alphas=(0.001, 0.01, 0.05, 0.1), history_len=15, fold_line_search_gradient=True
)


# --- builders --------------------------------------------------------------
def build_ik_config(
    num_candidates: int = 4,
    cuda_graph_mode: Literal["none", "full", "iter"] = "full",
    num_goal_candidates: Optional[int] = None,
    num_samples: int = 64,
    num_refine_samples: Optional[int] = None,
    collision_margin: float = 0.025,
    collision_weight: float = 20.0,
) -> IKSolverConfig:
    """Build the goal-IK multi-candidate funnel.

    Args:
        num_candidates: Default number of final IK goals.
        cuda_graph_mode: CUDA graph capture mode.
        num_goal_candidates: Number of final joint goals returned per query. Defaults to `num_candidates`.
        num_samples: Number of IK seeds sampled before the funnel narrows.
        num_refine_samples: Seeds retained for refinement. Defaults to `num_samples`.
        collision_margin: Clearance goal IK keeps from every scene geometry (goal IK has no self-collision term).
        collision_weight: Weight of that clearance: a cost, not a constraint, so answers can still end inside.

    Returns:
        A `samples -> refine -> goal` IK configuration.

    Examples:
        >>> config = build_ik_config(num_samples=128, num_refine_samples=64)
        >>> config.solver.num_candidates
        [128, 64, 4]
    """
    num_goal_candidates = num_candidates if num_goal_candidates is None else num_goal_candidates
    if num_goal_candidates > num_candidates:
        raise ValueError("num_goal_candidates must not exceed num_candidates.")
    num_refine_samples = num_samples if num_refine_samples is None else num_refine_samples
    if num_refine_samples > num_samples:
        raise ValueError("num_refine_samples must not exceed num_samples.")
    return (
        IKSolverConfig(
            solver=PopulationSolverConfig(
                stages=[  # fused LM (IKSolverConfig.fused): each step one kernel where it fits, else its launches
                    Stage(4, max(num_samples, num_candidates * 2), LMOptimizerConfig(lm_lambda=10.0)),
                    Stage(12, max(num_refine_samples, num_candidates * 2), LMOptimizerConfig(lm_lambda=1.0)),
                    Stage(0, num_goal_candidates, LMOptimizerConfig(lm_lambda=1.0)),
                ],
                cuda_graph_mode=cuda_graph_mode,
            )
        )
        .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
        .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=40.0))
        .add(PositionLimit(weight=50.0))
        .add(ConfigurationCost(rest_q=IKContext.REST_Q, weight=0.05))
        .add(
            SceneCollisionCost(
                scene=IKContext.SCENE,
                scene_indices=IKContext.SCENE_INDICES,
                weight=collision_weight,
                margin=collision_margin,
            ),
            name="ik_collision",
        )
        .add_score(build_goal_score(), name="goal_score")
    )


# --- pose-goal planning ----------------------------------------------------
def build_pose_goal_config(
    num_timesteps: int = 30,
    dt: float = 0.25,
    max_iter: int = 100,
    num_candidates: int = 4,
    max_retries: int = 20,
    virtual_hold_frames: int = 2,
    jerk_limit: float = 150.0,
    use_cuda_graph: bool = True,
    num_ik_samples: int = 128,
    torque_limits: bool = False,
    collision: bool = True,
) -> MotionPlannerConfig:
    """Build the configuration of `pose_lbfgs` (goal IK, a trajectory solve and a finetune) with overrides.

    Args:
        num_timesteps: Waypoints per plan.
        dt: Step the trajectory stage plans at, before retiming.
        max_iter: Trajectory-stage iterations.
        num_candidates: Trajectories optimized in parallel.
        max_retries: Plans attempted before giving up.
        virtual_hold_frames: Still frames held at each end, so the plan ramps from and to rest.
        jerk_limit: Joint jerk limit of the plan and its retimes.
        use_cuda_graph: Capture the whole solve, retries included, in one graph; otherwise run eagerly.
        num_ik_samples: Initial goal-IK samples; retries may reserve a larger goal pool.
        torque_limits: Keep the plan within the robot's joint effort limits (a payload).
        collision: Avoid the scene and the robot itself; False: neither, for a robot without collision spheres.

    Returns:
        A `MotionPlannerConfig` with the trajectory and finetune stages.

    Examples:
        >>> config = build_pose_goal_config()
        >>> [stage.solver.num_candidates for stage in config.stages]
        [[4], [4]]
        >>> [stage.solver.num_iters for stage in config.stages]
        [100, 180]
        >>> [t.name for t in build_pose_goal_config(collision=False).stages[0].terms]
        ['target', 'position_limit', 'derivative_bounds', 'derivative_smoothness']
    """
    trajopt = GradientTrajectoryOptimizerConfig(
        # the derivative bounds cover smoothness: no plain smoothness, rest, start or goal pulls
        terms=[
            # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
            TrajectoryCollisionCost(
                scene=ctx.SCENE,
                scene_indices=ctx.SCENE_INDICES,
                weight=500.0,
                margin=0.01,
                sweep_steps=4,
                penalty="smooth",  # quadratic inside the activation distance, then linear
                speed_dt=ctx.QUERY_STEP,  # scale by sphere speed
                name="collision",
            ),
            TrajectoryCost(
                FrameCost(
                    frame_index=ctx.TARGET_LINKS,
                    T_world_target=ctx.TARGET,
                    position_weight=11000.0,
                    orientation_weight=950.0,
                ),
                frame_indices=ctx.GOAL_FRAMES,
                name="target",
            ),
            TrajectoryCost(PositionLimit(weight=300.0, activation=0.05), name="position_limit"),
            TrajectoryLimitCost(
                order=(1, 2, 3),
                upper=_derivative_limits,
                weight=(300.0, 100.0, 3.0),
                dt=ctx.QUERY_STEP,
                activation=(0.0, 0.05, 0.05, 0.05),
                name="derivative_bounds",
            ),
            # the acceleration and jerk penalties fold dt^2 and dt^3 at the trajectory step
            TrajectoryLimitCost(
                order=(2, 3),
                lower=0.0,
                upper=0.0,
                weight=(300.0, 5.0),
                dt=ctx.QUERY_STEP,
                dt_power=(1.0, 1.5),
                name="derivative_smoothness",
            ),
            # the robot asset's link buffers inflate its spheres, as they do the score's check
            TrajectorySelfCollisionCost(weight=5000.0, margin=0.0, penalty="max_linear", name="self_collision"),
        ],
        solver=PopulationSolverConfig(
            stages=[
                Stage(
                    max_iter,
                    num_candidates,
                    dataclasses.replace(
                        _lbfgs,
                        line_search="approx_wolfe",
                        line_search_alphas=(0.3, 1.0),  # two trials cost less per iteration and plan as well as four
                        h0_scale=0.01,
                        wolfe_c1=1e-5,
                    ),
                )
            ]
        ),
        score_terms=[
            MotionPlanScoreCost(
                rotation_tolerance=2.0 * math.asin(0.05),  # the judge accepts sin(angle / 2) <= 0.05
                joint_limit_tolerance=0.2,  # as the judge allows
                interpolation_dt=0.025,  # the judge samples the plan at this step, so the score checks it there too
                self_collision=True,
                rank_retimed_path=True,  # rank by the retimed path length, which is what the plan costs to run
                keep_candidate_zero=False,
            )
        ],
        clamp_to_limits=True,  # every line-search trial is projected into the joint limits
        lock_frames=(0,),  # the plan starts exactly at the given configuration instead of being pulled towards it
    )
    finetune = dataclasses.replace(
        trajopt,
        solver=dataclasses.replace(trajopt.solver, stages=[dataclasses.replace(trajopt.solver.stages[0], iters=180)]),
        lock_frames=(0, -1),  # holds the terminal waypoint the trajectory stage reached, besides the start
        terms=[
            # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
            TrajectoryCollisionCost(
                scene=ctx.SCENE,
                scene_indices=ctx.SCENE_INDICES,
                weight=1500.0,
                margin=0.01,
                sweep_steps=4,
                penalty="smooth",  # quadratic inside the activation distance, then linear
                speed_dt=ctx.QUERY_STEP,  # scale by sphere speed
                name="collision",
            ),
            TrajectoryCost(
                FrameCost(
                    frame_index=ctx.TARGET_LINKS,
                    T_world_target=ctx.TARGET,
                    position_weight=11000.0,
                    orientation_weight=950.0,
                ),
                frame_indices=ctx.GOAL_FRAMES,
                name="target",
            ),
            TrajectoryCost(PositionLimit(weight=300.0, activation=0.05), name="position_limit"),
            TrajectoryLimitCost(
                order=(1, 2, 3),
                upper=_derivative_limits,
                weight=(300.0, 100.0, 3.0),
                dt=ctx.QUERY_STEP,
                activation=(0.0, 0.001, 0.001, 0.001),
                name="derivative_bounds",
            ),
            # the acceleration and jerk penalties fold dt^2 and dt^3 at the trajectory step
            TrajectoryLimitCost(
                order=(2, 3),
                lower=0.0,
                upper=0.0,
                weight=(300.0, 5.0),
                dt=ctx.QUERY_STEP,
                dt_power=(1.0, 1.5),
                name="derivative_smoothness",
            ),
            # the robot asset's link buffers inflate its spheres, as they do the score's check
            TrajectorySelfCollisionCost(weight=5000.0, margin=0.0, penalty="max_linear", name="self_collision"),
        ],
    )
    # goal IK keeps its own margin, wider than the trajectory objective's activation
    ik_config = build_ik_config(num_candidates, "full" if use_cuda_graph else "none", num_samples=num_ik_samples)
    if not collision:  # the stages share their score terms
        for config in (ik_config, trajopt, finetune):
            config.terms = [t for t in config.terms if t.name not in ("collision", "self_collision", "ik_collision")]
        for term in trajopt.score_terms:
            term.self_collision = False
    return MotionPlannerConfig(
        num_timesteps=num_timesteps,
        dt=dt,
        cuda_graph="solve" if use_cuda_graph else "none",
        stages=(trajopt, finetune),
        acceleration_limit=15.0,  # the judge's limit; planning to it keeps the retimed plan feasible
        jerk_limit=jerk_limit,
        # the finetune stage starts from this retime of the fastest feasible candidate, at the plan's limits
        stage_retime=RetimeConfig(speed_scale=1.0, minimum_dt=min(0.02, dt), virtual_hold_frames=virtual_hold_frames),
        retime=RetimeConfig(speed_scale=1.0, max_dt=1.0, virtual_hold_frames=virtual_hold_frames),
        stage_timing=StageTimingConfig(
            dt_scale=0.8,  # the finetune runs at 0.8 times the fastest feasible candidate's retimed step
            retries=2,  # a failed finetune retries with the step grown by 1.025 each time
            retry_iters=100,
        ),
        max_retries=max_retries,
        goal_ik=ik_config,
        torque_limits=torque_limits,
    )


pose_lbfgs = build_pose_goal_config()


def build_spline_config(
    iters: Tuple[int, int] = (45, 15), num_timesteps: int = 40, spline_steps: int = 2
) -> MotionPlannerConfig:
    """Pose-goal B-spline plans, timed time-optimally; the fastest wins.

    Args:
        iters: L-BFGS iterations of the two passes.
        num_timesteps: Spline samples per plan, less one; the plan returned is the timing's, every 10 ms or more.
        spline_steps: Samples per spline span.

    Returns:
        A `MotionPlannerConfig` whose plans are rest-to-rest and time-optimal along their path.

    Examples:
        >>> config = build_spline_config()
        >>> [stage.spline_steps for stage in config.stages], [stage.solver.num_iters for stage in config.stages]
        ([2, 2], [45, 15])
    """
    base = build_pose_goal_config(num_timesteps=num_timesteps, dt=7.5 / num_timesteps, jerk_limit=500.0)
    stage = dataclasses.replace(base.stages[1], terms=deepcopy(base.stages[1].terms))
    smooth = cast(TrajectoryLimitCost, next(t for t in stage.terms if t.name == "derivative_smoothness"))
    # the timed spline passes between its frames: keep them inside the judge's tolerance with room to spare
    cast(MotionPlanScoreCost, stage.score_terms[0]).joint_limit_tolerance = 0.19
    # an energy-like velocity penalty, |dq/dt|^2 dt, shortens the path
    smooth.order, smooth.weight, smooth.dt_power_arg = (1, 2, 3), (30.0, 300.0, 5.0), (0.5, 1.0, 1.5)
    solver = stage.solver
    optimizer = dataclasses.replace(cast(LBFGSOptimizerConfig, solver.stages[0].optimizer), history_len=6, fused="auto")
    stages = tuple(
        dataclasses.replace(
            stage,
            terms=deepcopy(stage.terms),
            solver=dataclasses.replace(
                solver, stages=[dataclasses.replace(solver.stages[0], iters=n, optimizer=optimizer)]
            ),
            clamp_to_limits=False,  # a clamped trial leaves the spline; the position limit keeps it inside
            spline_steps=spline_steps,
        )
        for n in iters
    )
    goal_ik = base.goal_ik
    goal_ik.terms = [t for t in goal_ik.terms if t.name != "ik_collision"]  # pose only; its score checks collision
    return dataclasses.replace(
        base,
        goal_ik=goal_ik,
        stages=stages,
        # straight-line seeds near their limits leave collision fastest; no finetune retries
        stage_timing=StageTimingConfig(initial_dt_scale=0.8, dt_scale=0.8),
        time_optimal_scale=0.96,  # the judged peaks land up to 3% above the nodes' limits
        init_detour_samples=(0, 64),  # the first round's candidates are straight lines to their goals
    )


pose_spline = build_spline_config()
pose_lm = dataclasses.replace(
    pose_lbfgs,
    cuda_graph="stages",
    max_retries=0,
    stage_timing=dataclasses.replace(pose_lbfgs.stage_timing, retry_iters=50),
    stages=tuple(
        dataclasses.replace(
            stage,
            solver=dataclasses.replace(
                stage.solver,
                stages=[
                    dataclasses.replace(
                        stage.solver.stages[0], iters=50, optimizer=dataclasses.replace(_lm, lm_lambda=0.01)
                    )
                ],
            ),
            terms=deepcopy(stage.terms),
        )
        for stage in pose_lbfgs.stages
    ),
)


# --- joint-space planning --------------------------------------------------
# Joint-space planning pins both endpoints and keeps the trajectory objective without its pose residual.
joint_lbfgs = dataclasses.replace(
    pose_lbfgs,
    stages=(
        dataclasses.replace(
            pose_lbfgs.stages[0],
            terms=[term for term in deepcopy(pose_lbfgs.stages[0].terms) if term.name != "target"],
            lock_frames=(0, -1),
        ),
    ),
)


# --- fast gradient planning: a short horizon from the current state, replanned each control step ---
# Fast L-BFGS replans fresh collision-aware trajectories from the current state.
pose_lbfgs_fast = MotionPlannerConfig(
    num_timesteps=15,
    dt=0.1,
    max_retries=0,
    lock_goal=False,  # a short horizon from the current state may not reach its goal
    stages=(
        GradientTrajectoryOptimizerConfig(
            terms=[
                # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
                TrajectoryCollisionCost(
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1000.0,
                    margin=0.025,
                    goal_radius=3.0,
                    goal_distance=ctx.GOAL_DISTANCE,
                    name="collision",
                ),
                TrajectoryCost(ConfigurationCost(rest_q=ctx.START_Q, weight=2000.0), frame_indices=[0], name="start"),
                TrajectorySmoothnessCost(weight=200.0, smooth_boundary=False, name="smoothness"),
                TrajectorySmoothnessCost(
                    weight=0.25, order=3, dt=ctx.STEP, history=ctx.HISTORY, name="jerk_smoothness"
                ),
                TrajectorySmoothnessCost(
                    weight=3.0, order=2, dt=ctx.STEP, history=ctx.HISTORY, name="acceleration_smoothness"
                ),
                TrajectoryLimitCost(
                    order=1,
                    upper=ctx.VELOCITY_LIMITS,
                    weight=5.0,
                    dt=ctx.STEP,
                    stencil="forward",
                    name="velocity_limit",
                ),
                TrajectoryCost(PositionLimit(weight=100.0), name="position_limit"),
                TrajectoryCost(ConfigurationCost(rest_q="midrange", weight=0.01), name="rest"),
                TrajectoryCost(ConfigurationCost(rest_q=ctx.GOAL_Q, weight=5000.0), frame_indices=[-1], name="goal"),
            ],
            score_terms=[MotionPlanScoreCost(keep_candidate_zero=False)],
            solver=PopulationSolverConfig(
                stages=[
                    Stage(
                        10,
                        16,  # eight candidates lose success on the full reactive benchmark
                        dataclasses.replace(_lbfgs, normalize_direction=True),  # ten iterations: steps are lengths
                    )
                ]
            ),
            lock_frames=(0,),
        ),
    ),
    goal_ik=build_ik_config(
        num_goal_candidates=1, num_samples=128, num_refine_samples=64, collision_margin=0.001, collision_weight=500.0
    ),
)

# Fast LM solves the same fresh planning problem with sparse Gauss-Newton steps.
pose_lm_fast = dataclasses.replace(
    pose_lbfgs_fast,
    stages=(
        dataclasses.replace(
            pose_lbfgs_fast.stages[0],
            solver=PopulationSolverConfig(
                stages=[Stage(5, 8, dataclasses.replace(_lm, lm_lambda=0.01, linear_solver="cg", cg_max_iter=4))]
            ),
            terms=deepcopy(pose_lbfgs_fast.stages[0].terms),
        ),
    ),
)


# --- a depth camera's volume (TSDF) for a scene: 1 cm clearance, 5 plans tried, tuned on `panda/pc_tsdf.py` ---
pose_lbfgs_volume = build_pose_goal_config(max_retries=4)
pose_lbfgs_volume.jerk_limit = 250
pose_lbfgs_volume.goal_ik = dataclasses.replace(  # (a volume's collision has no device functions: not fused)
    build_ik_config(num_candidates=4, collision_margin=0.01), fused=False
)
pose_lbfgs_volume.goal_ik.solver.stages = [
    dataclasses.replace(s, iters=i) for s, i in zip(pose_lbfgs_volume.goal_ik.solver.stages, (10, 20, 0))
]
for _term in pose_lbfgs_volume.goal_ik.terms:  # goal IK holds the pose hard and no posture
    if isinstance(_term, ConfigurationCost):
        _term.weight = 0
    if isinstance(_term, (PositionCost, RotationCost)):
        _term.weight = 100
for _stage in pose_lbfgs_volume.stages:  # both ends locked, short joint paths
    _stage.lock_frames = (0, -1)
    _stage.add(TrajectorySmoothnessCost(weight=50, order=1, name="joint_path"))


# --- MPPI planning: a short horizon from the current state, its distribution kept between solves ---
# Reactive acceleration MPPI uses caller-owned state and live IK goals without a separate discovery planner.
pose_mppi = MotionPlannerConfig(
    num_timesteps=31,  # -> num_frames = 32 (the MPPI horizon)
    dt=0.03,  # control step + rollout base dt
    max_retries=0,
    lock_goal=False,  # a short horizon from the current state may not reach its goal
    # 128 seeds lose full reactive-benchmark success
    goal_ik=build_ik_config(num_goal_candidates=1, collision_margin=0.005),
    stages=(
        MppiTrajectoryOptimizerConfig(
            terms=[
                # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
                TrajectoryCollisionCost(
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1500.0,
                    margin=0.005,
                    sweep_steps=4,
                    penalty="smooth",
                    name="collision",
                ),
                TrajectoryCost(
                    FrameCost(
                        frame_index=ctx.TARGET_LINKS,
                        T_world_target=ctx.TARGET,
                        position_weight=600.0,
                        orientation_weight=150.0,
                    ),
                    frame_indices=[-1],
                    name="target",
                ),
                TrajectorySmoothnessCost(weight=1.0, order=3, dt=ctx.STEP, name="jerk_smoothness"),
                TrajectorySmoothnessCost(weight=8.0, order=2, dt=ctx.STEP, name="acceleration_smoothness"),
                TrajectoryCost(PositionLimit(weight=300.0), name="position_limit"),
                TrajectoryCost(ConfigurationCost(rest_q=ctx.GOAL_Q, weight=40.0), name="goal_rest"),
                TrajectoryPositionCost(
                    frame_index=ctx.EE_LINK, target_positions=ctx.LINK_TARGETS, weight=300.0, name="link_position"
                ),
            ],
            solver=PopulationSolverConfig(
                stages=[Stage(5)],  # MPPI updates per tick
                samplers=[
                    ColoredGaussianSamplerConfig(
                        num_draws=384, temperature=0.2, init_std=1.5, min_std=0.005, knot_ratio=0.7
                    )
                ],
            ),
            settle_radius=0.05,
            control_space="acceleration",
            dt_max=0.05,
            q_limit_margin=0.1,
        ),
    ),
)


# --- first-order planning --------------------------------------------------
# The LM preset's stages with both endpoints fixed, descending with cosine-annealed first-order steps.
pose_gd, pose_adam, pose_adamw = (
    dataclasses.replace(
        pose_lm,
        stages=tuple(
            dataclasses.replace(
                stage,
                lock_frames=(0, -1),
                terms=deepcopy(stage.terms),
                solver=dataclasses.replace(
                    stage.solver,
                    stages=[
                        dataclasses.replace(
                            stage.solver.stages[0],
                            optimizer=GDOptimizerConfig(
                                learning_rate=learning_rate,
                                # cosine annealing to `low` over the stage's 50 iterations
                                lr_schedule=lambda it, lr, low=low: (
                                    low + 0.5 * (lr - low) * (1.0 + math.cos(math.pi * min(it, 50) / 50))
                                ),
                                optimizer_type="adam" if adam else "gd",
                                weight_decay=weight_decay,
                                early_stopping_interval=0,
                            ),
                        )
                    ],
                ),
            )
            for stage in pose_lm.stages
        ),
    )
    # the shared derivative residuals have large gradients: plain GD needs far smaller steps than Adam
    for adam, learning_rate, low, weight_decay in (
        (False, 1e-12, 1e-13, 0.0),
        (True, 0.02, 3e-3, 0.0),
        (True, 0.02, 3e-3, 1e-4),  # AdamW: Adam with decoupled weight decay
    )
)


# --- humanoids: floating-base goal IK and planted feet ---
def _humanoid_ik_config(stages: List[Stage]) -> IKSolverConfig:
    """Complete foot, balance, and posture stubs from the standing robot; collision margins may be zeroed on feet."""
    return IKSolverConfig(
        solver=PopulationSolverConfig(stages=stages, cuda_graph_mode="full"), optimize_base=True
    ).add_score(build_goal_score(), name="goal_score")


# the replanning presets' goal IK: wide, for a goal that keeps moving
_humanoid_ik_stages = [
    Stage(8, 128, LMOptimizerConfig(lm_lambda=10.0)),
    Stage(16, 64, LMOptimizerConfig(lm_lambda=1.0)),
    Stage(0, 1, LMOptimizerConfig(lm_lambda=1.0)),
]


humanoid_lbfgs = MotionPlannerConfig(
    num_timesteps=12,
    dt=0.12,
    max_retries=0,
    jerk_limit=100.0,
    retime=RetimeConfig(speed_scale=1.0, max_dt=1.0, virtual_hold_frames=2),  # rest to rest
    # 8 candidates around the standing start reach the goal: the humanoid benchmark's budget, 4x faster than 128
    goal_ik=_humanoid_ik_config(
        [Stage(10, 8, LMOptimizerConfig(lm_lambda=10.0)), Stage(0, 1, LMOptimizerConfig(lm_lambda=1.0))]
    )
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=40.0))
    .add(PositionLimit(weight=2000.0))  # above the feet's: a locked goal past a limit fails its whole path
    .add(
        ConfigurationCost(
            rest_q=IKContext.REST_Q,
            T_world_base_rest=IKContext.REST_BASE,
            weight=0.05,
            base_weight=[0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        )
    )  # upright pelvis: squat, not fold
    .add(SelfCollisionCost(weight=20.0, margin=0.005))
    # the goal keeps the feet planted, or the locked final waypoint snaps them to wherever IK left them
    .add(PositionCost(weight=100.0, fixed_target=True), name="feet_position")
    .add(RotationCost(weight=50.0, fixed_target=True), name="feet_rotation")
    # the goal keeps its CoM over the feet; the path to it then does too, with no balance term of its own (11 ms)
    .add(ComPositionCost(weight=[20.0, 20.0, 0.0]), name="balance")
    .add(
        SceneCollisionCost(scene=IKContext.SCENE, scene_indices=IKContext.SCENE_INDICES, weight=20.0, margin=0.001),
        name="ik_collision",
    ),
    stages=(
        GradientTrajectoryOptimizerConfig(
            solver=PopulationSolverConfig(
                stages=[
                    Stage(
                        80,
                        1,  # one path to the goal IK solution
                        dataclasses.replace(
                            _lbfgs,
                            line_search_alphas=(1e-3, 1e-2, 1e-1, 1.0),
                            history_len=10,
                            normalize_direction=True,  # the planted-feet weights dwarf the rest: steps are lengths
                        ),
                    )
                ]
            ),
            lock_frames=(0, -1),  # paths run from the start to the goal IK solution
            terms=[
                # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
                TrajectoryCollisionCost(
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1000.0,  # as heavy as self collision: a start inside an obstacle leaves it
                    margin=0.03,
                    sweep_steps=2,
                    name="collision",
                ),
                TrajectoryLimitCost(
                    order=1,
                    upper=ctx.VELOCITY_LIMITS,
                    weight=10.0,
                    dt=ctx.STEP,
                    stencil="forward",
                    name="velocity_limit",
                ),
                TrajectorySmoothnessCost(weight=0.1, dt=ctx.STEP),
                # spreads the bend evenly over the path
                TrajectorySmoothnessCost(weight=3.0, order=2, dt=ctx.STEP, history=ctx.HISTORY),
                TrajectoryCost(PositionLimit(weight=1e4)),  # above the feet's, or a knee overextends
                TrajectoryCost(SelfCollisionCost(weight=1000.0, margin=0.005), name="self_collision"),
                TrajectoryCost(PositionCost(weight=2000.0, fixed_target=True), name="feet_position"),
                TrajectoryCost(RotationCost(weight=800.0, fixed_target=True), name="feet_rotation"),
                TrajectoryCost(ConfigurationCost(weight=0.05), name="posture"),
            ],
        ),
    ),
)

humanoid_lbfgs_fast = MotionPlannerConfig(
    num_timesteps=15,
    dt=0.1,
    max_retries=0,
    lock_goal=False,  # a short horizon from the current state may not reach its goal
    init_sample_range=0.02,  # planted feet tolerate only small steps
    goal_ik=_humanoid_ik_config(_humanoid_ik_stages)
    # above the feet's, or the goal settles millimeters short of the hands' targets
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=15.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=3.0))
    .add(PositionLimit(weight=2000.0))
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.03, base_weight=0.0))
    .add(SelfCollisionCost(weight=10.0, margin=0.005))
    .add(PositionCost(weight=5.0, fixed_target=True), name="feet_position")
    .add(RotationCost(weight=2.0, fixed_target=True), name="feet_rotation")
    .add(ComPositionCost(weight=[1.0, 1.0, 0.0]), name="balance")
    .add(
        ConfigurationCost(
            rest_q=IKContext.REST_Q,
            T_world_base_rest=IKContext.REST_BASE,
            weight=0.05,
            base_weight=[0.0, 0.0, 0.0, 100.0, 100.0, 0.0],
        ),
        name="posture",
    )
    .add(
        SceneCollisionCost(scene=IKContext.SCENE, scene_indices=IKContext.SCENE_INDICES, weight=500.0, margin=0.001),
        name="ik_collision",
    ),
    stages=(
        GradientTrajectoryOptimizerConfig(
            solver=PopulationSolverConfig(
                # the planted-feet weights dwarf the rest: steps are lengths
                stages=[Stage(10, 4, dataclasses.replace(_lbfgs, normalize_direction=True)), Stage(50, 1)],
            ),
            score_terms=[MotionPlanScoreCost(keep_candidate_zero=False)],
            lock_frames=(0,),
            terms=[
                # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
                TrajectoryCollisionCost(
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1e6,
                    margin=0.01,
                    sweep_steps=4,
                    name="collision",
                ),
                TrajectoryCost(ConfigurationCost(rest_q=ctx.START_Q, weight=2000.0), frame_indices=[0], name="start"),
                TrajectorySmoothnessCost(
                    weight=0.25,
                    order=3,
                    dt=ctx.STEP,
                    history=ctx.HISTORY,
                    name="jerk_smoothness",
                ),
                TrajectorySmoothnessCost(
                    weight=3.0,
                    order=2,
                    dt=ctx.STEP,
                    history=ctx.HISTORY,
                    name="acceleration_smoothness",
                ),
                TrajectoryLimitCost(
                    order=1,
                    upper=ctx.VELOCITY_LIMITS,
                    weight=5.0,
                    dt=ctx.STEP,
                    stencil="forward",
                    name="velocity_limit",
                ),
                TrajectoryCost(PositionLimit(weight=1e6), name="position_limit"),  # as heavy as the feet
                TrajectoryCost(ConfigurationCost(rest_q="midrange", weight=0.01), name="rest"),
                TrajectoryCost(ConfigurationCost(rest_q=ctx.GOAL_Q, weight=500.0), frame_indices=[-1], name="goal"),
                TrajectorySmoothnessCost(weight=200.0, smooth_boundary=False, base_weight=1000.0),  # smooth pelvis too
                TrajectoryCost(SelfCollisionCost(weight=1e4, margin=0.005), name="self_collision"),
                TrajectoryCost(PositionCost(weight=1e6, fixed_target=True), name="feet_position"),
                TrajectoryCost(RotationCost(weight=4e5, fixed_target=True), name="feet_rotation"),
                TrajectoryCost(ComPositionCost(weight=[1000.0, 1000.0, 0.0]), name="balance"),
                TrajectoryCost(
                    ConfigurationCost(weight=50.0, base_weight=[0.0, 0.0, 0.0, 1e5, 1e5, 0.0]), name="posture"
                ),
            ],
        ),
    ),
)


# humanoid MPPI: acceleration draws keep the measured momentum, braked by a 0.5 rad/s soft cap and a velocity cost
humanoid_mppi = dataclasses.replace(
    humanoid_lbfgs_fast,
    num_timesteps=9,
    dt=0.1,
    acceleration_limit=2.0,  # the rollouts' limit
    stages=(
        MppiTrajectoryOptimizerConfig(
            control_space="acceleration",
            solver=PopulationSolverConfig(
                stages=[Stage(50)],
                samplers=[
                    ColoredGaussianSamplerConfig(
                        num_draws=64, init_std=0.1, min_std=0.001, temperature=0.05, knot_ratio=0.9
                    )
                ],
            ),
            fresh_noise=True,
            terms=[
                # first, so its term streams fork first: the swept cost runs longest and otherwise waits for SMs
                TrajectoryCollisionCost(
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1e4,
                    margin=0.01,
                    sweep_steps=2,
                    penalty="smooth",
                    name="collision",
                ),
                TrajectoryCollisionCost(  # the executed frame, frame 1, never enters the scene
                    scene=ctx.SCENE,
                    scene_indices=ctx.SCENE_INDICES,
                    weight=1e6,
                    margin=0.0,
                    sweep_steps=2,
                    penalty="smooth",
                    frame_sphere_mask=np.eye(10, 1, -1, bool),
                ),
                TrajectoryLimitCost(
                    order=1,
                    upper=0.5,  # rad/s
                    weight=1e5,
                    dt=ctx.STEP,
                    stencil="forward",
                    name="velocity_limit",
                ),
                TrajectoryCost(PositionLimit(weight=1e6), name="position_limit"),
                TrajectoryCost(
                    FrameCost(
                        frame_index=ctx.TARGET_LINKS,
                        T_world_target=ctx.TARGET,
                        position_weight=800.0,
                        orientation_weight=200.0,
                    ),
                    frame_indices=list(range(1, 10)),
                    name="target",
                ),
                TrajectoryCost(SelfCollisionCost(weight=1e6, margin=0.003), name="self_collision"),
                TrajectoryCost(PositionCost(weight=2000.0, fixed_target=True), name="feet_position"),
                TrajectoryCost(RotationCost(weight=800.0, fixed_target=True), name="feet_rotation"),
                TrajectoryCost(ConfigurationCost(weight=0.05), name="posture"),
                TrajectorySmoothnessCost(weight=300.0),
                TrajectorySmoothnessCost(weight=0.01, order=2),
                TrajectorySmoothnessCost(weight=0.1, order=3),
            ],
        ),
    ),
)


def stand(
    config: MotionPlannerConfig, robot: Robot, feet: Sequence[str], q: np.ndarray, T_world_base: np.ndarray
) -> MotionPlannerConfig:
    """Copy `config` into a humanoid preset that keeps the feet planted while standing at `q` and `T_world_base`.

    Args:
        config: `humanoid_lbfgs`, `humanoid_lbfgs_fast` or `humanoid_mppi`.
        robot: The floating-base humanoid, with collision spheres.
        feet: Its foot links, held where the standing pose puts them.
        q: The standing joints `(dofs,)`: the posture's rest.
        T_world_base: The standing base pose `(7,)`.

    Example:
        >>> feet = ("right_ankle_roll_link", "left_ankle_roll_link")
        >>> config = stand(humanoid_lbfgs, robot, feet, q, T_world_base)  # doctest: +SKIP
    """
    config, spec = deepcopy(config), robot.spec
    # fused LM's scene collision takes at most 32 joints: a humanoid with hands solves its goal IK unfused
    config.goal_ik.fused = robot.num_actuated_joints <= 32
    q, T_world_base = np.asarray(q, np.float32)[None], np.asarray(T_world_base, np.float32)[None]
    foot_indices = [robot.link_names.index(name) for name in feet]
    T_world_feet = robot.forward_kinematics_numpy(q, T_world_base)[0, foot_indices]
    com = robot.compute_center_of_mass_numpy(q, T_world_base)[0]
    on_feet = np.isin(spec.collision_spheres_link_indices, foot_indices)
    for stage in (config.goal_ik, *config.stages):
        for term in stage.terms:
            if term.name in ("feet_position", "feet_rotation"):
                term.set_frames(robot, foot_indices, T_world_feet)
            elif term.name == "balance":
                term.set_target(com)
            elif term.name == "posture":
                term.set_target(rest_q=q[0], T_world_base_rest=T_world_base)
            elif isinstance(term, TrajectoryCollisionCost):
                term.weight = np.where(on_feet, 0.0, term.weight).astype(np.float32)  # standing on the floor is free
    if config.stages[0].method == "mppi":  # the joints that carry the feet stay unsampled
        joints = spec.link_ancestor_joints_mask[foot_indices].any(axis=0) & (spec.actuated_joint_indices >= 0)
        carried = np.isin(np.arange(robot.num_actuated_joints), spec.actuated_joint_indices[joints])
        config.stages[0].std_scale = (~carried).astype(np.float32)
    return config


__all__ = [
    "build_ik_config",
    "build_pose_goal_config",
    "humanoid_lbfgs",
    "humanoid_lbfgs_fast",
    "humanoid_mppi",
    "joint_lbfgs",
    "pose_adam",
    "pose_adamw",
    "pose_gd",
    "pose_lbfgs",
    "pose_lbfgs_fast",
    "pose_lbfgs_volume",
    "pose_lm",
    "pose_lm_fast",
    "pose_mppi",
    "stand",
]
