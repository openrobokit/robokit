from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
import warp as wp
import yourdfpy

from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.motion_plan import (
    GradientTrajectoryOptimizerConfig,
    MotionPlannerConfig,
    Segment,
    SegmentMotionPlanner,
    SequenceMotionPlanner,
)
from robokit.helpers.motion_plan.constant_step import RetimeConfig, constant_step, retime, retime_buffers
from robokit.helpers.motion_plan.plan_goal import MotionPlanContext as ctx
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.robo import Robot


LIMITS = (2.0, 15.0, 150.0)  # rad/s (the URDF's), rad/s², rad/s³


def _plan(waypoints: list, fixed: tuple = (), one_segment: bool = False) -> tuple:
    xml = """<robot name="xy"><link name="base"/><link name="x"/><link name="tool"/>
    <joint name="qx" type="prismatic"><parent link="base"/><child link="x"/>
    <axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="2"/></joint>
    <joint name="qy" type="prismatic"><parent link="x"/><child link="tool"/>
    <axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="2"/></joint></robot>"""
    robot = Robot.load(yourdfpy.URDF.load(StringIO(xml)))
    stage = GradientTrajectoryOptimizerConfig(
        terms=[
            TrajectoryCost(PositionLimit(weight=100.0), name="position_limit"),
            TrajectoryLimitCost(
                order=(1, 2, 3),
                upper=(ctx.VELOCITY_LIMITS, ctx.ACCELERATION_LIMIT, ctx.JERK_LIMIT),
                weight=(300.0, 100.0, 10.0),
                dt=ctx.QUERY_STEP,
                name="derivative_bounds",
            ),
        ],
        lock_frames=(0, -1),
        solver=PopulationSolverConfig(
            stages=[Stage(200, 1, LBFGSOptimizerConfig(history_len=15, fold_line_search_gradient=True))]
        ),
    )
    config = MotionPlannerConfig(
        num_timesteps=20,
        acceleration_limit=LIMITS[1],
        jerk_limit=LIMITS[2],
        stages=(stage,),
        retime=RetimeConfig(speed_scale=1.0, max_dt=1.0, virtual_hold_frames=2),
        cuda_graph="none",
    )
    q = [np.asarray(w, np.float32) for w in waypoints]
    if one_segment:  # the start-goal move as one segment
        planner = SegmentMotionPlanner(replace(config), robot, "tool", device="cpu")
        return planner.solve_numpy(q[0], target_q=q[-1]), planner
    planner = SequenceMotionPlanner(replace(config), robot, "tool", device="cpu")
    durations = dict(fixed)
    result = planner.solve_numpy(q[0], [Segment(w, duration=durations.get(k)) for k, w in enumerate(q[1:])])
    return result, planner


def _peak_ratio(q: np.ndarray, time: np.ndarray) -> float:
    """The worst ratio of a plan's velocity, acceleration and jerk to the limits: the quartic through five frames."""
    first, last = time[1] - time[0], time[-1] - time[-2]
    p = np.concatenate([q[:1], q[:1], q, q[-1:], q[-1:]]).astype(np.float64)  # held still past both ends
    t = np.concatenate([time[0] - [2 * first, first], time, time[-1] + [last, 2 * last]]).astype(np.float64)
    worst = 0.0
    for f in range(len(q)):
        x = t[f : f + 5] - t[f + 2]
        c = np.linalg.solve(np.vander(x, 5, increasing=True), p[f : f + 5] - p[f + 2])  # q - q_f = sum c_k x^k
        derivatives = np.abs(c[1:4]) * np.array([1.0, 2.0, 6.0])[:, None]
        worst = max(worst, *(derivatives.max(1) / LIMITS))
    return worst


def _retime(q: np.ndarray, config, frames=(0, -1), seconds=(0.0,)) -> np.ndarray:
    """`retime` of one joint path `(frames,)` on CPU at the xy robot's limits; each frame's time."""
    q_wp = wp.array(q.astype(np.float32)[None, :, None], dtype=wp.float32, device="cpu")
    time = wp.empty((1, len(q)), dtype=wp.float32, device="cpu")
    ends = wp.array([f % len(q) for f in frames], dtype=wp.int32, device="cpu")
    held = wp.array(np.asarray(seconds, np.float32), dtype=wp.float32, device="cpu")
    limits = (wp.array([LIMITS[0]], dtype=wp.float32, device="cpu"), 0.25, LIMITS[1], LIMITS[2])
    retime(q_wp, *limits, config, ends, held, time)
    return time.numpy()[0]


class TestRetime:
    CONFIG = RetimeConfig(speed_scale=1.0, max_dt=1.0)

    def test_within_limits_at_their_bound(self):
        """A path's frames get times whose quartic derivatives stay within the limits and reach them somewhere."""
        q = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 24))) + 0.2 * np.linspace(0.0, 1.0, 24) ** 3
        time = _retime(q, self.CONFIG)
        assert (np.diff(time) > 0.0).all()
        assert 0.99 <= _peak_ratio(q[:, None], time) <= 1.0 + 1e-3  # the limits bind: no slower than needed

    @pytest.mark.regression("#523")
    def test_reused_scratch_keeps_each_plan_its_own_steps(self):
        """A slow plan, a fast one on the same scratch, then the slow one again: its times as the first time."""
        slow, fast = 0.1 * np.linspace(0.0, 1.0, 12) ** 2, np.linspace(0.0, 1.0, 12) ** 2
        q = wp.zeros((1, 12, 1), dtype=wp.float32, device="cpu")
        buffers, time = retime_buffers(1, 12, "cpu"), wp.empty((1, 12), dtype=wp.float32, device="cpu")
        ends, free = wp.array([0, 11], dtype=wp.int32, device="cpu"), wp.zeros(1, dtype=wp.float32, device="cpu")
        limits = (wp.array([LIMITS[0]], dtype=wp.float32, device="cpu"), 0.25, LIMITS[1], LIMITS[2])
        times = []
        for x in (slow, fast, slow):
            q.assign(x.astype(np.float32)[None, :, None])
            retime(q, *limits, self.CONFIG, ends, free, time, buffers)
            times.append(time.numpy().copy())
        np.testing.assert_allclose(times[2], times[0], rtol=1e-6)

    def test_speed_scale_stretches_every_step(self):
        q = np.linspace(0.0, 1.0, 16) ** 2
        fast, slow = _retime(q, self.CONFIG), _retime(q, replace(self.CONFIG, speed_scale=0.5))
        np.testing.assert_allclose(slow, 2.0 * fast, rtol=1e-4)

    def test_fixed_seconds_and_no_config(self):
        """A fixed segment spreads its seconds evenly; without a config every free step is the planning step."""
        q = np.linspace(0.0, 1.0, 9)
        time = _retime(q, None, frames=(0, 4, 8), seconds=(0.0, 2.0))
        np.testing.assert_allclose(time, np.r_[0.25 * np.arange(5), 1.0 + 0.5 * np.arange(1, 5)], rtol=1e-6)


class TestPlanTiming:
    def test_each_step_takes_its_own_time_within_limits(self):
        """A plan's steps differ, each what its frames need: shorter than one constant step, and within the limits."""
        start, goal = [0.0, 0.0], [1.0, 0.5]
        result, planner = _plan([start, goal])
        steps = np.diff(result.time_traj[0])
        assert steps.min() > 0.0
        assert steps.max() > 1.5 * steps.min()
        assert _peak_ratio(result.q_traj[0], result.time_traj[0]) <= 1.0 + 1e-3
        constant = wp.zeros(1, dtype=wp.float32, device="cpu")
        constant_step(
            wp.array(result.q_traj, dtype=wp.float32, device="cpu"),
            *planner._step_limits,
            planner.config.retime,
            constant,
        )
        assert result.motion_time[0] < 0.95 * float(constant.numpy()[0]) * len(steps)
        np.testing.assert_allclose(result.q_traj[0, [0, -1]], [start, goal], atol=1e-5)

    def test_a_segment_plan_times_as_its_one_segment_sequence(self):
        start, goal = [0.0, 0.0], [1.0, 0.5]
        sequence, _ = _plan([start, goal])
        segment, _ = _plan([start, goal], one_segment=True)
        np.testing.assert_allclose(segment.q_traj, sequence.q_traj, atol=1e-6)
        np.testing.assert_allclose(segment.time_traj, sequence.time_traj, rtol=1e-6)

    def test_fixed_segments_keep_their_durations(self):
        waypoints = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]]
        result, _ = _plan(waypoints, fixed=((1, 1.0),))
        w = result.waypoint_indices
        time = result.time_traj[0]
        assert time[w[2]] - time[w[1]] == pytest.approx(1.0)
        np.testing.assert_allclose(np.diff(time[w[1] : w[2] + 1]), 1.0 / (w[2] - w[1]), rtol=1e-5)  # spread evenly
        # the free move's, held at its end with its own last step where the plan goes on at the fixed segment's
        assert _peak_ratio(result.q_traj[0, : w[1] + 1], time[: w[1] + 1]) <= 1.03
        samples = result.interpolate(0.01)[0]  # the plan plays each segment over its own time
        assert len(samples) == int(np.ceil(np.diff(time[list(w)]) / 0.01).sum()) + 1
