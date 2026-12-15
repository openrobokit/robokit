# pyright: reportGeneralTypeIssues=false
import dataclasses
from typing import Any, Callable, Optional, cast

import numpy as np
import pytest
import warp as wp

from robokit.geom import WarpScene
from robokit.helpers.motion_plan import Segment, SegmentMotionPlanner, SequenceMotionPlanner, presets
from robokit.helpers.motion_plan.spline_time_optimizer import COEFFICIENTS, SplineTimeOptimizer, _TimingKey
from robokit.opt import VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout, entry
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.xform.numpy import pose7_to_tf_mat
from tests.robo.test_rnea import TWO_LINK_URDF


@wp.struct
class _PullArgs:
    weight: float


@wp.kernel
def _pull_kernel(
    y: wp.array2d(dtype=wp.float32),
    weight: float,
    need: int,
    costs: wp.array1d(dtype=wp.float32),
    jtj: wp.array3d(dtype=wp.float32),
    jtr: wp.array3d(dtype=wp.float32),
):
    path, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    r = weight * (y[path, k] - 0.5)
    wp.atomic_add(costs, path, 0.5 * r * r)
    if need != 0:
        wp.atomic_add(jtj, path, k, k, weight * weight)
        wp.atomic_add(jtr, path, k, 0, weight * r)


class _Pull(FusedCost):
    """Each speed coefficient pulled to 1/2: a plain term beside the spline's, fused or not."""

    var_key = _TimingKey.SPEED
    residual_weight = None

    def __init__(self, weight: float, device: str):
        self.weight, self._none = weight, wp.zeros((1, 1, 1), dtype=wp.float32, device=device)

    @property
    def residual_dim(self) -> int:
        return COEFFICIENTS

    def compute_weighted_residual(self, var_values: VarValues, *args: Any, **kwargs: Any) -> wp.array:
        raise NotImplementedError("_Pull adds its normal equations itself")

    def accumulate_normal_equations(
        self, var_values: VarValues, *, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ):
        y = cast(VectorVar, var_values.get(self.var_key)).x
        out = [costs, JtJ if JtJ is not None else self._none, Jtr if JtJ is not None else self._none]
        wp.launch(_pull_kernel, y.shape, [y, self.weight, int(JtJ is not None)], out, device=y.device)

    def get_entry_band(self, layout: FusedLayout) -> int:
        return 0

    def fused_args(self, state: VectorVar, layout: FusedLayout) -> _PullArgs:
        args = _PullArgs()
        args.weight = self.weight
        return args

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        add = layout.add()

        def residuals(a: _PullArgs, x: VectorVar.Fused, sums: layout.Sums) -> layout.Sums:
            for i in range(COEFFICIENTS):
                v, dv = entry(x, i)
                sums = add(sums, x, a.weight * (v - 0.5), a.weight * dv)
            return sums

        return residuals


def _derivatives(q: np.ndarray, dt: float):
    """The benchmark judge's five-point velocity, acceleration and jerk, with held ends."""
    p = np.pad(q, ((2, 2), (0, 0)), mode="edge")
    v = (p[:-4] - 8 * p[1:-3] + 8 * p[3:-1] - p[4:]) / (12 * dt)
    a = (-p[:-4] + 16 * p[1:-3] - 30 * p[2:-2] + 16 * p[3:-1] - p[4:]) / (12 * dt**2)
    j = (-0.5 * p[:-4] + p[1:-3] - p[3:-1] + 0.5 * p[4:]) / dt**3
    return v, a, j


class TestSplineTimeOptimal:
    def test_straight_line_is_jerk_limited_bang_coast_bang(self):
        # a monotone rest-to-rest spline: its time-optimal duration is the jerk-limited trapezoid's
        frames, steps, distance = 41, 2, 1.0
        spans = (frames - 1) // steps
        controls = np.r_[np.zeros(4), np.linspace(0, distance, spans - 3)[1:-1], np.full(4, distance)]
        basis = np.zeros((frames, spans + 3))
        for f in range(frames):
            span = min(f // steps, spans - 1)
            t = f / steps - span
            basis[f, span : span + 4] = (
                np.array([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3]) / 6
            )
        q = (basis @ controls)[None, :, None].astype(np.float32)
        opt = SplineTimeOptimizer(frames, steps, np.array([2.0]), 15.0, 500.0, device="cpu")
        timed, span = opt.solve(wp.array(q, dtype=wp.float32, device="cpu"))
        v, a, j = 2.0 * 0.95, 15.0 * 0.95, 500.0 * 0.95
        ideal = distance / v + v / a + a / j
        duration = float(opt.duration.numpy()[0])
        assert ideal <= duration < 1.03 * ideal
        vel, acc, jerk = _derivatives(
            timed.numpy()[0].astype(np.float64), float(span.numpy()[0]) / (opt.num_samples - 1)
        )
        assert np.abs(vel).max() <= 2.0
        assert np.abs(acc).max() <= 15.0
        assert np.abs(jerk).max() <= 500.0
        np.testing.assert_allclose(timed.numpy()[0, [0, -1], 0], [0.0, distance], atol=1e-5)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="fused LM needs CUDA")
    def test_fused_lm_matches_unfused(self):
        # CUDA's fused LM (a coefficient a thread, joints over copies, a banded solve) times as the CPU's LMOptimizer
        spec = RobotSpec.parse_urdf(
            TWO_LINK_URDF.format(m1=0.8, m2=0.8, l1=0.4, l2=0.3, mimic="")
        )  # gravity alone near j1's effort
        s = np.linspace(0.0, 1.0, 41)[:, None]
        moves = ((1.0, 0.3), (-0.5, 0.8), (2.0, -0.4))
        frames = np.stack([np.hstack([a * s, b * np.sin(np.pi * s)]) for a, b in moves]).astype(np.float32)
        durations = []
        for device in ("cpu", "cuda:0"):
            opt = SplineTimeOptimizer(41, 2, np.array([2.0, 2.0]), 15.0, 500.0, robot_spec=spec, device=device)
            opt.solve(wp.array(frames, dtype=wp.float32, device=device))
            durations.append(opt.duration.numpy())
        np.testing.assert_allclose(durations[1], durations[0], rtol=1e-3)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="fused LM needs CUDA")
    def test_fused_lm_after_a_plain_term(self):
        # a plain term before the spline's, its barrier shrunk by LM's epilogue, as the CPU's unfused LMOptimizer
        s = np.linspace(0.0, 1.0, 41)[:, None]
        moves = ((1.0, 0.3), (-0.5, 0.8), (2.0, -0.4))
        frames = np.stack([np.hstack([a * s, b * np.sin(np.pi * s)]) for a, b in moves]).astype(np.float32)
        durations = []
        for device in ("cpu", "cuda:0"):
            opt = SplineTimeOptimizer(41, 2, np.array([2.0, 2.0]), 15.0, 500.0, device=device)
            opt.allocate(len(moves))
            config = LMOptimizerConfig(max_iter=opt.iters, early_stopping_interval=0, fused="auto")
            lm = LMOptimizer([_Pull(0.05, device), opt._lm.terms[0]], config, device=device)
            lm.epilogue, opt._lm = opt._lm.epilogue, lm
            opt._lm.solve(opt._values)
            opt.solve(wp.array(frames, dtype=wp.float32, device=device))
            assert opt._lm.fused == (device != "cpu")
            durations.append(opt.duration.numpy())
        np.testing.assert_allclose(durations[1], durations[0], rtol=1e-3)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the spline preset's graph needs CUDA")
    def test_pose_spline_plans_within_limits(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        planner = SegmentMotionPlanner(presets.pose_spline, robot, "panda_hand", device="cuda:0")
        start_q = robot.spec.midrange_q.astype(np.float32)
        goal = robot.forward_kinematics_numpy((start_q + np.float32(0.4))[None], device="cuda:0")[
            0, planner.target_link_indices[0]
        ]
        result = planner.solve_numpy(start_q, T_world_target=goal)
        q = result.q_traj[0].astype(np.float64)
        dt = float(result.motion_time[0]) / (q.shape[0] - 1)
        vel, acc, jerk = _derivatives(q, dt)
        limits = planner.robot.spec.actuated_joint_velocity_limits
        assert np.all(np.abs(vel) <= limits)
        assert np.abs(acc).max() <= 15.0
        assert np.abs(jerk).max() <= 500.0
        np.testing.assert_allclose(q[0], start_q, atol=1e-5)
        reached = robot.forward_kinematics_numpy(q[-1:].astype(np.float32), device="cuda:0")[
            0, planner.target_link_indices[0]
        ]
        np.testing.assert_allclose(reached[:3], goal[:3], atol=5e-3)
        # a sequence's fixed duration (a lone segment's: all its frames) keeps its retime: no time-optimal timing
        duration = planner.config.num_timesteps * planner.config.dt
        sequence = SequenceMotionPlanner(presets.pose_spline, robot, "panda_hand", device="cuda:0")
        fixed = sequence.solve_numpy(start_q, [Segment({"panda_hand": goal}, duration=duration)])
        np.testing.assert_allclose(fixed.motion_time, [duration], rtol=1e-3)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the spline preset's graph needs CUDA")
    def test_pose_spline_takes_a_moved_sphere(self, panda_robot_with_collision):
        """A sphere moved into a box after a captured plan (`set_collision_spheres`): the next plan is captured anew."""
        robot, device = Robot(dataclasses.replace(panda_robot_with_collision.spec)), "cuda:0"  # (its own spheres)
        spec, hand = robot.spec, robot.spec.link_names.index("panda_hand")
        start_q = spec.midrange_q.astype(np.float32)
        poses = robot.forward_kinematics_numpy(start_q + np.array([[0.0], [0.2], [0.4]], np.float32), device=device)[
            :, hand
        ]
        box = np.eye(4, dtype=np.float32)
        box[:3, 3] = poses[1, :3] + [0.0, 0.0, 0.25]  # 25 cm above the path's middle

        def planner() -> SegmentMotionPlanner:
            scene = WarpScene(1, device).add(
                "box", [[0.05] * 3], poses=wp.array(box[None], dtype=wp.mat44, device=device)
            )
            return SegmentMotionPlanner(presets.pose_spline, robot, "panda_hand", scene=scene, device=device)

        captured = planner()
        before = captured.solve_numpy(start_q, T_world_target=poses[2]).q_traj
        # a hand sphere 25 cm above the hand (at the start) and 10 cm wide: midway, in the box
        k = int(np.flatnonzero(spec.collision_spheres_link_indices == hand)[0])
        centers, radii = spec.local_collision_sphere_centers.copy(), spec.collision_sphere_radii.copy()
        T_hand_world = np.linalg.inv(pose7_to_tf_mat(poses[0]))
        centers[k], radii[k] = (T_hand_world @ np.r_[poses[0, :3] + [0.0, 0.0, 0.25], 1.0])[:3], 0.1
        spec.set_collision_spheres(centers, radii, device)
        fresh = planner()
        after, again = (p.solve_numpy(start_q, T_world_target=poses[2]).q_traj for p in (captured, fresh))
        np.testing.assert_allclose(after, again, atol=1e-4)  # (replayed, and a new planner's)
        assert np.abs(after - before).max() > 0.1  # (around the box)
        # its start's clearance by the moved sphere's radius, as the new planner's (whose retries it gates)
        np.testing.assert_allclose(captured._start_distance.numpy(), fresh._start_distance.numpy(), atol=1e-6)

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the spline preset's planner needs CUDA")
    def test_time_optimal_needs_a_fixed_base_and_no_stage_retries(self, panda_robot_with_collision):
        floating = dataclasses.replace(presets.pose_spline.goal_ik, optimize_base=True)
        for config in (
            dataclasses.replace(
                presets.pose_spline, stage_timing=dataclasses.replace(presets.pose_spline.stage_timing, retries=1)
            ),
            dataclasses.replace(presets.pose_spline, goal_ik=floating),
        ):
            with pytest.raises(ValueError, match="time_optimal_scale"):
                SegmentMotionPlanner(config, panda_robot_with_collision, "panda_hand", device="cuda:0")
