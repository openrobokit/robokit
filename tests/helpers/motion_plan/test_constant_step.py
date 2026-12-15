import dataclasses

import numpy as np
import pytest
import warp as wp

from robokit.helpers.motion_plan import MotionPlanResult
from robokit.helpers.motion_plan.constant_step import RetimeConfig, constant_step
from robokit.robo import Robot


Q_TRAJ = np.array([[[0.0], [1.0], [2.0]], [[0.0], [2.0], [4.0]]], np.float32)
TIME_TRAJ = np.array([[0.0, 0.5, 1.0], [0.0, 0.25, 0.5]], np.float32)
LIMITS = (15.0, 500.0)  # acceleration (rad/s²) and jerk (rad/s³)
INTERPOLATED = np.array([[0.0, 0.5, 1.0, 1.5, 2.0], [0.0, 2.0, 4.0, 4.0, 4.0]], np.float32)[..., None]  # 0.25 s apart


def _velocity_limits(robot: Robot, device: str) -> wp.array:
    return wp.from_numpy(robot.spec.actuated_joint_velocity_limits.astype(np.float32), device=device)


class TestConstantStep:
    def test_virtual_hold_frames_ramp_within_limits(self, panda_robot):
        """A path moving from its first step needs a longer dt once start / goal are held, and then fits the limits."""
        num_frames = 16
        q = np.repeat(panda_robot.spec.midrange_q[None, None], num_frames, axis=1)
        q[0, :, 0] += np.linspace(0.0, 1.0, num_frames)  # one arm joint moves at constant speed from its first step
        q_wp = wp.from_numpy(q.astype(np.float32), dtype=wp.float32, device="cpu")
        base = RetimeConfig(speed_scale=1.0, max_dt=1.0)
        motion_time = {}
        for hold in (0, 2):
            config = dataclasses.replace(base, virtual_hold_frames=hold)
            step = wp.zeros(1, dtype=wp.float32, device="cpu")
            constant_step(q_wp, _velocity_limits(panda_robot, "cpu"), 0.25, *LIMITS, config, step)
            motion_time[hold] = float(step.numpy()[0]) * (num_frames - 1)
        assert motion_time[2] > motion_time[0]

        dt = motion_time[2] / (num_frames - 1)
        p = np.pad(q[0].astype(np.float64), ((2, 2), (0, 0)), mode="edge")
        vel = (p[:-4] - 8 * p[1:-3] + 8 * p[3:-1] - p[4:]) / (12 * dt)
        acc = (-p[:-4] + 16 * p[1:-3] - 30 * p[2:-2] + 16 * p[3:-1] - p[4:]) / (12 * dt**2)
        jerk = (-0.5 * p[:-4] + p[1:-3] - p[3:-1] + 0.5 * p[4:]) / dt**3
        tol = 1.0 + 1e-5
        assert (np.abs(vel) <= panda_robot.spec.actuated_joint_velocity_limits * tol).all()
        assert np.abs(acc).max() <= LIMITS[0] * tol
        assert np.abs(jerk).max() <= LIMITS[1] * tol

    def test_speed_scale_stretches_the_step(self, panda_robot):
        """Half speed doubles the step the limits allow."""
        q = np.repeat(panda_robot.spec.midrange_q[None, None], 8, axis=1)
        q[0, :, 0] += np.linspace(0.0, 1.0, 8)
        q_wp = wp.from_numpy(q.astype(np.float32), dtype=wp.float32, device="cpu")
        steps = []
        for speed_scale in (1.0, 0.5):
            config = RetimeConfig(speed_scale=speed_scale, max_dt=1.0)
            step = wp.zeros(1, dtype=wp.float32, device="cpu")
            constant_step(q_wp, _velocity_limits(panda_robot, "cpu"), 0.25, *LIMITS, config, step)
            steps.append(float(step.numpy()[0]))
        np.testing.assert_allclose(steps[1], 2.0 * steps[0], rtol=1e-6)


class TestInterpolate:
    """Each segment spreads ceil(its time / dt) steps over its time; the shorter plan holds its last frame."""

    def test_numpy(self):
        result = MotionPlanResult(Q_TRAJ, TIME_TRAJ)
        np.testing.assert_allclose(result.interpolate(0.25), INTERPOLATED)
        np.testing.assert_allclose(
            result.interpolate(0.5, speed_scale=0.5), INTERPOLATED
        )  # twice as long, same samples

    def test_torch(self):
        torch = pytest.importorskip("torch")
        for device in ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
            q_traj, time_traj = torch.from_numpy(Q_TRAJ).to(device), torch.from_numpy(TIME_TRAJ).to(device)
            out = MotionPlanResult(q_traj, time_traj).interpolate(0.25)
            torch.testing.assert_close(out, torch.from_numpy(INTERPOLATED).to(device))
