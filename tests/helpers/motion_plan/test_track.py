import numpy as np
import pytest
import warp as wp

from robokit.assets.robots.arms import franka_panda
from robokit.helpers.motion_plan import SegmentMotionPlanner, presets
from robokit.lie.se3_kernels import se3_interpolate_func
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7


@wp.kernel
def _interpolate_kernel(
    a: wp.array(dtype=wp_vec7), z: wp.array(dtype=wp_vec7), alpha: float, out: wp.array(dtype=wp_vec7)
):
    out[0] = se3_interpolate_func(a[0], z[0], alpha)


def _planner(spheres: bool = True) -> SegmentMotionPlanner:
    path = franka_panda.COLLISION_SPHERE_PATH if spheres else None
    robot = Robot.load(franka_panda.URDF_PATH, load_collision_spheres=spheres, collision_spheres_path=path)
    return SegmentMotionPlanner(presets.pose_lbfgs, robot, "panda_hand", device="cpu")


class TestTrack:
    """`track`: the hand on its straight path to the goal, frame by frame."""

    def test_se3_interpolate_lerps_and_slerps_the_short_way(self):
        half = np.sqrt(0.5)
        a = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], np.float32)
        z = np.array([[1.0, 2.0, 0.0, -half, 0.0, 0.0, -half]], np.float32)  # 90 deg about z, as its negated quaternion
        out = wp.empty(1, dtype=wp_vec7, device="cpu")
        a, z = (wp.array(x, dtype=wp_vec7, device="cpu") for x in (a, z))
        wp.launch(_interpolate_kernel, 1, [a, z, 0.5], [out], device="cpu")
        pose = out.numpy()[0]
        np.testing.assert_allclose(pose[:3], [0.5, 1.0, 0.0], atol=1e-6)
        angle = 2 * np.arccos(min(1.0, abs(pose[3])))
        np.testing.assert_allclose(angle, np.pi / 4, atol=1e-5)  # half of 90 deg, not of 270

    def test_the_hand_follows_its_straight_path_and_turns(self):
        planner = _planner()
        robot, hand = planner.robot, planner.robot.link_names.index("panda_hand")
        q = robot.spec.midrange_q.astype(np.float32)
        start = robot.forward_kinematics_numpy(q)[hand]
        c, s = np.cos(np.pi / 12), np.sin(np.pi / 12)  # 30 deg about the world z
        turn = np.array([c * start[3] - s * start[6], c * start[4] - s * start[5], c * start[5] + s * start[4],
                         c * start[6] + s * start[3]])  # fmt: skip
        goal = np.r_[start[:3] + np.array([0.05, 0.0, -0.1]), turn].astype(np.float32)
        plan = planner.track_numpy(q, goal, position_threshold_m=1e-3, orientation_threshold_rad=0.01)
        n = planner.config.num_timesteps
        assert plan.q_traj.shape == (1, n + 1, robot.num_actuated_joints)
        assert bool(plan.success[0])
        assert plan.motion_time[0] > 0.0
        np.testing.assert_allclose(plan.q_traj[0, 0], q)
        for k, qk in enumerate(plan.q_traj[0]):
            pose = robot.forward_kinematics_numpy(qk)[hand]
            np.testing.assert_allclose(pose[:3], start[:3] + k / n * (goal[:3] - start[:3]), atol=1.5e-3)

    def test_an_unreachable_goal_fails_and_fewer_queries_pad_the_batch(self):
        planner = _planner()
        robot, hand = planner.robot, planner.robot.link_names.index("panda_hand")
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (2, 1))
        start = robot.forward_kinematics_numpy(q[0])[hand]
        planner.warmup(2)
        far = start + np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        plan = planner.track_numpy(q[:1], far)
        assert plan.q_traj.shape[0] == 1
        assert not bool(plan.success[0])
        with pytest.raises(ValueError, match="Batch size mismatch"):
            planner.warmup(3)

    def test_a_robot_without_collision_spheres_tracks(self):
        """`track` needs the goal IK alone, not the trajectory stages' collision spheres."""
        planner = _planner(spheres=False)
        robot, hand = planner.robot, planner.robot.link_names.index("panda_hand")
        q = robot.spec.midrange_q.astype(np.float32)
        lowered = robot.forward_kinematics_numpy(q)[hand] - np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0])
        assert bool(planner.track_numpy(q, lowered).success[0])
