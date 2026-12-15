from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp
from robot_descriptions import panda_description

from robokit.helpers.motion_plan import Segment, SequenceMotionPlanner, presets
from robokit.robo import Robot
from robokit.utils.assembly_utils import assemble_urdf, merge_collision_spheres, merge_self_collision_ignore
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy.rotation_conversions import normalize_quaternion
from robokit.xform.numpy.transforms import pose7_to_tf_mat, tf_mat_to_pose7


pytestmark = pytest.mark.torch
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
HANDS = ("panda_hand", "b_panda_hand")


class TestPerLinkWaypoints:
    def _two_pandas(self, tmp_path: Path, device: str = DEVICE, **config) -> tuple:
        """Two Pandas facing each other 1.1 m apart, both at the ready pose; their planner and start."""
        T_mount_b = np.diag([-1.0, -1.0, 1.0, 1.0])
        T_mount_b[0, 3] = 1.1
        panda = Path(panda_description.URDF_PATH)
        urdf = assemble_urdf(tmp_path / "two.urdf", panda, panda, "panda_link0", "panda_link0", T_mount_b, "b_")
        franka = Path(__file__).parents[2] / "fixtures/franka_collision_spheres.yaml"
        spheres = merge_collision_spheres(tmp_path / "two.yaml", [(franka, ""), (franka, "b_")])
        franka_ignore = Path(__file__).parents[2] / "fixtures/franka_self_collision_ignore.yml"
        ignore = merge_self_collision_ignore(tmp_path / "two_ignore.yml", [(franka_ignore, ""), (franka_ignore, "b_")])
        robot = Robot.load(
            str(urdf), load_collision_spheres=True, collision_spheres_path=spheres, self_collision_ignore_path=ignore
        )
        planner_config = presets.build_pose_goal_config(max_retries=2, use_cuda_graph=device != "cpu")
        if device == "cpu":
            stages = tuple(
                replace(s, solver=replace(s.solver, stages=[replace(st, iters=60) for st in s.solver.stages]))
                for s in planner_config.stages
            )
            planner_config = replace(planner_config, stages=stages)
        planner = SequenceMotionPlanner(replace(planner_config, **config), robot, list(HANDS), device=device)
        start = np.zeros(robot.num_actuated_joints, np.float32)
        for prefix in ("", "b_"):
            for k, value in enumerate((0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)):
                start[robot.spec.actuated_joint_names.index(f"{prefix}panda_joint{k + 1}")] = value
        return planner, start

    def _hands(self, planner: SequenceMotionPlanner, q: np.ndarray) -> np.ndarray:
        """Each hand's pose `[x, y, z, qw, qx, qy, qz]` at each configuration, `(configs, 2, 7)`."""
        links = [planner.robot.link_names.index(name) for name in HANDS]
        return planner.robot.forward_kinematics_numpy(np.atleast_2d(q).astype(np.float32))[:, links]

    @pytest.mark.slow
    def test_each_arm_reaches_its_own_keyframe(self, tmp_path: Path):
        """Arm a reaches its keyframe while arm b is free and not there yet; then b reaches its own."""
        planner, start = self._two_pandas(tmp_path)
        key = pose7_to_tf_mat(self._hands(planner, start)[0])
        key[0, :3, 3] += (0.0, 0.1, -0.05)  # a's hand a little to its side and down, b's further to the other side
        key[1, :3, 3] += (0.0, -0.25, -0.1)
        result = planner.solve_numpy(start, [Segment({HANDS[0]: key[0]}, "a"), Segment({HANDS[1]: key[1]}, "b")])
        assert result.segment_frames is not None
        (_, a_end), (b_start, b_end) = result.segment_frames["a"], result.segment_frames["b"]
        reached = self._hands(planner, result.q_traj[0][[0, a_end, b_end]])[..., :3]
        miss = np.linalg.norm(reached - key[:, :3, 3], axis=-1)  # (start, a's end, b's end; hands)
        print(f"frames {result.segment_frames}, the miss per hand (m): {np.round(miss, 4).tolist()}")
        assert 0 < a_end == b_start < b_end
        assert miss[1, 0] < 0.005
        assert miss[2, 1] < 0.005
        assert miss[1, 1] > 0.03

    @pytest.mark.slow
    def test_naming_every_link_keeps_the_plan(self, tmp_path: Path):
        """On the CPU, NumPy pose dicts naming every target link plan bitwise the same as Warp ones."""
        planner, start = self._two_pandas(tmp_path, "cpu", max_retries=0)
        T_world_hand = self._hands(planner, start)[0]
        middle, goal = ((T_world_hand + np.array([0, 0.1, z, 0, 0, 0, 0])).astype(np.float32) for z in (0.0, 0.1))
        named = planner.solve_numpy(
            start, [Segment(dict(zip(HANDS, middle))), Segment(dict(zip(HANDS, goal)), path="joints")]
        )
        poses = [np.c_[T[:, :3], normalize_quaternion(T[:, 3:])] for T in (middle, goal)]
        poses = [{h: wp.array(T[k : k + 1], dtype=wp_vec7, device="cpu") for k, h in enumerate(HANDS)} for T in poses]
        plain = planner.solve(
            wp.array(start[None], device="cpu"), [Segment(poses[0]), Segment(poses[1], path="joints")]
        )
        for x, y in ((named.q_traj, plain.q_traj), (named.time_traj, plain.time_traj)):
            torch.testing.assert_close(torch.from_numpy(x), torch.from_numpy(y.numpy()), rtol=0, atol=0)

    @pytest.mark.slow
    def test_dict_keys_and_wrappers(self, tmp_path: Path):
        """Partial pose dicts plan alike in all APIs; a key naming no target link raises."""
        planner, start = self._two_pandas(tmp_path, "cpu", max_retries=0)
        key = pose7_to_tf_mat(self._hands(planner, start)[0])
        key[0, :3, 3] += (0.0, 0.1, -0.1)
        plain = planner.solve_numpy(start, [Segment({HANDS[0]: key[0]}), Segment(dict(zip(HANDS, key)))]).q_traj
        for goal in ({HANDS[0]: key[0], "other": key[1]}, {"other": key[0]}, {}):
            with pytest.raises(ValueError, match="names target links"):
                planner.solve_numpy(start, [Segment(goal), Segment(dict(zip(HANDS, key)))])
        T7 = tf_mat_to_pose7(key.astype(np.float32))  # as the NumPy wrapper reads the matrices
        T7 = np.c_[T7[:, :3], normalize_quaternion(T7[:, 3:])]
        pose = [wp.array(T[None], dtype=wp_vec7, device="cpu") for T in T7]
        warp_plan = planner.solve(
            wp.array(start[None], device="cpu"), [Segment({HANDS[0]: pose[0]}), Segment(dict(zip(HANDS, pose)))]
        )
        torch.testing.assert_close(torch.from_numpy(warp_plan.q_traj.numpy()), torch.from_numpy(plain), rtol=0, atol=0)
        T = torch.from_numpy(key.astype(np.float32))
        torch_plan = planner.solve_torch(
            torch.from_numpy(start), [Segment({HANDS[0]: T[0]}), Segment(dict(zip(HANDS, T)))]
        )
        torch.testing.assert_close(torch_plan.q_traj, torch.from_numpy(plain), rtol=0, atol=1e-3)
