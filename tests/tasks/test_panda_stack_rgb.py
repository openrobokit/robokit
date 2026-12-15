"""A wrist image follows its arm without changing the other world's observations."""

from dataclasses import replace

import pytest
import torch
import warp as wp


pytest.importorskip("mujoco_warp")

from robokit.env import Env
from robokit.tasks.gripper.panda_stack_rgb import PANDA_STACK_RGB


pytestmark = pytest.mark.torch


class TestPandaStackRgb:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_wrist_camera_is_attached_to_its_arm(self, physics: str):
        with wp.ScopedDevice("cpu"):
            env = Env(replace(PANDA_STACK_RGB, num_envs=2, physics=physics, renderer="mujoco"))
        try:
            before = env.reset(seed=489)[0]["policy"]
            cameras = env.sim.data.torch.cam_xpos.clone()
            robot = env.sim.entity("panda_")
            q = robot.data.joint_pos.clone()
            q[0, 0] += 0.22
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            env.sim.kinematics()
            after = env._observe()["policy"]
            torch.testing.assert_close(cameras[:, 0], env.sim.data.torch.cam_xpos[:, 0])
            assert (cameras[0, 1] - env.sim.data.torch.cam_xpos[0, 1]).norm() > 0.01
            assert (before[0, 1] != after[0, 1]).any()
            assert torch.equal(before[1], after[1])
            assert torch.equal(env.render(), after[:, 0])
        finally:
            env.close()
