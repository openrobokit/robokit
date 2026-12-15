"""Verify the coupled OpenArm gripper and task-specific object motion."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env
from robokit.tasks.gripper.cube_lift import CubeTarget, lift_reward
from robokit.tasks.gripper.openarm_drawer import OPENARM_DRAWER
from robokit.tasks.gripper.openarm_lift import OPENARM_CUBE_LIFT


pytestmark = pytest.mark.torch


class TestOpenArmManipulation:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_lift_masked_goal_and_gripper(self, physics: str):
        env = Env(replace(OPENARM_CUBE_LIFT, num_envs=2, physics=physics))
        try:
            env.reset(seed=17)
            goal = env.component(CubeTarget).goal
            previous = goal.clone()
            env.reset(options={"reset_mask": [True, False]})
            assert not torch.equal(goal[0], previous[0])
            torch.testing.assert_close(goal[1], previous[1])
            data = env.sim.data.torch
            action = data.ctrl.new_zeros((2, 8))
            action[:, -1] = action.new_tensor((-1, 1))
            for _ in range(8):
                env.step(action)
            torch.testing.assert_close(data.ctrl[:, -1], action.new_tensor((0, 0.044)))
            fingers = env.sim.entity("robot").data.joint_pos[:, -2:]
            torch.testing.assert_close(fingers[:, 0], fingers[:, 1], atol=0.003, rtol=0)
            assert (fingers[0] < fingers[1]).all()
            env.sim.entity("box").write_root_link_pose_to_sim(goal, torch.tensor([True, False], device=env.device))
            env.sim.kinematics()
            torch.testing.assert_close(
                lift_reward(env, success_only=True), torch.tensor([True, False], device=env.device)
            )
        finally:
            env.close()

    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_drawer_extension_and_arm_targets(self, physics: str):
        env = Env(replace(OPENARM_DRAWER, num_envs=2, physics=physics))
        try:
            env.reset(seed=17)
            data, handle = env.sim.data.torch, env.sim.mjm.site("handle").id
            start = data.site_xpos[:, handle].clone()
            qadr = int(env.sim.mjm.joint("drawer").qposadr[0])
            data.qpos[:, qadr] = data.qpos.new_tensor((0.31, 0.29))
            env.sim.kinematics()
            torch.testing.assert_close(data.site_xpos[:, handle, 0], start[:, 0] - data.qpos[:, qadr])
            env.reset(seed=17)
            action = data.ctrl.new_zeros((2, 8))
            action[:, 0] = action.new_tensor((0.05, -0.05))
            _, reward, terminated, _, _ = env.step(action)
            torch.testing.assert_close(
                data.ctrl[:, 0], env.sim.entity("robot").data.default_joint_pos[0] + action[:, 0]
            )
            assert reward.isfinite().all()
            assert not terminated.any()
        finally:
            env.close()
