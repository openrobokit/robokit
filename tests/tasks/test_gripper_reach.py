"""Arm reaching preserves the goal of each live world until its command interval ends."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig
from robokit.tasks.gripper.reach import (
    PANDA_REACH,
    PANDA_REACH_ABSOLUTE,
    PANDA_REACH_HOLD,
    PANDA_REACH_RELATIVE,
    UR10_REACH,
    PoseGoal,
)
from robokit.tasks.gripper.reach_osc import PANDA_REACH_OSC


pytestmark = pytest.mark.torch
mujoco = pytest.importorskip("mujoco")


class TestArmReach:
    @pytest.mark.parametrize("config", [PANDA_REACH, UR10_REACH, PANDA_REACH_HOLD], ids=["panda", "ur10", "hold"])
    def test_goal_and_action_follow_each_world(self, config: EnvConfig):
        e = Env(replace(config, num_envs=2))
        try:
            e.reset(seed=17)
            goal = e.component(PoseGoal).pose
            prior = goal.clone()
            e.reset(options={"reset_mask": [True, False]})
            assert not torch.equal(goal[0], prior[0])
            torch.testing.assert_close(goal[1], prior[1])
            prior = goal.clone()
            e.steps[0] = 119
            action = torch.full((2, len(e.action_names)), 0.2, device=e.device)
            e.step(action)
            robot = e.sim.entity("robot")
            initial = robot.data.default_joint_pos[robot.actuated_ids]
            torch.testing.assert_close(e.sim.data.torch.ctrl, initial.expand_as(action) + 0.1)
            torch.testing.assert_close(goal[1], prior[1])
            assert torch.equal(goal[0], prior[0]) == (config is PANDA_REACH_HOLD)
            tip = e.component(PoseGoal).tip
            goal[:, :3] = e.sim.data.torch.xpos[:, tip]
            goal[:, 3:] = e.sim.data.torch.xquat[:, tip]
            goal[0, 3:] *= -1
            goal[1, 0] += 0.051
            torch.testing.assert_close(e.component(PoseGoal).success(e), torch.tensor([True, False], device=e.device))
        finally:
            e.close()

    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_torque_actions_reduce_pose_error(self, physics: str):
        env = Env(replace(PANDA_REACH_OSC, num_envs=2, physics=physics))
        try:
            env.reset(seed=17)
            data, tip = env.sim.data.torch, env.component(PoseGoal).tip
            target = torch.cat((data.xpos[:, tip], data.xquat[:, tip], data.ctrl.new_ones((2, 6))), dim=1)
            target[:, 0] += target.new_tensor((0.03, -0.03))
            env.component(PoseGoal).pose[:, 0] = 10.0
            env.act(target)
            limit = data.ctrl.new_tensor((87.0,) * 4 + (12.0,) * 3)
            assert (data.ctrl.abs() <= limit).all()
            assert data.ctrl[0, 1] * data.ctrl[1, 1] < 0
            for _ in range(12):
                env.step(target)
            assert ((target[:, :3] - data.xpos[:, tip]).norm(dim=1) < 0.005).all()
        finally:
            env.close()

    @pytest.mark.parametrize("config", [PANDA_REACH_RELATIVE, PANDA_REACH_ABSOLUTE], ids=["relative", "absolute"])
    def test_pose_actions_reduce_goal_error(self, config: EnvConfig):
        e = Env(replace(config, num_envs=1))
        try:
            e.reset(seed=17)
            sim, tip = e.sim, e.component(PoseGoal).tip
            q = sim.data.torch.qpos[0].cpu().numpy().copy()
            position = sim.data.torch.xpos[0, tip].clone()
            action = torch.zeros(1, len(e.action_names), device=e.device)
            relative = config is PANDA_REACH_RELATIVE
            if relative:
                action[0, 0] = 0.2
                target = position + position.new_tensor((0.01, 0, 0))
            else:
                target = position.new_tensor((0.5, 0.0, 0.325))
                action[0, 3:] = sim.data.torch.xquat[0, tip]
            e.act(action)
            state = mujoco.MjData(sim.mjm)
            state.qpos[:] = q
            state.qpos[:7] = sim.data.torch.ctrl[0].cpu().numpy()
            mujoco.mj_kinematics(sim.mjm, state)
            pos_after = position.new_tensor(state.xpos[tip])
            assert (pos_after - target).norm() < (position - target).norm()
        finally:
            e.close()
