"""Check that the drawer controller smooths from the current target and respects masked resets."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig
from robokit.tasks.gripper.drawer import (
    PANDA_DRAWER,
    PANDA_DRAWER_ABSOLUTE,
    PANDA_DRAWER_RELATIVE,
    SOFT,
    grasp_and_open,
)
from robokit.xform.utils import quaternion_to_matrix


pytestmark = pytest.mark.torch
mujoco = pytest.importorskip("mujoco")


class TestDrawer:
    def test_commands_and_opening(self):
        env = Env(replace(PANDA_DRAWER, num_envs=2))
        try:
            env.reset(seed=17)
            data = env.sim.data.torch
            before = data.ctrl[:, :7].clone()
            lo, hi = env.sim.entity("robot", SOFT).data.soft_joint_pos_limits[:7].T
            action = torch.tensor([[1.0] * 7 + [-1.0], [-1.0] * 7 + [1.0]], device=env.device)
            env.act(action)
            torch.testing.assert_close(data.ctrl[:, :7], before.lerp(torch.stack((hi, lo)), 0.01))
            torch.testing.assert_close(data.ctrl[:, 7], action.new_tensor((0.0, 0.04)))
            before = grasp_and_open(env)
            drawer = env.sim.mjm.joint("drawer")
            qadr, vadr = int(drawer.qposadr[0]), int(drawer.dofadr[0])
            data.qpos[:, qadr] = action.new_tensor((-0.35, -0.2))
            data.qvel[:, vadr] = -0.1
            assert (grasp_and_open(env) > before).all()
            obs, _ = env.reset(options={"reset_mask": [True, False]})
            torch.testing.assert_close(obs["policy"][:, 18:20], action.new_tensor(((0, 0), (0.2, 0.1))))
        finally:
            env.close()

    @pytest.mark.parametrize("config", [PANDA_DRAWER_RELATIVE, PANDA_DRAWER_ABSOLUTE], ids=["relative", "absolute"])
    def test_pose_targets_and_gripper(self, config: EnvConfig):
        env = Env(replace(config, num_envs=1))
        try:
            env.reset(seed=17)
            sim, tip = env.sim, env.sim.mjm.body("robot/panda_hand").id
            data = sim.data.torch
            position = data.xpos[0, tip] + 0.107 * quaternion_to_matrix(data.xquat[0, tip])[:, 2]
            target = position + position.new_tensor((0.01, 0, 0))
            action = position.new_zeros((1, len(env.action_names)))
            if config is PANDA_DRAWER_ABSOLUTE:
                action[0, :3] = target
                action[0, 3:7] = data.xquat[0, tip]
            else:
                action[0, 0] = 0.02
            action[:, -1] = -1
            env.act(action)
            state = mujoco.MjData(sim.mjm)
            state.qpos[:] = data.qpos[0].cpu().numpy()
            state.qpos[:7] = data.ctrl[0, :7].cpu().numpy()
            mujoco.mj_kinematics(sim.mjm, state)
            pos_after = position.new_tensor(state.xpos[tip] + 0.107 * state.xmat[tip, 2::3])
            assert (pos_after - target).norm() < (position - target).norm()
            assert data.ctrl[0, -1] == 0.0
        finally:
            env.close()
