"""Test cube resets, grip commands, and goal rewards on all three 50 Hz controllers."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig
from robokit.tasks.gripper.cube_lift import (
    PANDA_CUBE_LIFT,
    PANDA_CUBE_LIFT_ABSOLUTE,
    PANDA_CUBE_LIFT_RELATIVE,
    CubeTarget,
    lift_reward,
)


pytestmark = pytest.mark.torch


class TestCubeLift:
    @pytest.mark.parametrize("config", [PANDA_CUBE_LIFT, PANDA_CUBE_LIFT_ABSOLUTE, PANDA_CUBE_LIFT_RELATIVE])
    def test_pick_contract(self, config: EnvConfig):
        env = Env(replace(config, num_envs=2))
        try:
            env.reset(seed=17)
            sim, tip = env.sim, env.sim.mjm.body("panda_hand").id
            data = sim.data.torch
            assert (env.dt, sim.substeps) == (0.02, 2)
            target = env.component(CubeTarget).goal
            old_target = target.clone()
            env.reset(options={"reset_mask": [True, False]})
            assert not torch.equal(target[0], old_target[0])
            torch.testing.assert_close(target[1], old_target[1])

            action = data.qpos.new_zeros((2, len(env.action_names)))
            if config is PANDA_CUBE_LIFT_ABSOLUTE:
                action[:, :3] = data.xpos[:, tip] + 0.107 * data.xmat[:, tip, :, 2]
                action[:, 3:7] = data.xquat[:, tip]
            else:
                action[:, 0] = 0.02
            action[:, -1] = action.new_tensor((-1, 1))
            box = env.sim.entity("box")
            for _ in range(3):
                _, reward, _, _, _ = env.step(action)
                assert reward.isfinite().all()
                height = data.qpos[:, box.data.root_q_adr + 2]
                torch.testing.assert_close(env.reward_values["lift"] > 0, height > 0.04)
            torch.testing.assert_close(data.ctrl[:, -1], action.new_tensor((0, 0.04)))
            if config is PANDA_CUBE_LIFT:
                home = env.sim.entity("panda_").data.default_joint_pos[:7].expand(2, 7)
                torch.testing.assert_close(data.ctrl[:, :7], home + 0.5 * action[:, :7])

            box.write_root_link_pose_to_sim(target, torch.tensor([True, False], device=env.device))
            env.sim.kinematics()
            torch.testing.assert_close(
                lift_reward(env, success_only=True), torch.tensor([True, False], device=env.device)
            )
            assert lift_reward(env)[0] > lift_reward(env)[1]
        finally:
            env.close()
