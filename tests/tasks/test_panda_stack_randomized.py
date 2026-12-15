"""Reset each world independently and observe the cube instance selected for each slot."""

from dataclasses import replace

import pytest
import torch
import warp as wp


pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig
from robokit.tasks.gripper.panda_stack import STACK, ResetStack
from robokit.tasks.gripper.panda_stack_randomized import PANDA_STACK_RANDOMIZED, PANDA_STACK_RANDOMIZED_IK_REL


pytestmark = pytest.mark.torch


class TestPandaStackRandomized:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    @pytest.mark.parametrize("config", [PANDA_STACK_RANDOMIZED, PANDA_STACK_RANDOMIZED_IK_REL])
    def test_instance_switch_and_timeout(self, config: EnvConfig, physics: str):
        with wp.ScopedDevice("cpu"):
            env = Env(replace(config, num_envs=4, physics=physics))
        try:
            first, _ = env.reset(seed=489)
            stack = env.component(ResetStack)
            cubes = stack.cubes + stack.spare_cubes
            first_positions = torch.stack([cube.data.root_link_pos_w for cube in cubes], dim=1)
            mask = torch.tensor([True, False, True, False])
            second, _ = env.reset(seed=490, options={"reset_mask": mask})
            positions = torch.stack([cube.data.root_link_pos_w for cube in cubes], dim=1)
            torch.testing.assert_close(positions[~mask], first_positions[~mask])
            torch.testing.assert_close(second["policy"][~mask], first["policy"][~mask])

            table = positions[:, :, 0] < 1
            assert (table[:, :3] ^ table[:, 3:]).all()
            assert (table[mask] != (first_positions[mask, :, 0] < 1)).any()
            active = torch.where(table[:, :3, None], positions[:, :3], positions[:, 3:])
            distances = torch.stack([(active[:, i] - active[:, j]).norm(dim=1) for i, j in ((0, 1), (1, 2), (0, 2))])
            assert (distances >= 0.1).all()
            offset = len(env.action_names) + 18
            poses = second["policy"][:, offset : offset + 21].reshape(4, 3, 7)
            torch.testing.assert_close(poses[:, :, :3], active)

            env.steps[:] = 598
            action = torch.zeros_like(env.action)
            if config is PANDA_STACK_RANDOMIZED:
                env.act(action)
                target = action.new_tensor(STACK.home_absolute[:7]).expand(env.num_envs, -1)
                torch.testing.assert_close(env.sim.data.torch.ctrl[:, :7], target)
            _, reward, terminated, timeout, _ = env.step(action)
            assert not reward.any()
            assert not terminated.any()
            assert not timeout.any()
            _, reward, terminated, timeout, _ = env.step(action)
            assert not reward.any()
            assert not terminated.any()
            assert timeout.all()
        finally:
            env.close()
