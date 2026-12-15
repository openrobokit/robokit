"""Verify each color order and that a two-cube stack ignores the spare cube."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig
from robokit.tasks.gripper.panda_stack import ResetStack
from robokit.tasks.gripper.panda_stack_colors import (
    PANDA_STACK_BLUE_GREEN,
    PANDA_STACK_BLUE_GREEN_RED,
    PANDA_STACK_RED_GREEN,
    PANDA_STACK_RED_GREEN_BLUE,
)


pytestmark = pytest.mark.torch


class TestPandaStackColors:
    @pytest.mark.parametrize(
        ("config", "order"),
        [
            (PANDA_STACK_RED_GREEN, (1, 2)),
            (PANDA_STACK_RED_GREEN_BLUE, (1, 2, 0)),
            (PANDA_STACK_BLUE_GREEN, (0, 2)),
            (PANDA_STACK_BLUE_GREEN_RED, (0, 2, 1)),
        ],
    )
    def test_success_order(self, config: EnvConfig, order: tuple[int, ...]):
        env = Env(replace(config, num_envs=2))
        try:
            env.reset(seed=489)
            qpos = env.sim.data.torch.qpos
            for i, cube in enumerate(env.component(ResetStack).cubes):
                twist = qpos.new_zeros((2, 6))
                if i in order:
                    rank = order.index(i)
                    z0 = 0.02 + 0.04 * rank
                    z1 = 0.02 + 0.04 * (len(order) - 1 - rank)
                    T_world_cube = qpos.new_tensor(((0.49, -0.07, z0, 1, 0, 0, 0), (0.49, -0.07, z1, 1, 0, 0, 0)))
                else:
                    T_world_cube = qpos.new_tensor((0.6, 0.1, 0.02, 1, 0, 0, 0)).expand(2, 7)
                    twist[:, 0] = 0.3
                cube.write_root_link_pose_to_sim(T_world_cube)
                cube.write_root_link_velocity_to_sim(twist)
            env.sim.kinematics()
            torch.testing.assert_close(env.score()["terminated"], torch.tensor([True, False], device=env.device))
        finally:
            env.close()
