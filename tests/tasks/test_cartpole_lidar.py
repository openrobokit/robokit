"""Cart-pole lidar geometry and per-world scan history."""

from dataclasses import replace

import pytest
import torch

from robokit.env import Env


pytestmark = pytest.mark.torch


class TestCartpoleLidar:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_center_hit_and_masked_frame_history(self, physics: str):
        pytest.importorskip("mujoco")
        pytest.importorskip("mujoco_warp")
        import warp as wp

        from robokit.tasks.classic_control.cartpole_lidar import LIDAR

        with wp.ScopedDevice("cpu"):
            env = Env(replace(LIDAR, num_envs=2, physics=physics))
            try:
                initial, _ = env.reset(seed=13)
                torch.testing.assert_close(initial["policy"][:, 0], initial["policy"][:, 1])
                env.sim.data.torch.qpos.zero_()
                env.sim.data.torch.qvel.zero_()
                env.sim.forward()
                stepped, _, _, _ = env._rollout_step(torch.zeros(2, 1))
                scan = stepped["policy"][:, 1]
                torch.testing.assert_close(scan[:, 24, 80], torch.full((2,), 4.9 / 12))
                assert scan[0, 24, 79].item() == 0
                assert scan[0, 0, 0].item() == 0
                torch.testing.assert_close(stepped["policy"][:, 0], initial["policy"][:, 1])
                reset, _ = env.reset(options={"reset_mask": torch.tensor([True, False])})
                torch.testing.assert_close(reset["policy"][0, 0], reset["policy"][0, 1])
                torch.testing.assert_close(reset["policy"][1], stepped["policy"][1])
            finally:
                env.close()
