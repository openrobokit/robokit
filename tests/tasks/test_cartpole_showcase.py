"""Observation and action contracts for the CartPole showcase tasks."""

from dataclasses import replace

import pytest
import torch
import warp as wp

from robokit.env import Env


pytestmark = pytest.mark.torch


class TestCartpoleShowcase:
    def test_state_preserves_the_pole_first_order_and_action_bounds(self):
        pytest.importorskip("mujoco")
        from robokit.tasks.classic_control.cartpole_showcase import STATE

        env = Env(replace(STATE, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=11)
            assert env.single_action_space.low.tolist() == [-1.0]
            assert env.single_action_space.high.tolist() == [1.0]
            observations, *_ = env.step(torch.full((1, 1), 2.0))
            data = env.sim.data.torch
            q, v = data.qpos[0], data.qvel[0]
            torch.testing.assert_close(observations["policy"][0], torch.stack((q[1], v[1], q[0], v[0])).float())
            torch.testing.assert_close(data.ctrl, torch.ones_like(data.ctrl))
        finally:
            env.close()

    def test_rgb_is_a_single_centered_image_rendered_after_reset(self):
        pytest.importorskip("mujoco_warp")
        from robokit.tasks.classic_control.cartpole_showcase import RGB

        with wp.ScopedDevice("cpu"):
            env = Env(replace(RGB, num_envs=2, physics="mjwarp"))
            try:
                initial, _ = env.reset(seed=11)
                assert initial["policy"].shape == (2, 100, 100, 3)
                assert initial.keys() == {"policy"}
                assert env.sim.data.torch.qpos[:, 1].abs().max() <= 0.125
                torch.testing.assert_close(initial["policy"].mean(dim=(1, 2)), torch.zeros(2, 3), atol=1e-7, rtol=0)
                updated, _ = env.reset(seed=31, options={"reset_mask": torch.tensor([True, False])})
                assert not torch.equal(initial["policy"][0], updated["policy"][0])
                torch.testing.assert_close(initial["policy"][1], updated["policy"][1])
            finally:
                env.close()
