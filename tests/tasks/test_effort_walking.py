"""Effort clipping and terminal reward checks for torque-controlled walking."""

from dataclasses import replace

import pytest
import torch

from robokit.env import Env


pytestmark = pytest.mark.torch


class TestEffortWalking:
    def test_motor_clips_effort_but_keeps_raw_action_cost(self):
        pytest.importorskip("mujoco")
        from robokit.tasks.locomotion.ant import ANT

        config = replace(ANT, num_envs=1, physics="mujoco")
        nominal, excessive = Env(config), Env(config)
        try:
            nominal.reset(seed=11)
            excessive.reset(seed=11)
            action = torch.ones(1, 8)
            obs, reward, *_ = nominal.step(action)
            heavy_obs, heavy_reward, *_ = excessive.step(2 * action)
            torch.testing.assert_close(obs["policy"][:, :-8], heavy_obs["policy"][:, :-8])
            torch.testing.assert_close(heavy_obs["policy"][:, -8:], 2 * action)
            assert (reward > heavy_reward).all()
        finally:
            nominal.close()
            excessive.close()

    @pytest.mark.parametrize(("name", "penalty"), [("ant", -2.0), ("humanoid", -1.0)])
    def test_fall_applies_the_full_terminal_penalty(self, name: str, penalty: float):
        pytest.importorskip("mujoco")
        from robokit.tasks.locomotion.ant import ANT
        from robokit.tasks.locomotion.humanoid import HUMANOID

        config = {"ant": ANT, "humanoid": HUMANOID}[name]
        env = Env(replace(config, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=11)
            env.sim.data.torch.qpos[:, 2] = 0.15
            env.sim.forward()
            result = env.score()
            assert result["terminated"].item()
            assert not result["truncated"].item()
            torch.testing.assert_close(result["reward"], torch.tensor([penalty + 0.6 * env.dt]), atol=2e-6, rtol=1e-5)
        finally:
            env.close()
