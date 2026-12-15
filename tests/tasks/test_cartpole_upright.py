"""The upright CartPole score penalizes whole revolutions of the pole."""

import math
from dataclasses import replace

import pytest
import torch

from robokit.env import Env


pytestmark = pytest.mark.torch


class TestCartpoleUpright:
    def test_full_revolution_changes_the_reward(self):
        pytest.importorskip("mujoco")
        from robokit.tasks.classic_control.cartpole_upright import UPRIGHT

        env = Env(replace(UPRIGHT, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=11)
            env.sim.data.torch.qpos[0] = env.sim.data.torch.qpos.new_tensor((0.0, math.tau))
            env.sim.data.torch.qvel.zero_()
            env.sim.forward()
            _, reward, terminated, truncated, _ = env.step(torch.zeros(1, 1))
            assert not (terminated | truncated).item()
            torch.testing.assert_close(reward, torch.tensor([(1.0 - math.tau**2) * env.dt]))
        finally:
            env.close()
