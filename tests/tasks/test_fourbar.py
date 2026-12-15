"""Closed-linkage resets and the sustained upright success condition."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.classic_control.fourbar import SWINGUP, Upright  # noqa: E402


class TestFourbar:
    @pytest.mark.parametrize(("physics", "worlds"), [("mujoco", 1), ("mjwarp", 3)])
    def test_loop_and_hold(self, physics: str, worlds: int):
        if physics == "mjwarp":
            pytest.importorskip("mujoco_warp")
        env = Env(replace(SWINGUP, physics=physics, num_envs=worlds))
        try:
            env.reset(seed=17)
            data = env.sim.data.torch
            left, right = (env.sim.mjm.site(name).id for name in ("left_pin", "right_pin"))
            torch.testing.assert_close(data.site_xpos[:, left], data.site_xpos[:, right], atol=2e-7, rtol=0)
            for step in range(16):
                obs, reward, _, _, _ = env.step(torch.full((worlds, 1), 0.2 * (step % 3 - 1), device=env.device))
            env.sim.kinematics()
            assert torch.isfinite(obs["policy"]).all()
            assert torch.isfinite(reward).all()
            assert (data.site_xpos[:, left] - data.site_xpos[:, right]).norm(dim=1).max() < 0.003
            data.qpos.zero_()
            data.qvel.zero_()
            env.sim.forward()
            action = torch.zeros(worlds, 1, device=env.device)
            upright = env.component(Upright)
            for step in range(30):
                env.step(action)
                assert upright.success.all().item() == (step == 29)
            mask = torch.arange(worlds, device=env.device) == 0
            env.reset_worlds(mask)
            torch.testing.assert_close(upright.success, ~mask)
        finally:
            env.close()
