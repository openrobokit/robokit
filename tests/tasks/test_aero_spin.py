"""Absolute Aero motor targets, lagged commands, and drop scoring."""

from dataclasses import replace

import pytest
import warp as wp


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.dex.aero_spin import AERO_SPIN, Actor  # noqa: E402


class TestAeroSpin:
    def test_targets_and_drop(self):
        """Six independently routed cables and one joint receive absolute controls, and a fall ends the episode."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(AERO_SPIN, num_envs=1, physics="mujoco"))
        try:
            obs, _ = env.reset(seed=17)
            assert (obs["policy"][:, :6].abs() <= 0.005).all()
            first = torch.tensor([[0.10, -0.06, 0.08, 0.02, -0.16, 0.09, -0.12]])
            second = -first
            obs, _, _, _, _ = env.step(first)
            torch.testing.assert_close(obs["policy"][:, -7:], torch.zeros_like(first))
            torch.testing.assert_close(obs["critic"][:, :14], obs["policy"])
            obs, _, _, _, _ = env.step(second)
            torch.testing.assert_close(obs["policy"][:, -7:], first)
            actor = env.component(Actor)
            torch.testing.assert_close(env.sim.data.torch.ctrl, actor.home_control + second * actor.scale)

            cube = env.sim.entity("cube").data
            data = env.sim.data.torch
            data.qpos[:, cube.root_q_adr + 2] = -0.1
            data.qvel[:, cube.root_v_adr : cube.root_v_adr + 6] = 0
            env.sim.forward()
            view = env.score()
            assert view["terminated"].item()
            assert not view["truncated"].item()
            torch.testing.assert_close(view["reward"], 0.05 * (-100.0 - (second - first).square().sum(1)))
        finally:
            env.close()
