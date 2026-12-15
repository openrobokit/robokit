"""Spin action history and drop scoring."""

from dataclasses import replace

import pytest
import warp as wp


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.dex.leap_spin import LEAP_SPIN  # noqa: E402


class TestLeapSpin:
    def test_actions_masked_reset_and_drop(self):
        """Home-relative controls and lagged actions survive a reset of one world."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(LEAP_SPIN, num_envs=2))
        try:
            env.reset(seed=11)
            home = env.sim.entity("robot").data.default_joint_pos
            first = torch.full_like(env.action, 0.15)
            second = torch.full_like(env.action, 1.2)
            obs, _, _, _, _ = env.step(first)
            torch.testing.assert_close(obs["policy"][:, -16:], torch.zeros_like(first))
            obs, _, _, _, _ = env.step(second)
            torch.testing.assert_close(obs["policy"][:, -16:], first)
            torch.testing.assert_close(env.sim.data.torch.ctrl, (home + 0.6 * second).expand_as(second))
            torch.testing.assert_close(obs["critic"][:, :32], obs["policy"])

            qpos = env.sim.data.torch.qpos
            active = qpos[1].clone()
            obs, _ = env.reset(options={"reset_mask": torch.tensor([True, False])})
            torch.testing.assert_close(qpos[1], active, atol=0, rtol=0)
            torch.testing.assert_close(obs["policy"][0, -16:], torch.zeros_like(first[0]))
            torch.testing.assert_close(obs["policy"][1, -16:], first[1])

            cube = env.sim.entity("cube").data
            qpos[0, cube.root_q_adr + 2] = -0.2
            env.sim.data.torch.qvel[0, cube.root_v_adr : cube.root_v_adr + 6] = 0
            env.sim.forward()
            _, reward, terminated, truncated, _ = env.step(torch.zeros_like(first))
            assert terminated[0]
            assert not truncated[0]
            torch.testing.assert_close(reward[0], torch.tensor(-5.0), atol=1e-6, rtol=0)
        finally:
            env.close()
