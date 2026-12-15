"""Frame history and masked resets for camera CartPole."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.classic_control import cartpole_vision  # noqa: E402


class TestCartpoleVision:
    def test_frame_history_advances_and_resets_one_world(self):
        cfg = replace(
            cartpole_vision.BALANCE,
            num_envs=2,
            scene=lambda: cartpole_vision.build_scene(device="cpu"),
        )
        env = Env(cfg)
        try:
            initial = env.reset(seed=489)[0]["policy"]
            saved = initial.clone()
            torch.testing.assert_close(initial, initial[:, :1].expand_as(initial))
            previous = initial
            for _ in range(5):
                observations, *_ = env.step(torch.full((2, 1), 0.8))
                frames = observations["policy"]
                torch.testing.assert_close(frames[:, :2], previous[:, 1:])
                previous = frames

            assert not torch.equal(previous[:, 0], previous[:, -1])
            torch.testing.assert_close(initial, saved)
            masked = env.reset(options={"reset_mask": torch.tensor([True, False])})[0]["policy"]
            torch.testing.assert_close(masked[0], masked[0, :1].expand_as(masked[0]))
            torch.testing.assert_close(masked[1], previous[1])
        finally:
            env.close()
