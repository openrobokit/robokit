"""Check that gaze changes the observation and stays bounded across selective resets."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.classic_control import cartpole_gaze  # noqa: E402


class TestCartpoleGaze:
    @pytest.mark.parametrize(("config", "channels"), [(cartpole_gaze.RGB, 3), (cartpole_gaze.DEPTH, 1)])
    def test_gaze_moves_images_and_resets_only_selected_world(self, config: EnvConfig, channels: int):
        with wp.ScopedDevice("cpu"):
            env = Env(replace(config, num_envs=2))
        try:
            obs = env.reset(seed=489)[0]
            start = obs["policy"]
            torch.testing.assert_close(start[:, :channels], start[:, channels:])
            torch.testing.assert_close(obs["gaze"], torch.zeros_like(obs["gaze"]))
            assert torch.equal(obs["oracle"][:, 2], torch.ones(env.num_envs))

            action = torch.tensor([[0.0, 1.0, -1.0], [0.0, -1.0, 1.0]])
            obs = env.step(action)[0]
            gaze = 0.1 * action[:, 1:]
            torch.testing.assert_close(obs["gaze"], torch.cat((gaze, gaze / env.dt), dim=1))
            torch.testing.assert_close(start[:, channels:], obs["policy"][:, :channels])
            assert not torch.equal(obs["policy"][:, :channels], obs["policy"][:, channels:])
            for _ in range(8):
                obs = env.step(action)[0]
            torch.testing.assert_close(obs["gaze"][:, :2].norm(dim=1), torch.ones(2))

            saved = env.get_state()
            reset = env.reset(options={"reset_mask": torch.tensor([True, False])})[0]
            torch.testing.assert_close(reset["gaze"][0], torch.zeros(4))
            torch.testing.assert_close(reset["gaze"][1], obs["gaze"][1])
            torch.testing.assert_close(reset["policy"][0, :channels], reset["policy"][0, channels:])
            torch.testing.assert_close(reset["policy"][1], obs["policy"][1])
            env.set_state(saved)
            torch.testing.assert_close(env._observe()["gaze"], obs["gaze"])
        finally:
            env.close()
