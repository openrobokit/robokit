"""Position-drive targets, balance failure, and ordered Hopper actions in the classical tasks."""

import math
from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytestmark = pytest.mark.torch

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.classic_control import cartpole_pd, hopper_pd  # noqa: E402


class TestPositionControl:
    @pytest.mark.parametrize("config", [cartpole_pd.SWINGUP, cartpole_pd.BALANCE])
    def test_cartpole_drive_and_failure(self, config: EnvConfig):
        env = Env(replace(config, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=37)
            data = env.sim.data.torch
            cart = data.qpos[:, :1].clone()
            offset = torch.full((1, 1), 0.2)
            env.act(offset)
            torch.testing.assert_close(data.ctrl, cart + offset)
            data.qpos[:] = data.qpos.new_tensor((0, math.pi))
            data.qvel.zero_()
            env.sim.forward()
            _, reward, terminated, truncated, _ = env.step(torch.zeros_like(offset))
            torch.testing.assert_close(reward, torch.zeros_like(reward), atol=1e-6, rtol=0)
            assert terminated.item() == (config is cartpole_pd.BALANCE)
            assert not truncated.item()
        finally:
            env.close()

    @pytest.mark.parametrize("config", [hopper_pd.STAND, hopper_pd.HOP])
    def test_hopper_drive_order_and_offsets(self, config: EnvConfig):
        env = Env(replace(config, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=37)
            data = env.sim.data.torch
            joint_names = ("hip", "knee", "waist", "ankle")
            addresses = [int(env.sim.mjm.joint(name).qposadr[0]) for name in joint_names]
            targets = data.qpos[:, addresses] + data.qpos.new_tensor((0.2, -0.4, 0.6, -0.32))
            action = torch.tensor([[0.1, -0.2, 0.3, -0.4]])
            _, reward, terminated, truncated, _ = env.step(action)
            assert env.action_names == joint_names
            actuators = [env.sim.mjm.actuator(name).id for name in joint_names]
            torch.testing.assert_close(data.ctrl[:, actuators], targets)
            assert torch.isfinite(reward).all()
            assert not terminated.item()
            assert not truncated.item()
        finally:
            env.close()
