"""State, scoring, and frame history checks for cart-pole stabilization."""

import math
from dataclasses import replace

import pytest
import torch

from robokit.env import Env


pytestmark = pytest.mark.torch


class TestCartpoleStabilize:
    def test_reward_and_rail_exit(self):
        pytest.importorskip("mujoco")
        from robokit.tasks.classic_control import cartpole_stabilize as task

        env = Env(replace(task.STATE, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=11)
            q = env.sim.data.torch.qpos
            q[0, :] = q.new_tensor((3.1, math.tau + 0.1))
            env.sim.forward()
            observed, reward, done, timeout, _ = env.step(torch.zeros(1, 1))
            position, angle, cart_speed, angle_speed = observed["policy"][0]
            assert position > 3.0
            assert done.item()
            assert not timeout.item()
            angle = (angle + math.pi).remainder(math.tau) - math.pi
            expected = (-2.0 - angle.square() - 0.01 * cart_speed.abs() - 0.005 * angle_speed.abs()) * env.dt
            torch.testing.assert_close(reward[0], expected)
        finally:
            env.close()

    def test_double_timeout_reports_upright_success(self):
        pytest.importorskip("mujoco")
        from robokit.tasks.classic_control import cartpole_stabilize as task

        env = Env(replace(task.DOUBLE, num_envs=1, physics="mujoco"))
        try:
            env.reset(seed=11)
            env.sim.data.torch.qpos.zero_()
            env.sim.forward()
            for _ in range(59):
                env.step(torch.zeros(1, 2))
            env.steps.fill_(298)
            observed, reward, done, timeout, _ = env.step(torch.zeros(1, 2))
            assert timeout.item()
            assert not done.item()
            torch.testing.assert_close(env.reward_values["success"], torch.ones(1))
            torch.testing.assert_close(reward, torch.full((1,), 4 * env.dt))
            torch.testing.assert_close(observed["policy"], torch.cat((observed["cart"], observed["extension"]), dim=1))
        finally:
            env.close()

    @pytest.mark.parametrize("depth", [False, True])
    def test_frames_advance_once_and_respect_masked_reset(self, depth: bool):
        pytest.importorskip("mujoco")
        pytest.importorskip("mujoco_warp")
        from robokit.tasks.classic_control import cartpole_stabilize as task

        config = task.DEPTH if depth else task.RGB
        env = Env(replace(config, num_envs=2, scene=lambda: task.build_scene(camera=True, device="cpu")))
        try:
            initial, _ = env.reset(seed=13)
            older, recent = initial["policy"].chunk(2, dim=1)
            torch.testing.assert_close(older, recent)
            stepped, _, _, _ = env._rollout_step(torch.full((2, 1), 0.4))
            new_older, new_recent = stepped["policy"].chunk(2, dim=1)
            torch.testing.assert_close(new_older, recent)
            assert not torch.equal(new_older, new_recent)
            observed, _ = env.reset(options={"reset_mask": torch.tensor([True, False])})
            reset_older, reset_recent = observed["policy"].chunk(2, dim=1)
            torch.testing.assert_close(reset_older[0], reset_recent[0])
            torch.testing.assert_close(observed["policy"][1], stepped["policy"][1])
        finally:
            env.close()
