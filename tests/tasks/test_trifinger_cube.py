"""Goal distributions, delta-drive order and normalized success at the TriFinger thresholds."""

import math
from dataclasses import replace

import pytest
import warp as wp


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.dex import trifinger_cube as cube  # noqa: E402


class TestTriFingerCube:
    @pytest.mark.parametrize(
        ("preset", "height", "rotation"),
        [
            (cube.TRIFINGER_TABLE, (0.0325, 0.0325), "identity"),
            (cube.TRIFINGER_YAW, (0.0325, 0.0325), "yaw"),
            (cube.TRIFINGER_LIFT, (0.0825, 0.0825), "identity"),
            (cube.TRIFINGER_MOVE, (0.0325, 0.1), "identity"),
            (cube.TRIFINGER_ORIENT, (math.sqrt(3) * 0.0325, 0.1), "xyz"),
        ],
    )
    def test_goal_reset(self, preset: EnvConfig, height: tuple[float, float], rotation: str):
        """Each target distribution survives a masked reset of one world."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(preset, num_envs=8))
        try:
            obs, _ = env.reset(seed=17)
            static = env.get_state()
            target = obs["policy"][:, 48:55]
            torch.testing.assert_close(target, env.component(cube.Goal).T_world_goal)
            assert ((height[0] - 1e-6 <= target[:, 2]) & (target[:, 2] <= height[1] + 1e-6)).all()
            if preset is cube.TRIFINGER_LIFT:
                torch.testing.assert_close(target[:, :2], torch.zeros_like(target[:, :2]))
            else:
                assert (target[:, :2].norm(dim=1) < 0.195 - math.sqrt(3) * 0.0325).all()
                assert target[:, :2].std() > 0.02
            if rotation == "identity":
                torch.testing.assert_close(target[:, 3:], target.new_tensor([1, 0, 0, 0]).expand(8, 4))
            elif rotation == "yaw":
                torch.testing.assert_close(target[:, 4:6], torch.zeros_like(target[:, 4:6]))
                assert target[:, 6].std() > 0.2
            else:
                assert (target[:, 4:6].std(dim=0) > 0.2).all()
            torch.testing.assert_close(target[:, 3:].norm(dim=1), torch.ones(8))

            mask = torch.arange(8) == 3
            env.reset(seed=18, options={"reset_mask": mask})
            current = env.get_state()
            for name in ("sim/qpos", "sim/ctrl"):
                torch.testing.assert_close(current[name][~mask], static[name][~mask], atol=0, rtol=0)
            torch.testing.assert_close(env.component(cube.Goal).T_world_goal[~mask], target[~mask], atol=0, rtol=0)
        finally:
            env.close()

    def test_control_and_success_thresholds(self):
        """Actions are finger-major while joint observations are joint-major, and success needs both tolerances."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(cube.TRIFINGER_LIFT, num_envs=4))
        try:
            obs, _ = env.reset(seed=17)
            data = env.sim.data.torch
            before = data.qpos[:, :9].clone()
            expected_order = [0, 3, 6, 1, 4, 7, 2, 5, 8]
            torch.testing.assert_close(obs["policy"][:, :9], before[:, expected_order])
            action = torch.arange(-4, 5, dtype=before.dtype).expand_as(before) / 3
            env.act(action)
            torch.testing.assert_close(data.ctrl, before + 0.1 * action.clamp(-1, 1))

            adrs = env.sim.entity("cube").data
            transform = data.qpos[:, adrs.root_q_adr : adrs.root_q_adr + 7]
            transform.copy_(env.component(cube.Goal).T_world_goal)
            transform[1, 0] += 0.0195
            transform[2, 0] += 0.0205
            transform[3, 3:] = transform.new_tensor([math.cos(0.105 / 2), math.sin(0.105 / 2), 0, 0])
            result = env.score()
            assert result["terminated"].tolist() == [True, True, False, False]
            torch.testing.assert_close(result["reward"][:2], torch.ones(2))
            assert (result["reward"][2:] < 1.0).all()
        finally:
            env.close()

    @pytest.mark.parametrize("worlds", [1, 4])
    def test_mujoco_steps_and_resets(self, worlds: int):
        """The live one-world and batched MuJoCo paths both settle the cube and reset selected worlds."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(cube.TRIFINGER_LIFT, num_envs=worlds, physics="mujoco"))
        try:
            obs, _ = env.reset(seed=17)
            cube_start = obs["policy"][:, -7:]
            assert (cube_start[:, 2] > 0.037).all()
            env.steps.fill_(249)
            obs, _, terminated, truncated, _ = env.step(torch.zeros_like(env.action))
            cube_stepped = obs["policy"][:, -7:]
            assert ((cube_stepped[:, 2] > 0.031) & (cube_stepped[:, 2] < 0.034)).all()
            assert not terminated.any()
            assert truncated.all()
            obs, _ = env.reset(options={"reset_mask": torch.arange(worlds) == 0})
            torch.testing.assert_close(obs["policy"][0, -7:], cube_start[0])
            torch.testing.assert_close(obs["policy"][1:, -7:], cube_stepped[1:])
        finally:
            env.close()
