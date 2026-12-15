"""Goal transitions and isolated faucet resets on native simulation backends."""

import math
from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.gripper import panda_articulation as task  # noqa: E402


pytestmark = pytest.mark.torch


class TestPandaArticulation:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    @pytest.mark.parametrize(
        ("config", "target", "score"),
        [
            (task.PANDA_OPEN_DRAWER, 0.375, 5),
            (task.PANDA_OPEN_DOOR, 0.375 * math.pi, 5),
            (task.PANDA_TURN_FAUCET, 0.45 * math.pi, 1),
        ],
    )
    def test_passive_joint_crosses_goal(self, config: EnvConfig, target: float, score: int, physics: str):
        env = Env(replace(config, physics=physics, num_envs=2))
        try:
            env.reset(seed=41)
            articulation, data = env.component(task.Articulation), env.sim.data.torch
            assert articulation.target == pytest.approx(target)
            success, reward = articulation.success, articulation.reward
            direction, position, speed = articulation.opening_direction, articulation.qpos_id, articulation.qvel_id
            action = data.qpos.new_zeros((env.num_envs, len(env.action_names)))
            for _ in range(3):
                _, score_step, done, _, _ = env.step(action)
                assert score_step.isfinite().all()
                assert not done.any()
            data.qpos[:, position] = direction * target * 0.99
            env.sim.forward()
            assert not success(env).any()

            data.qpos[:, position] = direction * target * 1.01
            data.qvel[:, speed] = 0
            env.sim.forward()
            assert success(env).all()
            torch.testing.assert_close(reward(env), data.qpos.new_full((env.num_envs,), score))
            if config is not task.PANDA_TURN_FAUCET:
                data.qvel[:, speed] = 1.5
                assert not success(env).any()
        finally:
            env.close()

    def test_reset_faucet_pose_only_changes_selected_world(self):
        env = Env(replace(task.PANDA_TURN_FAUCET, physics="mujoco", num_envs=2))
        try:
            env.reset(seed=41)
            faucet = env.component(task.Articulation)
            old_fixture, old_goal = faucet.position.clone(), faucet.lever.clone()
            mask = torch.tensor([True, False], device=env.device)
            env.reset(seed=42, options={"reset_mask": mask})
            torch.testing.assert_close(faucet.position[1], old_fixture[1], rtol=0, atol=0)
            torch.testing.assert_close(faucet.lever[1], old_goal[1], rtol=0, atol=0)
            assert not torch.equal(faucet.position[0], old_fixture[0])
            torch.testing.assert_close(faucet.lever, faucet.handle_position(env), rtol=0, atol=1e-6)
        finally:
            env.close()
