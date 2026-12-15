"""Shape-specific reset banks and observation histories stay independent across worlds."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env
from robokit.tasks.gripper.panda_object_lift import PANDA_OBJECT_LIFT, LiftState


pytestmark = pytest.mark.torch


class TestPandaObjectLift:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_reset_and_history_follow_each_shapes_world(self, physics: str):
        env = Env(replace(PANDA_OBJECT_LIFT, physics=physics, num_envs=8))
        try:
            env.reset(seed=19)
            lift, q = env.component(LiftState), env.sim.data.torch.qpos
            shape, bank = lift.shape, lift.bank
            torch.testing.assert_close(q, bank[shape, lift.start])
            prior = lift.history.clone()
            action = torch.zeros_like(env.action)
            action[:, 7] = -0.1
            obs, reward, terminated, truncated, _ = env.step(action)
            live = ~(terminated | truncated)
            assert live.all()
            assert reward.isfinite().all()
            torch.testing.assert_close(lift.history[:, :-1], prior[:, 1:])
            assert obs["policy"].isfinite().all()
            before, before_q = lift.history.clone(), q.clone()
            mask = torch.arange(env.num_envs, device=env.device) == 0
            env.reset(options={"reset_mask": mask})
            torch.testing.assert_close(q[0], bank[shape[0], lift.start[0]])
            assert not torch.equal(q[0], before_q[0])
            torch.testing.assert_close(q[1:], before_q[1:])
            torch.testing.assert_close(lift.history[1:], before[1:])
            torch.testing.assert_close(lift.history[0], lift.history[0, :1].expand_as(lift.history[0]))
        finally:
            env.close()
