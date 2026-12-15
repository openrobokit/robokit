"""The wrist controller and destination conditions of the fixed-base G1 wheel task."""

from dataclasses import replace

import pytest
import warp as wp


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env  # noqa: E402
from robokit.tasks.dex import g1_wheel_pick_place as task  # noqa: E402


class TestG1WheelPickPlace:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_wrist_commands_and_bin_conditions(self, physics: str):
        """Distinct wrist and finger targets move the corresponding links and control task termination."""
        with wp.ScopedDevice("cpu"):
            env = Env(replace(task.G1_WHEEL_PICK_PLACE, num_envs=3, physics=physics))
        try:
            env.reset(seed=489)
            data, wheel, targets = env.sim.data.torch, env.sim.entity("wheel"), env.component(task.WristTargets)
            before = data.xpos[:, targets.wrists].clone()
            transform = torch.cat((before, data.xquat[:, targets.wrists]), dim=-1)
            action = torch.cat((transform.flatten(1), env.action[:, 14:]), dim=1)
            action[0, 0] -= 0.06
            action[1, 7] += 0.06
            action[:, 14] = -0.3
            action[:, 17] = 0.3
            env.act(action)
            torch.testing.assert_close(data.ctrl[:, 29:43], action[:, 14:])
            for _ in range(15):
                env.step(action)
            _, reward, terminated, truncated, _ = env.step(action)
            assert not (terminated | truncated).any()
            torch.testing.assert_close(reward, torch.zeros_like(reward))
            change = data.xpos[:, targets.wrists, 0] - before[..., 0]
            assert change[0, 0] < change[2, 0] - 0.003
            assert change[1, 1] > change[2, 1] + 0.003
            assert abs(change[0, 1] - change[2, 1]) < abs(change[0, 0] - change[2, 0]) / 2
            assert (data.qpos[:, targets.q_adr[29]] < -0.05).all()
            assert (data.qpos[:, targets.q_adr[32]] > 0.05).all()
            assert (wheel.data.root_link_pos_w[:, 2] >= 0.695).all()

            T_world_wheel = action.new_tensor(
                [
                    (0.625, 0.450, 0.72, 1, 0, 0, 0),
                    (0.625, 0.450, 0.72, 1, 0, 0, 0),
                    (0.625, 0.450, 0.49, 1, 0, 0, 0),
                ]
            )
            velocity = action.new_zeros((3, 6))
            velocity[1, 3] = 5.0
            wheel.write_root_link_pose_to_sim(T_world_wheel)
            wheel.write_root_link_velocity_to_sim(velocity)
            env.sim.kinematics()
            assert task.placed(env).tolist() == [True, False, True]
            assert task.dropped(env).tolist() == [False, False, True]
            result = env.score()
            assert result["terminated"].tolist() == [True, False, True]

            preserved = data.qpos[1].clone()
            env.reset(options={"reset_mask": torch.tensor([True, False, True])})
            torch.testing.assert_close(data.qpos[1], preserved)
            assert not (task.placed(env) | task.dropped(env)).any()
        finally:
            env.close()
