"""OpenArm command timing, arm ordering, and passive jaw behavior."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.gripper.openarm_reach import OPENARM_BIMANUAL_REACH, OPENARM_REACH, PoseTargets  # noqa: E402


class TestOpenArmReach:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    @pytest.mark.parametrize("preset", [OPENARM_REACH, OPENARM_BIMANUAL_REACH])
    def test_command_timing_and_joint_targets(self, physics: str, preset: EnvConfig):
        with wp.ScopedDevice("cpu"):
            env = Env(replace(preset, num_envs=2, physics=physics))
            try:
                before, _ = env.reset(seed=21)
                robot = env.sim.entity("robot")
                commands = env.component(PoseTargets)
                target = commands.targets
                initial = target.clone()
                commands.remaining[0] = env.dt / 2
                action = torch.linspace(-0.2, 0.2, len(env.action_names)).expand_as(env.action)
                observed, reward, terminated, truncated, _ = env.step(action)
                assert not (terminated | truncated).any()
                assert torch.isfinite(reward).all()
                arm = commands.arm_joints
                arm_ctrl = env.sim.data.torch.ctrl[:, robot.actuator_ids[arm]]
                torch.testing.assert_close(arm_ctrl, robot.data.default_joint_pos[arm] + action * 0.5)
                fingers = [i for i in range(len(robot.joint_names)) if i not in arm]
                finger_ctrl = env.sim.data.torch.ctrl[:, robot.actuator_ids[fingers]]
                torch.testing.assert_close(finger_ctrl, torch.zeros_like(finger_ctrl))
                assert not torch.equal(target[0], initial[0])
                torch.testing.assert_close(target[1], initial[1])
                torch.testing.assert_close(observed["policy"][:, -action.shape[1] :], action)
                torch.testing.assert_close(before["policy"][:, -action.shape[1] :], torch.zeros_like(action))
                env.steps[:] = preset.terminations["timeout"].step_limit - 1
                _, _, terminated, truncated, _ = env.step(action)
                assert truncated.all()
                assert not terminated.any()
            finally:
                env.close()
