"""A bridge seats on its board and the placement check uses a strict five-millimeter radius."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")

from robokit.env import Env  # noqa: E402
from robokit.tasks.gripper.panda_bridge import GOAL, PANDA_ASSEMBLE_BRIDGE, Bridge  # noqa: E402


pytestmark = pytest.mark.torch


class TestPandaBridge:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_placement_radius_and_seating(self, physics: str):
        config = replace(PANDA_ASSEMBLE_BRIDGE, physics=physics, num_envs=2)
        env = Env(config)
        try:
            env.reset(seed=41)
            bridge, goal, placed = env.sim.entity("bridge"), env.component(Bridge).goal, env.component(Bridge).placed
            assert not placed(env).any()

            T_world_bridge = bridge.data.default_root_state[:7].expand(2, 7).clone()
            T_world_bridge[:, :3] = goal
            T_world_bridge[:, 3:] = goal.new_tensor(GOAL[3:])
            T_world_bridge[:, 0] += T_world_bridge.new_tensor((0.004, 0.006))
            bridge.write_root_link_pose_to_sim(T_world_bridge)
            env.sim.forward()
            assert placed(env).tolist() == [True, False]
            torch.testing.assert_close(placed(env).float(), goal.new_tensor((1, 0)))

            T_world_bridge[:, :3] = goal
            bridge.write_root_link_pose_to_sim(T_world_bridge)
            env.sim.forward()
            for _ in range(12):
                env.sim.step()
            assert placed(env).all()
            torch.testing.assert_close(bridge.data.root_link_pos_w, goal.expand(2, 3), rtol=0, atol=0.002)
        finally:
            env.close()
