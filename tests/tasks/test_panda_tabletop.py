"""Task specifications for Panda tabletop manipulation."""

from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")

from robokit.env import Env, EnvConfig  # noqa: E402
from robokit.tasks.gripper import panda_bimanual as bimanual  # noqa: E402
from robokit.tasks.gripper import panda_plug, panda_push_tee  # noqa: E402
from robokit.tasks.gripper import panda_tabletop as tabletop  # noqa: E402


pytestmark = pytest.mark.torch


class TestPandaTabletop:
    @pytest.mark.parametrize(
        ("config", "score"),
        [
            (tabletop.PANDA_LIFT_CUBE, 5),
            (tabletop.PANDA_STACK_CUBES, 8),
            (tabletop.PANDA_STACK_PYRAMID, 1),
            (tabletop.PANDA_PUSH_CUBE, 4),
            (tabletop.PANDA_PULL_CUBE, 3),
            (tabletop.PANDA_PLACE_SPHERE, 13),
            (tabletop.PANDA_POKE_CUBE, 10),
            (tabletop.PANDA_ROLL_BALL, 30),
            (tabletop.PANDA_STAND_PEG, 3),
            (tabletop.PANDA_INSERT_PEG_SIDE, 10),
        ],
    )
    def test_target_completion(self, config: EnvConfig, score: int):
        env = Env(replace(config, physics="mujoco", num_envs=2))
        try:
            env.reset(seed=93)
            table = env.component(tabletop.Tabletop)
            item, success, reward = table.object, table.success, table.reward
            assert not success(env).any()
            T_world_item = item.data.default_root_state[:7][None].repeat(env.num_envs, 1)
            task, insertion = table.task, table.insertion
            if task == "stack":
                T_world_item[:, :3] = env.sim.entity("support").data.root_link_pos_w + table.above
            elif task == "pyramid":
                support_pos = env.sim.entity("support").data.root_link_pos_w
                T_world_item[:, :3] = support_pos + T_world_item.new_tensor((0.04, 0, 0))
                T_world_top = T_world_item.clone()
                T_world_top[:, :3] = support_pos + T_world_item.new_tensor((0.02, 0, 0.04))
                env.sim.entity("top").write_root_link_pose_to_sim(T_world_top)
            elif task == "stand_peg":
                T_world_item[:, 2] = 0.12
                T_world_item[:, 3:] = T_world_item.new_tensor((0.5, 0.5, -0.5, 0.5))
            elif task == "bin":
                T_world_item[:, :3] = table.goal + table.above
            elif task == "insert":
                R_world_fixture = env.sim.data.torch.xmat[:, insertion.fixture]
                offset = insertion.hole_offset.clone()
                offset[:, 0] -= insertion.peg_size[:, 0]
                T_world_item[:, :3] = insertion.fixture_pos + (R_world_fixture @ offset.unsqueeze(-1)).squeeze(-1)
                T_world_item[:, 3:] = insertion.fixture_quat
            else:
                T_world_item[:, :2] = table.goal[:, :2]
                if task == "lift":
                    T_world_item[:, 2] = table.goal[:, 2]
            item.write_root_link_pose_to_sim(T_world_item)
            env.sim.forward()
            assert success(env).all()
            torch.testing.assert_close(reward(env), torch.full((env.num_envs,), float(score), device=env.device))

            if task == "push":
                T_world_item[:, 2] += 0.03
                item.write_root_link_pose_to_sim(T_world_item)
                env.sim.forward()
                assert not success(env).any()
            if task == "insert":
                assert insertion.peg_size.unique(dim=0).size(0) == env.num_envs
                T_world_item[:, :3] += R_world_fixture[:, :, 1] * (insertion.hole_size[:, None] + 0.01)
                item.write_root_link_pose_to_sim(T_world_item)
                env.sim.forward()
                assert not success(env).any()
        finally:
            env.close()

    def test_masked_reset_keeps_other_worlds(self):
        env = Env(replace(tabletop.PANDA_ROLL_BALL, physics="mujoco", num_envs=3))
        try:
            table = env.component(tabletop.Tabletop)
            obj = table.object.data
            old_pos = obj.root_link_pos_w.clone()
            old_goal = table.goal.clone()
            progress = env.component(tabletop.RollProgress)
            progress.reached.fill_(True)

            env.reset(seed=12, options={"reset_mask": torch.tensor([False, True, False], device=env.device)})

            torch.testing.assert_close(obj.root_link_pos_w[::2], old_pos[::2], rtol=0, atol=0)
            torch.testing.assert_close(table.goal[::2], old_goal[::2], rtol=0, atol=0)
            assert progress.reached.tolist() == [True, False, True]
            assert not torch.equal(obj.root_link_pos_w[1], old_pos[1])
        finally:
            env.close()

    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_grasp_requires_both_finger_contacts(self, physics: str):
        env = Env(replace(tabletop.PANDA_LIFT_CUBE, physics=physics, num_envs=1))
        try:
            env.reset(seed=1)
            table = env.component(tabletop.Tabletop)
            cube = table.object
            data, tcp = env.sim.data.torch, env.sim.mjm.body("panda_hand_tcp").id
            center = data.xpos[:, tcp] - 0.013 * data.xmat[:, tcp, :, 2]
            T_world_cube = torch.cat((center, data.xquat[:, tcp]), dim=1)
            data.qpos[:, 7:9] = 0.015
            data.ctrl[:, 7:9] = 0.005
            cube.write_root_link_pose_to_sim(T_world_cube)
            env.sim.forward()
            assert table.grasped(env).item()

            T_world_cube[:, :3] += 0.025 * data.xmat[:, tcp, :, 1]
            cube.write_root_link_pose_to_sim(T_world_cube)
            env.sim.forward()
            assert max(env.sim.get_sensor("left_force").norm(), env.sim.get_sensor("right_force").norm()) > 0.5
            assert not table.grasped(env).item()
        finally:
            env.close()

    def test_tool_pull_success_bonus(self):
        env = Env(replace(tabletop.PANDA_HOOK_CUBE, physics="mujoco", num_envs=2))
        try:
            env.reset(seed=93)
            table = env.component(tabletop.Tabletop)
            prev_success, prev_reward = table.outcomes(env)
            assert not prev_success.any()
            cube = table.object
            T_world_cube = cube.data.default_root_state[:7][None].repeat(env.num_envs, 1)
            T_world_cube[:, :2] = table.hook.workspace[:2]
            cube.write_root_link_pose_to_sim(T_world_cube)
            env.sim.forward()
            success, reward = table.outcomes(env)
            assert success.all()
            torch.testing.assert_close(reward, prev_reward + 5)
        finally:
            env.close()

    @pytest.mark.parametrize(
        ("config", "score"), [(bimanual.PANDA_HANDOFF_CUBE, 21), (bimanual.PANDA_COOPERATIVE_STACK, 10)]
    )
    def test_cooperation_commands_and_goal(self, config: EnvConfig, score: int):
        env = Env(replace(config, physics="mujoco", num_envs=2))
        try:
            env.reset(seed=93)
            part, data = env.component(bimanual.Bimanual), env.sim.data.torch
            q = data.qpos[:, :18].clone()
            torch.testing.assert_close(env.measurements["arms"]["q"], torch.cat((q[:, :8], q[:, 9:17]), 1))
            action = q.new_zeros((env.num_envs, 16))
            action[:, 0], action[:, 7], action[:, 8], action[:, 15] = 0.2, 1, -0.4, -1
            env.act(action)
            torch.testing.assert_close(data.ctrl[:, 0], q[:, 0] + 0.02)
            torch.testing.assert_close(data.ctrl[:, 9], q[:, 9] - 0.04)
            torch.testing.assert_close(data.ctrl[:, 7:9], q.new_full((env.num_envs, 2), 0.04))
            torch.testing.assert_close(data.ctrl[:, 16:18], q.new_full((env.num_envs, 2), -0.01))

            success, _ = part.outcomes(env)
            assert not success.any()
            top = env.sim.entity("cube")
            T_world_cube = top.data.default_root_state[:7][None].repeat(env.num_envs, 1)
            if part.stack:
                T_world_cube[:, :2] = part.goal[:, :2]
                env.sim.entity("support").write_root_link_pose_to_sim(T_world_cube)
                T_world_cube[:, 2] += 0.04
            else:
                T_world_cube[:, :3] = part.goal
            top.write_root_link_pose_to_sim(T_world_cube)
            env.sim.forward()
            success, reward = part.outcomes(env)
            assert success.all()
            torch.testing.assert_close(reward, reward.new_full((env.num_envs,), score))
        finally:
            env.close()

    @pytest.mark.parametrize(
        ("config", "score"),
        [(panda_plug.PANDA_PLUG, 1), (panda_push_tee.PANDA_PUSH_TEE, 3)],
    )
    def test_precision_task_checks_orientation(self, config: EnvConfig, score: int):
        env = Env(replace(config, physics="mujoco", num_envs=2))
        try:
            env.reset(seed=93)
            plug = config is panda_plug.PANDA_PLUG
            part = env.component(panda_plug.PlugTarget if plug else panda_push_tee.Tee)
            item = env.sim.entity("plug" if plug else "tee")
            success, reward = part.success, getattr(part, config.rewards["task"].fn.__name__)
            assert not success(env).any()
            T_world_item = item.data.default_root_state[:7][None].repeat(env.num_envs, 1)
            if isinstance(part, panda_plug.PlugTarget):
                T_world_item[:, :3] = part.socket_pos
                T_world_item[:, 3:] = part.q_wxyz
            else:
                T_world_item[:, :2] = part.goal[:2]
                T_world_item[:, 3:] = part.target_quat
            item.write_root_link_pose_to_sim(T_world_item)
            env.sim.forward()
            assert success(env).all()
            torch.testing.assert_close(reward(env).float(), T_world_item.new_full((env.num_envs,), score))

            q_wxyz = T_world_item[:, 3:].clone()
            T_world_item[:, 3:] = torch.stack((-q_wxyz[:, 3], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 0]), dim=1)
            item.write_root_link_pose_to_sim(T_world_item)
            env.sim.forward()
            assert not success(env).any()
        finally:
            env.close()
