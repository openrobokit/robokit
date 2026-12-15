"""The socket stops an off-center peg and allows an aligned peg to seat."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.env import Env
from robokit.tasks.gripper.peg_insert import PANDA_PEG_INSERT, insertion


pytestmark = pytest.mark.torch


class TestPegInsertion:
    @pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
    def test_socket_clearance(self, backend: str):
        env = Env(replace(PANDA_PEG_INSERT, num_envs=2, physics=backend))
        try:
            env.reset(seed=17)
            sim, peg = env.sim, env.sim.entity("peg")
            data = sim.data.torch
            data.mocap_pos[:, sim.mjm.body("socket").mocapid[0]] = data.qpos.new_tensor((0.6, 0, 0.05))
            data.qpos[:, :7] = data.qpos.new_tensor((0, -0.569, 0, -2.81, 0, 3.037, 0.741))
            data.ctrl.copy_(data.qpos[:, :7])
            T_world_peg = data.qpos.new_tensor(((0.6, 0, 0.101, 1, 0, 0, 0), (0.608, 0, 0.101, 1, 0, 0, 0)))
            peg.write_root_link_pose_to_sim(T_world_peg)
            data.qfrc_applied[:, peg.data.root_v_adr + 2] = -0.1
            sim.kinematics()
            for _ in range(6):
                sim.step(refresh=True)
            torch.testing.assert_close(
                insertion(env, success_only=True), torch.tensor([True, False], device=env.device)
            )
            assert data.xpos[1, peg.root_body, 2] > 0.099
        finally:
            env.close()
