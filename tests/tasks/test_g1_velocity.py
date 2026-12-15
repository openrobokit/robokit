"""G1 task models preserve the robot's orientation and use physical finger joint limits."""

from dataclasses import replace

import pytest
import torch


pytest.importorskip("mujoco_warp")

from robokit.assets.robots.humanoids import unitree_g1
from robokit.tasks.locomotion.g1_velocity import G1_ROUGH_VELOCITY, build_scene


pytestmark = pytest.mark.torch
mujoco = pytest.importorskip("mujoco")


class TestG1Velocity:
    @pytest.mark.parametrize("depth", [False, True], ids=["state", "depth"])
    def test_compiled_joint_ranges(self, depth: bool):
        stock = mujoco.MjModel.from_xml_path(str(unitree_g1.MJCF_PATH))
        config = replace(G1_ROUGH_VELOCITY, num_envs=1, physics="mujoco")
        model = build_scene(depth=depth).simulate(config).mjm
        angles = (
            ("index_0", -1.571, 0.0),
            ("index_1", -1.745, 0.0),
            ("middle_0", -1.571, 0.0),
            ("middle_1", -1.745, 0.0),
            ("thumb_0", -1.047, 1.047),
            ("thumb_1", -0.724, 1.047),
            ("thumb_2", 0.0, 1.745),
        )
        for finger, lo, hi in angles:
            for side, bounds in (("left", (lo, hi)), ("right", (-hi, -lo))):
                joint = model.joint(f"robot/{side}_hand_{finger}_joint")
                torch.testing.assert_close(torch.as_tensor(joint.range), torch.tensor(bounds, dtype=torch.float64))
        for index in range(stock.njnt):
            original = stock.joint(index)
            attached = model.joint(f"robot/{original.name}")
            torch.testing.assert_close(torch.as_tensor(attached.range), torch.as_tensor(original.range))
            torch.testing.assert_close(torch.as_tensor(attached.axis), torch.as_tensor(original.axis))
        for index in range(1, stock.nbody):
            original = stock.body(index)
            attached = model.body(f"robot/{original.name}")
            torch.testing.assert_close(torch.as_tensor(attached.pos), torch.as_tensor(original.pos))
            torch.testing.assert_close(torch.as_tensor(attached.quat), torch.as_tensor(original.quat))
