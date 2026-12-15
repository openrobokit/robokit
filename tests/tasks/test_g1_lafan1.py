"""SuperMimic's task on any humanoid: the robot's description, read off its model, as the G1's export has it."""

import json
import re

import numpy as np
import pytest


torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.torch

from robokit.tasks.locomotion import g1_lafan1  # noqa: E402


class TestRobotMeta:
    def test_g1_matches_its_export(self):
        """The G1's tree, joints, pose, action scales, tracked bodies and mirror equal `meta.json`'s (blinkmimic's)."""
        meta = json.loads((g1_lafan1.SCENE / "meta.json").read_text())
        xml = (g1_lafan1.SCENE / "scene.xml").read_text()  # without its meshes, a download: kinematics and motors
        xml = re.sub(
            r'<(mesh|texture|material|light) [^>]*/>|<geom [^>]*mesh="[^"]*"[^>]*/>| material="[^"]*"', "", xml
        )  # (looks dropped too: MuJoCo 3.2 lacks some of their attributes)
        model = mujoco.MjModel.from_xml_string(xml)
        for k, v in meta["exact"].items():
            getattr(model, k)[:] = np.asarray(v).reshape(getattr(model, k).shape)
        derived = g1_lafan1.robot_meta(model)
        names = meta["joint_names"]
        for key in ("joint_names", "qpos_adr", "actuator_of_joint", "tracked_bodies", "kin_tracked_idx", "com_body_id"):
            assert derived[key] == meta[key], key
        for key in ("kin_body_names", "kin_parent", "kin_joint_idx"):
            assert derived[key] == meta[key], key
        for key in ("q_lo", "q_hi", "default_joint_pos", "action_scale", "kin_axes", "kin_off_p", "kin_off_R"):
            torch.testing.assert_close(torch.tensor(derived[key]), torch.tensor(meta[key]), atol=1e-6, rtol=0, msg=key)
        swap = [n.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for n in names]
        assert derived["mirror"] == [names.index(n) for n in swap]  # SuperMimic's mirror, by name before
        assert derived["mirror_sign"] == [-1.0 if "_roll_" in n or "_yaw_" in n else 1.0 for n in names]
