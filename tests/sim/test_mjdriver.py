"""`SimDriver` on the CPU: the joints and tendons its actuators drive, read and written by name."""

import pytest


torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.sim import SimDriver, build_sim  # noqa: E402


XML = """
<mujoco>
  <worldbody>
    <body><joint name="a" type="slide"/><geom size="0.1" mass="1"/></body>
    <body><joint name="f1" type="slide"/><geom size="0.1" mass="1"/></body>
    <body><joint name="f2" type="slide"/><geom size="0.1" mass="1"/></body>
    <body><joint name="free" type="slide"/><geom size="0.1" mass="1"/></body>
  </worldbody>
  <tendon><fixed name="split"><joint joint="f1" coef="0.5"/><joint joint="f2" coef="0.5"/></fixed></tendon>
  <actuator><motor joint="a"/><position tendon="split" kp="10"/></actuator>
</mujoco>
"""


class TestSimDriver:
    def test_joints_and_tendons(self):
        """The driver reads and commands every actuated joint or tendon in `ctrl` order, or the names asked for."""
        sim = build_sim(mujoco.MjModel.from_xml_string(XML), "mjwarp", 2, device="cpu")
        assert SimDriver(sim).joint_names == ("a", "split")
        driver = SimDriver(sim, ["split", "a"])
        sim.data.torch.qpos[:] = torch.tensor([0.1, 0.2, 0.4, 0.8])
        sim.forward()
        torch.testing.assert_close(driver.get_measurement()["q"], torch.tensor([[0.3, 0.1]] * 2))
        driver.send_command(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        torch.testing.assert_close(sim.data.torch.ctrl, torch.tensor([[2.0, 1.0], [4.0, 3.0]]))
        with pytest.raises(ValueError, match="free"):
            SimDriver(sim, ["a", "free"])
        twice = XML.replace('<motor joint="a"/>', '<motor joint="a"/><velocity joint="a"/>')
        with pytest.raises(ValueError, match="two actuators drive 'a'"):
            SimDriver(build_sim(mujoco.MjModel.from_xml_string(twice), "mjwarp", 1, device="cpu"))
