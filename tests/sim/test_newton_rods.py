"""Exercise rigid/rod contact, sensor witnesses, and masked reset in one coupled simulation."""

import numpy as np
import pytest


pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytest.importorskip("newton", minversion="1.8.0")
pytestmark = pytest.mark.torch

import mujoco  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

from robokit.sim import NewtonConfig, Rod, Rods, build_sim  # noqa: E402


class TestNewtonRods:
    def test_loaded_plate_and_masked_rod_reset(self):
        """A free rod stays above a spring plate, changes its load, and resets independently across worlds."""
        spec = mujoco.MjSpec.from_string("""
            <mujoco>
              <option timestep=".002" gravity="0 0 -9.81"/>
              <worldbody>
                <geom type="plane" size="1 1 .01"/>
                <body name="plate" pos="0 0 .20">
                  <joint name="spring" type="slide" axis="0 0 1"/>
                  <geom type="box" size=".13 .05 .01" mass=".0312"/>
                </body>
              </worldbody>
              <actuator><position joint="spring" kp="45" kv="5"/></actuator>
            </mujoco>
        """)
        cable = Rod(
            [(float(x), 0, 0.28) for x in np.linspace(-0.11, 0.11, 12)],
            radius=0.009,
            density=1500,
            stretch_stiffness=2e5,
            stretch_damping=0.1,
            bend_stiffness=0.1,
            bend_damping=0.01,
        )
        config = Rods({"cable": cable}, vbd_iterations=8, coupling_iterations=3)
        with wp.ScopedDevice("cpu"):
            sim = build_sim(spec, NewtonConfig(), 2, deformable=config)
            sim.set_torch_stream()
            ref = build_sim(spec, NewtonConfig(), 2)
            sensor = sim.deformable.contact_sensor([("plate", "cable", slice(None))])
            initial = sim.deformable.positions("cable").clone()
            observed = torch.full((2, 1), 0.002)
            for _ in range(200):
                sim.step()
                ref.step()
                observed = torch.minimum(observed, sensor.read())
            assert (sim.deformable.positions("cable")[:, :, 2].mean(1) > 0.08).all()
            assert (sim.data.torch.qpos[:, 0] < ref.data.torch.qpos[:, 0] - 0.003).all()
            assert (observed < 0.001).all()
            untouched = sim.deformable.positions("cable")[1].clone()
            sim.reset(wp.array([True, False], dtype=bool))
            torch.testing.assert_close(sim.deformable.positions("cable")[0], initial[0])
            torch.testing.assert_close(sim.deformable.positions("cable")[1], untouched)
