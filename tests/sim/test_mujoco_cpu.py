"""Native MuJoCo entities and the first physics step after a reset."""

import pytest
import warp as wp


torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.sim import Sim, build_sim  # noqa: E402


class TestMujocoCpu:
    @pytest.mark.regression("#598")
    def test_key_entity_and_step_after_reset(self):
        """Read key defaults and step from reset or edited state exactly as MuJoCo does."""
        model = mujoco.MjModel.from_xml_string(
            """<mujoco>
            <option timestep="0.01" integrator="implicitfast"/>
            <worldbody>
              <geom type="plane" size="1 1 .1"/>
              <body name="robot/base" pos="0 0 .2">
                <freejoint name="robot/root"/>
                <geom size=".05" mass="1"/>
                <body name="robot/pole">
                  <joint name="robot/hinge" axis="0 1 0"/>
                  <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" mass=".1"/>
                </body>
              </body>
            </worldbody>
            <actuator><position joint="robot/hinge" kp="50" kv="3"/></actuator>
            <keyframe><key name="home" qpos="0 0 .4 1 0 0 0 .2"/></keyframe>
            </mujoco>"""
        )
        sim = build_sim(model, "mujoco", 1, cpu_state=True, key="home")
        torch.testing.assert_close(sim.data.torch.qpos[0], torch.from_numpy(model.key("home").qpos))
        robot = sim.build_entity("robot/")
        torch.testing.assert_close(robot.data.default_joint_pos, torch.tensor([0.2]))
        torch.testing.assert_close(robot.data.default_root_state[:3], torch.tensor([0.0, 0.0, 0.4]))
        reference = mujoco.MjData(model)
        mask = wp.ones(1, dtype=int, device="cpu")

        def edit(simulation: Sim, ids: torch.Tensor):
            simulation.data.torch.qpos[0, [2, 7]] = torch.tensor([0.18, -0.35], dtype=torch.float64)
            simulation.data.torch.ctrl[0, 0] = 0.4

        for settle in (False, True):
            mujoco.mj_resetDataKeyframe(model, reference, model.key("home").id)
            reference.qpos[[2, 7]] = [0.18, -0.35]
            reference.ctrl[0] = 0.4
            mujoco.mj_step(model, reference)
            if settle:
                sim.reset_batch(edit, torch.tensor([0]), (), 1, True)
            else:
                sim.reset(mask)
                edit(sim, torch.tensor([0]))
                sim.kinematics()
                sim.step()
            torch.testing.assert_close(sim.data.torch.qpos[0], torch.from_numpy(reference.qpos), atol=1e-12, rtol=0)
            torch.testing.assert_close(sim.data.torch.qvel[0], torch.from_numpy(reference.qvel), atol=1e-12, rtol=0)
