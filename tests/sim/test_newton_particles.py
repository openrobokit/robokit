"""Verify two-way rigid-particle contact and per-world resets through build_sim."""

import numpy as np
import pytest
import warp as wp

from robokit.sim import NewtonConfig, ParticleMaterial, build_sim


class TestNewtonParticles:
    def test_contact_and_masked_reset(self):
        mujoco = pytest.importorskip("mujoco")
        pytest.importorskip("mujoco_warp")
        pytest.importorskip("newton")

        model = mujoco.MjModel.from_xml_string(
            """<mujoco><option timestep="0.008333333333333333"/><worldbody>
              <geom name="ground" type="plane" size="2 2 .1"/>
              <body name="box" pos="0 0 .16">
                <freejoint/><geom type="box" size=".025 .025 .02"/>
              </body>
              <body name="catcher" mocap="true" pos="0 1 .11">
                <geom type="box" size=".08 .08 .005"/>
              </body>
            </worldbody></mujoco>"""
        )
        grid = np.stack(np.meshgrid(*(np.arange(6),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
        start = grid * 0.0125 + np.array((-0.03, -0.03, 0.020))
        material = ParticleMaterial(
            start, 0.00625, 1000.0, 0.025, ("ground",), ("box", "catcher"), max_active_cells=16384
        )
        config = NewtonConfig(substeps=3)
        rigid = build_sim(model, config, 2, nconmax=32, njmax=32, device="cpu")
        coupled = build_sim(model, config, 2, nconmax=32, njmax=32, device="cpu", deformable=material)
        initial = coupled.deformable.positions.numpy().copy()
        for _ in range(48):
            rigid.step()
            coupled.step()
        positions = coupled.deformable.positions.numpy().copy()
        # The box displaces the bed, and the bed supports the box above its rigid-only resting height.
        assert np.all(np.linalg.norm(positions - initial, axis=-1).mean(axis=1) > 0.020)
        assert np.all(coupled.data.qpos.numpy()[:, 2] - rigid.data.qpos.numpy()[:, 2] > 0.004)

        coupled.reset(wp.array([False, True], dtype=bool, device="cpu"))
        current = coupled.deformable.positions.numpy()
        np.testing.assert_array_equal(current[0], positions[0])
        np.testing.assert_array_equal(current[1], initial[1])
        assert np.count_nonzero(coupled.deformable.velocities.numpy()[1]) == 0

        catcher = coupled.data.mocap_pos.numpy()
        catcher[1, 0, 1] = 0
        coupled.data.mocap_pos.assign(catcher)
        for _ in range(24):
            coupled.step()
        np.testing.assert_allclose(coupled.data.qpos.numpy()[1, 2], 0.135, atol=0.012)
