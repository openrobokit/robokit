"""`MjWarpConfig(legacy_boxes=True)`: box pairs collide as MuJoCo 3.3 to 3.11 collided them."""

import numpy as np
import pytest


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")

from robokit.sim import MjWarpConfig, build_sim  # noqa: E402


XML = """<mujoco><option gravity="0 0 0"/><worldbody>
<body><freejoint/><geom type="box" size="{} {} {}"/></body>
<body><freejoint/><geom type="box" size="{} {} {}"/></body></worldbody></mujoco>"""

# Two boxes each (sizes, positions, quaternions) and MuJoCo 3.3.0's contacts: points and distances.
CASES = [
    (
        [0.008, 0.004, 0.008, 0.008, 0.004, 0.008],
        [0, 0, 0, 0.707043, 0.000116, 0.70717, -2.3e-05, 0.008316, 0.009048, 0.01465, 0.641229, 0.002364, -0.348377,
         0.683706],
        [[0.007155, 0.003656, 0.007783], [0.008002, 0.00372, 0.007824]],
        [-0.0008094, -0.0006556],
    ),
    (
        [0.00177, 0.00694, 0.0376, 0.03383, 0.03602, 0.00919],
        [0, 0, 0, 0.56433, 0.142793, -0.192717, -0.789938, -0.033327, -0.015217, -0.012279, 0.545864, -0.025416,
         -0.1422, 0.825328],
        [[-0.008697, 0.005681, 0.00671], [-0.008361, 0.002503, 0.005958],
         [-0.000474, -0.000739, -0.012156]],
        [-0.0028676, -0.0049874, -0.0027382],
    ),
    (
        [0.02991, 0.03511, 0.00769, 0.01775, 0.01271, 0.04127],
        [0, 0, 0, 0.532552, -0.480082, 0.560876, 0.413918, -0.006902, 0.012844, 0.023918, 0.732918, 0.678864, 0.015784,
         0.041548],
        [[-0.023405, -0.000981, 0.020517], [0.012772, -0.008227, 0.022374]],
        [-0.0178761, -0.0176359],
    ),
]  # fmt: skip


@pytest.mark.parametrize(("sizes", "qpos", "points", "dists"), CASES)
def test_legacy_boxes_collide_as_mujoco_33(sizes, qpos, points, dists) -> None:
    """MuJoCo 3.3's contacts, which MuJoCo Warp's own box-box collider, as MuJoCo 3.12's, counts otherwise."""
    model = mujoco.MjModel.from_xml_string(XML.format(*sizes))
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    found = {}
    for legacy in (True, False):
        found[legacy] = _contacts(build_sim(model, MjWarpConfig(legacy_boxes=legacy), 1, data=data, device="cpu"))
    np.testing.assert_allclose(found[True][0], points, atol=5e-6)
    np.testing.assert_allclose(found[True][1], dists, atol=2e-6)
    assert len(found[False][1]) != len(points)
    resized = _contacts(build_sim(model, MjWarpConfig(legacy_boxes=True), 1, data=data, device="cpu").resized(2))
    np.testing.assert_allclose(resized[0], np.concatenate([points, points]), atol=5e-6)


def _contacts(sim):
    """MuJoCo Warp's contacts after a forward, every world's: points and distances."""
    sim.forward()
    count = int(sim.data.torch.nacon[0])
    return sim.data.contact.pos.numpy()[:count], sim.data.contact.dist.numpy()[:count]
