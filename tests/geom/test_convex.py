import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.geom import WarpScene
from robokit.geom.convex import _mesh_polygons
from robokit.utils.warp_utils import wp_vec7


mujoco = pytest.importorskip("mujoco")

_GEOMS = {
    "sphere": 'type="sphere" size="0.03"',
    "capsule": 'type="capsule" size="0.02 0.04"',
    "ellipsoid": 'type="ellipsoid" size="0.03 0.02 0.04"',
    "cylinder": 'type="cylinder" size="0.025 0.03"',
    "box": 'type="box" size="0.03 0.02 0.04"',
    "mesh": 'type="mesh" mesh="hull"',
}


class TestConvexCollision:
    def test_mesh_polygons(self) -> None:
        """A hull's polygons are MuJoCo's, each the same vertices, in the mesh asset's frame where MuJoCo makes them."""
        pytest.importorskip("mujoco", minversion="3.6")  # MuJoCo 3.3 has polygons, but merges faces unlike ours (3.6+)
        rng = np.random.default_rng(0)
        box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 2) for z in (-0.5, 0.5)]) * 0.01
        for vertices in (box, box + rng.normal(size=box.shape) * 1e-7, rng.normal(size=(40, 3)) * 0.04):
            xml = f'<mujoco><asset><mesh name="m" vertex="{" ".join(map(str, vertices.ravel()))}"/></asset>'
            model = mujoco.MjModel.from_xml_string(xml + '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>')
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, model.mesh_quat[0])
            vert = model.mesh_vert.astype(np.float64)
            hull = trimesh.convex.convex_hull(vert)
            index = {tuple(v): i for i, v in enumerate(vert)}
            ours = _mesh_polygons(hull.vertices @ R.reshape(3, 3).T, hull.faces)
            ours = {tuple(sorted(index[tuple(hull.vertices[i])] for i in path)) for path in ours}
            adr, num = model.mesh_polyvertadr, model.mesh_polyvertnum
            expected = {tuple(sorted(model.mesh_polyvert[a : a + n])) for a, n in zip(adr, num)}
            assert ours == expected

    @pytest.mark.parametrize("seed", range(4))
    def test_distance_matches_mujoco_warp(self, device: str, seed: int) -> None:
        """A MuJoCo model's every pair distance is MuJoCo Warp's `distance` sensor's, for every pair of geom types."""
        mjw = pytest.importorskip("mujoco_warp")
        rng = np.random.default_rng(seed)
        hull = " ".join(map(str, (rng.normal(size=(20, 3)) * 0.04).ravel()))
        names = list(_GEOMS)
        bodies = "".join(f'<body name="{n}" mocap="true"><geom name="{n}" {g}/></body>' for n, g in _GEOMS.items())
        pairs = np.array([(i, j) for i in range(len(names)) for j in range(i + 1, len(names))], np.int32)
        sensors = "".join(f'<distance geom1="{names[i]}" geom2="{names[j]}" cutoff="1"/>' for i, j in pairs)
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><asset><mesh name="hull" vertex="{hull}"/></asset><worldbody>{bodies}</worldbody>'
            f"<sensor>{sensors}</sensor></mujoco>"
        )
        nworld = 256
        data = mjw.put_data(model, mujoco.MjData(model), nworld=nworld, nconmax=64 * nworld, naconmax=64 * nworld)
        quat = rng.normal(size=(nworld, len(names), 4))
        data.mocap_pos.assign(rng.uniform(-0.06, 0.06, (nworld, len(names), 3)).astype(np.float32))
        data.mocap_quat.assign((quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32))
        mjw.forward(mjw.put_model(model), data)
        expected = data.sensordata.numpy()

        scene = WarpScene.from_mujoco(model, device)  # a geom a mocap body
        T_world_body = np.concatenate([data.xpos.numpy(), data.xquat.numpy()], -1)
        T_world_body = wp.array(T_world_body, dtype=wp_vec7, device=device)
        dist, *_ = scene.collide(T_world_body, wp.array(pairs, dtype=wp.int32, device=device), margin=1.0)
        dist = np.minimum(dist.numpy(), 1.0)
        assert (expected < 0).mean() > 0.2
        assert (expected > 0).mean() > 0.2
        assert ((dist < 0) != (expected < 0)).sum() <= 1  # a contact within float32 roundoff of touching
        near = expected > -0.01  # deeper, MuJoCo Warp 4.1's depths exceed the least (3.17's and ours) on ~1%
        assert (np.abs(dist - expected) < 1e-5)[near].mean() > 0.985  # float32 GJK/EPA amplify pose roundoff on ~1%
        assert (dist > expected - 1e-5).mean() > 0.985

    @pytest.mark.regression("#651")
    @pytest.mark.regression("#658")
    def test_welded_mesh_collides_as_its_hull(self, device: str) -> None:
        """A mesh welded to the world (a static row) is as far from a sphere as its hull is, on any MuJoCo."""
        rng = np.random.default_rng(0)
        hull = " ".join(map(str, (rng.normal(size=(20, 3)) * 0.04).ravel()))
        model = mujoco.MjModel.from_xml_string(
            f'<mujoco><asset><mesh name="hull" vertex="{hull}"/></asset><worldbody>'
            '<body pos="0 0 0.1" euler="20 30 40"><geom type="mesh" mesh="hull"/></body>'
            '<body mocap="true"><geom type="sphere" size="0.03"/></body></worldbody></mujoco>'
        )
        data, scene = mujoco.MjData(model), WarpScene.from_mujoco(model, device)
        T_world_body, expected = [], []
        for pos in rng.uniform([-0.12, -0.12, -0.02], [0.12, 0.12, 0.22], (32, 3)):
            data.mocap_pos[0] = pos
            mujoco.mj_kinematics(model, data)
            T_world_body.append(np.concatenate([data.xpos, data.xquat], -1))
            vertices = model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
            expected.append(-trimesh.convex.convex_hull(vertices).nearest.signed_distance([pos])[0] - 0.03)
        T_world_body = wp.array(np.array(T_world_body, np.float32), dtype=wp_vec7, device=device)
        dist, *_ = scene.collide(T_world_body, wp.array([[0, 1]], dtype=wp.int32, device=device), margin=1.0)
        apart = np.array(expected) > 0  # the exact gap (MuJoCo 3.2's mj_geomDistance misses it by up to 3 cm)
        assert 0 < apart.mean() < 1
        np.testing.assert_allclose(dist.numpy()[apart, 0], np.array(expected)[apart], atol=1e-5)
