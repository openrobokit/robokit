import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.geom import WarpScene
from robokit.geom.sdf_volume import SdfVolume
from robokit.utils.warp_utils import wp_vec7


_DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
_MJCF = """
<mujoco>
  <asset>
    <mesh name="hull" vertex="0 0 0.3  0.3 0 -0.2  -0.2 0.25 -0.2  -0.2 -0.25 -0.2  0.1 0.1 0.2"/>
    <hfield name="field" nrow="4" ncol="5" size="0.4 0.3 0.2 0.1"
            elevation="0 1 3 2 1  2 4 1 0 3  1 0 2 5 2  3 1 0 2 4"/>
  </asset>
  <worldbody>
    <geom type="plane" size="0 0 1"/>
    <geom type="sphere" size="0.3" pos="1 0 0.5"/>
    <geom type="capsule" size="0.15 0.3" pos="-1 0 0.6" euler="40 10 0"/>
    <geom type="ellipsoid" size="0.4 0.2 0.3" pos="0 1 0.5" euler="0 30 60"/>
    <geom type="cylinder" size="0.2 0.35" pos="0 -1 0.6" euler="70 0 20"/>
    <geom type="box" size="0.3 0.2 0.1" pos="1 1 0.4" euler="15 25 35"/>
    <geom type="mesh" mesh="hull" pos="-1 -1 0.5" euler="10 50 0"/>
    <geom type="hfield" hfield="field" pos="-1.8 0 0.3" euler="0 0 30"/>
    <geom type="plane" size="0.5 0.3 1" pos="0.3 -0.2 1.7" euler="0 20 40"/>
    <body pos="-1.2 1.2 1.3" euler="20 0 10"><geom type="cylinder" size="0.2 0.3" group="1"/></body>
    <body pos="1.2 -1.2 1.2">
      <freejoint/>
      <geom type="box" size="0.2 0.1 0.15"/>
      <geom type="mesh" mesh="hull" pos="0 0 0.4"/>
      <geom type="capsule" size="0.1 0.2" pos="0.3 0 0" group="2"/>
    </body>
  </worldbody>
</mujoco>
"""


class TestQueryRay:
    @pytest.mark.parametrize("device", _DEVICES)
    def test_every_kind_matches_mj_ray(self, device: str):
        """Each kind's first surface, its geom and normal, as `mj_ray` finds them: static, welded, moving, by group."""
        mujoco = pytest.importorskip("mujoco", minversion="3.3")
        mjm = mujoco.MjModel.from_xml_string(_MJCF)
        mjd = mujoco.MjData(mjm)
        mjd.qpos[3:] = (0.8, 0.3, -0.4, 0.33)  # the free body turned
        mujoco.mj_normalizeQuat(mjm, mjd.qpos)
        mujoco.mj_forward(mjm, mjd)
        rng = np.random.default_rng(0)
        n = 600
        origins = rng.normal(size=(n, 3))
        origins = 3.0 * origins / np.linalg.norm(origins, axis=1, keepdims=True)
        origins[:, 2] = np.abs(origins[:, 2]) + 0.1  # above the plane, MuJoCo's planes are one-sided
        targets = mjd.geom_xpos[rng.integers(1, mjm.ngeom, n)] + rng.normal(scale=0.2, size=(n, 3))
        directions = targets - origins
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        scene = WarpScene.from_mujoco(mjm, device)
        T_world_body = wp.array(np.concatenate([mjd.xpos, mjd.xquat], 1)[None], dtype=wp_vec7, device=device)
        with_normal = "normal" in (mujoco.mj_ray.__doc__ or "")
        for groups in (None, [0, 1]):
            hits = scene.query_ray(origins, directions, T_world_frame=T_world_body, groups=groups)
            dists, normals, rows = (a.numpy() for a in hits)
            geomgroup = None if groups is None else np.isin(np.arange(6), groups).astype(np.uint8)
            for i in range(n):
                geom, normal = np.array([-1], np.int32), np.zeros(3)
                extra = {"normal": normal} if with_normal else {}
                dist = mujoco.mj_ray(mjm, mjd, origins[i], directions[i], geomgroup, 1, -1, geom, **extra)
                assert rows[i] == geom[0], (groups, i, rows[i], geom[0])
                np.testing.assert_allclose(dists[i], dist, atol=1e-4)
                if with_normal and geom[0] >= 0:
                    np.testing.assert_allclose(normals[i], normal, atol=1e-3)

    @pytest.mark.parametrize("device", _DEVICES)
    def test_scaled_posed_rows_in_their_scenes(self, device: str):
        """A scaled, posed sphere and a box, each ray in its own scene (by offsets or by index)."""
        T_world_sphere = np.eye(4, dtype=np.float32)[None]
        T_world_sphere[0, :3, 3] = (1.0, 0.0, 0.0)
        scene = WarpScene(2, device)
        scene.add("sphere", [0.5], np.array([0, 1, 1], np.int32), poses=T_world_sphere, scales=np.array([2.0]))
        scene.add("box", [[0.5, 0.5, 0.5]], np.array([0, 0, 1], np.int32))
        origins = np.array([[5.0, 0, 0], [5.0, 0, 0], [0, 0, 5.0]], np.float32)
        directions = np.array([[-1.0, 0, 0], [-2.0, 0, 0], [0, 0, -1.0]], np.float32)
        offsets = wp.array([0, 1, 3], dtype=wp.int32, device=device)
        indices = wp.array([0, 1, 1], dtype=wp.int32, device=device)
        for by_offsets, by_index in ((offsets, None), (None, indices)):
            dists, normals, rows = (a.numpy() for a in scene.query_ray(origins, directions, by_offsets, by_index))
            np.testing.assert_allclose(dists, [3.0, 4.5, 4.5], atol=1e-5)  # the sphere: radius 1 about x = 1
            np.testing.assert_allclose(normals, [[1, 0, 0], [1, 0, 0], [0, 0, 1]], atol=1e-5)
            assert rows.tolist() == [0, 1, 1]

    def test_volume_matches_its_sphere(self, volume_device: str):
        """A baked sphere's sphere-traced hits, within its voxels of the analytic sphere's."""
        voxel = 0.01
        volume = SdfVolume.from_mesh(
            trimesh.creation.icosphere(4, 0.2), voxel_size=voxel, padding=0.05, device=volume_device
        )
        rng = np.random.default_rng(1)
        origins = rng.normal(size=(64, 3))
        origins = 1.0 * origins / np.linalg.norm(origins, axis=1, keepdims=True)
        directions = rng.normal(scale=0.08, size=(64, 3)) - origins
        dists = WarpScene(1, volume_device).add("volume", [volume]).query_ray(origins, directions)[0].numpy()
        truth = WarpScene(1, volume_device).add("sphere", [0.2]).query_ray(origins, directions)[0].numpy()
        assert (dists >= 0).tolist() == (truth >= 0).tolist()
        np.testing.assert_allclose(dists, truth, atol=2 * voxel)
