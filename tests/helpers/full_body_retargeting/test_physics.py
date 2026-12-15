"""The physics scene's robot: each mesh is a file its URDF names (G1's own palm once stood in for Inspire's)."""

import re

import numpy as np
import pytest
import trimesh


mujoco = pytest.importorskip("mujoco")


class TestRobotSpec:
    @pytest.mark.skipif(mujoco.mj_version() < 324, reason="MjSpec.from_file is static from MuJoCo 3.2.4")
    def test_meshes_are_the_urdf_files(self):
        """Each compiled mesh has the hull volume of a file of its name that the URDF names."""
        from robokit.assets.robots.assembly import g1_inspire
        from robokit.helpers.full_body_retargeting.physics import robot_spec

        volumes = {}
        for name in re.findall(r'filename="([^"]+)"', g1_inspire.URDF_PATH.read_text()):
            path = (g1_inspire.URDF_PATH.parent / name).resolve()
            volumes.setdefault(path.stem, []).append(trimesh.load(str(path), force="mesh").convex_hull.volume)
        model = robot_spec().compile()
        assert model.nmesh == len(volumes)
        for i in range(model.nmesh):
            start, count = model.mesh_vertadr[i], model.mesh_vertnum[i]
            volume = trimesh.Trimesh(model.mesh_vert[start : start + count]).convex_hull.volume
            assert np.isclose(volume, volumes[model.mesh(i).name], rtol=0.01).any(), model.mesh(i).name
