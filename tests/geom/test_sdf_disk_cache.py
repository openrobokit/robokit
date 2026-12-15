# pyright: reportArgumentType=false
"""Mesh disk caching and SdfVolume.save/load round-trip."""

from pathlib import Path

import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.geom import WarpScene
from robokit.geom import sdf_volume as sdf_volume_module
from robokit.geom.sdf_volume import SdfVolume


def _volume_signed_dists(vol: SdfVolume, points: np.ndarray) -> np.ndarray:
    device = vol.volume.device
    scene = WarpScene(1, device).add("volume", [vol])
    points_wp = wp.from_numpy(points.astype(np.float32), dtype=wp.vec3, device=device)
    scene_offsets = wp.from_numpy(np.array([0, len(points)], np.int32), dtype=wp.int32, device=device)
    return scene.query_sdf(points_wp, scene_offsets, distance_only=True).numpy()


class TestSdfDiskCache:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path, monkeypatch):
        wp.init()
        self.cache_dir = tmp_path / "sdf_cache"
        monkeypatch.setattr(sdf_volume_module, "SDF_CACHE_DIR", self.cache_dir)

    def test_save_load_roundtrip(self, volume_device: str, tmp_path: Path):
        box = trimesh.creation.box((0.4, 0.4, 0.4))
        vol = SdfVolume.from_mesh(box, 0.01, padding=0.05, device=volume_device)
        vol.save(str(tmp_path / "vol"))
        loaded = SdfVolume.load(str(tmp_path / "vol"), device=volume_device)
        np.testing.assert_allclose(loaded.aabb_min, vol.aabb_min)
        np.testing.assert_allclose(loaded.aabb_max, vol.aabb_max)
        assert loaded.padding == vol.padding
        pts = np.array([[0.0, 0.0, 0.0], [0.24, 0.0, 0.0], [0.1, 0.1, 0.1]], np.float32)
        np.testing.assert_allclose(_volume_signed_dists(loaded, pts), _volume_signed_dists(vol, pts), atol=1e-6)
