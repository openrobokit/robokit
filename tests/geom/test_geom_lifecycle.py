# pyright: reportArgumentType=false
# pyright: reportOptionalMemberAccess=false
"""Scene updates in place: sizes, scales, poses and counts within capacity, and their input checks."""

from typing import Optional

import numpy as np
import pytest
import warp as wp

from robokit.geom import WarpScene


def _query(scene: WarpScene, points: np.ndarray, scenes: Optional[np.ndarray] = None) -> np.ndarray:
    """Signed distances of `scene` at `points`, all in scene 0 unless `scenes` says otherwise."""
    indices = np.zeros(len(points), np.int32) if scenes is None else scenes
    return scene.query_sdf(
        wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=scene.device),
        scene_indices=wp.array(indices, dtype=wp.int32, device=scene.device),
        distance_only=True,
    ).numpy()


def _poses(translations: np.ndarray) -> wp.array:
    """Translation-only `(N, 4, 4)` poses on the CPU."""
    T = np.tile(np.eye(4, dtype=np.float32), (len(translations), 1, 1))
    T[:, :3, 3] = translations
    return wp.array(T, dtype=wp.mat44, device="cpu")


class TestUpdate:
    def test_sphere_and_capsule_sizes(self):
        """New radii and half heights change the SDF in place."""
        spheres = WarpScene(1, "cpu").add("sphere", [0.2])
        capsules = WarpScene(1, "cpu").add("capsule", [[0.1, 0.3]])
        points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(_query(spheres, points), [0.8, 0.8], atol=1e-6)
        np.testing.assert_allclose(_query(capsules, points), [0.9, 0.6], atol=1e-6)
        spheres.update(0, [[0.5]])
        capsules.update(0, [[0.2, 0.5]])
        np.testing.assert_allclose(_query(spheres, points), [0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(_query(capsules, points), [0.8, 0.3], atol=1e-6)

    def test_scales_change_sdf_in_place(self):
        """Scales update in place, so callers reuse one captured graph across scenes."""
        device = "cuda:0" if wp.get_cuda_device_count() else "cpu"
        scene = WarpScene(1, device).add(
            "box",
            [[0.1, 0.1, 0.1]],
            poses=wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=device),
            scales=wp.from_numpy(np.array([1.0], np.float32), dtype=wp.float32, device=device),
        )
        revision = scene.graph_revision
        before = _query(scene, np.array([[0.15, 0.0, 0.0]]))[0]
        scene.update(0, scales=wp.from_numpy(np.array([2.0], np.float32), dtype=wp.float32, device=device))
        after = _query(scene, np.array([[0.15, 0.0, 0.0]]))[0]
        assert before > 0.0 > after, f"doubling the box scale should swallow the point: {before} -> {after}"
        assert scene.graph_revision == revision  # in place: no resource swap, captured graphs stay valid

    def test_rejects_unposed_or_unscaled_group(self):
        """Poses or scales on a group added without them would be ignored by the query, so `update` raises."""
        scene = WarpScene(1, "cpu").add("box", [[0.1, 0.1, 0.1]])
        with pytest.raises(ValueError, match="without scales"):
            scene.update(0, scales=np.array([2.0], np.float32))
        with pytest.raises(ValueError, match="without poses"):
            scene.update(0, poses=np.eye(4, dtype=np.float32)[None])

    def test_capacity_query_matches_plain(self):
        """Spare capacity rows never answer a query."""
        he = np.array([[0.1, 0.2, 0.3], [0.15, 0.15, 0.15]], np.float32)
        tl = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]], np.float32)
        points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.6, 0.0, 0.0], [1.0, 0.0, 0.0]])
        scene = WarpScene(1, "cpu").add("box", he, poses=_poses(tl), capacity=8)
        plain = WarpScene(1, "cpu").add("box", he, poses=_poses(tl))
        np.testing.assert_allclose(_query(scene, points), _query(plain, points), atol=1e-5)

    def test_update_changes_box_count_in_place(self):
        """A new box count within capacity reuses the table's buffers and matches a freshly built scene."""
        points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.9, 0.0, 0.0], [1.3, 0.0, 0.0]])
        scene = WarpScene(1, "cpu").add("box", [[0.1, 0.1, 0.1]], poses=_poses(np.zeros((1, 3))), capacity=8)
        revision, data = scene.graph_revision, scene.data
        buffers = [getattr(data, k).ptr for k in ("size", "inv_pose", "offsets")]
        he3 = np.array([[0.1, 0.2, 0.3], [0.15, 0.15, 0.15], [0.2, 0.1, 0.1]], np.float32)
        tl3 = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [1.2, 0.0, 0.0]], np.float32)
        scene.update(0, he3, np.array([0, 3], np.int32), poses=_poses(tl3))
        # the same buffers (in place; otherwise a captured graph would break)
        assert scene.data is data
        assert [getattr(scene.data, k).ptr for k in ("size", "inv_pose", "offsets")] == buffers
        assert scene.graph_revision == revision
        plain = WarpScene(1, "cpu").add("box", he3, poses=_poses(tl3))
        np.testing.assert_allclose(_query(scene, points), _query(plain, points), atol=1e-5)

    def test_update_multi_scene(self):
        """An update moves boxes between scenes: scene 0 keeps one box, scene 1 gets two."""
        he = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.2, 0.2, 0.2]], np.float32)
        tl = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.6, 0.0, 0.0]], np.float32)
        offsets = np.array([0, 1, 3], np.int32)
        points = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [1.0, 0.0, 0.0], [1.6, 0.0, 0.0], [2.0, 0.0, 0.0]])
        scenes = np.array([0, 0, 1, 1, 1], np.int32)
        scene = WarpScene(2, "cpu").add(
            "box", [[0.1, 0.1, 0.1]], np.array([0, 1, 1], np.int32), poses=_poses(np.zeros((1, 3))), capacity=8
        )
        scene.update(0, he, offsets, poses=_poses(tl))
        plain = WarpScene(2, "cpu").add("box", he, offsets, poses=_poses(tl))
        np.testing.assert_allclose(_query(scene, points, scenes), _query(plain, points, scenes), atol=1e-5)
