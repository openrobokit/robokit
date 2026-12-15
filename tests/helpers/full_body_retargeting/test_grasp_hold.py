"""Grasps from contact runs: refining a two-finger pinch on a box, then blending the hand into it and back."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh

from robokit.geom import WarpScene
from robokit.helpers.full_body_retargeting.clip import HandTrack
from robokit.helpers.full_body_retargeting.grasp_refine import _Hand, _refine_grasps
from robokit.robo import Robot


pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def gripper(tmp_path_factory: pytest.TempPathFactory) -> Robot:
    """A palm with a thumb and an index finger hanging 7 cm down at y = -/+3.5 cm, closing about x."""
    root = tmp_path_factory.mktemp("gripper")
    trimesh.creation.box((0.02, 0.01, 0.06)).export(root / "finger.stl")
    fingers = "".join(
        f'<link name="{name}"><collision><origin xyz="0 0 -0.04"/><geometry><mesh filename="finger.stl"/></geometry>'
        f'</collision></link><joint name="{name}_joint" type="revolute"><parent link="palm"/><child link="{name}"/>'
        f'<origin xyz="0 {y} 0"/><axis xyz="1 0 0"/><limit lower="-0.5" upper="0.5" effort="1" velocity="1"/></joint>'
        for name, y in (("thumb", -0.035), ("index", 0.035))
    )
    (root / "gripper.urdf").write_text(f'<robot name="gripper"><link name="palm"/>{fingers}</robot>')
    raw = Robot.load(root / "gripper.urdf", load_meshes=True, mesh_dir=str(root))
    return Robot(
        replace(
            raw.spec,
            local_collision_sphere_centers=np.array([[0.0, 0.0, -0.04]] * 2, np.float32),
            collision_sphere_radii=np.full(2, 0.005, np.float32),
            collision_spheres_link_indices=np.array(
                [raw.spec.link_names.index(n) for n in ("thumb", "index")], np.int32
            ),
        )
    )


def _hand(
    gripper: Robot, num_frames: int, run: slice, offset: float = 0.0, palm_x: float = 0.0, scene: bool = True
) -> _Hand:
    """The open gripper 6 cm up at x = `palm_x` over a 4 cm box at x = `offset`; thumb and index touch over `run`."""
    box = trimesh.creation.box((0.04, 0.04, 0.04)).apply_translation((offset, 0.0, 0.0))
    mask = np.zeros((num_frames, 10), bool)
    mask[run, 0] = mask[run, 2] = True
    zeros = np.zeros((num_frames, 10, 3), np.float32)
    poses = np.zeros((num_frames, 7), np.float32)
    track = HandTrack(zeros[:, :1].repeat(21, 1), poses[:, :4], "box", box, poses, poses, zeros, zeros, mask)
    T_object_base = np.tile(np.eye(4, dtype=np.float32), (num_frames, 1, 1))
    T_object_base[:, :3, 3] = (palm_x, 0.0, 0.06)
    warp_scene = WarpScene(1, "cpu").add("mesh", [box]) if scene else None
    thumb, index = (gripper.spec.link_names.index(name) for name in ("thumb", "index"))
    links = np.array([thumb, thumb] + [index] * 8, np.int32)  # thumb slots, then every finger slot on the index
    return _Hand(track, gripper, warp_scene, np.zeros((num_frames, 2), np.float32), T_object_base, links)


class TestRefineGrasps:
    def test_solver_is_cached_per_batch_shape(self, gripper: Robot):
        """Runs of the same robot, slot count and batch size reuse one solver with the same answer."""
        cache: dict = {}
        run = (_hand(gripper, 8, slice(1, 7)), 1, 7, np.array([0, 2]))
        first = _refine_grasps([run], "cpu", cache)
        batch = cache[(id(gripper), 2)]
        second = _refine_grasps([run], "cpu", cache)
        assert cache[(id(gripper), 2)] is batch
        np.testing.assert_allclose(second[0][0], first[0][0], atol=1e-6)
        pair = _refine_grasps([run, (_hand(gripper, 8, slice(1, 7), offset=0.1), 1, 7, np.array([0, 2]))], "cpu", cache)
        assert cache[(id(gripper), 2)] is not batch
        assert pair[1] is None
        np.testing.assert_allclose(pair[0][0], first[0][0], atol=1e-4)
