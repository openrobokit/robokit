# pyright: reportArgumentType=false
from typing import Tuple

import numpy as np
import pytest
import torch
import trimesh
import warp as wp

from robokit.geom import WarpScene
from robokit.xform.warp.torch_wrappers import euler_angles_to_matrix, rot_tl_to_tf_mat


pytestmark = pytest.mark.torch


def _mesh_plus_box_scene() -> Tuple[WarpScene, "torch.Tensor", "torch.Tensor"]:
    """Mesh (group 0, half-extent 0.5) at origin, box (group 1, half-extent 0.2) posed at x=2; both win somewhere."""
    scene = WarpScene(1, "cpu").add("mesh", [trimesh.creation.box((1.0, 1.0, 1.0))]).add("box", [[0.2, 0.2, 0.2]])
    qp = torch.tensor(
        [[0.71, 0.13, 0.06], [0.21, 0.11, 0.04], [2.33, 0.06, 0.02], [2.12, 0.07, 0.05]], dtype=torch.float32
    )
    return scene, qp, torch.tensor([0, 4])


class TestQuerySdf:
    def test_query_sdf_torch(self):
        box = trimesh.creation.box((1.0, 1.0, 1.0))
        meshes = WarpScene(1, "cpu").add("mesh", [box])
        query_pts = torch.tensor([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        signed_dists, normals, pts = meshes.query_sdf_torch(query_pts, scene_offsets=torch.tensor([0, 2]))
        assert torch.allclose(pts, torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        assert torch.allclose(normals, torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        assert torch.allclose(signed_dists, torch.tensor([0.5, -0.4]))

        mesh_scales = torch.tensor([0.5], device="cpu")
        signed_dists, normals, pts = meshes.query_sdf_torch(
            query_pts, scene_offsets=torch.tensor([0, 2]), scales={0: mesh_scales}
        )
        assert torch.allclose(pts, torch.tensor([[0.25, 0.0, 0.0], [0.25, 0.0, 0.0]]))
        assert torch.allclose(normals, torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        assert torch.allclose(signed_dists, torch.tensor([0.75, -0.15]))

        box1 = trimesh.creation.box((1.0, 1.0, 1.0))
        box2 = trimesh.creation.box((1.0, 1.0, 1.0))
        box2.apply_translation([1.3, 0.0, 0.0])
        meshes = WarpScene(1, "cpu").add("mesh", [box1, box2])
        query_pts = torch.tensor([[1.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
        signed_dists, normals, pts = meshes.query_sdf_torch(query_pts, scene_offsets=torch.tensor([0, 2]))
        assert torch.allclose(pts, torch.tensor([[0.8, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        assert torch.allclose(normals, torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        assert torch.allclose(signed_dists, torch.tensor([-0.2, 0.1]))

        mesh_poses = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
        mesh_poses[..., 0, 3] = 0.2
        signed_dists, normals, pts = meshes.query_sdf_torch(
            query_pts, scene_offsets=torch.tensor([0, 2]), poses={0: mesh_poses}
        )
        assert torch.allclose(pts, torch.tensor([[1.0, 0.0, 0.0], [0.7, 0.0, 0.0]]))
        assert torch.allclose(normals, torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        assert torch.allclose(signed_dists, torch.tensor([0.0, -0.1]))

    def test_query_sdf_torch_grad(self):
        device = "cpu"
        box = trimesh.creation.box((1, 1, 1))
        meshes = WarpScene(1, "cpu").add("mesh", [box])
        pts = torch.tensor(
            [
                [0.1, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
                [1.5, 1.5, 1.5],
            ],
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        signed_dists, _normals, _clse_pts = meshes.query_sdf_torch(pts, torch.tensor([0, 4]))
        signed_dists.abs().sum().backward()
        assert torch.allclose(
            pts.grad,
            torch.tensor(
                [
                    [-1.0000, 0.0000, 0.0000],
                    [0.0000, 0.0000, 0.0000],
                    [0.5774, 0.5774, 0.5774],
                    [0.5774, 0.5774, 0.5774],
                ],
                device=device,
            ),
            atol=1e-4,
        )

        pts = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
                [1.5, 1.5, 1.5],
            ],
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        pose = rot_tl_to_tf_mat(euler_angles_to_matrix(torch.tensor([0.1, 0.2, 0.3])), torch.tensor([-0.1, -0.1, -0.1]))
        pose.requires_grad_(True)
        signed_dists, _normals, _clse_pts = meshes.query_sdf_torch(
            pts, torch.tensor([0, 4]), poses={0: pose.unsqueeze(0)}
        )
        signed_dists.sum().backward()
        assert torch.allclose(
            pts.grad,
            torch.tensor(
                [
                    [0.2184, -0.0370, 0.9752],
                    [0.6689, 0.1173, 0.7340],
                    [0.6237, 0.4680, 0.6261],
                    [0.6041, 0.5183, 0.6054],
                ],
                device=device,
            ),
            atol=1e-4,
        )
        assert torch.allclose(
            pose.grad,
            torch.tensor(
                [
                    [1.9159, 0.9930, 2.5419, -2.1150],
                    [1.9159, 0.9930, 2.5419, -1.0666],
                    [1.9159, 0.9930, 2.5419, -2.9407],
                    [0.0000, 0.0000, 0.0000, 0.0000],
                ],
                device=device,
            ),
            atol=1e-4,
        )

    @pytest.mark.slow
    def test_query_sdf_torch_multi_geom_pose_gradients(self):
        """Poses dict on a mesh + box scene: autograd matches finite differences; a losing geom gets zero gradient."""
        scene, qp, offs = _mesh_plus_box_scene()
        pose_mesh = rot_tl_to_tf_mat(
            euler_angles_to_matrix(torch.tensor([0.05, -0.1, 0.15])), torch.tensor([0.02, -0.03, 0.01])
        ).unsqueeze(0)
        pose_box = rot_tl_to_tf_mat(
            euler_angles_to_matrix(torch.tensor([0.1, 0.05, -0.05])), torch.tensor([2.0, 0.0, 0.0])
        ).unsqueeze(0)
        pose_mesh.requires_grad_(True)
        pose_box.requires_grad_(True)
        signed_dists, _, _ = scene.query_sdf_torch(qp, offs, poses={0: pose_mesh, 1: pose_box})
        signed_dists.sum().backward()
        assert pose_mesh.grad.abs().sum() > 0
        assert pose_box.grad.abs().sum() > 0

        def _signed_dist_sum(pm: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            s, _, _ = scene.query_sdf_torch(qp, offs, poses={0: pm, 1: pb})
            return s.sum()

        eps = 1e-3
        for pose, is_mesh in ((pose_mesh, True), (pose_box, False)):
            fd = torch.zeros(4, 4)
            for i in range(3):
                for j in range(4):
                    plus, minus = pose.detach().clone(), pose.detach().clone()
                    plus[0, i, j] += eps
                    minus[0, i, j] -= eps
                    frozen = pose_box.detach() if is_mesh else pose_mesh.detach()
                    args = ((plus, frozen), (minus, frozen)) if is_mesh else ((frozen, plus), (frozen, minus))
                    fd[i, j] = (_signed_dist_sum(*args[0]) - _signed_dist_sum(*args[1])) / (2 * eps)
            torch.testing.assert_close(pose.grad[0], fd, atol=1e-2, rtol=1e-2)

        # Points only near the mesh: the box never wins the min, so its pose grad is exactly zero.
        pose_mesh2 = pose_mesh.detach().clone().requires_grad_(True)
        pose_box2 = pose_box.detach().clone().requires_grad_(True)
        signed_dists2, _, _ = scene.query_sdf_torch(qp[:2], torch.tensor([0, 2]), poses={0: pose_mesh2, 1: pose_box2})
        signed_dists2.sum().backward()
        assert pose_mesh2.grad.abs().sum() > 0
        assert pose_box2.grad.abs().sum() == 0

    @pytest.mark.slow
    def test_query_sdf_torch_multi_geom_scales_gradient(self):
        """Scales dict on the mesh of a mesh + box scene: autograd matches finite differences."""
        scene, qp, offs = _mesh_plus_box_scene()
        pose_box = rot_tl_to_tf_mat(torch.eye(3), torch.tensor([2.0, 0.0, 0.0])).unsqueeze(0)
        scales_mesh = torch.tensor([0.8], requires_grad=True)
        signed_dists, _, _ = scene.query_sdf_torch(qp, offs, poses={1: pose_box}, scales={0: scales_mesh})
        signed_dists.sum().backward()

        eps = 1e-3
        plus, minus = scales_mesh.detach().clone(), scales_mesh.detach().clone()
        plus += eps
        minus -= eps
        signed_dists_p, _, _ = scene.query_sdf_torch(qp, offs, poses={1: pose_box}, scales={0: plus})
        signed_dists_m, _, _ = scene.query_sdf_torch(qp, offs, poses={1: pose_box}, scales={0: minus})
        fd = ((signed_dists_p.sum() - signed_dists_m.sum()) / (2 * eps)).unsqueeze(0)
        torch.testing.assert_close(scales_mesh.grad, fd, atol=1e-2, rtol=1e-2)
        assert scales_mesh.grad.abs().sum() > 0

    def test_query_sdf_scene_indices_matches_offsets(self):
        """Any-shape points + scene_indices routes each point exactly like flat points + scene_offsets."""
        box_a = trimesh.creation.box((1.0, 1.0, 1.0))  # half-extent 0.5, scene 0
        box_b = trimesh.creation.box((0.4, 0.4, 0.4))  # half-extent 0.2, scene 1
        meshes = WarpScene(2, "cpu").add("mesh", [box_a, box_b], np.array([0, 1, 2], dtype=np.int32))
        flat = torch.tensor([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.5, 0.0, 0.0]])
        qp_flat = wp.from_torch(flat, dtype=wp.vec3)
        signed_dists_off, _, _ = meshes.query_sdf(
            qp_flat, wp.from_torch(torch.tensor([0, 3, 4], dtype=torch.int32), dtype=wp.int32)
        )

        qp_2d = wp.from_torch(flat.reshape(2, 2, 3), dtype=wp.vec3)  # (B, k, 3), any shape
        # same shape as points
        indices = wp.from_torch(torch.tensor([[0, 0], [0, 1]], dtype=torch.int32), dtype=wp.int32)
        signed_dists_idx, _, _ = meshes.query_sdf(qp_2d, scene_indices=indices)
        assert torch.allclose(wp.to_torch(signed_dists_off), wp.to_torch(signed_dists_idx))

        with pytest.raises(ValueError, match="exactly one of scene_offsets"):  # neither routing
            meshes.query_sdf(qp_flat)
        with pytest.raises(ValueError, match="exactly one of scene_offsets"):  # both routings
            meshes.query_sdf(
                qp_flat,
                wp.from_torch(torch.tensor([0, 3, 4], dtype=torch.int32), dtype=wp.int32),
                scene_indices=wp.from_torch(torch.zeros(4, dtype=torch.int32), dtype=wp.int32),
            )

    def test_scene_offsets_with_empty_scenes(self):
        """CSR `scene_offsets`, empty scenes included, route each point to its scene on the Warp and torch paths."""
        centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], np.float32)
        radii = np.array([0.1, 0.2, 0.3], np.float32)
        poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
        poses[:, :3, 3] = centers
        scene = WarpScene(3, "cpu").add("sphere", radii, np.array([0, 1, 2, 3]), poses=poses)  # a sphere per scene
        rng = np.random.default_rng(0)
        for offsets in ([0, 4, 8, 12], [0, 3, 8, 10], [0, 0, 2, 4], [0, 2, 2, 5], [0, 2, 3, 3]):
            points = torch.from_numpy(rng.uniform(-1.0, 2.0, (offsets[-1], 3)).astype(np.float32))
            scenes = np.repeat(np.arange(3), np.diff(offsets))
            expected = torch.from_numpy(np.linalg.norm(points.numpy() - centers[scenes], axis=1) - radii[scenes])
            signed_dists, _, _ = scene.query_sdf(
                wp.from_torch(points, dtype=wp.vec3), wp.array(offsets, dtype=wp.int32, device="cpu")
            )
            torch.testing.assert_close(wp.to_torch(signed_dists), expected)
            signed_dists_torch, _, _ = scene.query_sdf_torch(points, torch.tensor(offsets))
            torch.testing.assert_close(signed_dists_torch, expected)
