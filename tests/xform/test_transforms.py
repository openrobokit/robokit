import numpy as np
import pytest
import torch
import warp as wp

from robokit.xform.numpy import pose7_to_tf_mat as pose7_to_tf_mat_np
from robokit.xform.numpy import project_points as project_points_np
from robokit.xform.numpy import quaternion_to_matrix as quaternion_to_matrix_np
from robokit.xform.numpy import random_quaternions as random_quaternions_np
from robokit.xform.numpy import rot_tl_to_tf_mat as rot_tl_to_tf_mat_np
from robokit.xform.numpy import rotate_points as rotate_points_np
from robokit.xform.numpy import transform_points as transform_points_np
from robokit.xform.warp.torch_wrappers import pose7_to_tf_mat as pose7_to_tf_mat_warp
from robokit.xform.warp.torch_wrappers import project_points as project_points_warp
from robokit.xform.warp.torch_wrappers import rot_tl_to_tf_mat as rot_tl_to_tf_mat_warp
from robokit.xform.warp.torch_wrappers import rotate_points as rotate_points_warp
from robokit.xform.warp.torch_wrappers import tf_mat_to_pose7 as tf_mat_to_pose7_warp
from robokit.xform.warp.torch_wrappers import transform_points as transform_points_warp


pytestmark = pytest.mark.torch


class TestTransforms:
    """Test suite for warp transform functions."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Initialize Warp before each test."""
        wp.init()


class TestTransformPoints(TestTransforms):
    """Tests for transform_points function."""

    def _test_consistency(self, pts: torch.Tensor, tf_mat: torch.Tensor) -> torch.Tensor:
        """Warp result, checked against NumPy."""
        result = transform_points_warp(pts, tf_mat)
        expected = transform_points_np(pts.numpy(force=True), tf_mat.numpy(force=True))
        torch.testing.assert_close(result, torch.as_tensor(expected, device=result.device), atol=1e-5, rtol=1e-5)
        return result

    def test_broadcasting(self):
        """Test broadcasting between points and transformation matrices."""
        # single transformation, multiple point sets
        pts = torch.randn(3, 4, 3, dtype=torch.float32)  # 3 batches of 4 points
        tf_mat = torch.eye(4, dtype=torch.float32)  # single transformation

        result = self._test_consistency(pts, tf_mat)
        assert result.shape == pts.shape

        # multiple transformations, single point set
        pts_single = torch.randn(4, 3, dtype=torch.float32)  # single batch of 4 points
        tf_mats = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)  # 2 transformations

        result = self._test_consistency(pts_single, tf_mats)
        assert result.shape == (2, 4, 3)

    def test_gradient_computation(self):
        """Test gradient computation for both points and transformation matrix."""
        pts = torch.randn(2, 3, dtype=torch.float32, requires_grad=True)
        tf_mat = torch.eye(4, dtype=torch.float32, requires_grad=True)

        # test that gradients can be computed (but don't verify correctness due to Warp non-determinism)
        def func(p, t):
            return transform_points_warp(p, t)

        result = func(pts, tf_mat)
        loss = result.sum()

        # check that backward pass completes without error
        loss.backward()
        # verify gradients exist and have correct shapes
        assert pts.grad is not None
        assert tf_mat.grad is not None
        assert pts.grad.shape == pts.shape
        assert tf_mat.grad.shape == tf_mat.shape

    def test_device_mismatch_error(self):
        """Test error when points and transformation matrix are on different devices."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available for device mismatch test")

        pts_cpu = torch.randn(2, 3, dtype=torch.float32)
        tf_mat_gpu = torch.eye(4, dtype=torch.float32).cuda()

        with pytest.raises(ValueError, match="must be on the same device"):
            transform_points_warp(pts_cpu, tf_mat_gpu)


class TestRotatePoints(TestTransforms):
    """Tests for rotate_points function."""

    def _test_consistency(self, pts: torch.Tensor, rot_mat: torch.Tensor) -> torch.Tensor:
        """Warp result, checked against NumPy."""
        result = rotate_points_warp(pts, rot_mat)
        expected = rotate_points_np(pts.numpy(force=True), rot_mat.numpy(force=True))
        torch.testing.assert_close(result, torch.as_tensor(expected, device=result.device), atol=1e-5, rtol=1e-5)
        return result

    def test_batch_rotation(self):
        """Test batch processing with multiple rotation matrices."""
        pts = torch.randn(3, 5, 3, dtype=torch.float32)
        rot_mats = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)

        # apply different rotations to each batch
        angle = torch.tensor(torch.pi / 4, dtype=torch.float32)  # 45 degrees
        rot_mats[1] = torch.tensor(
            [[torch.cos(angle), -torch.sin(angle), 0], [torch.sin(angle), torch.cos(angle), 0], [0, 0, 1]]
        )

        result = self._test_consistency(pts, rot_mats)
        assert result.shape == pts.shape

    def test_gradient_computation(self):
        """Test gradient computation for rotation."""
        pts = torch.randn(3, 3, dtype=torch.float32, requires_grad=True)
        rot_mat = torch.eye(3, dtype=torch.float32, requires_grad=True)

        def func(p, r):
            return rotate_points_warp(p, r)

        result = func(pts, rot_mat)
        loss = result.sum()

        loss.backward()
        # verify gradients exist and have correct shapes
        assert pts.grad is not None
        assert rot_mat.grad is not None
        assert pts.grad.shape == pts.shape
        assert rot_mat.grad.shape == rot_mat.shape


class TestRotTlToTfMat(TestTransforms):
    """Tests for rot_tl_to_tf_mat function."""

    def _test_consistency(self, rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
        """Return warp result (single backend after torch removal)."""
        return rot_tl_to_tf_mat_warp(rotation, translation)

    def test_gradient_computation(self):
        """Test gradient computation for both rotation and translation."""
        rotation = torch.eye(3, dtype=torch.float32, requires_grad=True)
        translation = torch.zeros(3, dtype=torch.float32, requires_grad=True)

        result = rot_tl_to_tf_mat_warp(rotation, translation)
        loss = result.sum()

        # verify backward pass completes and produces gradients
        loss.backward()

        # verify gradients exist and have correct shapes
        assert rotation.grad is not None
        assert translation.grad is not None
        assert rotation.grad.shape == rotation.shape
        assert translation.grad.shape == translation.shape

        # verify gradients are not NaN or infinite
        assert not torch.isnan(rotation.grad).any()
        assert not torch.isnan(translation.grad).any()
        assert torch.isfinite(rotation.grad).all()
        assert torch.isfinite(translation.grad).all()

    def test_consistency_with_transform_points(self):
        """Test that rot_tl_to_tf_mat is consistent with transform_points."""
        rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        translation = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        points = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        # using rot_tl_to_tf_mat + transform_points
        tf_mat = rot_tl_to_tf_mat_warp(rotation, translation)
        result1 = transform_points_warp(points, tf_mat)

        # manual computation
        rotated = rotate_points_warp(points, rotation)
        result2 = rotated + translation.unsqueeze(0)

        torch.testing.assert_close(result1, result2, atol=1e-6, rtol=1e-6)

    def test_device_mismatch_error(self):
        """Test error when rotation and translation are on different devices."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available for device mismatch test")

        rotation_cpu = torch.eye(3, dtype=torch.float32)
        translation_gpu = torch.zeros(3, dtype=torch.float32).cuda()

        with pytest.raises(ValueError, match="must be on the same device"):
            rot_tl_to_tf_mat_warp(rotation_cpu, translation_gpu)

    def test_defaults_match_numpy(self):
        """A missing rotation is the identity and a missing translation zero, broadcast to the other's batch."""
        rotations = torch.from_numpy(
            quaternion_to_matrix_np(random_quaternions_np(2, np.random.default_rng(0)))
        ).float()
        translations = torch.randn(5, 3)
        for rotation, translation in ((None, translations), (rotations, None), (rotations[0], translations)):
            result = rot_tl_to_tf_mat_warp(rotation, translation)
            expected = rot_tl_to_tf_mat_np(
                None if rotation is None else rotation.numpy(), None if translation is None else translation.numpy()
            )
            torch.testing.assert_close(result, torch.from_numpy(expected))
        torch.testing.assert_close(rot_tl_to_tf_mat_warp(tl=translations)[:, :3, :3], torch.eye(3).expand(5, 3, 3))
        assert rot_tl_to_tf_mat_warp(rotations).shape == (2, 4, 4)
        for backend in (rot_tl_to_tf_mat_warp, rot_tl_to_tf_mat_np):
            with pytest.raises(ValueError, match="Either rot_mat or tl"):
                backend()


class TestIntegration(TestTransforms):
    """Integration tests combining multiple functions."""

    def test_transform_pipeline_consistency(self):
        """Test consistency of the complete transformation pipeline."""
        # create test data
        points = torch.randn(5, 3, dtype=torch.float32)
        rotation = torch.randn(3, 3, dtype=torch.float32)
        rotation, _ = torch.linalg.qr(rotation)  # make orthogonal
        translation = torch.randn(3, dtype=torch.float32)

        # method 1: use rot_tl_to_tf_mat + transform_points
        tf_mat = rot_tl_to_tf_mat_warp(rotation, translation)
        result1 = transform_points_warp(points, tf_mat)

        # method 2: use rotate_points + manual translation
        rotated = rotate_points_warp(points, rotation)
        result2 = rotated + translation.unsqueeze(0)

        torch.testing.assert_close(result1, result2, atol=1e-6, rtol=1e-6)


class TestPose7(TestTransforms):
    """Tests for pose7_to_tf_mat / tf_mat_to_pose7."""

    @pytest.fixture
    def pose7(self):
        """Random [2, 3, 7] poses with unit quaternions."""
        pose7 = torch.randn(2, 3, 7, dtype=torch.float32)
        pose7[..., 3:] = torch.nn.functional.normalize(pose7[..., 3:], dim=-1)
        return pose7

    def test_matches_numpy(self, pose7):
        """Torch matrices match the NumPy reference."""
        expected = torch.from_numpy(pose7_to_tf_mat_np(pose7.numpy()))
        torch.testing.assert_close(pose7_to_tf_mat_warp(pose7), expected, atol=1e-6, rtol=1e-6)

    def test_round_trip(self, pose7):
        """tf_mat -> pose7 -> tf_mat recovers the matrix (the quaternion sign is free)."""
        tf_mat = pose7_to_tf_mat_warp(pose7)
        back = tf_mat_to_pose7_warp(tf_mat)
        assert back.shape == pose7.shape
        torch.testing.assert_close(pose7_to_tf_mat_warp(back), tf_mat, atol=1e-6, rtol=1e-6)


class TestProjectPoints(TestTransforms):
    """Tests for project_points."""

    def test_matches_numpy_and_pinhole(self):
        """Torch matches NumPy and u = fx x / z + cx under broadcast intrinsics; points behind clamp at 1e-3 m."""
        pts = torch.randn(2, 5, 3, dtype=torch.float32)
        pts[..., 2] = pts[..., 2].abs() + 0.5
        pts[0, 0, 2] = -1.0
        K = torch.tensor([[[500.0, 0, 320], [0, 400, 240], [0, 0, 1]], [[300.0, 0, 100], [0, 300, 80], [0, 0, 1]]])
        uv = project_points_warp(pts, K)
        torch.testing.assert_close(
            uv, torch.from_numpy(project_points_np(pts.numpy(), K.numpy())), atol=1e-4, rtol=1e-5
        )
        z = pts[..., 2:].clamp(min=1e-3)
        expected = pts[..., :2] / z * torch.stack([K[:, 0, 0], K[:, 1, 1]], -1)[:, None] + K[:, None, :2, 2]
        torch.testing.assert_close(uv, expected, atol=1e-3, rtol=1e-5)
