"""Test the backend-neutral transform helpers: coordinate specs, look-at rotations and the 6D rotation."""

import numpy as np
import pytest
import torch

from robokit.xform.numpy import quaternion_to_matrix, random_quaternions
from robokit.xform.utils import coord_conversion, look_at_rotation, matrix_to_rotation_6d, rotation_6d_to_matrix


pytestmark = pytest.mark.torch


class TestCoordConversion:
    def test_rejects_bad_specs(self):
        """Malformed specs, repeated axes, mirrors and unknown return types raise."""
        with pytest.raises(ValueError, match="Invalid coordinate specification: 'x: right, y: down'"):
            coord_conversion("x: right, y: down", "opencv")
        with pytest.raises(ValueError, match="Invalid coordinate specification"):
            coord_conversion("opencv", "x: right, x: left, z: up")
        mirror = "x: left, y: down, z: front"
        with pytest.raises(RuntimeWarning, match="not right-handed"):
            coord_conversion("opencv", mirror)
        assert np.linalg.det(coord_conversion("opencv", mirror, check_handness=False)) == pytest.approx(-1.0)
        with pytest.raises(ValueError, match="Invalid return_tensors: 'jax'"):
            coord_conversion("opencv", "opengl", return_tensors="jax")  # pyright: ignore[reportCallIssue, reportArgumentType]


class TestLookAtRotation:
    def _check_camera(self, R: torch.Tensor, camera: torch.Tensor, at: torch.Tensor):
        """Each `R` is a rotation whose third column points from `at` back to the camera."""
        eye = torch.eye(3).expand_as(R)
        torch.testing.assert_close(R.transpose(-1, -2) @ R, eye, atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.linalg.det(R), torch.ones(R.shape[:-2]), atol=1e-5, rtol=0)
        backward = torch.nn.functional.normalize(camera - at, dim=-1)
        torch.testing.assert_close(R[..., :, 2], backward, atol=1e-5, rtol=0)

    def test_up_along_the_view_axis(self):
        """When `up` is parallel to the view axis, a stand-in up still gives a valid rotation."""
        camera = torch.tensor([[0.0, 0.0, 5.0], [3.0, 0.0, 0.0]])
        R = look_at_rotation(camera, torch.zeros(3), torch.tensor([0.0, 0.0, 1.0]))
        assert torch.isfinite(R).all()
        self._check_camera(R, camera, torch.zeros(3))
        torch.testing.assert_close(R[1], look_at_rotation(camera[1], torch.zeros(3), torch.tensor([0.0, 0.0, 1.0])))


class TestRotation6d:
    def test_round_trip(self):
        """Rotation matrices survive a trip through the 6D representation, batched."""
        R = torch.from_numpy(quaternion_to_matrix(random_quaternions(12, np.random.default_rng(0)))).float()
        R = R.reshape(3, 4, 3, 3)
        d6 = matrix_to_rotation_6d(R)
        assert d6.shape == (3, 4, 6)
        torch.testing.assert_close(d6, R[..., :2, :].reshape(3, 4, 6))
        torch.testing.assert_close(rotation_6d_to_matrix(d6), R, atol=1e-6, rtol=0)
