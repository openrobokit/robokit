"""Test the Warp rotation and SE(3) wrappers' values, adjoint kernels and backward bookkeeping."""

from typing import Callable, List, Tuple

import pytest
import torch

from robokit.lie import se3_torch_wrappers as se3_wp
from robokit.xform.warp import torch_wrappers as xform_wp


pytestmark = pytest.mark.torch


class TestWrapperBackwardBookkeeping:
    def _case(self, name: str) -> Tuple[Callable[..., torch.Tensor], List[torch.Tensor]]:
        """Return a wrapper and its float32 inputs."""
        gen = torch.Generator().manual_seed(0)
        q_wxyz = torch.randn(4, 4, generator=gen)
        q_wxyz = q_wxyz / q_wxyz.norm(dim=-1, keepdim=True)
        rot_mat, t = xform_wp.quaternion_to_matrix(q_wxyz), torch.randn(4, 3, generator=gen)
        T, xyz_wxyz = xform_wp.rot_tl_to_tf_mat(rot_mat, t), torch.cat([t, q_wxyz], dim=-1)
        points, angles, log = (
            torch.randn(4, 5, 3, generator=gen),
            torch.randn(4, 3, generator=gen),
            torch.randn(4, 6, generator=gen),
        )
        return {
            "axis_angle_to_quaternion": (xform_wp.axis_angle_to_quaternion, [angles]),
            "euler_angles_to_matrix": (xform_wp.euler_angles_to_matrix, [angles]),
            "matrix_to_euler_angles": (xform_wp.matrix_to_euler_angles, [rot_mat]),
            "matrix_to_quaternion": (xform_wp.matrix_to_quaternion, [rot_mat]),
            "quaternion_to_matrix": (xform_wp.quaternion_to_matrix, [q_wxyz]),
            "quaternion_apply": (xform_wp.quaternion_apply, [q_wxyz, t]),
            "quaternion_invert": (xform_wp.quaternion_invert, [q_wxyz]),
            "quaternion_to_axis_angle": (xform_wp.quaternion_to_axis_angle, [q_wxyz]),
            "quaternion_multiply": (xform_wp.quaternion_multiply, [q_wxyz, q_wxyz.flip(0)]),
            "transform_points": (xform_wp.transform_points, [points, T]),
            "rotate_points": (xform_wp.rotate_points, [points, rot_mat]),
            "inverse_tf_mat": (xform_wp.inverse_tf_mat, [T]),
            "se3_compose": (se3_wp.SE3Compose.apply, [xyz_wxyz, xyz_wxyz.flip(0)]),
            "se3_adjoint": (se3_wp.SE3Adjoint.apply, [xyz_wxyz]),
            "se3_jlog": (se3_wp.SE3Jlog.apply, [xyz_wxyz]),
            "se3_exp": (se3_wp.SE3ExpMap.apply, [0.5 * log]),
            "se3_exp_to_matrix": (se3_wp.SE3ExpMapToMatrix.apply, [0.5 * log]),
            "se3_log": (se3_wp.SE3LogMap.apply, [xyz_wxyz]),
            "se3_inverse": (se3_wp.SE3Inverse.apply, [xyz_wxyz]),
            "se3_apply": (se3_wp.SE3Apply.apply, [xyz_wxyz, t]),
            "se3_to_matrix": (se3_wp.SE3ToMatrix.apply, [xyz_wxyz]),
        }[name]

    @pytest.mark.regression("#495")
    @pytest.mark.parametrize(
        "name",
        [
            "axis_angle_to_quaternion", "euler_angles_to_matrix", "matrix_to_euler_angles", "matrix_to_quaternion",
            "quaternion_to_matrix", "quaternion_apply", "quaternion_invert", "quaternion_to_axis_angle",
            "quaternion_multiply", "transform_points", "rotate_points", "inverse_tf_mat", "se3_compose",
            "se3_adjoint", "se3_jlog", "se3_exp", "se3_exp_to_matrix", "se3_log", "se3_inverse", "se3_apply",
            "se3_to_matrix",
        ],
    )  # fmt: skip
    def test_backward_keeps_upstream_and_earlier_gradients(self, name: str):
        """A backward leaves its upstream gradient intact, and repeated or shared backwards neither add up nor clash."""
        fn, inputs = self._case(name)
        leaves = [x.detach().clone().requires_grad_() for x in inputs]
        out = fn(*leaves)
        weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
        upstream = weights.clone()
        first = torch.autograd.grad(out, leaves, upstream, retain_graph=True)
        torch.testing.assert_close(upstream, weights, atol=0, rtol=0)  # used to be zeroed in place
        expected = [g.clone() for g in first]
        second = torch.autograd.grad(out, leaves, upstream * 2, retain_graph=True)
        for g_first, g_second, g in zip(first, second, expected):
            torch.testing.assert_close(g_first, g, atol=0, rtol=0)  # used to be overwritten by the second pass
            torch.testing.assert_close(g_second, 2 * g)  # used to add onto the first pass
        others = [x.detach().clone().requires_grad_() for x in inputs]
        ((fn(*leaves) + fn(*others)) * weights).sum().backward()  # one upstream gradient feeds two wrappers
        for leaf, other, g in zip(leaves, others, expected):
            torch.testing.assert_close(leaf.grad, g)
            torch.testing.assert_close(other.grad, g)
