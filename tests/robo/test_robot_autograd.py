import pytest

from robokit.robo import Robot


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch


class TestForwardKinematicsGradients:
    @pytest.mark.regression("#495")
    @pytest.mark.parametrize("analytical", [True, False])
    def test_backward_keeps_the_upstream_gradient(self, panda_robot: Robot, analytical: bool):
        """FK and link-point backwards leave the upstream gradient intact, so one can feed two calls."""
        q = torch.full((2, 8), 0.2, requires_grad=True)
        T_world_link = panda_robot.forward_kinematics_via_matrix_torch(q, analytical_backward=analytical)
        points = panda_robot.transform_link_points_torch(T_world_link, torch.ones(3, 3), torch.tensor([1, 4, 7]))
        weights = torch.randn(points.shape, generator=torch.Generator().manual_seed(0))
        upstream = weights.clone()
        (grad_q,) = torch.autograd.grad(points, q, upstream, retain_graph=True)
        torch.testing.assert_close(upstream, weights, atol=0, rtol=0)  # used to be zeroed in place
        (again,) = torch.autograd.grad(points, q, upstream)
        torch.testing.assert_close(again, grad_q)
