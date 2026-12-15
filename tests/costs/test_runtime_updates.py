"""Updates helpers make between queries: rest targets, weights, joint masks, limit margins and previous states."""

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.velocity_limit_cost import VelocityLimitCost
from robokit.opt.var_values import VarValues
from robokit.robo import Robot


class TestRuntimeUpdates:
    @pytest.fixture(autouse=True)
    def setup(self, panda_robot: Robot):
        wp.init()
        self.robot = panda_robot
        self.limits = panda_robot.spec.actuated_joint_limits
        self.middle = panda_robot.spec.midrange_q.astype(np.float32)

    def _variables(self, q: np.ndarray) -> VarValues:
        return VarValues({VarKey.ROBOT: self._state(q)})

    def _state(self, q: np.ndarray) -> object:
        return self.robot.state(q=wp.array(np.atleast_2d(q).astype(np.float32), dtype=wp.float32))

    def _residual(self, task: object, q: np.ndarray) -> np.ndarray:
        return task.compute_weighted_residual(self._variables(q)).numpy()[0]

    @pytest.mark.parametrize("mode", ["exp_barrier", "abs", "sqrt_abs"])
    def test_position_limit_mask_frees_joints(self, mode: str):
        """A mask by name or per joint frees joint 0 in the residual, Jacobian and cost-gradient paths alike."""
        beyond = self.limits[:, 1] + 0.1  # every joint 0.1 past its upper limit
        for mask in ({self.robot.spec.actuated_joint_names[0]: 0.0}, np.r_[0.0, np.ones(len(beyond) - 1)]):
            task, variables = PositionLimit(self.robot, mask=mask, residual_mode=mode), self._variables(beyond)
            residual = task.compute_weighted_residual(variables).numpy()[0]
            jacobian = task.compute_weighted_jacobian_analytic(variables).numpy()[0]
            cost, gradient = wp.zeros(1), wp.zeros((1, variables.tangent_dim))
            task.compute_weighted_cost_and_gradient(variables, out_cost=cost, out_gradient=gradient)
            assert residual[0] == 0
            assert not jacobian[0].any()
            assert gradient.numpy()[0, 0] == 0
            assert np.abs(residual[1:]).min() > 0
            np.testing.assert_allclose(cost.numpy()[0], 0.5 * np.square(residual).sum(), rtol=1e-5)

    def test_position_limit_margins_and_settings(self):
        span = self.limits[:, 1] - self.limits[:, 0]
        task = PositionLimit(self.robot, activation=0.1)  # keep 10% of each range away from both limits
        inside = self.limits[:, 1] - 0.05 * span
        np.testing.assert_allclose(self._residual(task, inside), 0.05 * span, rtol=1e-4)
        task.set_weight(2.0)
        np.testing.assert_allclose(self._residual(task, inside), 0.1 * span, rtol=1e-4)
        for limits in (self.limits[:3], self.limits[:, ::-1]):
            with pytest.raises(ValueError, match="ordered bounds"):  # checked when its buffers are built
                PositionLimit(self.robot, joint_limits=limits).compute_weighted_residual(self._variables(self.middle))
        for kwargs, match in [
            ({"residual_mode": "square"}, "Unsupported residual_mode"),
            ({"base_axis": 3}, "base_axis"),
            ({"base_axis": 2, "base_bounds": (1.0, 0.5)}, "lo < hi"),
            ({"include_joints": False}, "joints or a base bound"),
        ]:
            with pytest.raises(ValueError, match=match):
                PositionLimit(**kwargs)

    def test_velocity_limit_follows_the_previous_state(self):
        velocity = self.robot.spec.actuated_joint_velocity_limits
        template = VelocityLimitCost(dt=0.1, weight=2.0)
        template.resolve(self._variables(self.middle), {})
        assert template.robot is self.robot
        previous = self._state(self.middle)
        template.set_prev_state(previous)
        fast = self.middle + 0.15 * velocity  # 1.5x the velocity limit over one step
        np.testing.assert_allclose(np.abs(self._residual(template, fast)), 2.0 * 0.5 * velocity, rtol=1e-4)
        template.set_weight(1.0)
        np.testing.assert_allclose(np.abs(self._residual(template, fast)), 0.5 * velocity, rtol=1e-4)
        template.set_prev_state(self._state(fast))  # same shape: copied into the term's own state
        wp.copy(previous.q, wp.array(np.zeros((1, len(velocity)), dtype=np.float32)))
        np.testing.assert_allclose(self._residual(template, fast), 0.0, atol=1e-6)
        template.set_prev_state(self._state(np.stack([self.middle, fast])))  # a new batch width: cloned
        assert template.prev_state_var.q.shape == (2, len(velocity))
