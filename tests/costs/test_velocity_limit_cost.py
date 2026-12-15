import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.velocity_limit_cost import VelocityLimitCost
from robokit.opt.var_values import VarValues


class TestWarpVelocityLimitCost:
    """Test VelocityLimitCost."""

    def test_velocity_limit_term(self, panda_robot):
        robot = panda_robot
        q_prev = wp.from_numpy(robot.spec.zero_q, dtype=wp.float32)
        q_curr = wp.from_numpy(robot.spec.zero_q + 0.5, dtype=wp.float32)  # large change

        state_prev = robot.state(q=q_prev)
        state_curr = robot.state(q=q_curr)

        dt = 0.1
        vel_task = VelocityLimitCost(robot=robot, dt=dt, weight=1.0)
        residual = vel_task.compute_weighted_residual(VarValues({VarKey.ROBOT: state_curr}), state_prev)
        jacobian = vel_task.compute_weighted_jacobian(VarValues({VarKey.ROBOT: state_curr}), state_prev)

        # residual should be positive where velocity exceeds limits
        assert residual.shape == (1, robot.num_actuated_joints)
        residual_np = residual.numpy()
        assert np.all(residual_np >= 0)

        # jacobian shape should be correct
        assert jacobian.shape == (1, robot.num_actuated_joints, robot.num_actuated_joints)
