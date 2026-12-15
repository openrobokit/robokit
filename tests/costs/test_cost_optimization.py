"""Each warp term reduces cost during optimization; multi-instance + multi-candidate layouts isolate targets."""

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.com_position_cost import ComPositionCost
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7


# --- helpers ---------------------------------------------------------------
def _initial_cost(terms, state):
    """Sum of squared residuals across all terms for a single-batch state."""
    cost = 0.0
    for t in terms:
        r = t.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()
        cost += float(np.sum(r**2))
    return cost


def _solve(terms, state, max_iter=30, lm_lambda=1.0):
    """Run LMOptimizer and return (final_state, final_costs_np)."""
    config = LMOptimizerConfig(max_iter=max_iter, lm_lambda=lm_lambda)
    optimizer = LMOptimizer(terms=terms, config=config)
    final_state = optimizer.solve(VarValues({VarKey.ROBOT: state}))[0].get(VarKey.ROBOT)
    return final_state, optimizer.costs.numpy()


# --- test A: optimization effectiveness - each term reduces cost -----------
class TestOptimizationEffectiveness:
    """Verify that each term actually reduces cost when used in LMOptimizer."""

    def test_fixed_frame_tasks(self, panda_robot):
        robot = panda_robot
        hand_idx = robot.link_names.index("panda_hand")
        target_state = robot.forward_kinematics(robot.state(q=wp.from_numpy(robot.spec.midrange_q, dtype=wp.float32)))
        target_pose = target_state.get_T_world_link(hand_idx)

        target = target_pose.reshape((target_pose.shape[0], 1))
        tasks = [
            PositionCost(robot, [hand_idx], target, weight=10.0, fixed_target=True),
            RotationCost(robot, [hand_idx], target, weight=5.0, fixed_target=True),
        ]
        terms = [*tasks, PositionLimit(robot, weight=2.0)]

        state = robot.state(q=wp.from_numpy(robot.spec.zero_q, dtype=wp.float32))
        robot.forward_kinematics(state)
        init_cost = _initial_cost(tasks, state)
        assert init_cost > 0.01

        state = robot.state(q=wp.from_numpy(robot.spec.zero_q, dtype=wp.float32))
        _final_state, final_costs = _solve(terms, state)
        assert float(final_costs[0]) < init_cost * 0.1

    def test_base_position_limit(self, panda_robot):
        robot = panda_robot
        # Start with base z below lo; expect the optimizer to push z up into the [lo, hi] band.
        T_base_np = np.array([[0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        T_base = wp.from_numpy(T_base_np, dtype=wp_vec7)
        state = robot.state(q=wp.from_numpy(robot.spec.zero_q, dtype=wp.float32), T_world_base=T_base)

        task = PositionLimit(robot, include_joints=False, base_axis=2, base_bounds=(0.3, 0.76), base_weight=100.0)
        terms = [task]

        init_cost = _initial_cost(terms, state)
        assert init_cost > 0.01

        state = robot.state(q=wp.from_numpy(robot.spec.zero_q, dtype=wp.float32), T_world_base=T_base)
        final_state, final_costs = _solve(terms, state, max_iter=50)
        final_z = float(final_state.T_world_base.numpy()[0, 2])
        assert final_z >= 0.3 - 1e-3, f"base z={final_z} did not clear lo=0.3"
        assert float(final_costs[0]) < init_cost * 0.05


# --- test B: multi-instance target isolation - each instance converges to own target ---
class TestMultiInstanceTargetIsolation:
    """Verify batch_size=2 with different targets per instance converges each to its own target."""

    NUM_CANDIDATES = 4
    BATCH_SIZE = 2

    def _expand_for_candidates(self, array_np):
        """Repeat each row NUM_CANDIDATES times (instance-major)."""
        return np.repeat(array_np, self.NUM_CANDIDATES, axis=0)

    def _check_per_instance_convergence(self, achieved_np, target_a_np, target_b_np, atol=0.02):
        """Check instance 0 candidates near target A, instance 1 candidates near target B."""
        for s in range(self.NUM_CANDIDATES):
            np.testing.assert_allclose(
                achieved_np[0 * self.NUM_CANDIDATES + s],
                target_a_np,
                atol=atol,
                err_msg=f"Instance 0, candidate {s} did not converge to target A",
            )
            np.testing.assert_allclose(
                achieved_np[1 * self.NUM_CANDIDATES + s],
                target_b_np,
                atol=atol,
                err_msg=f"Instance 1, candidate {s} did not converge to target B",
            )

    def test_fixed_frame_tasks(self, panda_robot):
        robot = panda_robot
        hand_idx = robot.link_names.index("panda_hand")

        q_a = robot.spec.midrange_q.astype(np.float32)
        q_b = (robot.spec.midrange_q + 0.2).astype(np.float32)
        q_b = np.clip(q_b, robot.spec.actuated_joint_limits[:, 0], robot.spec.actuated_joint_limits[:, 1])

        targets_q = np.stack([q_a, q_b])
        target_state = robot.forward_kinematics(robot.state(q=wp.from_numpy(targets_q, dtype=wp.float32)))
        target_pos_np = target_state.get_T_world_link(hand_idx).numpy()[:, :3]

        # expand each target for every candidate
        total_batch = self.BATCH_SIZE * self.NUM_CANDIDATES
        expanded_np = self._expand_for_candidates(target_state.get_T_world_link(hand_idx).numpy())
        expanded_target = wp.from_numpy(expanded_np, dtype=wp_vec7)

        target = expanded_target.reshape((total_batch, 1))
        tasks = [
            PositionCost(robot, [hand_idx], target, weight=10.0, fixed_target=True),
            RotationCost(robot, [hand_idx], target, weight=5.0, fixed_target=True),
        ]
        terms = [*tasks, PositionLimit(robot, weight=2.0)]

        # start from midrange for better convergence
        q_init = np.tile(robot.spec.midrange_q, (total_batch, 1)).astype(np.float32)
        state = robot.state(q=wp.from_numpy(q_init, dtype=wp.float32))

        final_state, _ = _solve(terms, state, max_iter=100)
        final_state = robot.forward_kinematics(final_state)
        achieved = final_state.get_T_world_link(hand_idx).numpy()[:, :3]

        self._check_per_instance_convergence(achieved, target_pos_np[0], target_pos_np[1], atol=0.05)

    def test_configuration_term(self, panda_robot):
        robot = panda_robot
        # two different rest configs
        rest_a = robot.spec.midrange_q.astype(np.float32)
        rest_b = (robot.spec.midrange_q + 0.3).astype(np.float32)
        rest_b = np.clip(rest_b, robot.spec.actuated_joint_limits[:, 0], robot.spec.actuated_joint_limits[:, 1])

        rest_q_batch = np.stack([rest_a, rest_b])  # [2, num_joints]

        task = ConfigurationCost(robot=robot, rest_q=rest_a, weight=1.0)
        task.set_target(wp.from_numpy(rest_q_batch, dtype=wp.float32))
        terms = [task]

        total_batch = self.BATCH_SIZE * self.NUM_CANDIDATES
        start_q = np.tile(robot.spec.zero_q, (total_batch, 1)).astype(np.float32)
        state = robot.state(q=wp.from_numpy(start_q, dtype=wp.float32))

        final_state, _ = _solve(terms, state, max_iter=50)
        final_q = final_state.q.numpy()

        self._check_per_instance_convergence(final_q, rest_a, rest_b, atol=0.05)

    def test_com_position_term(self, g1_robot):
        robot = g1_robot
        T_base_np = np.array([[0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        # two different CoM targets (batched)
        target_com_a = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        target_com_b = np.array([0.05, 0.0, 0.5], dtype=np.float32)
        target_com_batch = np.stack([target_com_a, target_com_b])  # [2, 3]

        task = ComPositionCost(robot=robot, target_com_position=target_com_batch, weight=5.0)
        terms = [task, PositionLimit(robot, weight=2.0)]

        total_batch = self.BATCH_SIZE * self.NUM_CANDIDATES
        T_base_expanded = wp.from_numpy(np.tile(T_base_np, (total_batch, 1)), dtype=wp_vec7)
        q_init = np.tile(robot.spec.zero_q, (total_batch, 1)).astype(np.float32)
        state = robot.state(q=wp.from_numpy(q_init, dtype=wp.float32), T_world_base=T_base_expanded)

        init_cost = _initial_cost(terms, state)

        state = robot.state(q=wp.from_numpy(q_init, dtype=wp.float32), T_world_base=T_base_expanded)
        _final_state, final_costs = _solve(terms, state, max_iter=50)

        # cost should decrease
        assert float(final_costs.sum()) < init_cost * 0.5
