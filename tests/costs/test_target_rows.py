"""Position and rotation terms read their targets through `target_rows` as through a gathered copy."""

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7
from tests.fused_optimizers import FusedLM


class TestTargetRows:
    @pytest.mark.parametrize("task_type", [PositionCost, RotationCost])
    def test_rows_match_gathered_targets(self, panda_robot, task_type: type):
        robot, rng = panda_robot, np.random.default_rng(0)
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        q = (robot.spec.midrange_q + 0.2 * rng.standard_normal((3, robot.num_actuated_joints))).astype(np.float32)
        links = [robot.link_names.index("panda_hand"), robot.link_names.index("panda_link4")]
        targets = robot.forward_kinematics_numpy(q[[0, 1, 2, 0, 1]][::-1] + 0.1, device=device)[:, links]
        rows = np.array([4, 0, 2], dtype=np.int32)

        def build(target: np.ndarray, target_rows: bool) -> task_type:
            task = task_type(robot, links, wp.from_numpy(target, dtype=wp_vec7, device=device), weight=[2.0, 3.0])
            if target_rows:
                task.target_rows = wp.from_numpy(rows, dtype=wp.int32, device=device)
            return task

        indexed, gathered = build(targets, True), build(targets[rows], False)
        state = lambda: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device))
        residuals = [
            task.compute_weighted_residual(VarValues({VarKey.ROBOT: state()})).numpy() for task in (indexed, gathered)
        ]
        np.testing.assert_allclose(*residuals, atol=1e-6)
        if device.startswith("cuda"):  # the fused term reads the same rows
            steps = []
            for task in (indexed, gathered):
                var = VarValues({VarKey.ROBOT: state()})
                FusedLM([task], LMOptimizerConfig(max_iter=3), device).solve(var)
                steps.append(var.get(VarKey.ROBOT).q.numpy())
            np.testing.assert_allclose(*steps, atol=1e-5)
