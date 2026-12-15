import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.lie.se3 import se3_identity
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.opt.test_fused import fused_matches_unfused


class TestWarpConfigurationCost:
    """Test ConfigurationCost."""

    def test_configuration_task_fixed_base_batched(self, panda_robot):
        robot = panda_robot
        batch_size = 4
        num_candidates = 2
        total_batch = batch_size * num_candidates
        rest_q = robot.spec.midrange_q
        q_np = np.tile(rest_q + 0.1, (total_batch, 1)).astype(np.float32)
        state = robot.state(q=wp.from_numpy(q_np, dtype=wp.float32))

        configuration_term = ConfigurationCost(robot=robot, rest_q=rest_q, weight=0.1)
        residual = configuration_term.compute_weighted_residual(VarValues({VarKey.ROBOT: state}))

        assert residual.shape == (total_batch, robot.num_actuated_joints)
        residual_np = residual.numpy()
        expected = 0.1 * 0.1
        assert np.allclose(residual_np, expected, atol=1e-5)

        # verify set_target with correct batch size
        new_rest_q = wp.from_numpy(np.tile(rest_q + 0.05, (batch_size, 1)).astype(np.float32), dtype=wp.float32)
        configuration_term.set_target(new_rest_q)
        residual2 = configuration_term.compute_weighted_residual(VarValues({VarKey.ROBOT: state}))
        expected2 = 0.05 * 0.1
        assert np.allclose(residual2.numpy(), expected2, atol=1e-5)

    def test_configuration_task_base_only(self, panda_robot):
        robot = panda_robot
        T_world_base = se3_identity(shape=(1,))
        state = robot.state(q=robot.zero_q, T_world_base=T_world_base)
        task = ConfigurationCost(
            robot=robot,
            T_world_base_rest=T_world_base,
            weight=0.0,
            base_weight=1.0,
            include_joints=False,
        )

        residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state}))
        jacobian = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state}))

        assert residual.shape == (1, 6)
        assert jacobian.shape == (1, 6, state.tangent_dim)
        assert np.allclose(residual.numpy(), 0.0)


class TestFusedConfigurationCost:
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the fused optimizers run on CUDA")
    @pytest.mark.parametrize("include_joints", [True, False])
    def test_base_rows(self, include_joints: bool):
        # a floating base held near a rest pose tilted 0.3 rad about x, roll and pitch weighted most, as a humanoid's IK
        def terms(robot: Robot, links: list, targets: wp.array) -> list:
            s, c = np.sin(0.15), np.cos(0.15)
            rest = wp.array([[0.1, 0.0, 0.7, c, s, 0.0, 0.0]], dtype=wp_vec7, device="cuda:0")
            config = ConfigurationCost(robot, rest_q="midrange", T_world_base_rest=rest, weight=0.05,
                                       base_weight=[2.0, 2.0, 0.0, 10.0, 10.0, 0.0], include_joints=include_joints)  # fmt: skip
            return [PositionCost(robot, links, wp.clone(targets), weight=10.0), config]

        fused_matches_unfused("g1", terms)

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize("include_joints", [True, False])
    def test_base_row_thresholds(self, device: str, include_joints: bool):
        # a score's base rows each bounded by its own (after the joints'): x 0.1 off within 1, y 0.1 off past 0.01
        from robokit.costs.composite_cost import CompositeCost
        from robokit.opt.gd.optimizer import GDOptimizerConfig
        from robokit.opt.lm.optimizer import LMOptimizerConfig
        from tests.fused_optimizers import FusedGD, FusedLM
        from tests.opt.test_fused import _robot

        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        problems, candidates = 4, 2
        B = problems * candidates
        base = np.tile(np.array([0.1, 0.0, 0.8, 1, 0, 0, 0], np.float32), (B, 1))
        base[:, 1] = 0.1 * (np.random.default_rng(0).random(B) < 0.5)
        with wp.ScopedDevice(device):  # (every array on it)
            robot = _robot("g1")
            q = np.tile(robot.spec.midrange_q, (B, 1)).astype(np.float32)
            state = robot.state(q=wp.from_numpy(q, dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
            values = VarValues({VarKey.ROBOT: state})
            rest = wp.array([[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]], dtype=wp_vec7)
            bounds = [1.0] * (robot.num_actuated_joints if include_joints else 0) + [1.0, 0.01, 1.0, 1.0, 1.0, 1.0]

            def score() -> CompositeCost:
                config = ConfigurationCost(
                    robot, rest_q="midrange", T_world_base_rest=rest, include_joints=include_joints
                )
                return CompositeCost([config], thresholds=[bounds], num_candidates=candidates)

            unfused = score()
            expected = unfused.compute_weighted_residual(values).numpy()[:, 0]
            fused = score()
            cuda = wp.get_device(device).is_cuda
            opt = (
                FusedLM([fused], LMOptimizerConfig(fused=True))
                if cuda
                else FusedGD([fused], GDOptimizerConfig(fused=True))
            )
            opt.reset_fused(values)
            assert opt.fused
            scores = wp.zeros(B)
            fused.precompute(values)
            opt._fused.evaluate(values, scores, None)
            assert 0 < np.isfinite(expected).sum() < B
            np.testing.assert_array_equal(np.isinf(scores.numpy()), np.isinf(expected))
            np.testing.assert_array_equal(fused.valid_count.numpy(), unfused.valid_count.numpy())
