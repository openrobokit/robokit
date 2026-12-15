import numpy as np
import pytest
import warp as wp

from robokit.costs.autodiff import autodiff_weighted_jacobian
from robokit.costs.cost import VarKey
from robokit.costs.dense.com_position_cost import ComPositionCost
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.warp_utils import wp_vec7
from tests.fused_optimizers import FusedGD, FusedLBFGS, FusedLM


class TestWarpComPositionCostJacobian:
    def test_jacobian_floating_base(self, g1_robot):
        robot = g1_robot
        rng = np.random.default_rng(42)
        q_np = (rng.standard_normal(robot.num_actuated_joints) * 0.1 + robot.spec.midrange_q).astype(np.float32)
        q = wp.from_numpy(q_np, dtype=wp.float32)

        T_world_base_np = np.array([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        T_world_base = wp.from_numpy(T_world_base_np, dtype=wp_vec7)

        state = robot.state(q=q, T_world_base=T_world_base)
        robot.forward_kinematics(state)
        robot.compute_motion_subspace(state)

        target_com = np.array([0.0, 0.0, 0.3], dtype=np.float32)
        task = ComPositionCost(robot=robot, target_com_position=target_com, weight=1.0)

        analytic_jac = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()
        autodiff_jac = autodiff_weighted_jacobian(task, VarValues({VarKey.ROBOT: state})).numpy()

        assert analytic_jac.shape == autodiff_jac.shape
        assert np.allclose(analytic_jac, autodiff_jac, atol=1e-4, rtol=1e-4)

    def test_jacobian_fixed_base(self, panda_robot):
        robot = panda_robot
        rng = np.random.default_rng(42)
        q_np = (rng.standard_normal(robot.num_actuated_joints) * 0.1 + robot.spec.midrange_q).astype(np.float32)
        q = wp.from_numpy(q_np, dtype=wp.float32)

        state = robot.state(q=q)
        robot.forward_kinematics(state)
        robot.compute_motion_subspace(state)

        target_com = np.array([0.0, 0.0, 0.3], dtype=np.float32)
        task = ComPositionCost(robot=robot, target_com_position=target_com, weight=2.0)

        analytic_jac = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()
        autodiff_jac = autodiff_weighted_jacobian(task, VarValues({VarKey.ROBOT: state})).numpy()

        assert analytic_jac.shape == autodiff_jac.shape
        assert np.allclose(analytic_jac, autodiff_jac, atol=1e-4, rtol=1e-4)


@pytest.fixture(scope="module")
def chain40_robot(tmp_path_factory: pytest.TempPathFactory) -> Robot:
    """A 40-joint chain: more joints than a 32-bit subtree mask holds."""
    links = (
        f'<link name="l{i}"><inertial><origin xyz="0.05 0.02 0"/><mass value="1"/>'
        '<inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/></inertial></link>'
        f'<joint name="j{i}" type="revolute"><parent link="l{i - 1}"/><child link="l{i}"/>'
        f'<origin xyz="0 0 0.05"/><axis xyz="{"0 1 0" if i % 2 else "1 0 0"}"/>'
        '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
        for i in range(1, 41)
    )
    parts = ['<robot name="chain40"><link name="l0"/>', *links]
    path = tmp_path_factory.mktemp("chain40") / "chain40.urdf"
    path.write_text("".join(parts) + "</robot>")
    return Robot(RobotSpec.parse(path, load_meshes=False, mesh_dir=None))


class TestFusedComPositionCost:
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize("name", ["ur10", "g1", "chain40"])
    def test_matches_unfused(self, name: str, device: str, request: pytest.FixtureRequest):
        # fused LM and GD take the unfused optimizers' steps: one LM step to float32, ten and GD to the same costs
        if device == "cuda" and (not wp.is_cuda_available() or name == "chain40"):
            pytest.skip("no CUDA device, or more joints than a team's lanes")
        robot, B = request.getfixturevalue(f"{name}_robot"), 16
        rng = np.random.default_rng(0)
        q0 = (robot.spec.midrange_q + 0.3 * rng.normal(size=(B, robot.num_actuated_joints))).astype(np.float32)
        base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, 1)) if name == "g1" else None
        target = (robot.compute_center_of_mass_numpy(q0, base) + 0.05 * rng.normal(size=(B, 3))).astype(np.float32)
        for base_cls, cls, cfg in (
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=1, lm_lambda=1e-2, early_stopping_interval=0)),
            (LMOptimizer, FusedLM, LMOptimizerConfig(max_iter=10, lm_lambda=1e-2, early_stopping_interval=0)),
            (GDOptimizer, FusedGD, GDOptimizerConfig(max_iter=20, learning_rate=1e-2, early_stopping_interval=0)),
            (None, FusedLBFGS, LBFGSOptimizerConfig(max_iter=3, early_stopping_interval=0)),
        ):
            if device == "cpu" and cls is FusedLBFGS:  # (its line-search trials: CUDA's)
                continue
            out = []
            for c in (base_cls, cls) if base_cls is not None else (cls,):
                T_world_base = None if base is None else wp.from_numpy(base, dtype=wp_vec7, device=device)
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32, device=device), T_world_base=T_world_base)
                terms: list = [ComPositionCost(robot, target, weight=[4.0, 4.0, 1.0])]
                terms.append(ConfigurationCost(robot, rest_q="midrange", weight=0.1))
                opt = c(terms, cfg, device=device)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, st.q.numpy(), costs.numpy()))
            fu = out[-1][0]
            assert fu.fused
            if len(out) == 2:
                (_, q_base, c_base), (_, q_fu, c_fu) = out
                np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
                np.testing.assert_allclose(q_fu, q_base, atol=1e-3 if cfg.max_iter == 1 else 2e-2)
