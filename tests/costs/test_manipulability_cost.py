import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.manipulability_cost import ManipulabilityCost
from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.fused_optimizers import FusedGD, FusedLBFGS, FusedLM


# a chain listed tip first: joint 0 (prismatic) moves the tip, joint 3 the root
_TIP_FIRST = """<robot name="tip_first">
  <link name="base"/><link name="a"/><link name="b"/><link name="c"/><link name="ee"/>
  <joint name="j3" type="prismatic"><parent link="c"/><child link="ee"/><origin xyz="0 0.1 0.3"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="1" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="b"/><child link="c"/><origin xyz="0 0 0.4"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j1" type="revolute"><parent link="a"/><child link="b"/><origin xyz="0 0 0.4"/><axis xyz="1 0 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j0" type="revolute"><parent link="base"/><child link="a"/><origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
</robot>"""


class TestWarpManipulabilityCost:
    """Test ManipulabilityCost residual and Jacobian correctness."""

    @staticmethod
    def _ee_position(robot, ee_idx, q_np):
        state = robot.state(q=wp.from_numpy(q_np.astype(np.float32), dtype=wp.float32))
        robot.forward_kinematics(state)
        return state.get_T_world_link(ee_idx).numpy()[0, :3]

    def test_manipulability_value_matches_fk_jacobian(self, panda_robot):
        # Use finite-difference EE Jacobians for sqrt(det(JJᵀ)); invert the term residual to compare.
        robot = panda_robot
        rng = np.random.default_rng(0)
        q_np = (rng.standard_normal(robot.num_actuated_joints) * 0.3 + robot.spec.midrange_q).astype(np.float32)
        ee_idx = robot.link_names.index("panda_hand")
        weight, eps = 0.01, 1e-6

        h = 1e-4
        J = np.zeros((3, robot.num_actuated_joints))
        for d in range(robot.num_actuated_joints):
            qp, qm = q_np.copy(), q_np.copy()
            qp[d] += h
            qm[d] -= h
            J[:, d] = (self._ee_position(robot, ee_idx, qp) - self._ee_position(robot, ee_idx, qm)) / (2 * h)
        manip_ref = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

        state = robot.state(q=wp.from_numpy(q_np, dtype=wp.float32))
        robot.forward_kinematics(state)
        robot.compute_motion_subspace(state)
        res = float(
            ManipulabilityCost(robot, ee_idx, weight=weight, epsilon=eps)
            .compute_weighted_residual(VarValues({VarKey.ROBOT: state}))
            .numpy()[0, 0]
        )
        manip_task = weight / res - eps
        assert np.isclose(manip_task, manip_ref, rtol=5e-3, atol=1e-4)

    def test_jacobian_analytic_vs_finite_difference(self, panda_robot):
        # The residual depends on a second derivative Warp autodiff doesn't support, so use central finite differences.
        robot = panda_robot
        rng = np.random.default_rng(0)
        q_np = (rng.standard_normal(robot.num_actuated_joints) * 0.3 + robot.spec.midrange_q).astype(np.float32)
        ee_idx = robot.link_names.index("panda_hand")
        task = ManipulabilityCost(robot, ee_idx, weight=0.01)

        state = robot.state(q=wp.from_numpy(q_np, dtype=wp.float32))
        robot.forward_kinematics(state)
        robot.compute_motion_subspace(state)
        analytic_jac = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()[0, 0]

        def residual(q: np.ndarray) -> float:
            st = robot.state(q=wp.from_numpy(q.astype(np.float32), dtype=wp.float32))
            return float(task.compute_weighted_residual(VarValues({VarKey.ROBOT: st})).numpy()[0, 0])

        eps = 1e-3
        fd_jac = np.zeros_like(analytic_jac)
        for d in range(robot.num_actuated_joints):
            qp, qm = q_np.copy(), q_np.copy()
            qp[d] += eps
            qm[d] -= eps
            fd_jac[d] = (residual(qp) - residual(qm)) / (2 * eps)

        assert np.allclose(analytic_jac, fd_jac, atol=2e-3, rtol=1e-2)


class TestFusedManipulabilityCost:
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize(("name", "link"), [("ur10", "ee_link"), ("g1", "right_wrist_yaw_link")])
    def test_matches_unfused(self, name: str, link: str, device: str, request: pytest.FixtureRequest):
        # fused LM and GD take the unfused optimizers' steps: one LM step to float32, ten and GD to the same costs
        if device == "cuda" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        robot, B = request.getfixturevalue(f"{name}_robot"), 16
        rng = np.random.default_rng(0)
        q0 = (robot.spec.midrange_q + 0.3 * rng.normal(size=(B, robot.num_actuated_joints))).astype(np.float32)
        base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, 1)) if name == "g1" else None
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
                terms: list = [ManipulabilityCost(robot, robot.link_names.index(link), weight=0.05)]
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

    def test_chain_out_of_index_order(self, tmp_path):
        # joint indices tip first (a prismatic tip joint 0), CUDA only: the CPU fuses robots listing parents first
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        device = "cuda"
        (tmp_path / "r.urdf").write_text(_TIP_FIRST)
        robot, B = Robot.load(str(tmp_path / "r.urdf")), 16
        q0 = (0.5 * np.random.default_rng(0).uniform(-1, 1, (B, robot.num_actuated_joints))).astype(np.float32)
        for cfg in (
            LMOptimizerConfig(max_iter=1, lm_lambda=1e-2, early_stopping_interval=0),
            LMOptimizerConfig(max_iter=10, lm_lambda=1e-2, early_stopping_interval=0),
        ):
            out = []
            for cls in (LMOptimizer, FusedLM):
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32, device=device))
                terms: list = [ManipulabilityCost(robot, robot.link_names.index("ee"), weight=0.05)]
                terms.append(ConfigurationCost(robot, rest_q="midrange", weight=0.1))
                opt = cls(terms, cfg, device=device)
                out.append((opt, st.q.numpy(), opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy()))
            (_, q_base, c_base), (fu, q_fu, c_fu) = out
            assert fu.fused
            np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(q_fu, q_base, atol=1e-3 if cfg.max_iter == 1 else 2e-2)
