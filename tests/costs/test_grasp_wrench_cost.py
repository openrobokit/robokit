import numpy as np
import pytest
import warp as wp
from scipy.optimize import minimize

from robokit.costs.cost import VarKey
from robokit.costs.dense.grasp_wrench_cost import GraspWrenchCost
from robokit.geom import WarpScene
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_vec7


RADIUS = 0.04  # the object: a sphere at the origin


def _var(robot, q: np.ndarray, T_world_base: np.ndarray, device: str) -> VarValues:
    state = robot.state(
        q=wp.array(q, dtype=wp.float32, device=device),
        T_world_base=wp.array(T_world_base, dtype=wp_vec7, device=device),
    )
    state.has_floating_base = True
    return VarValues({VarKey.ROBOT: state})


class TestGraspWrenchCost:
    @pytest.fixture
    def problem(self, allegro_hand_robot, device: str) -> tuple:
        robot = allegro_hand_robot
        scene = WarpScene(1, device).add("sphere", [RADIUS])
        tips = ["link_3_tip", "link_7_tip", "link_11_tip", "link_15_tip"]
        contacts = {
            "robot": robot,
            "warp_meshes": scene,
            "num_contact_points": 4,
            "local_contact_points": np.zeros((4, 3)),
            "contact_link_indices": np.array([robot.link_names.index(t) for t in tips]),
            "contact_radii": np.full(4, 0.01),
            "object_centers": np.zeros((1, 3)),
            "object_scales": np.array([RADIUS]),
            "pressure_groups": [([0, 1, 2, 3], 1.0), ([3], 0.5)],
        }
        rng = np.random.default_rng(0)
        lo, hi = robot.spec.actuated_joint_limits.T
        q = rng.uniform(lo + 0.3 * (hi - lo), hi - 0.3 * (hi - lo), (4, robot.spec.num_actuated_joints))
        T_world_base = np.tile([-0.08, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0], (4, 1))
        T_world_base[:, :3] += rng.normal(0.0, 0.01, (4, 3))
        return contacts, q.astype(np.float32), T_world_base.astype(np.float32)

    def test_qp_matches_scipy(self, problem: tuple, device: str) -> None:
        contacts, q, T_world_base = problem
        task = GraspWrenchCost(**contacts, energy="qp", admm_iters=400)
        task.compute_weighted_residual(_var(contacts["robot"], q, T_world_base, device))
        buf = task._by_batch[len(q)]
        points, normals, forces = buf.points.numpy(), buf.normals.numpy(), buf.x.numpy()[..., :12]
        C, lo, hi = task._constraints()
        C = C[:, :12]
        for b in range(len(q)):
            G = np.zeros((6, 12))
            for c in range(4):
                n = normals[b, c]
                ref = np.array([0.0, 0.0, 1.0]) if abs(n[1]) > 0.99 else np.array([0.0, 1.0, 0.0])
                t1 = ref - ref @ n * n
                t1 /= np.linalg.norm(t1)
                for k, axis in enumerate([-n, t1, np.cross(n, t1)]):
                    G[:, 3 * c + k] = np.r_[axis, np.cross(points[b, c] / RADIUS, axis)]
            for j, w in enumerate(task._wrenches.numpy()):
                cost = lambda f: np.sum((G @ f - task.wrench_scale * w) ** 2) + task.pressure_reg * np.sum(f[0::3] ** 2)
                slack = lambda f: np.r_[(hi - C @ f)[hi < 1e8], (C @ f - lo)[lo > -1e8]]
                ref = minimize(cost, np.tile([0.3, 0.0, 0.0], 4), constraints=[{"type": "ineq", "fun": slack}])
                assert slack(forces[b, j]).min() > -2e-3
                assert cost(forces[b, j]) < ref.fun + 2e-3

    @pytest.mark.parametrize("capsule", [False, True])
    @pytest.mark.parametrize("energy", ["qp", "touch", "track"])
    def test_jacobian_matches_finite_differences(self, problem: tuple, device: str, energy: str, capsule: bool) -> None:
        contacts, q, T_world_base = problem
        robot = contacts["robot"]
        if capsule:  # its axis ends as candidates, on a nearly flat object: no ties between them
            contacts = {
                **contacts,
                "contact_candidates": np.array([[[0.0, 0.0, -0.02], [0.0, 0.0, 0.02]]] * 4),
                "warp_meshes": WarpScene(1, device).add("sphere", [1.0]),
            }
            T_world_base = T_world_base - np.array([1.0, 0, 0, 0, 0, 0, 0], np.float32)
        task = GraspWrenchCost(**contacts, gap=0.005, energy=energy)
        var = _var(robot, q, T_world_base, device)
        if energy == "track":
            task.capture_targets(var)
            var = _var(robot, q + 0.05, T_world_base, device)
        task.compute_weighted_residual(var)
        if energy == "qp":  # hold the forces (the envelope theorem), normal pressures only: tangents are a gauge
            task.admm_iters = 0
            buf = task._by_batch[len(q)]
            x = buf.x.numpy()
            x[..., 1::3] = x[..., 2::3] = 0.0
            wp.copy(buf.x, wp.array(x, dtype=wp.float32, device=device))
            task.compute_weighted_residual(var)
        analytic = task.compute_weighted_jacobian_analytic(var).numpy()
        state, eps = var.get(VarKey.ROBOT), 1e-3
        numeric = np.zeros_like(analytic)
        for col in range(state.tangent_dim):
            residuals = []
            for sign in (1.0, -1.0):
                velocity = np.zeros((len(q), state.tangent_dim), np.float32)
                velocity[:, col] = sign * eps
                moved = state.integrate(wp.array(velocity, dtype=wp.float32, device=device))
                moved.has_floating_base = True
                residuals.append(task.compute_weighted_residual(VarValues({VarKey.ROBOT: moved})).numpy())
            numeric[:, :, col] = (residuals[0] - residuals[1]) / (2 * eps)
        assert np.abs(analytic).max() > 1.0
        np.testing.assert_allclose(analytic, numeric, atol=2e-2 * np.abs(numeric).max(), rtol=0.0)
