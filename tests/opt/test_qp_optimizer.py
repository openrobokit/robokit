# pyright: reportArgumentType=false
"""`solve_qp_func` against the KKT conditions, and `QPOptimizer` on hard rows, limits and hard collision terms."""

from enum import Enum
from typing import Tuple

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.geom import WarpScene
from robokit.opt import VarValues, VectorVar
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.optimizer import ResidualCost
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.qp.optimizer import QPOptimizer, QPOptimizerConfig, solve_qp_func
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7


f64 = wp.float64
DEVICE = "cuda" if wp.is_cuda_available() else "cpu"


def _solve_qp(
    H: np.ndarray, g: np.ndarray, C: np.ndarray, r: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> Tuple[np.ndarray, ...]:
    B, n = g.shape
    solve = solve_qp_func(n)

    def solve_qp(
        H: wp.array3d(dtype=f64),
        g: wp.array2d(dtype=f64),
        C: wp.array3d(dtype=float),
        r: wp.array2d(dtype=float),
        lower: wp.array2d(dtype=f64),
        upper: wp.array2d(dtype=f64),
        x: wp.array2d(dtype=f64),
        free: wp.array2d(dtype=int),
        active: wp.array2d(dtype=int),
        mats: wp.array4d(dtype=f64),
        vecs: wp.array3d(dtype=f64),
        status: wp.array(dtype=int),
    ):
        b = wp.tid()
        status[b] = solve(
            H[b], g[b], f64(0.0), C[b], r[b], C.shape[1], lower[b], upper[b], x[b], free[b], active[b], mats[b, 0],
            mats[b, 1], mats[b, 2], vecs[b],
        )  # fmt: skip

    kernel = wp.kernel(enable_backward=False, module="unique")(solve_qp)
    outputs = [
        wp.zeros((B, n), dtype=f64, device=DEVICE),
        wp.zeros((B, n), dtype=int, device=DEVICE),
        wp.zeros((B, n), dtype=int, device=DEVICE),
        wp.zeros((B, 3, n, n), dtype=f64, device=DEVICE),
        wp.zeros((B, 5, n), dtype=f64, device=DEVICE),
        wp.zeros(B, dtype=int, device=DEVICE),
    ]
    inputs = [wp.array(a, dtype=f64, device=DEVICE) for a in (H, g)]
    inputs += [wp.array(a, dtype=float, device=DEVICE) for a in (C, r)]
    inputs += [wp.array(a, dtype=f64, device=DEVICE) for a in (lower, upper)]
    wp.launch(kernel, B, inputs=inputs, outputs=outputs, device=DEVICE)
    x, free, active, _, vecs, status = (a.numpy() for a in outputs)
    return x, vecs[:, 0], active, free, status


class _Key(Enum):
    X = 0


class _LeastSquares(ResidualCost):
    """Each element's `A x - b`."""

    var_key = _Key.X

    def __init__(self, A: np.ndarray, b: np.ndarray):
        self.A, self.b = A.astype(np.float32), b.astype(np.float32)

    @property
    def residual_dim(self) -> int:
        return self.b.shape[1]

    def compute_weighted_residual(self, var_values: VarValues, *, out_residual: wp.array, row_offset: int = 0):
        r = out_residual.numpy()
        x = var_values.get(_Key.X).x.numpy()
        r[:, row_offset : row_offset + self.residual_dim] = np.einsum("ijk,ik->ij", self.A, x) - self.b
        out_residual.assign(r)

    def compute_weighted_jacobian(self, var_values: VarValues, *, out_jacobian: wp.array, row_offset: int = 0):
        J = out_jacobian.numpy()
        J[:, row_offset : row_offset + self.residual_dim] = self.A
        out_jacobian.assign(J)


class TestSolveQP:
    @pytest.mark.parametrize(("n", "num_rows"), [(8, 0), (8, 12), (16, 12)])
    def test_meets_kkt_conditions(self, n: int, num_rows: int):
        """On random problems, in registers (8) and arrays (16): feasible, stationary, multipliers >= 0, to 1e-8."""
        rng = np.random.default_rng(num_rows)
        B, m = 256, num_rows
        M = rng.normal(size=(B, n, n))
        H = M @ M.transpose(0, 2, 1) + 0.1 * np.eye(n)
        g = 3.0 * rng.normal(size=(B, n))
        C = rng.normal(size=(B, m, n)).astype(np.float32)
        r = -np.abs(rng.normal(size=(B, m))).astype(np.float32)  # x = 0 is feasible
        lower, upper = -rng.uniform(0.1, 1.0, (B, n)), rng.uniform(0.1, 1.0, (B, n))
        lower[:, ::3] = -1e30  # some unbounded
        x, u, active, free, status = _solve_qp(H, g, C, r, lower, upper)
        assert (status == 1).all()
        C64, r64 = C.astype(np.float64), r.astype(np.float64)
        assert (r64 + (C64 @ x[..., None])[..., 0] <= 1e-8).all()
        assert (x >= lower - 1e-12).all()
        assert (x <= upper + 1e-12).all()
        binds = 0
        for b in range(B):
            stationarity = H[b] @ x[b] + g[b]
            for a, j in enumerate(active[b]):
                if j < 0:
                    continue
                normal = -C64[b, j] if j < m else np.eye(n)[(j - m) % n] * (1.0 if j < m + n else -1.0)
                bound = r64[b, j] if j < m else lower[b, j - m] if j < m + n else -upper[b, j - m - n]
                assert u[b, a] >= -1e-12
                assert abs(normal @ x[b] - bound) <= 1e-8 * (1.0 + abs(bound))
                stationarity -= u[b, a] * normal
                binds += 1
            np.testing.assert_allclose(stationarity, 0.0, atol=1e-8 * (1.0 + np.abs(g[b]).max()))
            bound_rows = active[b][active[b] >= m] - m
            assert set(np.flatnonzero(free[b] == 0)) == set(bound_rows % n)
        assert binds > B  # the constraints bind, often

    def test_reports_infeasible_and_indefinite(self):
        """`x0 <= -1` with `x0 >= 1` is infeasible (-1); a negative definite Hessian is not solved (0)."""
        H = np.stack([np.eye(2), -np.eye(2)])
        C = np.array([[[1.0, 0.0], [-1.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], np.float32)
        r = np.array([[1.0, 1.0], [0.0, 0.0]], np.float32)
        lower, upper = np.full((2, 2), -1e30), np.full((2, 2), 1e30)
        status = _solve_qp(H, np.zeros((2, 2)), C, r, lower, upper)[4]
        assert status.tolist() == [-1, 0]


class TestQPOptimizer:
    def test_hard_row_and_limit(self):
        """Nearest to (2, 2) with `x0 + x1 <= 2` hard and `x1 <= 0.5` a limit: (1.5, 0.5); (1, 1) without the limit."""
        limits = wp.array([[-10.0, 10.0], [-10.0, 0.5]], dtype=float, device=DEVICE)
        solutions = []
        for bounds in (None, limits):
            x = VectorVar(wp.zeros((2, 2), dtype=float, device=DEVICE), limits=bounds)
            distance = _LeastSquares(np.tile(np.eye(2), (2, 1, 1)), np.full((2, 2), 2.0))
            under = _LeastSquares(np.ones((2, 1, 2)), np.full((2, 1), 2.0))
            under.hard = True
            config = QPOptimizerConfig(max_iter=20)
            optimizer = QPOptimizer([distance, under], config, device=DEVICE)
            solutions.append(optimizer.solve(VarValues({_Key.X: x}))[0].get(_Key.X).x.numpy())
        np.testing.assert_allclose(solutions[0], [[1.0, 1.0]] * 2, atol=1e-4)
        np.testing.assert_allclose(solutions[1], [[1.5, 0.5]] * 2, atol=1e-4)

    @pytest.mark.parametrize(
        ("start", "weights", "target", "row", "solution"),
        [
            ((1.0, 0.0), (1.0, 10.0), (3.0, 0.0), (1.0, 1.0), (3 / 101, -3 / 101)),  # off the limit it starts at
            ((0.0, 0.0), (1.0, 1.0), (3.0, 3.0), (-1.0, 1.0), (1.0, 1.0)),  # onto the limit, the row still met
        ],
    )
    def test_steps_at_a_limit(
        self,
        start: Tuple[float, float],
        weights: Tuple[float, float],
        target: Tuple[float, float],
        row: Tuple[float, float],
        solution: Tuple[float, float],
    ):
        """Nearest to `target` with `row @ x <= 0` hard and `x0 <= 1` a limit: the QP bounds the steps at the limit."""
        limits = wp.array([[-10.0, 1.0], [-10.0, 10.0]], dtype=float, device=DEVICE)
        x = VectorVar(wp.array([start], dtype=float, device=DEVICE), limits=limits)
        distance = _LeastSquares(np.diag(weights)[None], (np.array(weights) * target)[None])
        hard = _LeastSquares(np.array([[row]]), np.zeros((1, 1)))
        hard.hard = True
        config = QPOptimizerConfig(max_iter=3, lm_lambda=1e-6)  # a QP: a step or two
        optimizer = QPOptimizer([distance, hard], config, device=DEVICE)
        x = optimizer.solve(VarValues({_Key.X: x}))[0].get(_Key.X).x.numpy()
        np.testing.assert_allclose(x, [solution], atol=1e-4)

    @pytest.mark.parametrize("n", [8, 60])
    def test_nonnegative_least_squares(self, n: int):
        """`x >= 0` as a hard term, dense and banded (past 47 entries) steps: the KKT conditions hold."""
        rng = np.random.default_rng(n)
        B = 4
        A, b = rng.normal(size=(B, n + 10, n)), rng.normal(size=(B, n + 10))
        x = VectorVar(wp.zeros((B, n), dtype=float, device=DEVICE))
        nonnegative = _LeastSquares(-np.tile(np.eye(n), (B, 1, 1)), np.zeros((B, n)))  # -x <= 0
        nonnegative.hard = True
        optimizer = QPOptimizer([_LeastSquares(A, b), nonnegative], QPOptimizerConfig(max_iter=30), device=DEVICE)
        x = optimizer.solve(VarValues({_Key.X: x}))[0].get(_Key.X).x.numpy().astype(np.float64)
        gradient = np.einsum("bri,br->bi", A, np.einsum("bri,bi->br", A, x) - b)
        held = x < 1e-5
        assert (x >= -1e-6).all()
        assert held.any()
        assert (~held).any()
        np.testing.assert_allclose(np.where(held, 0.0, gradient), 0.0, atol=2e-3)  # stationary off the bound
        assert (np.where(held, gradient, 0.0) >= -2e-3).all()  # pushing out where held

    def test_population_scores_only_violation(self):
        """A `PopulationSolver` ranks by a hard term's violation alone: a row it meets costs nothing."""
        var = VarValues({_Key.X: VectorVar(wp.array([[0.5], [3.0]], dtype=float, device="cpu"))})
        soft = _LeastSquares(np.ones((2, 1, 1)), np.full((2, 1), 2.0))
        hard = _LeastSquares(-np.ones((2, 1, 1)), np.zeros((2, 1)))  # -x <= 0, met by both
        hard.hard = True
        config = PopulationSolverConfig(stages=[Stage(1, optimizer=QPOptimizerConfig())], cuda_graph_mode="none")
        cost = wp.zeros(2, dtype=float, device="cpu")
        residual = wp.zeros((2, 2), dtype=float, device="cpu")
        PopulationSolver([[soft, hard]], config, "cpu")._accumulate_cost(var, [soft, hard], residual, cost)
        np.testing.assert_allclose(cost.numpy(), [1.125, 0.5])  # the soft cost alone

    def test_lm_rejects_hard_terms(self):
        """Only `QPOptimizer` takes hard terms."""
        term = SceneCollisionCost(penalty="plain")
        term.hard = True
        with pytest.raises(ValueError, match="hard"):
            LMOptimizer([term], LMOptimizerConfig())

    def test_hard_collision_keeps_the_margin(self, panda_robot_with_collision: Robot):
        """A target inside a sphere: a soft term lets the hand in, a hard one keeps it out and reaches as near as LM."""
        robot = panda_robot_with_collision
        identity = wp.from_numpy(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=DEVICE)
        scene = WarpScene(1, DEVICE).add("sphere", [0.1], poses=identity)
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = (0.5, 0.0, 0.45)
        scene.update(0, poses=wp.from_numpy(pose[None], dtype=wp.mat44, device=DEVICE))
        target = wp.from_numpy(np.array([[[0.5, 0.0, 0.45, 0.0, 1.0, 0.0, 0.0]]], np.float32), dtype=wp_vec7)
        frame = robot.link_names.index("panda_hand")
        penetration, miss = [], []
        lm, qp = LMOptimizerConfig(lm_lambda=1.0, max_iter=100), QPOptimizerConfig(lm_lambda=1.0, max_iter=100)
        for Optimizer, config, weight in ((LMOptimizer, lm, 1.0), (QPOptimizer, qp, 1.0), (LMOptimizer, lm, 1e3)):
            reach = FrameCost(robot=robot, frame_index=frame, T_world_target=target.to(DEVICE), orientation_weight=0.2)
            collision = SceneCollisionCost(robot, scene=scene, weight=weight, margin=0.02, penalty="plain")
            collision.hard = Optimizer is QPOptimizer
            q = robot.spec.midrange_q[None].astype(np.float32)
            state = robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=DEVICE))
            var = Optimizer([reach, collision], config, device=DEVICE).solve(VarValues({VarKey.ROBOT: state}))[0]
            for term, out in ((collision, penetration), (reach, miss)):
                residual = wp.zeros((1, term.residual_dim), dtype=float, device=DEVICE)
                term.precompute(var)
                term.compute_weighted_residual(var, out_residual=residual)
                out.append(residual.numpy().max() / weight if term is collision else np.linalg.norm(residual.numpy()))
        assert penetration[0] > 1e-3  # soft: a sphere deep in the margin
        assert penetration[1] <= 1e-4  # hard: none in it
        assert miss[1] <= 1.05 * miss[2]  # as near the target as a stiff soft term gets
