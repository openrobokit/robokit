"""The population solver's update engine is chosen by config, not by subclassing."""

import gc
import weakref
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description
from test_iteration_callback import Key, QuadraticCost

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.opt.gd.optimizer import GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import _TILE_SELECT, PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.sampler import GaussianSamplerConfig, RobertsSamplerConfig
from robokit.opt.var_values import VarValues, VectorVar
from robokit.robo.robot import Robot


class TestPopulationSolver:
    def _solver(self, **config_kwargs) -> PopulationSolver:
        robot = Robot.load(load_robot_description("panda_description"))
        q = wp.from_numpy(np.zeros((4, robot.num_actuated_joints), dtype=np.float32), dtype=wp.float32, device="cpu")
        solver = PopulationSolver(
            terms=[[ConfigurationCost(robot, weight=1.0)]],
            config=PopulationSolverConfig(stages=[Stage(1, 2, **config_kwargs)]),
            device="cpu",
        )
        solver.setup(VarValues({VarKey.ROBOT: robot.state(q=q)}))
        return solver

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "optimizer",
        [
            LMOptimizerConfig(),
            LBFGSOptimizerConfig(),
            LBFGSOptimizerConfig(gradient_mode="autodiff"),
            GDOptimizerConfig(),
            GDOptimizerConfig(gradient_mode="autodiff"),
        ],
        ids=["lm", "lbfgs", "lbfgs-autodiff", "gd", "gd-autodiff"],
    )
    def test_solved_optimizer_frees_without_gc(self, optimizer):
        """Avoid optimizer cycles that defer scene freeing to GC, which may destroy SDF volumes during CUDA capture."""
        robot = Robot.load(load_robot_description("ur10_description"))
        q = wp.from_numpy(np.zeros((4, robot.num_actuated_joints), dtype=np.float32), dtype=wp.float32, device="cpu")

        def solve() -> weakref.ref:
            solver = PopulationSolver(
                [[ConfigurationCost(robot, weight=1.0)]],
                PopulationSolverConfig(stages=[Stage(2, optimizer=optimizer)]),
                device="cpu",
            )
            solver.solve(VarValues({VarKey.ROBOT: robot.state(q=q)}))
            return weakref.ref(solver._optimizers[0])

        solve()  # build the cached kernels first; Warp 1.15+ leaves that one-time build in a GC cycle
        gc.collect()
        gc.disable()
        freed = solve()() is None
        gc.enable()
        assert freed, "the optimizer outlived its solver: only a GC pass can free it"

    @pytest.mark.regression("#507")
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_tile_select_ranks_nan_last(self, device: str):
        """NaN and inf costs rank last, inside the instance: sorted among the sort's padding, they gave garbage rows."""
        if not _TILE_SELECT or (device == "cuda:0" and not wp.is_cuda_available()):
            pytest.skip("tile select on this device required")
        for width, keep in ((8, 1), (64, 4)):
            costs = np.random.default_rng(0).random((3, width)).astype(np.float32)
            costs[0], costs[1, ::3], costs[1, 1::3] = np.nan, np.nan, np.inf  # all NaN; NaN, inf and finite; finite
            out = wp.empty((3, keep), dtype=wp.int32, device=device)
            kernel = PopulationSolver._build_select_best_k_kernel(width, keep)
            inputs = [wp.array(costs.ravel(), dtype=wp.float32, device=device), out]
            wp.launch_tiled(kernel, dim=[3], inputs=inputs, block_dim=32 * ((width + 31) // 32), device=device)
            rows = out.numpy() - width * np.arange(3)[:, None]  # each instance's own candidates
            assert ((rows >= 0) & (rows < width)).all()
            for b in (1, 2):
                finite = np.flatnonzero(np.isfinite(costs[b]))
                expected = finite[np.argsort(costs[b, finite])][:keep]  # enough finite costs to fill `keep`
                assert sorted(rows[b].tolist()) == sorted(expected.tolist())

    @pytest.mark.parametrize("mode", ["iter", "full"])
    def test_outer_capture_replays_updates(self, mode: str):
        if not wp.is_cuda_available():
            pytest.skip("CUDA required")
        torch = pytest.importorskip("torch")
        solver = PopulationSolver(
            [QuadraticCost()],
            PopulationSolverConfig(
                stages=[Stage(1, 1, GDOptimizerConfig(learning_rate=0.5, early_stopping_interval=1))],
                cuda_graph_mode=mode,
                use_early_stopping=True,
            ),
            "cuda:0",
        )
        solver.solve(VarValues({Key.X: VectorVar(wp.array([[2.0, 0.0]], dtype=wp.float32, device="cuda:0"))}))
        var = VarValues({Key.X: VectorVar(wp.array([[8.0, 0.0]], dtype=wp.float32, device="cuda:0"))})
        with wp.ScopedCapture(device="cuda:0") as capture:
            result, _ = solver.solve(var)
        for value in (4.0, 2.0):
            wp.capture_launch(capture.graph)
            torch.testing.assert_close(wp.to_torch(result.get(Key.X).x), torch.tensor([[value, 0.0]], device="cuda:0"))


class TestSampledPopulations:
    """What the solver returns and scores when samplers change the population (from a review's reproductions)."""

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_composite_threshold_scoring(self, device: str):
        from robokit.costs.composite_cost import CompositeCost

        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA required")
        values = np.array([[0, 1], [0.6, 0], [0.5, 2], [0, -1], [np.nan, 0], [-0.5, -2]], np.float32)
        var = VarValues({Key.X: VectorVar(wp.array(values, dtype=wp.float32, device=device))})
        tasks = [QuadraticCost(), QuadraticCost()]
        plain = CompositeCost(tasks)
        out = wp.array(np.full((6, 6), 17.0, np.float32), dtype=wp.float32, device=device)
        plain.compute_weighted_residual(var, out_residual=out, row_offset=1)
        np.testing.assert_array_equal(out.numpy()[:, 1:5], np.tile(values, (1, 2)))
        np.testing.assert_array_equal(out.numpy()[:, [0, 5]], np.full((6, 2), 17.0))

        ranked = CompositeCost(tasks, thresholds=[[0.5, 2.0], None], num_candidates=3)
        ranked.compute_weighted_residual(var, out_residual=out, row_offset=2)
        np.testing.assert_allclose(out.numpy()[:, 2], [1, np.inf, np.sqrt(4.25), 1, np.inf, np.sqrt(4.25)])
        np.testing.assert_array_equal(ranked.valid_count.numpy(), [2, 2])
        # a sequence repeats over a child's rows: both copies of (x0, x1) must stay within (0.5, 2.0)
        repeated = CompositeCost([CompositeCost(tasks), QuadraticCost()], thresholds=[[0.5, 2.0], None])
        repeated.compute_weighted_residual(var, out_residual=out, row_offset=2)
        np.testing.assert_allclose(out.numpy()[:, 2], [1, np.inf, np.sqrt(4.25), 1, np.inf, np.sqrt(4.25)])
        scores = wp.zeros((6, 1), dtype=wp.float32, device=device)
        if device.startswith("cuda"):
            with wp.ScopedCapture(device=device) as capture:
                ranked.compute_weighted_residual(var, out_residual=scores)
        wp.copy(var.get(Key.X).x, wp.array(np.full((6, 2), 3.0, np.float32), dtype=wp.float32, device=device))
        if device.startswith("cuda"):
            assert capture.graph is not None
            wp.capture_launch(capture.graph)
        else:
            ranked.compute_weighted_residual(var, out_residual=scores)
        assert np.isinf(scores.numpy()).all()
        np.testing.assert_array_equal(ranked.valid_count.numpy(), [0, 0])
        with pytest.raises(ValueError, match="selection"):
            ranked.precompute(var, need_gradient=True)
        with pytest.raises(ValueError, match="entry per term"):
            CompositeCost(tasks, thresholds=[0.0])
        with pytest.raises(ValueError, match="nonnegative"):
            CompositeCost(tasks, thresholds=[-1, None]).compute_weighted_residual(var)

    def _x(self, value: float = 2.0) -> VarValues:
        return VarValues({Key.X: VectorVar(wp.array([[value, 0.0]], dtype=wp.float32, device="cpu"))})

    def _solve(self, var: VarValues, terms=None, score_terms=None, **config) -> tuple:
        config.setdefault("cuda_graph_mode", "none")
        config.setdefault("use_early_stopping", False)
        solver = PopulationSolver([terms or QuadraticCost()], PopulationSolverConfig(**config), "cpu", score_terms)
        return solver.solve(var)

    def test_sampling_alone_scores_at_the_draws_width(self):
        # the fused GD scoring a sampling-only population is built for the drawn population it scores
        if not wp.is_cuda_available():
            pytest.skip("CUDA required")
        from robokit.assets.robots.arms import ur5e

        robot, widths = Robot.load(str(ur5e.URDF_PATH)), []

        class SpiedCost(ConfigurationCost):
            def compute_weighted_residual_and_jacobian_func(
                self, state: Any, layout: Dict[str, Any]
            ) -> Optional[Tuple[Any, Any]]:
                widths.append(state.batch_size)
                return super().compute_weighted_residual_and_jacobian_func(state, layout)

        sampler = GaussianSamplerConfig(var_key=VarKey.ROBOT, num_draws=8)
        config = PopulationSolverConfig(stages=[Stage(1)], samplers=[sampler], cuda_graph_mode="none", fused=True)
        solver = PopulationSolver([[SpiedCost(robot, weight=1.0)]], config, "cuda:0")
        q = wp.zeros((2, robot.num_actuated_joints), dtype=wp.float32, device="cuda:0")
        solver.setup(VarValues({VarKey.ROBOT: robot.state(q=q)}))
        assert solver._scorers[0] is not None
        assert solver._scorers[0].fused
        assert widths
        assert set(widths) == {16}

    def test_best_mode_lands_on_the_optimized_draw(self):
        sampler = GaussianSamplerConfig(sample_mode="best", var_key=Key.X, num_draws=8)
        result, costs = self._solve(
            self._x(), stages=[Stage(1, optimizer=GDOptimizerConfig(learning_rate=1.0))], samplers=[sampler]
        )
        np.testing.assert_allclose(result.get(Key.X).x.numpy(), 0.0, atol=1e-6)  # one GD step solves the quadratic
        np.testing.assert_allclose(costs.numpy(), 0.0, atol=1e-6)

    def test_sampling_with_zero_iterations_still_samples(self):
        result, _ = self._solve(
            self._x(), stages=[Stage(0), Stage(0)], samplers=[RobertsSamplerConfig(var_key=Key.X, scale=[2.0, 0.0])]
        )
        np.testing.assert_allclose(result.get(Key.X).x.numpy(), [[1.0, 0.0]])

    def test_a_sample_restarts_the_optimizer(self):
        result, _ = self._solve(
            self._x(),
            stages=[Stage(1, optimizer=GDOptimizerConfig(learning_rate=1.0)), Stage(1, sample_every=1)],
            samplers=[RobertsSamplerConfig(var_key=Key.X, scale=[2.0, 0.0])],
        )
        np.testing.assert_allclose(result.get(Key.X).x.numpy(), 0.0, atol=1e-6)

    def test_rejects_two_drawing_samplers(self):
        with pytest.raises(ValueError, match="one sampler"):
            PopulationSolverConfig(
                samplers=[
                    GaussianSamplerConfig(var_key=Key.X, num_draws=8),
                    GaussianSamplerConfig(var_key=Key.Y, num_draws=8),
                ]
            )


class TestPopulationConfigOwnership:
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_shared_config_has_independent_samplers_and_releases_buffers(self, device: str):
        import gc
        import weakref

        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("CUDA required")
        config = PopulationSolverConfig(
            stages=[Stage(3)],
            cuda_graph_mode="full",
            use_early_stopping=False,
            samplers=[GaussianSamplerConfig(var_key=Key.X, num_draws=8, seed=7)],
        )
        settings = asdict(config)
        mask = wp.array([1.0, 0.0], dtype=wp.float32, device=device)
        first = PopulationSolver([QuadraticCost()], config, device, active_dof_mask=mask)
        second = PopulationSolver([QuadraticCost()], config, device, active_dof_mask=mask)
        values = VarValues({Key.X: VectorVar(wp.array([[2.0, 1.0]], dtype=wp.float32, device=device))})
        first_result = first.solve(values.clone())[0].get(Key.X).x.numpy().copy()
        second_result = second.solve(values.clone())[0].get(Key.X).x.numpy().copy()
        np.testing.assert_array_equal(first_result, second_result)
        assert first_result[0, 1] == 1.0
        assert first.samplers[0] is not second.samplers[0]
        assert first.samplers[0].std.ptr != second.samplers[0].std.ptr
        first.samplers[0].std_reset.fill_(0.0)
        assert np.all(second.samplers[0].std_reset.numpy() > 0.0)
        assert asdict(config) == settings
        refs = [weakref.ref(first), weakref.ref(first.samplers[0]), weakref.ref(first.samplers[0].std)]
        del first
        gc.collect()
        wp.synchronize_device(device)
        assert all(ref() is None for ref in refs)
        np.testing.assert_array_equal(second.solve(values.clone())[0].get(Key.X).x.numpy(), second_result)

    def test_rejects_runtime_samplers_and_nested_annealing(self):
        from robokit.opt.gd.optimizer import AnnealedGDConfig
        from robokit.opt.sampler import RobertsSampler

        with pytest.raises(TypeError, match="SamplerConfig"):
            PopulationSolverConfig(samplers=[RobertsSampler(1, [0.1], var_key=VarKey.ROBOT)])
        var = VarValues({Key.X: VectorVar(wp.array([[2.0, 0.0]], dtype=wp.float32, device="cpu"))})
        solver = PopulationSolver(
            [QuadraticCost()], PopulationSolverConfig(stages=[Stage(10, optimizer=AnnealedGDConfig())]), "cpu"
        )
        with pytest.raises(ValueError, match="AnnealedGDConfig"):
            solver.setup(var)


class TestGraphsRecordAnew:
    """Its graphs record anew when what they bake in changes: a term's arrays, its population's settings."""

    def _solve(self, fused: bool, mode: str, iters: int, lm_lambda: float, q: float, batch: int) -> Tuple[Any, ...]:
        if not wp.is_cuda_available():
            pytest.skip("CUDA required")
        robot = Robot.load(load_robot_description("panda_description"))
        term = ConfigurationCost(robot, rest_q=np.zeros(robot.num_actuated_joints, np.float32))
        stage = Stage(iters, 1, LMOptimizerConfig(lm_lambda=lm_lambda))
        solver = PopulationSolver([term], PopulationSolverConfig([stage], cuda_graph_mode=mode, fused=fused), "cuda:0")
        st = robot.state(wp.array(np.full((batch, robot.num_actuated_joints), q, np.float32), device="cuda:0"))
        var = VarValues({VarKey.ROBOT: st})
        solver.solve(var)
        assert (solver._full_graph is not None) == (mode == "full")
        assert solver._optimizers[0].fused == fused
        return term, st, solver, var

    @pytest.mark.parametrize("mode", ["iter", "full"])
    @pytest.mark.parametrize("fused", [False, True])
    def test_replaced_target(self, fused: bool, mode: str):
        # recorded on one rest row both problems share, then two rows (a new array): the replay reads them
        term, st, solver, var = self._solve(fused, mode, 3, 1e-4, 0.0, 2)
        rows = np.repeat([[0.3], [-0.3]], st.q.shape[1], 1).astype(np.float32)
        term.set_target(wp.array(rows, dtype=wp.float32, device="cuda:0"))
        st.q.zero_()
        var.invalidate()
        solver.solve(var)
        np.testing.assert_allclose(st.q.numpy(), rows, atol=1e-3)

    @pytest.mark.parametrize("fused", [False, True])
    def test_epilogue_once(self, fused: bool):
        # an epilogue its LM config's build installs runs once a step taken, whole solve captured or not (warmup: none)
        from tests.opt.test_fused import _count, _Marks

        if not wp.is_cuda_available():
            pytest.skip("CUDA required")
        robot = Robot.load(load_robot_description("panda_description"))
        n, marks, out = robot.num_actuated_joints, _Marks(), []
        marks.marks = wp.zeros(2, device="cuda:0")

        class Counting(LMOptimizerConfig):
            def build(self, terms: Any, device: Any, active_dof_mask: Optional[wp.array] = None) -> Any:
                lm = super().build(terms, device, active_dof_mask)
                lm.epilogue = (_count, marks)
                return lm

        for mode in ("none", "full"):
            term = ConfigurationCost(robot, rest_q=np.zeros(n, np.float32))
            stage = Stage(3, 1, Counting(lm_lambda=1.0, early_stopping_interval=0))
            config = PopulationSolverConfig([stage], cuda_graph_mode=mode, fused=fused, use_early_stopping=False)
            solver = PopulationSolver([term], config, "cuda:0")
            st = robot.state(wp.array(np.full((2, n), 0.5, np.float32), device="cuda:0"))
            var = VarValues({VarKey.ROBOT: st})
            for _ in range(2):  # (recorded, then replayed)
                st.q.fill_(0.5)
                var.invalidate()
                marks.marks.zero_()
                solver.solve(var)
                out.append(marks.marks.numpy())
            assert (solver._full_graph is not None) == (mode == "full")
            assert solver._optimizers[0].fused == fused
        np.testing.assert_array_equal(out[0], 3.0)
        for m in out[1:]:
            np.testing.assert_array_equal(m, out[0])

    @pytest.mark.parametrize("fused", [False, True])
    def test_new_settings(self, fused: bool):
        # one LM step on r = q from 1 with damping 1 halves q; then capped at .01 a joint, the full graph steps .01
        _, st, solver, var = self._solve(fused, "full", 1, 1.0, 1.0, 1)
        np.testing.assert_allclose(st.q.numpy(), 0.5, atol=1e-5)
        st.q.fill_(1.0)
        st.max_joint_step = 0.01
        var.invalidate()
        solver.solve(var)
        np.testing.assert_allclose(st.q.numpy(), 0.99, atol=1e-5)
