from enum import Enum
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.opt.optimizer import Cost
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.sampler import (
    GaussianSampler,
    GaussianSamplerConfig,
    RobertsSampler,
    roberts_samples,
)
from robokit.opt.var_values import VarValues, VectorVar


class _Key(Enum):
    DATA = 0


class TestRobertsSampler:
    DEVICE = "cpu"

    def _fill(self, num_candidates=4, batch=2, scale=(0.5, 0.5), **kwargs):
        device = self.DEVICE
        sampler = RobertsSampler(
            num_candidates=num_candidates, scale=scale, device=device, var_key=VarKey.ROBOT, **kwargs
        )
        tangent = wp.zeros((batch * num_candidates, len(scale)), dtype=wp.float32, device=device)
        sampler.fill(tangent)
        return tangent.numpy()

    def test_shape_and_bounds(self):
        noise = self._fill()
        assert noise.shape == (8, 2)
        assert np.abs(noise).max() <= 0.25  # centered offsets in [-0.5, 0.5) times scale 0.5

    def test_every_instance_gets_the_same_seed_offsets(self):
        noise = self._fill(num_candidates=4, batch=3)
        np.testing.assert_array_equal(noise[0:4], noise[4:8])
        np.testing.assert_array_equal(noise[0:4], noise[8:12])

    def test_seed_shifts_the_sequence(self):
        assert not np.array_equal(self._fill(seed=0), self._fill(seed=7))

    def test_rejects_mismatched_tangent_dim(self):
        device = self.DEVICE
        sampler = RobertsSampler(num_candidates=2, scale=(1.0, 1.0), device=device, var_key=VarKey.ROBOT)
        with pytest.raises(ValueError, match="tangent_dim"):
            sampler.fill(wp.zeros((4, 3), dtype=wp.float32, device=device))

    def test_covers_more_evenly_than_random(self):
        """The point of a Roberts sequence: no cell of the unit square is left empty."""
        cells = lambda pts: len({(int(x * 8), int(y * 8)) for x, y in pts})
        roberts = cells(roberts_samples(64, 2))
        random = cells(np.random.default_rng(0).random((64, 2)))
        assert roberts > random


class TestGaussianSamplerManyDraws:
    """Draws past one block's shared memory (about 12k floats on sm_86) still move the center and refit std."""

    @pytest.mark.parametrize("weighting", ["softmax", "fitness_shaping"])
    def test_update_matches_numpy(self, weighting):
        device, n = ("cuda:0" if wp.is_cuda_available() else "cpu"), 20000
        sampler = GaussianSampler(
            n, 4, 1, weighting=weighting, gamma=0.5, temperature=0.5, device=device, var_key=VarKey.ROBOT
        )
        draws = sampler.sample(
            VarValues({VarKey.ROBOT: VectorVar(wp.zeros((1, 4), dtype=wp.float32, device=device))}), None
        )
        noise = sampler.noise.numpy().copy()
        cost = ((noise - 0.3) ** 2).sum(1).astype(np.float32)
        center = sampler.sample(draws, wp.array(cost, device=device)).get(VarKey.ROBOT).x.numpy()[0]  # draw zero
        if weighting == "softmax":
            w = np.exp((cost.min() - cost) / 0.5) / np.exp((cost.min() - cost) / 0.5).sum()
            np.testing.assert_allclose(sampler.std.numpy()[0], np.sqrt(0.5 * 0.1**2 + 0.5 * (w @ noise**2)), rtol=1e-4)
            np.testing.assert_allclose(center, w @ noise, rtol=1e-4, atol=1e-7)
        else:
            w = (cost.mean() - cost) / (cost.std(ddof=1) + 1e-6)
            np.testing.assert_allclose(
                center, 0.1 * (w @ noise) / (n * np.sqrt((w * w).mean()) * 0.01 + 1e-6), rtol=1e-4
            )


@wp.kernel
def _distance_cost_kernel(x: wp.array2d(dtype=wp.float32), cost: wp.array(dtype=wp.float32)):
    i = wp.tid()
    for j in range(x.shape[1]):
        cost[i] += (x[i, j] - 0.3) * (x[i, j] - 0.3)


class _DistanceCost(Cost):
    """A cost-only term: it adds each candidate's squared distance to 0.3 straight into the costs."""

    def compute_weighted_cost(self, var_values, *, out_cost):
        x = var_values.get(VarKey.ROBOT).x
        wp.launch(_distance_cost_kernel, dim=out_cost.shape[0], inputs=[x, out_cost], device=out_cost.device)


class TestGaussianSamplerOptions:
    """The options SimMPC turns on, all off by default: the elite rule, decay, draw bounds, and the plateau stop."""

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    def test_elite_rule_decay_and_bounds(self, device):
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        sampler = GaussianSampler(8, 2, 1, init_std=1.0, gamma=0, elite_ratio=0.25, mean_elites=True, noise_decay=0.5,
                                  device=device, var_key=VarKey.ROBOT)  # fmt: skip
        sampler.lower, sampler.upper = wp.full((1, 2), -0.5, device=device), wp.full((1, 2), 0.5, device=device)
        draws = sampler.sample(VarValues({VarKey.ROBOT: VectorVar(wp.zeros((1, 2), device=device))}), None)
        x = draws.get(VarKey.ROBOT).x.numpy().copy()
        assert np.abs(x).max() <= 0.5
        assert np.allclose(sampler.noise.numpy(), x)
        cost = (x**2).sum(1)
        center = sampler.sample(draws, wp.array(cost.astype(np.float32), device=device)).get(VarKey.ROBOT).x.numpy()[0]
        elite = np.argsort(cost, kind="stable")[:2]  # max(2, 0.25 * 8)
        temperature = cost[elite].std() + 1e-9
        assert sampler.temperatures.numpy()[0] == pytest.approx(temperature, rel=1e-5)
        np.testing.assert_array_equal(sampler.best_draws.get(VarKey.ROBOT).x.numpy()[0], x[elite[0]])
        weights = np.exp((cost[elite].min() - cost[elite]) / temperature)
        np.testing.assert_allclose(center, weights @ x[elite] / weights.sum(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(sampler.std.numpy(), 0.5)  # decayed before the refit, which gamma=0 skips

    @pytest.mark.parametrize("min_improvement", [0.0, 1e6])
    def test_cost_only_task_and_plateau_stop(self, min_improvement):
        """PopulationSolver's MPPI scores with a cost-only term; a plateau ends the solve after `patience` scores."""
        sampler = GaussianSamplerConfig(var_key=VarKey.ROBOT, num_draws=64, init_std=0.2, seed=1)
        config = PopulationSolverConfig(stages=[Stage(20)], samplers=[sampler], cuda_graph_mode="none", patience=3)
        config.min_improvement = min_improvement
        solver, scores = PopulationSolver([_DistanceCost()], config, "cpu"), []
        solver.setup(VarValues({VarKey.ROBOT: VectorVar(wp.zeros((2, 3), device="cpu"))}))
        sample = solver.samplers[0].sample
        solver.samplers[0].sample = lambda var, s: (scores.append(s is not None), sample(var, s))[1]
        best, cost = solver.solve(solver._pop)
        x = best.get(VarKey.ROBOT).x.numpy()
        np.testing.assert_allclose(cost.numpy(), ((x - 0.3) ** 2).sum(1), rtol=1e-5)
        assert sum(scores) == (3 if min_improvement else 20)
        assert min_improvement or np.abs(x - 0.3).max() < 0.05


class TestFusedGaussianSampler:
    """On CUDA, MPPI's move and draw run as two fused kernels: the same draws, centers and std as the unfused path."""

    @staticmethod
    def _rounds(
        make: Callable[[], Tuple[GaussianSampler, VarValues]], monkeypatch: pytest.MonkeyPatch, fused: bool
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if not fused:
            monkeypatch.setattr(GaussianSampler, "_fusable", lambda self, var: False)
        sampler, var = make()
        assert sampler._fusable(var) == fused
        out = []
        draws = sampler.sample(var, None)
        for _ in range(3):
            x = draws.get(VarKey.ROBOT).x.numpy()
            out.append((x.copy(), sampler.noise.numpy().copy()))
            cost = wp.array((((x - 0.3) ** 2).sum(1)).astype(np.float32), device="cuda:0")
            draws = sampler.sample(draws, cost)
            out.append((sampler.std.numpy().copy(), var.get(VarKey.ROBOT).x.numpy().copy()))
        monkeypatch.undo()
        return out

    @pytest.mark.parametrize("case", ["plain", "bounded_masked_wide", "colored"])
    def test_matches_unfused(self, case: str, monkeypatch: pytest.MonkeyPatch):
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        from robokit.helpers.motion_plan.mppi_trajectory_optimizer import ColoredGaussianSampler

        def make() -> Tuple[GaussianSampler, VarValues]:
            var = VarValues({VarKey.ROBOT: VectorVar(wp.full((2, 24), 0.1, device="cuda:0"))})
            kw = {
                "num_draws": 48,
                "tangent_dim": 24,
                "instances": 2,
                "init_std": 0.5,
                "gamma": 0.7,
                "seed": 3,
                "device": "cuda:0",
                "var_key": VarKey.ROBOT,
            }
            if case == "colored":
                knots = np.array([0, 3, 7], np.int32)
                sampler = ColoredGaussianSampler(8, 3, (0.5, 0.3, 0.2), knots, 20, **kw)
            elif case == "bounded_masked_wide":
                mask = wp.array(np.tile([1.0, 0.0, 1.0], 8).astype(np.float32), device="cuda:0")
                sampler = GaussianSampler(**kw, active_dof_mask=mask, wide_ratio=0.25, wide_scale=3.0)
                sampler.lower, sampler.upper = (
                    wp.full((2, 24), -0.4, device="cuda:0"),
                    wp.full((2, 24), 0.6, device="cuda:0"),
                )
            else:
                sampler = GaussianSampler(**kw)
            return sampler, var

        fused, plain = self._rounds(make, monkeypatch, True), self._rounds(make, monkeypatch, False)
        for a, b in zip(fused, plain):
            for x, y in zip(a, b):
                np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)

    def test_data_var_follows(self):
        # a zero-tangent data var beside the sampled one: each round's draws carry its data as it is now
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")

        class _Data(VectorVar):
            tangent_dim = 0  # (data: no tangent, moved by no step)

            def integrate(self, velocity: wp.array, out: Optional[VectorVar] = None, **_: Any) -> VectorVar:
                return self if out is None else out

            def gather(self, indices: wp.array, out: Optional[VectorVar] = None) -> VectorVar:
                return super().gather(indices, out) if out is not None else _Data(super().gather(indices).x)

        var = VarValues(
            {
                VarKey.ROBOT: VectorVar(wp.full((2, 24), 0.1, device="cuda:0")),
                _Key.DATA: _Data(wp.zeros((2, 3), device="cuda:0")),
            }
        )
        kw = {
            "num_draws": 48,
            "tangent_dim": 24,
            "instances": 2,
            "init_std": 0.5,
            "gamma": 0.7,
            "seed": 3,
            "device": "cuda:0",
            "var_key": VarKey.ROBOT,
        }
        sampler = GaussianSampler(**kw)
        assert sampler._fusable(var)
        draws = sampler.sample(var, None)
        for value in (1.0, 2.0):
            var.get(_Key.DATA).x.fill_(value)
            draws = sampler.sample(draws, wp.zeros(draws.batch_size, device="cuda:0"))
            np.testing.assert_array_equal(draws.get(_Key.DATA).x.numpy(), value)
