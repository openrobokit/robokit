# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportMissingImports=false
"""Swap five solvers on one Rosenbrock problem."""

from enum import Enum
from typing import Callable, Optional, cast

import warp as wp

from robokit.opt import PopulationSolver, PopulationSolverConfig, Stage, VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout, entry
from robokit.opt.gd.optimizer import AnnealedGDConfig, AnnealedGDOptimizer
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.sampler import GaussianSamplerConfig


class Key(Enum):
    X = 0


@wp.kernel
def residual_kernel(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array2d(dtype=wp.float32)):
    i = wp.tid()
    out[i, row] = 1.0 - x[i, 0]
    out[i, row + 1] = 10.0 * (x[i, 1] - x[i, 0] * x[i, 0])


@wp.kernel
def jacobian_kernel(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array3d(dtype=wp.float32)):
    i = wp.tid()
    out[i, row, 0] = -1.0
    out[i, row + 1, 0] = -20.0 * x[i, 0]
    out[i, row + 1, 1] = 10.0


@wp.struct
class RosenbrockArgs:  # (no data)
    pass


class RosenbrockCost(FusedCost):
    residual_weight = None
    var_key = Key.X

    @property
    def residual_dim(self) -> int:
        return 2

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        x = cast(VectorVar, var_values.get(self.var_key)).x
        if out_residual is None:
            out_residual = wp.empty((var_values.batch_size, 2), dtype=wp.float32, device=x.device)
        wp.launch(residual_kernel, var_values.batch_size, inputs=[x, row_offset], outputs=[out_residual])
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        x = cast(VectorVar, var_values.get(self.var_key)).x
        if out_jacobian is None:
            out_jacobian = wp.zeros((var_values.batch_size, 2, 2), dtype=wp.float32, device=x.device)
        wp.launch(jacobian_kernel, var_values.batch_size, inputs=[x, row_offset], outputs=[out_jacobian])
        return out_jacobian

    def fused_args(self, state: VectorVar, layout: FusedLayout) -> RosenbrockArgs:
        return RosenbrockArgs()

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        """Fused (an entry a thread): both residuals on every thread, each differentiated along this thread's entry."""
        add = layout.add()

        def residuals(args: RosenbrockArgs, x: VectorVar.Fused, sums: layout.Sums) -> layout.Sums:
            x0, d0 = entry(x, 0)  # x0, its derivative along this thread's entry
            x1, d1 = entry(x, 1)
            sums = add(sums, x, 1.0 - x0, -d0)  # residual, its derivative
            return add(sums, x, 10.0 * (x1 - x0 * x0), 10.0 * (d1 - 2.0 * x0 * d0))  # chain rule

        return residuals


def solve(name: str, iterations: int) -> float:
    task = RosenbrockCost()
    values = VarValues.from_var(VectorVar(wp.array([[-1.2, 1.0]], dtype=wp.float32, device="cuda")), Key.X)
    device = wp.get_device("cuda")
    if name == "Annealed GD":
        config = AnnealedGDConfig(max_iter=iterations, learning_rate=0.01, starting_temperature=0.5, seed=0, fused=True)
        solver = AnnealedGDOptimizer([task], config, device)
    elif name == "L-BFGS":
        solver = LBFGSOptimizerConfig(max_iter=iterations, fused=True).build([task], device)
    elif name == "LM":
        solver = LMOptimizerConfig(max_iter=iterations, early_stopping_interval=0, fused=True).build([task], device)
    elif name in (
        "MPPI",
        "ES",
    ):  # sampling alone: each round draws 512 candidates around each and moves it by their scores
        sampler = GaussianSamplerConfig(
            var_key=Key.X,
            num_draws=512,
            weighting="softmax" if name == "MPPI" else "fitness_shaping",
            init_std=0.5,
            min_std=0.01 if name == "MPPI" else 0.5,
            temperature=0.1,
            learning_rate=0.1,
            sample_mode="best",
        )
        solver = PopulationSolver(
            [[task]],
            PopulationSolverConfig(stages=[Stage(iterations)], cuda_graph_mode="none", samplers=[sampler]),
            device,
        )
    else:
        raise ValueError(name)
    _, costs = solver.solve(values)
    cost = 2.0 * costs.numpy()[0]
    assert cost < 0.03, f"{name} final cost {cost:.3g}"  # 24.2 at the start
    return cost


def main():
    for name in ("L-BFGS", "LM", "MPPI", "ES"):
        print(f"{name}: final cost={solve(name, 32):.3e}")
    # annealing trades iterations for the ability to escape local minima, so it gets a longer budget
    print(f"Annealed GD: final cost={solve('Annealed GD', 5000):.3e}")


if __name__ == "__main__":
    main()
