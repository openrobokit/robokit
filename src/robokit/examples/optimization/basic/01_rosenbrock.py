# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportMissingImports=false
"""Write a residual term from scratch and solve Rosenbrock with LM."""

from enum import Enum
from typing import Callable, Optional, cast

import matplotlib.pyplot as plt
import numpy as np
import warp as wp

from robokit.assets import RUNS_DIR
from robokit.opt import VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout, entry
from robokit.opt.lm.optimizer import LMOptimizerConfig


class Key(Enum):
    X = 0


plt.switch_backend("Agg")


@wp.kernel
def rosenbrock_residual_kernel(
    x: wp.array2d(dtype=wp.float32),
    row_offset: int,
    out: wp.array2d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    out[batch_idx, row_offset] = 1.0 - x[batch_idx, 0]
    out[batch_idx, row_offset + 1] = 10.0 * (x[batch_idx, 1] - x[batch_idx, 0] * x[batch_idx, 0])


@wp.kernel
def rosenbrock_jacobian_kernel(
    x: wp.array2d(dtype=wp.float32),
    row_offset: int,
    out: wp.array3d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    out[batch_idx, row_offset, 0] = -1.0
    out[batch_idx, row_offset + 1, 0] = -20.0 * x[batch_idx, 0]
    out[batch_idx, row_offset + 1, 1] = 10.0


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
        self,
        var_values: VarValues,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        x = cast(VectorVar, var_values.get(self.var_key)).x
        if out_residual is None:
            out_residual = wp.empty((var_values.batch_size, 2), dtype=wp.float32, device=x.device)
        wp.launch(rosenbrock_residual_kernel, var_values.batch_size, inputs=[x, row_offset], outputs=[out_residual])
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        x = cast(VectorVar, var_values.get(self.var_key)).x
        if out_jacobian is None:
            out_jacobian = wp.zeros((var_values.batch_size, 2, 2), dtype=wp.float32, device=x.device)
        wp.launch(rosenbrock_jacobian_kernel, var_values.batch_size, inputs=[x, row_offset], outputs=[out_jacobian])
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


def main():
    start = np.array([[-1.2, 1.0]], dtype=np.float32)
    values = VarValues.from_var(VectorVar(wp.array(start, dtype=wp.float32, device="cuda")), Key.X)
    solver = LMOptimizerConfig(max_iter=30, early_stopping_interval=0, fused=True).build(
        [RosenbrockCost()], wp.get_device("cuda")
    )
    path = []

    def record_path(_: int, values: VarValues, __: wp.array):
        path.append(cast(VectorVar, values.get(Key.X)).x.numpy()[0].copy())

    solver.solve(values, iteration_callback=record_path)
    path = np.asarray(path)
    final_cost = (1.0 - path[-1, 0]) ** 2 + 100.0 * (path[-1, 1] - path[-1, 0] ** 2) ** 2
    print(f"solution={path[-1].tolist()} cost={final_cost:.3e}")
    assert final_cost < 1e-8, f"final cost {final_cost:.3g}"  # 24.2 at the start

    grid_x = np.linspace(-2.0, 2.0, 300)
    grid_y = np.linspace(-1.0, 3.0, 300)
    X, Y = np.meshgrid(grid_x, grid_y)
    Z = (1.0 - X) ** 2 + 100.0 * (Y - X**2) ** 2
    plt.contour(X, Y, Z, levels=np.logspace(-1, 3, 20), norm="log", cmap="viridis")
    plt.plot(path[:, 0], path[:, 1], "o-", color="tab:red", markersize=3, label="LM")
    plt.scatter(
        [1.0],
        [1.0],
        marker="*",
        s=300,
        color="gold",
        edgecolor="black",
        linewidth=1.5,
        zorder=10,
        label="minimum (1, 1)",
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    out_path = RUNS_DIR / "01_rosenbrock.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()
