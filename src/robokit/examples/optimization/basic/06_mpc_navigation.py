# pyright: reportArgumentType=false, reportOperatorIssue=false, reportGeneralTypeIssues=false
"""Navigate a 2D double integrator around a circle with receding-horizon MPPI."""

from typing import Any, Callable, Optional, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from matplotlib.patches import Circle

from robokit.assets import RUNS_DIR
from robokit.costs.cost import VarKey
from robokit.opt import PopulationSolver, PopulationSolverConfig, Stage, VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.sampler import GaussianSampler, GaussianSamplerConfig


INITIAL = np.array([-2.0, -0.5, 0.0, 0.0], np.float32)
STD, LIMIT = 0.75, 1.0


@wp.func
def _step_func(x: wp.vec4, u: wp.vec2) -> wp.vec4:
    return wp.vec4(
        float(x[0]) + 0.1 * float(x[2]),
        float(x[1]) + 0.1 * float(x[3]),
        float(x[2]) + 0.1 * float(u[0]),
        float(x[3]) + 0.1 * float(u[1]),
    )


@wp.func
def _cost_func(x: wp.vec4) -> float:
    x0, x1, x2, x3 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    penetration = wp.max(0.75 - wp.sqrt(x0 * x0 + x1 * x1), 0.0)  # radius 0.6 plus clearance 0.15
    return 2.0 * ((x0 - 2.0) * (x0 - 2.0) + x1 * x1) + 0.2 * (x2 * x2 + x3 * x3) + 1000.0 * penetration * penetration


@wp.kernel
def _rollout_kernel(
    actions: wp.array2d(dtype=float), initial: wp.array(dtype=wp.vec4), row_offset: int, out: wp.array2d(dtype=float)
):
    row = wp.tid()
    x = wp.vec4(initial[0])
    cost = float(0.0)
    horizon = actions.shape[1] // 2
    for t in range(horizon):
        ux, uy = wp.clamp(actions[row, 2 * t], -1.0, 1.0), wp.clamp(actions[row, 2 * t + 1], -1.0, 1.0)
        x = _step_func(x, wp.vec2(ux, uy))
        cost += _cost_func(x) + 0.02 * (ux * ux + uy * uy)
    out[row, row_offset] = wp.sqrt(2.0 * (cost + 10.0 * _cost_func(x)) / float(horizon))


@wp.struct
class RolloutArgs:
    state: wp.array(dtype=wp.vec4)  # the measured state the draws roll out from


class RolloutCost(FusedCost):
    """A draw's rollout cost as a residual, sqrt(2 cost)."""

    residual_weight = None
    var_key = VarKey.ACTION

    def __init__(self, state: wp.array):
        self.state = state

    @property
    def residual_dim(self) -> int:
        return 1

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        *args: object,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        actions = cast(VectorVar, var_values.get(VarKey.ACTION)).x
        if out_residual is None:
            out_residual, row_offset = wp.empty((actions.shape[0], 1), device=actions.device), 0
        # a thread rolls one draw out step by step: small blocks spread the draws over more multiprocessors
        inputs = [actions, self.state, row_offset]
        wp.launch(_rollout_kernel, actions.shape[0], inputs, [out_residual], device=actions.device, block_dim=16)
        return out_residual

    def get_shared_memory(self, state: VectorVar, layout: FusedLayout) -> Tuple[int, int]:
        return layout.item_rows_memory(1)  # (its one row's)

    def fused_args(self, state: VectorVar, layout: FusedLayout) -> RolloutArgs:
        """The measured state."""
        args = RolloutArgs()
        args.state = self.state
        return args

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        """Fused: `_rollout_kernel`'s residual, the draw's one item (never a gradient)."""
        N, Zero = layout.num_entries, wp.types.vector(layout.columns, float)  # (Zero: no derivative's columns)
        stage, value = VectorVar.stage, VectorVar.value  # (value(k, j): the draw's action j, once staged)

        def setup(p: RolloutArgs, k: VectorVar.Fused) -> wp.vec4:  # the draw's actions readable, the measured state
            stage(k)
            return wp.vec4(p.state[0])

        def scan(p: RolloutArgs, k: VectorVar.Fused, x: wp.vec4, i: int, v: Any):  # the rollout, its residual kept
            y, cost = wp.vec4(x), float(0.0)
            for t in range(N // 2):
                ux = wp.clamp(value(k, 2 * t), -1.0, 1.0)
                uy = wp.clamp(value(k, 2 * t + 1), -1.0, 1.0)
                y = _step_func(y, wp.vec2(ux, uy))
                cost += _cost_func(y) + 0.02 * (ux * ux + uy * uy)
            r = wp.sqrt(2.0 * (cost + 10.0 * _cost_func(y)) / float(N // 2))
            return True, wp.vec4(r, 0.0, 0.0, 0.0), wp.vec4()

        def row(
            p: RolloutArgs, k: VectorVar.Fused, i: int, a: wp.vec4, b: wp.vec4, v: Any
        ):  # its residual, no derivative
            return a[0], Zero()

        return layout.item_rows(setup, scan, row, 1, RolloutArgs, static, local=True)


@wp.kernel
def _shift_kernel(
    actions: wp.array2d(dtype=float), limit: float, epoch: wp.array(dtype=wp.int32), first: wp.array(dtype=float)
):
    # the plan's first action out, the rest one step earlier (the last repeated), and fresh noise for the next tick
    j = wp.tid()
    nu = first.shape[0]
    first[j] = wp.clamp(actions[0, j], -limit, limit)
    steps = actions.shape[1] // nu
    for t in range(steps - 1):
        actions[0, t * nu + j] = wp.clamp(actions[0, (t + 1) * nu + j], -limit, limit)
    actions[0, (steps - 1) * nu + j] = wp.clamp(actions[0, (steps - 1) * nu + j], -limit, limit)
    if j == 0:
        epoch[0] = epoch[0] + 1


def main():
    device, seed, steps = "cuda", 0, 100
    state = INITIAL.copy()
    task = RolloutCost(wp.array(state[None], dtype=wp.vec4, device=device))
    actions = wp.zeros((1, 64 * 2), device=device)
    values = VarValues.from_var(VectorVar(actions), VarKey.ACTION)
    solver = PopulationSolver(
        [task],
        PopulationSolverConfig(
            stages=[Stage(4)],
            cuda_graph_mode="none",
            use_early_stopping=False,
            fused=True,
            samplers=[GaussianSamplerConfig(var_key=VarKey.ACTION, num_draws=512, init_std=STD, gamma=0.0, seed=seed)],
        ),
        device,
    )
    solver.setup(values)
    sampler = cast(GaussianSampler, solver.samplers[0])
    sampler.lower = wp.full(actions.shape, -LIMIT, device=device)
    sampler.upper = wp.full(actions.shape, LIMIT, device=device)
    solver.solve(values)
    actions.zero_()
    # one tick is one graph: the measured state in, the solve, the first action out and the shifted plan
    state_in = wp.array(state[None], dtype=wp.vec4, device="cpu", pinned=True)
    first = wp.zeros(2, device=device)
    u_out = wp.zeros(2, device="cpu", pinned=True)
    with wp.ScopedCapture(device=device) as capture:
        wp.copy(task.state, state_in)
        solver.solve(values)
        wp.launch(_shift_kernel, 2, [actions, LIMIT, sampler.epoch], [first], device=device)
        wp.copy(u_out, first)
    graph = capture.graph
    assert graph is not None
    actions.zero_()
    states, controls = [state.copy()], []
    for _ in range(steps):
        state_in.numpy()[0] = state
        wp.capture_launch(graph)
        wp.synchronize_device(device)
        u = u_out.numpy().copy()
        state = np.array(_step_func(wp.vec4(*state), wp.vec2(*u)), np.float32)
        states.append(state.copy())
        controls.append(u)
    states, controls = np.array(states), np.array(controls)
    error = np.linalg.norm(states[-1, :2] - [2.0, 0.0])
    clearance = np.linalg.norm(states[:, :2], axis=1).min() - 0.6
    assert error < 0.2
    assert clearance > 0.0
    assert np.max(np.abs(controls)) <= LIMIT
    print(f"navigation: goal_error={error:.4f} clearance={clearance:.4f} acceleration_max={np.abs(controls).max():.3f}")
    plt.switch_backend("Agg")
    fig, ax = plt.subplots()
    ax.add_patch(Circle((0, 0), 0.6, color="tab:red", alpha=0.5))
    (trajectory,) = ax.plot([], [], label="executed path")
    (robot,) = ax.plot([], [], "o")
    ax.scatter([-2.0, 2.0], [-0.5, 0.0], marker="x", label="start / goal")
    margin = 0.25
    ax.set(
        xlim=(states[:, 0].min() - margin, states[:, 0].max() + margin),
        ylim=(states[:, 1].min() - margin, states[:, 1].max() + margin),
        xlabel="x (m)",
        ylabel="y (m)",
        aspect="equal",
    )
    ax.legend()

    def update(frame: int) -> Tuple[Artist, ...]:
        trajectory.set_data(states[: frame + 1, 0], states[: frame + 1, 1])
        robot.set_data([states[frame, 0]], [states[frame, 1]])
        ax.set_title(f"t = {frame * 0.1:.1f} s")
        return trajectory, robot, ax.title

    path = RUNS_DIR / "06_mpc_navigation.webp"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    animation = FuncAnimation(fig, update, frames=len(states), interval=100)
    animation.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"saved=\n{path}")


if __name__ == "__main__":
    main()
