# pyright: reportArgumentType=false, reportOperatorIssue=false, reportGeneralTypeIssues=false
"""Pendulum swing-up with MPPI: optimize torques, execute one step, shift, repeat."""

from typing import Any, Callable, Optional, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.artist import Artist

from robokit.assets import RUNS_DIR
from robokit.costs.cost import VarKey
from robokit.opt import PopulationSolver, PopulationSolverConfig, Stage, VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.sampler import GaussianSampler, GaussianSamplerConfig


wp.set_module_options({"fast_math": True})  # the rollout's sines and cosines in hardware: a draw rolls out serially
INITIAL = np.array([np.pi, 0.0], np.float32)
STD, LIMIT = 1.5, 2.0


@wp.func
def _step_func(x: wp.vec2, u: wp.vec2) -> wp.vec2:
    # Angle zero is upright; unit mass/length, gravity 10, semi-implicit Euler.
    angle, velocity = float(x[0]), float(x[1])
    velocity = wp.clamp(velocity + 0.05 * (15.0 * wp.sin(angle) + 3.0 * float(u[0])), -8.0, 8.0)
    return wp.vec2(angle + 0.05 * velocity, velocity)


@wp.func
def _cost_func(x: wp.vec2) -> float:
    return 10.0 * (1.0 - wp.cos(float(x[0]))) + 0.1 * float(x[1]) * float(x[1])


@wp.kernel
def _rollout_kernel(
    actions: wp.array2d(dtype=float), initial: wp.array(dtype=wp.vec2), row_offset: int, out: wp.array2d(dtype=float)
):
    row = wp.tid()
    x = wp.vec2(initial[0])
    cost = float(0.0)
    for t in range(actions.shape[1]):
        u = wp.clamp(actions[row, t], -2.0, 2.0)
        x = _step_func(x, wp.vec2(u, 0.0))
        cost += _cost_func(x) + 0.02 * u * u
    out[row, row_offset] = wp.sqrt(2.0 * (cost + 10.0 * _cost_func(x)) / float(actions.shape[1]))


@wp.struct
class RolloutArgs:
    state: wp.array(dtype=wp.vec2)  # the measured state the draws roll out from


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

        def setup(p: RolloutArgs, k: VectorVar.Fused) -> wp.vec2:  # the draw's actions readable, the measured state
            stage(k)
            return wp.vec2(p.state[0])

        def scan(p: RolloutArgs, k: VectorVar.Fused, x: wp.vec2, i: int, v: Any):  # the rollout, its residual kept
            y, cost = wp.vec2(x), float(0.0)
            for t in range(int(N)):  # (int: a loop; fused kernels unroll constant ranges)
                u = wp.clamp(value(k, t), -2.0, 2.0)
                y = _step_func(y, wp.vec2(u, 0.0))
                cost += _cost_func(y) + 0.02 * u * u
            r = wp.sqrt(2.0 * (cost + 10.0 * _cost_func(y)) / float(N))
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
    device, seed, steps = "cuda", 0, 250
    state = INITIAL.copy()
    task = RolloutCost(wp.array(state[None], dtype=wp.vec2, device=device))
    actions = wp.zeros((1, 64), device=device)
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
    state_in = wp.array(state[None], dtype=wp.vec2, device="cpu", pinned=True)
    first = wp.zeros(1, device=device)
    u_out = wp.zeros(1, device="cpu", pinned=True)
    with wp.ScopedCapture(device=device) as capture:
        wp.copy(task.state, state_in)
        solver.solve(values)
        wp.launch(_shift_kernel, 1, [actions, LIMIT, sampler.epoch], [first], device=device)
        wp.copy(u_out, first)
    graph = capture.graph
    assert graph is not None
    actions.zero_()
    states, controls = [state.copy()], []
    for _ in range(steps):
        state_in.numpy()[0] = state
        wp.capture_launch(graph)
        wp.synchronize_device(device)
        u = float(u_out.numpy()[0])
        state = np.array(_step_func(wp.vec2(*state), wp.vec2(u, 0.0)), np.float32)
        states.append(state.copy())
        controls.append(u)
    states, controls = np.array(states), np.array(controls)
    angle = np.arctan2(np.sin(states[:, 0]), np.cos(states[:, 0]))
    assert np.max(np.abs(angle[-20:])) < 0.2
    assert np.max(np.abs(states[-20:, 1])) < 0.5
    assert np.max(np.abs(controls)) <= LIMIT
    print(f"pendulum: angle={angle[-1]:.4f} velocity={states[-1, 1]:.4f} torque_max={np.abs(controls).max():.3f}")
    plt.switch_backend("Agg")
    fig, axes = plt.subplot_mosaic(
        [["pendulum", "angle"], ["pendulum", "torque"]], figsize=(9, 4), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    axes["pendulum"].set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    axes["pendulum"].plot([0, 0], [0, 1], "--", color="0.7", label="upright")
    (rod,) = axes["pendulum"].plot([], [], "o-", linewidth=3, markersize=10)
    clock = axes["pendulum"].set_title("")
    times = np.arange(steps + 1) * 0.05
    axes["angle"].plot(times, angle)
    axes["angle"].set_ylabel("angle from upright (rad)")
    axes["torque"].sharex(axes["angle"])
    axes["torque"].step(times, np.r_[controls, controls[-1]], where="post")
    axes["torque"].set(xlabel="time (s)", ylabel="torque (Nm)")
    cursors = [axes[name].axvline(0, color="tab:red", alpha=0.7) for name in ("angle", "torque")]

    def update(frame: int) -> Tuple[Artist, ...]:
        rod.set_data([0, np.sin(states[frame, 0])], [0, np.cos(states[frame, 0])])
        clock.set_text(f"t = {times[frame]:.2f} s")
        for cursor in cursors:
            cursor.set_xdata([times[frame], times[frame]])
        return rod, clock, *cursors

    path = RUNS_DIR / "05_mpc_pendulum.webp"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    animation = FuncAnimation(fig, update, frames=len(states), interval=50)
    animation.save(path, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"saved=\n{path}")


if __name__ == "__main__":
    main()
