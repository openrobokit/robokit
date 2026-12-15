"""TrajectoryCost must reproduce the hand-written sparse trajectory terms exactly."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.opt.fused import FusedBackend, FusedEvaluator
from robokit.opt.var_values import VarValues
from tests.conftest import dense_jacobian


_FRAMES = 5
_BATCH = 2


def _traj_var(robot, device, seed=4):
    rng = np.random.default_rng(seed)
    limits = robot.spec.actuated_joint_limits
    q = rng.uniform(limits[:, 0], limits[:, 1], (_BATCH, _FRAMES, robot.spec.num_actuated_joints)).astype(np.float32)
    return VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device))})


class TestFlatten:
    def test_flatten_is_a_view(self, panda_robot, device):
        var = _traj_var(panda_robot, device)
        state = var.get(VarKey.ROBOT)
        panda_robot.forward_kinematics(state)
        flat = state.flatten()
        assert flat.q.ptr == state.q.ptr
        assert flat.T_world_link.ptr == state.T_world_link.ptr
        assert flat.batch_size == _BATCH * _FRAMES
        assert not flat.is_trajectory
        assert flat.is_fk_computed
        np.testing.assert_array_equal(flat.q.numpy(), state.q.numpy().reshape(_BATCH * _FRAMES, -1))


class TestRestConfig:
    @pytest.mark.parametrize("row_offset", [0, 3])
    def test_residual_closed_form(self, panda_robot, device, row_offset):
        robot = panda_robot
        var = _traj_var(robot, device)
        rest_q = robot.spec.midrange_q.astype(np.float32)

        task = TrajectoryCost(ConfigurationCost(robot=robot, rest_q=rest_q, weight=0.7), num_frames=_FRAMES)
        task.init_buffers(device)
        out = wp.zeros((_BATCH, row_offset + task.residual_dim), dtype=wp.float32, device=device)
        task.compute_weighted_residual(var, out_residual=out, row_offset=row_offset)

        expected = 0.7 * (var.get(VarKey.ROBOT).q.numpy() - rest_q)
        np.testing.assert_allclose(out.numpy()[:, row_offset:], expected.reshape(_BATCH, -1), atol=1e-6, rtol=1e-6)

    def test_cost_and_gradient(self, panda_robot, device):
        robot = panda_robot
        var = _traj_var(robot, device, seed=11)
        rest_q = robot.spec.midrange_q.astype(np.float32)
        task = TrajectoryCost(ConfigurationCost(robot=robot, rest_q=rest_q, weight=0.3), num_frames=_FRAMES)
        task.init_buffers(device)

        cost = wp.zeros(_BATCH, dtype=wp.float32, device=device)
        grad = wp.zeros((_BATCH, var.tangent_dim), dtype=wp.float32, device=device)
        task.compute_weighted_cost_and_gradient(var, out_cost=cost, out_gradient=grad)

        residual = 0.3 * (var.get(VarKey.ROBOT).q.numpy() - rest_q)
        np.testing.assert_allclose(cost.numpy(), 0.5 * (residual**2).sum(axis=(1, 2)), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(grad.numpy(), (0.3 * residual).reshape(_BATCH, -1), atol=1e-5, rtol=1e-5)

    def test_jacobian_matches_finite_difference(self, panda_robot, device):
        robot = panda_robot
        var = _traj_var(robot, device, seed=7)
        rest_q = robot.spec.midrange_q.astype(np.float32)
        task = TrajectoryCost(ConfigurationCost(robot=robot, rest_q=rest_q, weight=1.3), num_frames=_FRAMES)
        task.init_buffers(device)
        analytic = dense_jacobian(task, var)

        q0 = var.get(VarKey.ROBOT).q.numpy()
        num_dofs = q0.shape[2]
        eps = 1e-3
        fd = np.zeros_like(analytic)
        for t in range(_FRAMES):
            for d in range(num_dofs):
                sides = []
                for sign in (1.0, -1.0):
                    qp = q0.copy()
                    qp[:, t, d] += sign * eps
                    probe = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(qp, dtype=wp.float32, device=device))})
                    sides.append(task.compute_weighted_residual(probe).numpy().astype(np.float64))
                fd[:, :, t * num_dofs + d] = (sides[0] - sides[1]) / (2.0 * eps)
        np.testing.assert_allclose(analytic, fd, atol=1e-3, rtol=1e-3)


def _fused_run(terms: list, var: VarValues, velocity: np.ndarray, mask: np.ndarray):
    """The fused terms' cost and Jᵀr, and one integrate step by `velocity`, as the fused optimizers run a trajectory."""
    from robokit.opt.fused import FusedLayout
    from robokit.utils.warp_utils import group_sum

    state: Any = var.get(VarKey.ROBOT)
    info = state.fused_layout()
    entry_order = info.pop("order")  # (the variable's: where each fused entry sits in its tangent)
    layout = FusedLayout(**info, backend=FusedBackend.of(state.device))
    (load, args), (store, _) = state.load_func(), state.store_func()
    precompute, (thread_state, _) = state.precompute_func()[0], state.precompute_func(evaluate_jacobians=True)
    W, D = layout.width, layout.num_entries + layout.shared_dim
    S = -(-D // W)
    T = len(entry_order) // S  # the problem's threads
    term_layout = replace(
        layout,
        accumulate="gradient",
        thread_type=thread_state.func.__annotations__["return"],
        var_values=var,
    )
    built = [
        (
            t.compute_weighted_residual_and_jacobian_func(state, term_layout),
            t.compute_weighted_residual_and_jacobian_func(state, replace(term_layout, accumulate="cost")),
        )
        for t in terms
    ]
    assert all(j is not None for j, _ in built)
    funcs = [(j[1]._cls, j[0], r[0]) for j, r in built]
    CostArgs, jacobian_terms, _ = FusedEvaluator._get_chained_terms(funcs, term_layout)
    term_args = built[-1][0][1]
    for i in range(len(funcs) - 2, -1, -1):
        both = FusedEvaluator._get_chained_terms(funcs[i:], term_layout)[0]()
        both.a, both.b = built[i][0][1], term_args
        term_args = both
    gradient_func, Sums = FusedEvaluator._get_rows_funcs(term_layout)[0], layout.Sums
    integrate, _ = state.integrate_func(W)
    Step = wp.types.vector(length=S, dtype=wp.float32)

    def run(
        var: args._cls,
        terms: CostArgs,
        mask: wp.array1d(dtype=wp.float32),
        order: wp.array1d(dtype=wp.int32),
        velocity: wp.array2d(dtype=wp.float32),
        costs: wp.array1d(dtype=wp.float32),
        gradient: wp.array2d(dtype=wp.float32),
        batch: int,
    ):
        warp_index, lane = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
        thread = lane % T
        first_thread = lane - thread
        b = wp.min(warp_index * wp.static(32 // T) + lane // T, batch - 1)
        live = warp_index * wp.static(32 // T) + lane // T < batch
        value = load(var, b, thread)
        shared_vec4 = wp.tile_zeros(shape=(1,), dtype=wp.vec4, storage="shared")
        shared_int = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")
        frame = precompute(var, thread, first_thread, value)
        k = thread_state(var, b, batch, thread, first_thread, mask, 1, value, frame)
        s = jacobian_terms(terms, k, Sums(), shared_vec4, shared_int)
        total = 0.5 * (group_sum(s.rr, T) + s.rr_shared)
        g = gradient_func(s, thread, first_thread)
        step = Step()
        for i in range(wp.static(S)):
            e = order[i * T + thread]
            if e >= 0:
                step[i] = velocity[b, e]
                if live:
                    gradient[b, e] = g[i]
        value_new, _taken = integrate(var, value, step, mask, 1, 0, velocity, thread, first_thread)
        if live:
            store(var, b, thread, value_new)
            if thread == 0:
                costs[b] = total

    kernel = wp.kernel(enable_backward=False, module="unique")(run)
    B = state.batch_size
    costs, gradient = wp.zeros(B, device=state.device), wp.zeros((B, state.tangent_dim), device=state.device)
    order = wp.array(np.array(entry_order, np.int32), device=state.device)
    inputs = [args, term_args, wp.array(mask, device=state.device), order, wp.array(velocity, device=state.device)]
    wp.launch_tiled(
        kernel, dim=[-(-B // (32 // T))], inputs=[*inputs, costs, gradient, B], block_dim=32, device=state.device
    )
    return costs.numpy(), gradient.numpy()


class TestFusedTrajectory:
    @pytest.mark.parametrize(
        ("name", "frames", "floating", "select", "valid"),
        [
            ("ur5e", 2, False, None, None),
            ("ur5e", 3, True, [0, 2], None),  # a padding frame (3 frames of 8 threads in 32), the base's slot 1
            ("panda", 2, False, None, [2, 1, 2]),  # a mimic finger joint's threads; batch 1's last frame invalid
        ],
    )
    def test_matches_unfused(self, name: str, frames: int, floating: bool, select, valid, device):
        # frame f's joints on threads f * W + j: the per-pose terms' cost, Jᵀr and step on their frames, as unfused
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robot_descriptions.loaders.yourdfpy import load_robot_description

        from robokit.assets.robots.arms import ur5e
        from robokit.costs.dense.position_cost import PositionCost
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7

        robot = Robot.load(str(ur5e.URDF_PATH) if name == "ur5e" else load_robot_description(f"{name}_description"))
        rng, lim, B = np.random.default_rng(0), robot.spec.actuated_joint_limits, 3
        q = rng.uniform(lim[:, 0] - 0.2, lim[:, 1] + 0.2, (B, frames, len(lim))).astype(np.float32)
        base = np.tile(np.array([0.1, 0, 0.2, 0.96, 0.0, 0.28, 0.0], np.float32), (B, frames, 1)) if floating else None
        links = [robot.spec.link_names.index(n) for n in robot.spec.link_names[-2:]]
        q_t = rng.uniform(lim[:, 0], lim[:, 1], (B * frames, len(lim))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_t)[:, links], dtype=wp_vec7, device=device)

        def var() -> VarValues:
            T = None if base is None else wp.from_numpy(base, dtype=wp_vec7, device=device)
            return VarValues(
                {VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device), T_world_base=T)}
            )

        terms = [
            TrajectoryCost(PositionCost(robot, links, targets, weight=3.0), num_frames=frames, frame_indices=select),
            TrajectoryCost(PositionLimit(robot, weight=2.0), num_frames=frames),
        ]
        for t in terms:
            t.init_buffers(device)
            if valid is not None:
                t.set_valid_lengths(np.array(valid, np.int32))
        v, D = var(), var().tangent_dim
        mask = np.ones(D, np.float32)
        mask[D // frames + 1] = 0.0  # frame 1's second entry frozen
        velocity = rng.normal(0, 0.05, (B, D)).astype(np.float32)
        cost_fu, grad_fu = _fused_run(terms, v, velocity, mask)
        cost, grad = wp.zeros(B, device=device), wp.zeros((B, D), device=device)
        for t in terms:
            t.compute_weighted_cost_and_gradient(var(), out_cost=cost, out_gradient=grad)
        np.testing.assert_allclose(cost_fu, cost.numpy(), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(grad_fu, grad.numpy() * mask, rtol=1e-3, atol=1e-4)
        # the step taken as the unfused state's integrate takes it
        expected = (
            var()
            .get(VarKey.ROBOT)
            .integrate(wp.array(velocity, device=device), tangent_mask=wp.array(mask, device=device))
        )
        np.testing.assert_allclose(v.get(VarKey.ROBOT).q.numpy(), expected.q.numpy(), atol=1e-5)
        np.testing.assert_allclose(v.get(VarKey.ROBOT).T_world_base.numpy(), expected.T_world_base.numpy(), atol=1e-5)

    def test_repeated_frames_unfused(self, panda_robot, device):
        # a frame listed twice counts twice, as unfused: fused=True can't fuse it, "auto" runs it unfused
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.opt.fused import FusionError
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig

        rest = panda_robot.spec.midrange_q.astype(np.float32)
        costs = []
        for fused in (False, "auto", True):
            term = TrajectoryCost(ConfigurationCost(panda_robot, rest_q=rest), num_frames=2, frame_indices=[0, 0])
            q = np.tile(rest, (1, 2, 1))
            q[0, 0, 0] += 1.0  # a unit residual on frame 0
            var = VarValues({VarKey.ROBOT: panda_robot.state(q=wp.from_numpy(q, dtype=wp.float32, device=device))})
            opt = GDOptimizer([term], GDOptimizerConfig(fused=fused, max_iter=1, learning_rate=0.0), device)
            if fused is True:
                with pytest.raises(FusionError, match="TrajectoryCost"):
                    opt.solve(var)
                continue
            costs.append(opt.solve(var)[1].numpy())
            assert not opt.fused
        np.testing.assert_allclose(costs, [[1.0], [1.0]], rtol=1e-6)  # ½ (1² + 1²)

    @pytest.mark.parametrize("frames", [2, 8])  # 16 threads, a warp's half; 64 threads, two warps of a block
    def test_optimizers_match_unfused(self, frames: int, device):
        # FusedGD steps a trajectory as GDOptimizer; FusedLBFGS's first step is Armijo's largest passing trial on -g
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.assets.robots.arms import ur5e
        from robokit.costs.dense.position_cost import PositionCost
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizer, LBFGSOptimizerConfig
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7
        from tests.fused_optimizers import FusedGD, FusedLBFGS

        robot = Robot.load(str(ur5e.URDF_PATH))
        rng, lim, B = np.random.default_rng(1), robot.spec.actuated_joint_limits, 3
        q = rng.uniform(lim[:, 0], lim[:, 1], (B, frames, len(lim))).astype(np.float32)
        links = [robot.spec.link_names.index(n) for n in robot.spec.link_names[-2:]]
        q_t = (q.reshape(B * frames, -1) + rng.normal(0, 0.2, (B * frames, len(lim)))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_t)[:, links], dtype=wp_vec7, device=device)

        def terms() -> list:
            return [
                TrajectoryCost(PositionCost(robot, links, targets, weight=3.0), num_frames=frames),
                TrajectoryCost(PositionLimit(robot, weight=2.0), num_frames=frames),
            ]

        def var(x: np.ndarray) -> VarValues:
            return VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(x, dtype=wp.float32, device=device))})

        def solve(cls: type, cfg: Any) -> tuple:
            v = var(q)
            opt = cls(terms(), cfg)
            _, costs = opt.solve(v)
            return opt, costs.numpy(), v.get(VarKey.ROBOT).q.numpy()

        def cost_and_gradient(x: np.ndarray) -> tuple:
            v, (c, g) = var(x), (wp.zeros(B, device=device), wp.zeros((B, q[0].size), device=device))
            for t in terms():
                t.init_buffers(device)
                t.compute_weighted_cost_and_gradient(v, out_cost=c, out_gradient=g)
            return c.numpy(), g.numpy().reshape(q.shape)

        cfg = GDOptimizerConfig(fused=False, max_iter=8, early_stopping_interval=0)
        _, c, q_un = solve(GDOptimizer, cfg)
        opt, c_fu, q_fu = solve(FusedGD, cfg)
        assert opt.fused
        np.testing.assert_allclose(c_fu, c, rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(q_fu, q_un, atol=1e-4)
        cfg = LBFGSOptimizerConfig(fused=True, max_iter=1, early_stopping_interval=0)
        opt, c_fu, q_fu = solve(FusedLBFGS, cfg)
        assert opt.fused
        c0, g = cost_and_gradient(q)
        for b in range(B):  # trials largest first; the first passing Armijo is taken
            for alpha in sorted(cfg.line_search_alphas, reverse=True):
                c1, _ = cost_and_gradient(q - alpha * g)
                if c1[b] <= c0[b] - cfg.wolfe_c1 * alpha * float((g[b] * g[b]).sum()):
                    break
            np.testing.assert_allclose(q_fu[b], q[b] - alpha * g[b], atol=1e-4)
        _, c_un, q_un = solve(LBFGSOptimizer, cfg)
        np.testing.assert_allclose(q_un, q_fu, atol=1e-4)
        np.testing.assert_allclose(c_un, c_fu, rtol=1e-4, atol=1e-6)
        # approx Wolfe (motion-plan presets'): along -h0 g, the largest trial passing from the smallest's, else smallest
        cfg = LBFGSOptimizerConfig(
            fused=True,
            max_iter=1,
            early_stopping_interval=0,
            line_search="approx_wolfe",
            line_search_alphas=(0.3, 1.0),
            h0_scale=0.01,
            wolfe_c1=1e-5,
        )
        opt, c_fu, q_fu = solve(FusedLBFGS, cfg)
        assert opt.fused
        d = -cfg.h0_scale * g
        trials = [(alpha, *cost_and_gradient(q + alpha * d)) for alpha in cfg.line_search_alphas]
        for b in range(B):
            _, c_0, g_0 = trials[0]
            slope_0, taken = float((g_0[b] * d[b]).sum()), trials[0]
            for alpha, c_a, g_a in trials[1:]:
                if (
                    c_a[b] <= c_0[b] + cfg.wolfe_c1 * alpha * slope_0
                    and (g_a[b] * d[b]).sum() >= cfg.wolfe_c2 * slope_0
                ):
                    taken = (alpha, c_a, g_a)
            np.testing.assert_allclose(q_fu[b], q[b] + taken[0] * d[b], atol=1e-4)
            np.testing.assert_allclose(c_fu[b], taken[1][b], rtol=1e-4, atol=1e-6)
        _, c_un, q_un = solve(LBFGSOptimizer, replace(cfg, fold_line_search_gradient=True))
        np.testing.assert_allclose(q_un, q_fu, atol=1e-4)
        np.testing.assert_allclose(c_un, c_fu, rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("fused", [False, True])
    def test_population_candidates_read_their_targets(self, fused: bool, device):
        # a population's candidates in a row step as each alone: on its problem's per-pose targets and valid frames
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.assets.robots.arms import ur5e
        from robokit.costs.dense.position_cost import PositionCost
        from robokit.costs.dense.position_limit import PositionLimit
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7

        robot, B, C, F = Robot.load(str(ur5e.URDF_PATH)), 2, 3, 3
        rng, lim = np.random.default_rng(2), robot.spec.actuated_joint_limits
        q = rng.uniform(lim[:, 0], lim[:, 1], (B * C, F, len(lim))).astype(np.float32)
        links = [robot.spec.link_names.index(n) for n in robot.spec.link_names[-2:]]
        q_t = rng.uniform(lim[:, 0], lim[:, 1], (B * F, len(lim))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_t)[:, links], dtype=wp_vec7, device=device)
        terms = [
            TrajectoryCost(PositionCost(robot, links, targets, weight=3.0), num_frames=F),
            TrajectoryCost(PositionLimit(robot, weight=2.0), num_frames=F),
        ]
        for t in terms:
            t.init_buffers(device)
            t.set_valid_lengths(np.array([3, 2], np.int32))

        def var(x: np.ndarray) -> VarValues:
            return VarValues({VarKey.ROBOT: robot.state(q=wp.array(np.ascontiguousarray(x), device=device))})

        cfg = LBFGSOptimizerConfig(max_iter=1, early_stopping_interval=0, fused=fused)
        q_ref, c_ref = np.empty_like(q), np.empty(B * C, np.float32)
        for c in range(C):  # candidate c of each problem, alone
            v = var(q[c::C])
            _, cost = cfg.build(terms, device).solve(v)
            q_ref[c::C], c_ref[c::C] = v.get(VarKey.ROBOT).q.numpy(), cost.numpy()
        solver = PopulationSolver([terms], PopulationSolverConfig(stages=[Stage(1, C, cfg)]), device)
        solver.solve(var(q))
        opt = solver._optimizers[0]
        assert (opt.fused) == fused
        np.testing.assert_allclose(solver.final_var.get(VarKey.ROBOT).q.numpy(), q_ref, atol=1e-4)
        np.testing.assert_allclose(solver.candidate_scores.numpy(), c_ref, rtol=1e-4, atol=1e-6)

    def test_narrowed_population_reads_its_targets(self, device):
        # four candidates a problem, then one: L-BFGS's deferred steps read each problem's per-pose targets, as unfused
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.assets.robots.arms import ur5e
        from robokit.costs.dense.position_cost import PositionCost
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7

        robot, B, C, F = Robot.load(str(ur5e.URDF_PATH)), 2, 4, 3
        rng, lim = np.random.default_rng(3), robot.spec.actuated_joint_limits
        q = rng.uniform(lim[:, 0], lim[:, 1], (B, F, len(lim))).astype(np.float32)
        links = [robot.spec.link_names.index(n) for n in robot.spec.link_names[-2:]]
        q_t = rng.uniform(lim[:, 0], lim[:, 1], (B * F, len(lim))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_t)[:, links], dtype=wp_vec7, device=device)

        def var(x: np.ndarray, repeats: int) -> VarValues:
            v = VarValues({VarKey.ROBOT: robot.state(q=wp.array(np.ascontiguousarray(x), device=device))})
            v.repeats = repeats
            return v

        out = []
        for fused in (False, True):
            term = TrajectoryCost(PositionCost(robot, links, targets, weight=3.0), num_frames=F)
            opt = LBFGSOptimizerConfig(max_iter=4, early_stopping_interval=0, fused=fused).build([term], device)
            opt.solve(var(np.repeat(q, C, axis=0), C))
            v = var(q, 1)
            _, cost = opt.solve(v)
            out.append((cost.numpy(), v.get(VarKey.ROBOT).q.numpy()))
        assert opt.fused
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-4)

    @pytest.mark.parametrize("name", ["h1", "g1"])  # few spheres a link: a link pair a thread; many: a sphere a thread
    def test_self_collision_matches_unfused(self, name: str, device):
        # two frames of 32 threads, a block's two warps: each frame's joint poses in shared memory, spheres from them
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.assets.robots.humanoids import unitree_g1, unitree_h1
        from robokit.costs.dense.self_collision_cost import SelfCollisionCost
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7
        from tests.fused_optimizers import FusedGD

        spheres = unitree_g1.COLLISION_SPHERE_PATH if name == "g1" else unitree_h1.COLLISION_SPHERE_FULL_BODY_PATH
        urdf = unitree_g1.URDF_PATH if name == "g1" else unitree_h1.URDF_PATH
        robot = Robot.load(str(urdf), load_collision_spheres=True, collision_spheres_path=spheres)
        rng, lim, B, frames = np.random.default_rng(0), robot.spec.actuated_joint_limits, 3, 2
        q = rng.uniform(lim[:, 0], lim[:, 1], (B, frames, len(lim))).astype(np.float32)
        base = np.tile(np.array([0.1, 0, 0.8, 0.96, 0.0, 0.28, 0.0], np.float32), (B, frames, 1))

        def var(x: np.ndarray) -> VarValues:
            T = wp.from_numpy(base, dtype=wp_vec7, device=device)
            state = robot.state(q=wp.from_numpy(x, dtype=wp.float32, device=device), T_world_base=T)
            return VarValues({VarKey.ROBOT: state})

        def terms() -> list:  # (every near pair: past the cap, fused and unfused keep different ones)
            return [
                TrajectoryCost(SelfCollisionCost(robot, weight=1.0, margin=0.1, max_active_pairs=400), num_frames=2)
            ]

        cfg = GDOptimizerConfig(fused=False, max_iter=4, learning_rate=1e-3, early_stopping_interval=0)
        fused, v = FusedGD(terms(), cfg), var(q)
        fused.reset_fused(v)
        assert fused.fused
        D = v.get(VarKey.ROBOT).tangent_dim
        cost, gradient = wp.zeros(B, device=device), wp.zeros((B, D), device=device)
        fused._fused.evaluate(v, cost, gradient)
        c0, g0 = wp.zeros(B, device=device), wp.zeros((B, D), device=device)
        for t in terms():
            t.init_buffers(device)
            t.compute_weighted_cost_and_gradient(var(q), out_cost=c0, out_gradient=g0)
        assert c0.numpy().min() > 0.0  # every problem collides
        np.testing.assert_allclose(cost.numpy(), c0.numpy(), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(gradient.numpy(), g0.numpy(), rtol=1e-3, atol=1e-4 * np.abs(g0.numpy()).max())
        out = []  # GD steps as GDOptimizer
        for cls in (GDOptimizer, FusedGD):
            v = var(q)
            _, costs = cls(terms(), cfg).solve(v)
            out.append((costs.numpy(), v.get(VarKey.ROBOT).q.numpy()))
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-4)

    def test_clamped_steps_match_unfused(self, device):
        # every frame's joints clamped as the unfused integrate does: FusedGD as GDOptimizer, FusedLBFGS's trials
        if not wp.get_device(device).is_cuda:
            pytest.skip("the fused functions run on CUDA")
        from robokit.assets.robots.arms import ur5e
        from robokit.costs.dense.position_cost import PositionCost
        from robokit.opt.gd.optimizer import GDOptimizer, GDOptimizerConfig
        from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
        from robokit.robo import Robot
        from robokit.utils.warp_utils import wp_vec7
        from tests.fused_optimizers import FusedGD, FusedLBFGS

        robot, frames, B = Robot.load(str(ur5e.URDF_PATH)), 8, 3
        rng, mid = np.random.default_rng(3), robot.spec.actuated_joint_limits.mean(1)
        lims = np.stack([mid - 0.15, mid + 0.15], 1).astype(np.float32)  # narrowed: steps reach them
        q = np.clip(mid + rng.normal(0, 0.2, (B, frames, len(mid))), lims[:, 0], lims[:, 1]).astype(np.float32)
        links = [robot.spec.link_names.index(n) for n in robot.spec.link_names[-2:]]
        q_t = (q.reshape(B * frames, -1) + rng.normal(0, 0.3, (B * frames, len(mid)))).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_t)[:, links], dtype=wp_vec7, device=device)

        def term() -> TrajectoryCost:
            return TrajectoryCost(PositionCost(robot, links, targets, weight=3.0), num_frames=frames)

        def var(x: np.ndarray) -> VarValues:
            state = robot.state(q=wp.from_numpy(x, dtype=wp.float32, device=device))
            state.clamp_q_on_integrate, state.clamp_q_limits = True, wp.array(lims, device=device)
            return VarValues({VarKey.ROBOT: state})

        def solve(cls: type, cfg: Any) -> tuple:
            v, opt = var(q), cls([term()], cfg)
            _, costs = opt.solve(v)
            return opt, costs.numpy(), v.get(VarKey.ROBOT).q.numpy()

        cfg = GDOptimizerConfig(fused=False, max_iter=8, early_stopping_interval=0)
        (_, c, q_un), (opt, c_fu, q_fu) = solve(GDOptimizer, cfg), solve(FusedGD, cfg)
        assert opt.fused
        assert np.mean((q_un == lims[:, 0]) | (q_un == lims[:, 1])) > 0.1  # many joints end at a limit
        np.testing.assert_allclose(c_fu, c, rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(q_fu, q_un, atol=1e-4)
        cfg = LBFGSOptimizerConfig(fused=True, max_iter=1, early_stopping_interval=0)
        opt, _, q_fu = solve(FusedLBFGS, cfg)
        assert opt.fused
        c0, g = wp.zeros(B, device=device), wp.zeros((B, q[0].size), device=device)
        t = term()
        t.init_buffers(device)
        t.compute_weighted_cost_and_gradient(var(q), out_cost=c0, out_gradient=g)
        c0, g = c0.numpy(), g.numpy().reshape(q.shape)
        for b in range(B):  # trials largest first; the first passing Armijo is taken
            for alpha in sorted(cfg.line_search_alphas, reverse=True):
                x, c1 = np.clip(q - alpha * g, lims[:, 0], lims[:, 1]), wp.zeros(B, device=device)
                t.compute_weighted_cost_and_gradient(var(x), out_cost=c1)
                if c1.numpy()[b] <= c0[b] - cfg.wolfe_c1 * alpha * float((g[b] * g[b]).sum()):
                    break
            assert np.any(x[b] != q[b] - alpha * g[b])  # the trial taken was clamped
            np.testing.assert_allclose(q_fu[b], x[b], atol=1e-4)
