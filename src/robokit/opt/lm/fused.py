# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportAttributeAccessIssue=false
"""`LMOptimizer`'s fused loop (`config.fused`): every iteration in one kernel, each linearized, solved and scored."""

import functools
import zlib
from typing import Any, List, Tuple

import warp as wp

from robokit.opt.fused.cost import _INLINE, _KERNEL_CACHE, FusedCost
from robokit.opt.fused.cpu import CPUFusedBackend
from robokit.opt.lm.optimizer import held_at_limit, lm_accepted, lm_damping
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import group_shuffle, group_sum, put, row_sync, warp_sync


def launch(opt: Any, var: VarValues, iters: int) -> None:
    """`iters` iterations of `opt` (an `LMOptimizer`) in one launch, none stopping early (LM's host checks stop it)."""
    ev, cfg, B = opt._fused, opt.config, opt.batch_size
    state, terms, mask = var.fused_var(), ev._get_term_args(var), opt._active_dof_mask
    integrate, args = ev._backend.integrate(ev, state)
    limits = state.clamp_limits(fused=True)
    build, scratch, dim = _parts(ev._backend, ev, B)
    epilogue = opt.epilogue  # (its owner's ``f(args, b)`` on each step problem b takes: built into its kernel)
    # its structs and config by id (kept beside it), its epilogue's function itself, its arrays by where they are
    arrays = (mask, limits[1] if limits is not None else None, opt.costs, opt.lm, opt.accept_mask, *scratch)
    key = (id(args), id(terms), id(cfg), iters, B, *((epilogue[0], id(epilogue[1])) if epilogue else ()))
    key += tuple([(a.ptr, a.shape, a.strides) if a is not None else None for a in arrays])
    hit = ev._launches.get(key)
    if hit is None:
        if len(ev._launches) > 64:  # callers that hand over new arrays every solve
            ev._launches.clear()
        inputs = [args, terms, mask if mask is not None else ev._dummy["f1"], int(mask is not None)]
        inputs += [int(limits is not None), arrays[1] if limits is not None else ev._dummy["lims"]]
        inputs += [int(iters), opt.costs, opt.lm, float(cfg.rho_min)]
        inputs += [float(cfg.gain_ratio_epsilon), float(cfg.lambda_factor), wp.vec2(cfg.lambda_min, cfg.lambda_max)]
        inputs += [opt.accept_mask, B, epilogue[1] if epilogue else 0, *scratch]
        kernel_key = ev._kernel_key("lm", integrate.key, opt._entry_band, *((epilogue[0],) if epilogue else ()))
        kernel = _KERNEL_CACHE[kernel_key] if kernel_key in _KERNEL_CACHE else build(opt, kernel_key, integrate, args)
        cmd = wp.launch(kernel, dim, inputs=inputs, block_dim=ev._block, device=opt.device, record_cmd=True)
        ev._launches[key] = hit = (cmd, args, terms, cfg, epilogue)
    hit[0].launch()
    state.invalidate()


@functools.singledispatch
def _parts(backend: Any, ev: Any, B: int) -> Tuple[Any, List[Any], Any]:
    """LM's kernel builder, last inputs and launch shape on `backend`, by its type: a team's lanes (CUDA), none."""
    G = ev._problem_threads
    return _kernel_lanes, [], [-(-B // max(1, 32 // G)), max(32, G)]  # its problems' teams, a block's at least a warp


@_parts.register
def _(backend: CPUFusedBackend, ev: Any, B: int) -> Tuple[Any, List[Any], Any]:
    """The CPU's: a problem a thread, its problems' JᵀJ and -Jᵀr rows (allocated for a new batch size)."""
    if B not in ev._scratch:
        backend.allocate(ev, B, ev._policy.tangent_dim)
    return _kernel_thread, list(ev._scratch[B][:2]), B


def _kernel_lanes(opt: Any, key: tuple, integrate: Any, args: Any) -> wp.Kernel:
    """LM's kernel: its iterations, each linearized, solved over the team's lanes, scored and taken or not."""
    args_type = args._cls  # the variable's device args
    threads, p = opt._fused._width, opt._fused._policy
    load, store, precompute, state = (
        opt._fused._load,
        opt._fused._store,
        opt._fused._precompute,
        opt._fused._state,
    )
    CostArgs, jacobian_terms, residual_terms = opt._fused._term_funcs
    D = p.tangent_dim
    slots = -(-D // threads)  # a thread's fused entries: entry k * threads + thread in slot k
    BANDED = opt._entry_band is not None and slots == 1  # JᵀJ banded, an entry a thread: shuffles alone
    REACH = min(opt._entry_band, D - 1) if BANDED else D - 1  # the columns past j that column j's rows reach
    G = p.team.size  # a problem's threads: each W of them solving alike
    problems_per_warp, factor_rows = max(1, 32 // G), max(32, G) // G * threads * slots  # (the factor's: a block's)
    shared_vec4_size, shared_int_size = p.scratch[:2]
    Sums = FusedCost.get_sums(p.shape.entries)
    Rows = wp.types.matrix(shape=(slots, D), dtype=wp.float32)
    Slots = wp.types.vector(length=slots, dtype=wp.float32)
    SlotInts = wp.types.vector(length=slots, dtype=wp.int32)
    SharedFactor = wp.tile(dtype=wp.float32, shape=(factor_rows, D), storage="shared", owner=False)
    hessian, compute_gradient = opt._fused._hessian, opt._fused._gradient
    shuffle, sync = group_shuffle(threads), warp_sync if G <= 32 else row_sync  # past a warp: the block's
    EPI, Epilogue = opt.epilogue is not None, opt.epilogue[1]._cls if opt.epilogue else int  # (its owner's)
    epilogue: Any = opt.epilogue[0] if EPI else None

    # a thread's rows of JᵀJ + λI and its -Jᵀr: LM's step and its prediction
    def solve(
        A: Rows,
        neg_Jtr: Slots,
        lam: float,
        thread: int,
        first_thread: int,
        shared_factor: SharedFactor,
    ) -> Tuple[Slots, float]:
        # δ = -(JᵀJ + λI)⁻¹ Jᵀr, its predicted reduction ½ δᵀ(λδ - Jᵀr); entry e: row e % threads, slot e // threads
        entry = SlotInts()
        for k in range(wp.static(slots)):
            entry[k] = k * threads + thread
        for e in range(wp.static(D)):
            A[wp.static(e // threads), e] += wp.where(thread == wp.static(e % threads), lam, 0.0)
        # A = L Lᵀ a column at a time, and L y = -Jᵀr beside it
        solution = neg_Jtr
        for j in range(wp.static(D)):
            A_jj = shuffle(A[wp.static(j // threads), j], first_thread + wp.static(j % threads))
            L_jj = wp.sqrt(wp.max(A_jj, 1.0e-20))
            for k in range(wp.static(slots)):
                A[k, j] = wp.where(entry[k] == j, L_jj, wp.where(entry[k] > j, A[k, j] / L_jj, A[k, j]))
                solution[k] = wp.where(entry[k] == j, solution[k] / L_jj, solution[k])
            y_j = shuffle(solution[wp.static(j // threads)], first_thread + wp.static(j % threads))
            for c in range(wp.static(j + 1), wp.static(min(D, j + 1 + REACH))):
                L_cj = shuffle(A[wp.static(c // threads), j], first_thread + wp.static(c % threads))
                for k in range(wp.static(slots)):
                    if entry[k] >= c:
                        A[k, c] -= A[k, j] * L_cj
            for k in range(wp.static(slots)):
                if entry[k] > j:
                    solution[k] -= A[k, j] * y_j
        if wp.static(BANDED):  # Lᵀ δ = y backward: row j's band (L[j, j - d]) shuffled from thread j
            for jj in range(wp.static(D)):
                j = wp.static(D - 1 - jj)
                solution[0] = wp.where(thread == j, solution[0] / A[0, j], solution[0])
                x_j = shuffle(solution[0], first_thread + j)
                for d in range(1, wp.static(min(REACH, D - 1 - jj) + 1)):
                    L_jk = shuffle(A[0, wp.static(D - 1 - jj - d)], first_thread + j)
                    if thread == wp.static(D - 1 - jj - d):
                        solution[0] -= L_jk * x_j
            dx = Slots()
            dx[0] = wp.where(thread < D, solution[0], 0.0)
            return dx, 0.5 * group_sum(dx[0] * (lam * dx[0] + neg_Jtr[0]), threads)
        # Lᵀ δ = y a row at a time, backward: row j of L from shared memory, the diagonal kept
        diagonal = Slots()
        for e in range(wp.static(D)):
            diagonal[wp.static(e // threads)] = wp.where(
                thread == wp.static(e % threads), A[wp.static(e // threads), e], diagonal[wp.static(e // threads)]
            )
        rows = first_thread // G * threads  # its problem's first row (G > W: each W threads' rows alike, shared)
        sync()  # the factor's last reads done before it is stored
        if wp.static(G <= threads) or first_thread % G == 0:  # (one copy writes the problem's rows, unsynced: alike)
            for k in range(wp.static(slots)):
                for e in range(wp.static(D)):
                    put(shared_factor, ((rows + thread) * slots + k) * D + e, A[k, e])  # (flat: row-major)
        sync()  # the whole factor stored before any thread reads it
        for jj in range(int(D)):  # (int: a loop, not unrolled)
            j = D - 1 - jj
            for k in range(wp.static(slots)):
                if entry[k] == j:
                    solution[k] = solution[k] / diagonal[k]
            x_j = solution[0]
            for k in range(1, wp.static(slots)):
                x_j = wp.where(j // threads == k, solution[k], x_j)
            x_j = shuffle(x_j, first_thread + j % threads)
            row = (rows + j % threads) * slots + j // threads  # the factor's row j
            for k in range(wp.static(slots)):
                if entry[k] < j:
                    solution[k] -= shared_factor[row, wp.min(entry[k], D - 1)] * x_j
        sync()  # every read of the factor done before the next one's stores
        dx = Slots()
        reduction = float(0.0)
        for k in range(wp.static(slots)):
            dx[k] = wp.where(entry[k] < D, solution[k], 0.0)
            reduction += dx[k] * (lam * dx[k] + neg_Jtr[k])
        return dx, 0.5 * group_sum(reduction, threads)

    # its own solve: Warp resolves loop-variable wp.statics as this kernel builds: no other build changes its hash
    crc = zlib.crc32(repr(key).encode())
    solve.__name__ = solve.__qualname__ = f"_flm_solve_{D}_{crc:x}"
    # forced inline (Warp 1.19+): left to nvcc, the large `solve` becomes a call and spills more for big problems
    solve = wp.func(solve, **_INLINE)  # pyright: ignore[reportAssignmentType]  # (Warp 1.10's stubs)

    def iterate(
        var: args_type,
        terms: CostArgs,
        mask: wp.array1d(dtype=wp.float32),
        has_mask: int,
        clamp: int,
        clamp_lims: wp.array2d(dtype=wp.float32),
        iters: int,
        costs: wp.array1d(dtype=wp.float32),
        lams: wp.array1d(dtype=wp.float32),
        rho_min: float,
        gain_eps: float,
        lam_factor: float,
        lam_bounds: wp.vec2,  # (the damping's least and most)
        accepted_out: wp.array1d(dtype=wp.int32),  # whether each problem took its last step
        batch_size: int,
        epilogue_args: Epilogue,  # (its owner's, `LMOptimizer.epilogue`)
    ):
        warp_index, thread_in_warp = wp.tid()  # pyright: ignore[reportAssignmentType]
        # this thread's problem, entry and state, read here (copied off a returned struct, the loop runs 15% slower)
        thread = thread_in_warp % threads
        first_thread = thread_in_warp - thread  # its copy's
        b = warp_index * problems_per_warp + thread_in_warp // G
        live = b < batch_size
        b = wp.min(b, batch_size - 1)
        value = load(var, b, thread)
        lam = lams[b]
        cost_cur = costs[b]
        shared_factor = wp.tile_zeros(shape=(wp.static(factor_rows), wp.static(D)), dtype=wp.float32, storage="shared")
        shared_vec4 = wp.tile_zeros(shape=(shared_vec4_size,), dtype=wp.vec4, storage="shared")
        shared_int = wp.tile_zeros(shape=(shared_int_size,), dtype=wp.int32, storage="shared")
        pre = precompute(var, thread, first_thread, value)  # the precompute's result, kept across iterations
        last_accepted = int(0)  # whether it took its last step
        for _it in range(iters):
            # the terms: JᵀJ and -Jᵀr, a thread's row of each block
            k_cur = state(var, b, batch_size, thread, first_thread, mask, has_mask, value, pre)
            sums = jacobian_terms(terms, k_cur, Sums(), shared_vec4, shared_int)
            cost = 0.5 * (group_sum(sums.rr, threads) + sums.rr_shared)
            A = hessian(sums, thread, first_thread)  # this thread's rows of JᵀJ and its -Jᵀr
            neg_Jtr = -compute_gradient(sums, thread, first_thread)
            step, predicted = solve(A, neg_Jtr, lam, thread, first_thread, shared_factor)
            value_new, _taken = integrate(var, value, step, mask, has_mask, clamp, clamp_lims, thread, first_thread)
            pre_new = precompute(var, thread, first_thread, value_new)
            k_new = state(var, b, batch_size, thread, first_thread, mask, has_mask, value_new, pre_new)
            sums_new = residual_terms(terms, k_new, Sums(), shared_vec4, shared_int)
            cost_new = 0.5 * (group_sum(sums_new.rr, threads) + sums_new.rr_shared)
            accepted = lm_accepted(cost, cost_new, predicted, rho_min, gain_eps)
            if accepted:
                value = value_new
                pre = pre_new
                cost_cur = cost_new
                if wp.static(EPI):
                    if thread_in_warp % G == 0 and live:  # (its problem's first thread; a padding row's: none)
                        epilogue(epilogue_args, b)
            else:
                cost_cur = cost
            lam = lm_damping(lam, accepted, lam_factor, lam_bounds[0], lam_bounds[1])
            last_accepted = wp.where(accepted, 1, 0)
            if wp.static(EPI):
                sync()  # (its updates seen by every thread)
        if wp.static(G > threads):  # (the first copy stores; the copies' are alike)
            live = live and thread_in_warp % G < threads
        if live:
            store(var, b, thread, value)
        if thread == 0 and live:
            costs[b] = cost_cur
            lams[b] = lam
            accepted_out[b] = last_accepted

    return opt._fused._build_fused_kernel(key, iterate)


def _kernel_thread(opt: Any, key: tuple, integrate: Any, args: Any) -> wp.Kernel:
    """LM's kernel: a problem a thread, its JᵀJ and -Jᵀr rows in memory, solved by Cholesky."""
    args_type, p = args._cls, opt._fused._policy  # the variable's device args
    load, store, precompute = opt._fused._load, opt._fused._store, opt._fused._precompute
    CostArgs, jacobian_terms, residual_terms = opt._fused._term_funcs
    Sums, D = opt._fused._backend.sums(None), p.tangent_dim
    S4, SI = p.scratch  # (the terms' shared memory: a problem's)
    VD, VD64 = wp.types.vector(D, wp.float32), wp.types.vector(D, wp.float64)
    HOLD = "q" in args_type.vars  # (a variable clamping its values `q`: its last tangent entries)
    EPI, Epilogue = opt.epilogue is not None, opt.epilogue[1]._cls if opt.epilogue else int  # (its owner's)
    epilogue: Any = opt.epilogue[0] if EPI else None

    def iterate_cpu(
        var: args_type,
        terms: CostArgs,
        mask: wp.array1d(dtype=wp.float32),
        has_mask: int,
        clamp: int,
        clamp_lims: wp.array2d(dtype=wp.float32),
        iters: int,
        costs: wp.array1d(dtype=wp.float32),
        lams: wp.array1d(dtype=wp.float32),
        rho_min: float,
        gain_eps: float,
        lam_factor: float,
        lam_bounds: wp.vec2,  # (the damping's least and most)
        accepted_out: wp.array1d(dtype=wp.int32),  # whether each problem took its last step
        batch_size: int,
        epilogue_args: Epilogue,  # (its owner's, `LMOptimizer.epilogue`)
        jtj: wp.array3d(dtype=wp.float64),
        jtr: wp.array2d(dtype=wp.float64),
    ):
        b = wp.tid()
        k = precompute(var, load(var, b, batch_size, mask, has_mask))
        lam = lams[b]
        cost_cur = costs[b]
        shared_vec4 = wp.tile_zeros(shape=(S4,), dtype=wp.vec4, storage="shared")
        shared_int = wp.tile_zeros(shape=(SI,), dtype=wp.int32, storage="shared")
        last_accepted = int(0)
        fresh, cost = int(0), float(0.0)  # (JᵀJ, -Jᵀr and the cost at k: kept while its steps are turned down)
        for _it in range(iters):
            s = Sums()
            s.JtJ = jtj
            s.neg_Jtr = jtr
            s.row = b
            if fresh == 0:
                for i in range(D):
                    jtr[b, i] = wp.float64(0.0)
                    for c in range(i + 1):
                        jtj[b, i, c] = wp.float64(0.0)
                s = jacobian_terms(terms, k, s, shared_vec4, shared_int)
                cost = 0.5 * s.rr
                # an entry at a limit the descent pushes past holds (LMOptimizer's projected Newton)
                if wp.static(HOLD):
                    if clamp != 0:
                        for i in range(clamp_lims.shape[0]):
                            c = D - clamp_lims.shape[0] + i
                            g = -wp.float32(jtr[b, c])
                            if held_at_limit(k.q[i], clamp_lims[i, 0], clamp_lims[i, 1], g):
                                for m in range(D):
                                    jtj[b, wp.max(c, m), wp.min(c, m)] = wp.float64(0.0)
                                jtr[b, c] = wp.float64(0.0)
            # δ = -(JᵀJ + λI)⁻¹ Jᵀr: JᵀJ + λI = L Lᵀ, L y = -Jᵀr, Lᵀ δ = y (Lᵀ above JᵀJ, kept below it)
            y, ld, lam64 = VD64(), VD64(), wp.float64(lam)  # (float64, as its sums)
            for j in range(D):
                d = jtj[b, j, j] + lam64
                for c in range(j):
                    d -= jtj[b, c, j] * jtj[b, c, j]
                ld[j] = wp.float64(1.0) / wp.sqrt(wp.max(d, wp.float64(1.0e-20)))  # (1 / L_jj: one divide)
                for i in range(j + 1, D):
                    v = jtj[b, i, j]
                    for c in range(j):
                        v -= jtj[b, c, i] * jtj[b, c, j]
                    jtj[b, j, i] = v * ld[j]
                v = jtr[b, j]
                for c in range(j):
                    v -= jtj[b, c, j] * y[c]
                y[j] = v * ld[j]
            step64, step = VD64(), VD()
            predicted64 = wp.float64(0.0)
            for jj in range(D):
                j = D - 1 - jj
                v = y[j]
                for i in range(j + 1, D):
                    v -= jtj[b, j, i] * step64[i]
                step64[j] = v * ld[j]
                step[j] = wp.float32(step64[j])
                predicted64 += step64[j] * (lam64 * step64[j] + jtr[b, j])
            predicted = wp.float32(0.5) * wp.float32(predicted64)  # its predicted reduction ½ δᵀ(λδ - Jᵀr)
            k_new = precompute(var, integrate(var, k, step, clamp, clamp_lims))
            s.rr = 0.0
            s = residual_terms(terms, k_new, s, shared_vec4, shared_int)  # (its ‖r‖² alone)
            cost_new = 0.5 * s.rr
            accepted = lm_accepted(cost, cost_new, predicted, rho_min, gain_eps)
            if accepted:
                k = k_new
                cost_cur = cost_new
                fresh = 0
                if wp.static(EPI):
                    epilogue(epilogue_args, b)
            else:
                cost_cur = cost
                fresh = 1
            lam = lm_damping(lam, accepted, lam_factor, lam_bounds[0], lam_bounds[1])
            last_accepted = wp.where(accepted, 1, 0)
        store(var, k)
        costs[b] = cost_cur
        lams[b] = lam
        accepted_out[b] = last_accepted

    return opt._fused._build_fused_kernel(key, iterate_cpu)
