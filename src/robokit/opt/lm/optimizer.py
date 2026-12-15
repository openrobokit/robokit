# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
"""Levenberg-Marquardt solvers that solve their linear systems by Cholesky or matrix-free conjugate gradients."""

import zlib
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.opt.optimizer import (
    Cost,
    EagerCost,
    Optimizer,
    OptimizerConfig,
    ResidualCost,
    _jtr_kernel,
    _launch_strided_cost,
    warming,
)
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import struct_key, wp_device_type


TILE_THREADS = 32
# Above _LM_FUSED_MAX_ENTRIES (rows x dofs) the fused solve overflows shared memory; stream J in _LM_SOLVE_CHUNK rows.
_LM_SOLVE_CHUNK = 64
_LM_FUSED_MAX_ENTRIES = 512 * 32
_CG_EPS = 1e-8
_KERNEL_CACHE: Dict[tuple, Any] = {}


def _cholesky_kernel(D: int, bandwidth: int):
    """Build the kernel that solves `(JᵀJ+λI)δ = -Jᵀr` and its predicted reduction in one or banded 16x16 tiles."""
    dense = D <= 47  # one tile factors JᵀJ up to 47 DOFs; beyond, banded 16x16 tiles are faster and one stops fitting
    key = ("chol", D) if dense else ("chol", D, bandwidth)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    tangent_dim, band_blocks = wp.constant(D), wp.constant((bandwidth + 15) // 16)

    def dense_cholesky(  # pragma: no cover (a Warp kernel body)
        JtJ: wp.array3d(dtype=wp.float32),
        Jtr: wp.array3d(dtype=wp.float32),
        lm_lambda: wp.array1d(dtype=wp.float32),
        delta_out: wp.array2d(dtype=wp.float32),
        pred_out: wp.array1d(dtype=wp.float32),
    ):
        batch_idx = wp.tid()
        lam = lm_lambda[batch_idx]
        A = wp.tile_load(JtJ[batch_idx], shape=(tangent_dim, tangent_dim))
        diag = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            diag[i] = lam
        A = wp.tile_diag_add(A, diag)
        g_col = wp.tile_load(Jtr[batch_idx], shape=(tangent_dim, 1))
        g = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            g[i] = g_col[i, 0]
        delta = wp.tile_cholesky_solve(wp.tile_cholesky(A), wp.tile_map(wp.neg, g))
        wp.tile_store(delta_out[batch_idx], delta)
        lam_delta = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            lam_delta[i] = lam * delta[i]
        pred_out[batch_idx] = (
            wp.float32(0.5) * wp.tile_sum(wp.tile_map(wp.mul, delta, wp.tile_map(wp.sub, lam_delta, g)))[0]
        )

    def banded_cholesky(  # pragma: no cover (a Warp kernel body)
        JtJ: wp.array3d(dtype=wp.float32),
        Jtr: wp.array3d(dtype=wp.float32),
        lm_lambda: wp.array1d(dtype=wp.float32),
        delta_out: wp.array2d(dtype=wp.float32),
        pred_out: wp.array1d(dtype=wp.float32),
    ):
        batch_idx = wp.tid()
        lam = lm_lambda[batch_idx]
        # Factor small tiles in place so long trajectories do not exhaust shared memory.
        for j in range((tangent_dim + 15) // 16):
            A = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * j, 16 * j))
            for k in range(wp.max(0, j - band_blocks), j):
                L = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * j, 16 * k))
                wp.tile_matmul(-L, wp.tile_transpose(L), A)
            for d in range(16):
                A[d, d] = A[d, d] + lam
            diagonal = wp.tile_cholesky(A)
            wp.tile_store(JtJ[batch_idx], diagonal, offset=(16 * j, 16 * j))
            for i in range(j + 1, wp.min((tangent_dim + 15) // 16, j + band_blocks + 1)):
                Aij = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * i, 16 * j))
                for k in range(wp.max(0, i - band_blocks), j):
                    Lik = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * i, 16 * k))
                    Ljk = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * j, 16 * k))
                    wp.tile_matmul(-Lik, wp.tile_transpose(Ljk), Aij)
                Lij = wp.tile_transpose(wp.tile_lower_solve(diagonal, wp.tile_transpose(Aij)))
                wp.tile_store(JtJ[batch_idx], Lij, offset=(16 * i, 16 * j))
        for i in range((tangent_dim + 15) // 16):
            forward_rhs = -wp.tile_load(Jtr[batch_idx], shape=(16, 1), offset=(16 * i, 0))
            for j in range(wp.max(0, i - band_blocks), i):
                forward_L = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * i, 16 * j))
                y = wp.tile_reshape(wp.tile_load(delta_out[batch_idx], shape=(16,), offset=(16 * j,)), shape=(16, 1))
                wp.tile_matmul(-forward_L, y, forward_rhs)
            forward_diagonal = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * i, 16 * i))
            for d in range(16):
                if 16 * i + d >= tangent_dim:
                    forward_diagonal[d, d] = wp.sqrt(lam)
            y = wp.tile_lower_solve(forward_diagonal, forward_rhs)
            wp.tile_store(delta_out[batch_idx], wp.tile_reshape(y, shape=(16,)), offset=(16 * i,))
        pred = wp.float32(0.0)
        for reverse in range((tangent_dim + 15) // 16):
            i = (tangent_dim + 15) // 16 - 1 - reverse
            back_rhs = wp.tile_reshape(wp.tile_load(delta_out[batch_idx], shape=(16,), offset=(16 * i,)), shape=(16, 1))
            for j in range(i + 1, wp.min((tangent_dim + 15) // 16, i + band_blocks + 1)):
                Lji = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * j, 16 * i))
                x = wp.tile_reshape(wp.tile_load(delta_out[batch_idx], shape=(16,), offset=(16 * j,)), shape=(16, 1))
                wp.tile_matmul(-wp.tile_transpose(Lji), x, back_rhs)
            back_diagonal = wp.tile_load(JtJ[batch_idx], shape=(16, 16), offset=(16 * i, 16 * i))
            for d in range(16):
                if 16 * i + d >= tangent_dim:
                    back_diagonal[d, d] = wp.sqrt(lam)
            x = wp.tile_reshape(wp.tile_upper_solve(wp.tile_transpose(back_diagonal), back_rhs), shape=(16,))
            wp.tile_store(delta_out[batch_idx], x, offset=(16 * i,))
            g = wp.tile_reshape(wp.tile_load(Jtr[batch_idx], shape=(16, 1), offset=(16 * i, 0)), shape=(16,))
            pred += wp.float32(0.5) * wp.tile_sum(wp.tile_map(wp.mul, x, lam * x - g))[0]
        pred_out[batch_idx] = pred

    cholesky = dense_cholesky if dense else banded_cholesky
    cholesky.__name__ = cholesky.__qualname__ = f"_lm_chol_{D}" if dense else f"_lm_chol_{D}_bw{bandwidth}"
    kernel = wp.kernel(enable_backward=False, module="unique")(cholesky)
    _KERNEL_CACHE[key] = kernel
    return kernel


def _get_jtj_kernels(max_cols: int, max_nnz: int) -> tuple:  # pragma: no cover (CUDA only)
    """`JᵀJ`, `Jᵀr` from the merged sparse Jacobian via slot tables, for the fused `linear_solver="cg"`."""
    key = ("jtj", max_cols, max_nnz)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    def dense(
        values: wp.array2d(dtype=wp.float32),
        residuals: wp.array2d(dtype=wp.float32),
        local: wp.array1d(dtype=wp.int32),
        row_starts: wp.array1d(dtype=wp.int32),
        group_row: wp.array1d(dtype=wp.int32),
        group_rows: wp.array1d(dtype=wp.int32),
        group_cols: wp.array2d(dtype=wp.int32),
        group_ncols: wp.array1d(dtype=wp.int32),
        group_slot: wp.array2d(dtype=wp.int32),
        H: wp.array2d(dtype=wp.float32),
        g: wp.array2d(dtype=wp.float32),
    ):
        b, group, thread = wp.tid()  # pyright: ignore[reportAssignmentType]
        num_rows = group_rows[group]
        row = group_row[group] + wp.min(thread, num_rows - 1)
        start = row_starts[row]
        end = row_starts[row + 1]
        # every thread writes alike (a shared write synchronizes the block); past its row's end, its last entry again
        J = wp.tile_zeros(shape=(32, max_cols), dtype=wp.float32, storage="shared")
        r_group = wp.tile_zeros(shape=(32, 1), dtype=wp.float32, storage="shared")
        for k in range(wp.static(max_nnz)):
            a = wp.max(wp.min(start + k, end - 1), 0)
            J[thread, local[a]] = wp.where(thread < num_rows, values[b, a], 0.0)
        r_group[thread, 0] = wp.where(thread < num_rows, residuals[b, row], 0.0)
        JtJ = wp.tile_zeros(shape=(max_cols, max_cols), dtype=wp.float32, storage="shared")
        wp.tile_matmul(wp.tile_transpose(J), J, JtJ)
        Jtr = wp.tile_zeros(shape=(max_cols, 1), dtype=wp.float32, storage="shared")
        wp.tile_matmul(wp.tile_transpose(J), r_group, Jtr)
        num_cols = group_ncols[group]
        for idx in range(thread, num_cols * num_cols, 32):
            i = idx // num_cols
            j = idx - i * num_cols
            slot = group_slot[group, i * max_cols + j]
            if slot >= 0:  # columns no row shares have no slot; their sums are 0
                wp.atomic_add(H, b, slot, JtJ[i, j])
        for i in range(thread, num_cols, 32):
            wp.atomic_add(g, b, group_cols[group, i], Jtr[i, 0])

    def sparse(
        values: wp.array2d(dtype=wp.float32),
        residuals: wp.array2d(dtype=wp.float32),
        cols: wp.array1d(dtype=wp.int32),
        row_starts: wp.array1d(dtype=wp.int32),
        rows: wp.array1d(dtype=wp.int32),
        pair_start: wp.array1d(dtype=wp.int32),
        pairs: wp.array2d(dtype=wp.int32),
        H: wp.array2d(dtype=wp.float32),
        g: wp.array2d(dtype=wp.float32),
    ):
        b, k = wp.tid()  # pyright: ignore[reportAssignmentType]
        row = rows[k]
        res = residuals[b, row]
        for a in range(row_starts[row], row_starts[row + 1]):
            wp.atomic_add(g, b, cols[a], values[b, a] * res)
        for q in range(pair_start[k], pair_start[k + 1]):  # (nonzero, nonzero, slot)
            if pairs[q, 2] >= 0:
                wp.atomic_add(H, b, pairs[q, 2], values[b, pairs[q, 0]] * values[b, pairs[q, 1]])

    kernels = []
    for fn in (dense, sparse):
        fn.__name__ = fn.__qualname__ = f"_lm_jtj_{fn.__name__}_{max_cols}_{max_nnz}"
        kernels.append(wp.kernel(enable_backward=False, module="unique")(fn))
    _KERNEL_CACHE[key] = tuple(kernels)
    return _KERNEL_CACHE[key]


@wp.kernel(enable_backward=False, module="unique")
def _sparse_cg_kernel(
    H: wp.array2d(dtype=wp.float32),
    width: int,
    cols: wp.array1d(dtype=wp.int32),
    gradient: wp.array2d(dtype=wp.float32),
    lm_lambda: wp.array1d(dtype=wp.float32),
    iters: int,
    eps: float,
    r: wp.array2d(dtype=wp.float32),
    p: wp.array2d(dtype=wp.float32),
    Ap: wp.array2d(dtype=wp.float32),
    delta: wp.array2d(dtype=wp.float32),
    pred: wp.array1d(dtype=wp.float32),
):
    """`_compute_sparse_delta`'s CG on `(JᵀJ + λI) δ = -Jᵀr`, a block a problem, `JᵀJ` stored ELL-style."""
    b, t = wp.tid()  # pyright: ignore[reportAssignmentType]
    D = gradient.shape[1]
    lam = lm_lambda[b]
    part = float(0.0)
    for i in range(t, D, wp.block_dim()):
        v = -gradient[b, i]
        r[b, i] = v
        p[b, i] = v
        delta[b, i] = 0.0
        part += v * v
    rTr = wp.tile_sum(wp.tile(part))[0]
    for _ in range(iters):
        part = float(0.0)
        for i in range(t, D, wp.block_dim()):
            acc = lam * p[b, i]
            for k in range(width):
                acc += H[b, k * D + i] * p[b, cols[k * D + i]]
            Ap[b, i] = acc
            part += p[b, i] * acc
        alpha = rTr / (wp.tile_sum(wp.tile(part))[0] + eps)
        part = float(0.0)
        for i in range(t, D, wp.block_dim()):
            delta[b, i] = delta[b, i] + alpha * p[b, i]
            v = r[b, i] - alpha * Ap[b, i]
            r[b, i] = v
            part += v * v
        new_rTr = wp.tile_sum(wp.tile(part))[0]
        beta = new_rTr / (rTr + eps)
        rTr = new_rTr
        for i in range(t, D, wp.block_dim()):
            p[b, i] = r[b, i] + beta * p[b, i]
        wp.tile_sum(wp.tile(float(0.0)))  # the next product reads every thread's p
    # the undamped Gauss-Newton reduction -gᵀδ - ½δᵀJᵀJδ, as `compute_predicted_reduction_fixed_kernel`
    part = float(0.0)
    for i in range(t, D, wp.block_dim()):
        acc = float(0.0)
        for k in range(width):
            acc += H[b, k * D + i] * delta[b, cols[k * D + i]]
        part += -delta[b, i] * gradient[b, i] - 0.5 * delta[b, i] * acc
    total = wp.tile_sum(wp.tile(part))[0]
    if t == 0:
        pred[b] = total


def _build_jtj_tables(  # pragma: no cover (CUDA only)
    row_starts: np.ndarray, cols: np.ndarray, max_cols: int, min_nnz: int, slot: Callable
) -> tuple:
    """`_get_jtj_kernels`' tables: dense row groups (at least `min_nnz` columns) and per-pair slots for the rest."""
    num_rows = len(row_starts) - 1
    nnz = np.diff(row_starts)
    local = np.zeros(len(cols), np.int64)
    first, count, group_cols, ncols, sparse, pairs, pair_start = [], [], [], [], [], [], [0]
    r = 0
    while r < num_rows:
        if nnz[r] < min_nnz:
            idx = np.arange(row_starts[r], row_starts[r + 1])
            left, right = np.repeat(idx, len(idx)), np.tile(idx, len(idx))
            pairs.append(np.stack([left, right, slot(cols[left], cols[right])], 1))
            pair_start.append(pair_start[-1] + len(left))
            sparse.append(r)
            r += 1
            continue
        union = set(cols[row_starts[r] : row_starts[r + 1]].tolist())
        n = 1
        while r + n < num_rows and n < 32 and nnz[r + n] >= min_nnz:
            grown = union | set(cols[row_starts[r + n] : row_starts[r + n + 1]].tolist())
            if len(grown) > max_cols:
                break
            union, n = grown, n + 1
        ordered = sorted(union)
        position = {c: i for i, c in enumerate(ordered)}
        span = slice(row_starts[r], row_starts[r + n])
        local[span] = [position[c] for c in cols[span].tolist()]
        first.append(r)
        count.append(n)
        group_cols.append(ordered + [ordered[-1]] * (max_cols - len(ordered)))
        ncols.append(len(ordered))
        r += n
    group_cols = np.array(group_cols, np.int64).reshape(-1, max_cols)
    group_slots = slot(np.repeat(group_cols, max_cols, axis=1), np.tile(group_cols, (1, max_cols)))
    group_slots = group_slots.reshape(-1, max_cols * max_cols)
    num_cols = np.array(ncols, np.int64)[:, None]
    entries = np.arange(max_cols * max_cols)[None]
    group_slots[(entries // max_cols >= num_cols) | (entries % max_cols >= num_cols)] = -1
    return (
        np.array(first, np.int64),
        np.array(count, np.int64),
        group_cols,
        num_cols[:, 0] if len(num_cols) else np.zeros(0, np.int64),
        group_slots,
        local,
        np.array(sparse, np.int64),
        np.array(pair_start, np.int64),
        np.concatenate(pairs) if pairs else np.zeros((0, 3), np.int64),
    )


def _solve_kernel(R: int, D: int):  # pragma: no cover (CUDA only)
    """Fused fast-path kernel: wide `J`/`r` + λ → δ, pred_reduction, costs, `JᵀJ`/`Jᵀr` tile-local, no streaming."""
    key = ("solve", R, D)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    residual_dim, tangent_dim = wp.constant(R), wp.constant(D)

    def solve(  # pragma: no cover (a Warp kernel body)
        jacobians: wp.array3d(dtype=wp.float32),
        residuals_col: wp.array3d(dtype=wp.float32),
        lm_lambda: wp.array1d(dtype=wp.float32),
        costs_out: wp.array1d(dtype=wp.float32),
        delta_out: wp.array2d(dtype=wp.float32),
        pred_out: wp.array1d(dtype=wp.float32),
    ):
        batch_idx = wp.tid()
        lam = lm_lambda[batch_idx]
        J = wp.tile_load(jacobians[batch_idx], shape=(residual_dim, tangent_dim))
        r = wp.tile_load(residuals_col[batch_idx], shape=(residual_dim, 1))
        Jt = wp.tile_transpose(J)
        H = wp.tile_zeros(shape=(tangent_dim, tangent_dim), dtype=wp.float32)
        wp.tile_matmul(Jt, J, H)
        diag = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            diag[i] = lam
        A = wp.tile_diag_add(H, diag)
        g_col = wp.tile_zeros(shape=(tangent_dim, 1), dtype=wp.float32)
        wp.tile_matmul(Jt, r, g_col)
        g = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            g[i] = g_col[i, 0]
        delta = wp.tile_cholesky_solve(wp.tile_cholesky(A), wp.tile_map(wp.neg, g))
        wp.tile_store(delta_out[batch_idx], delta)
        lam_delta = wp.tile_zeros(shape=(tangent_dim,), dtype=wp.float32)
        for i in range(tangent_dim):
            lam_delta[i] = lam * delta[i]
        pred_out[batch_idx] = (
            wp.float32(0.5) * wp.tile_sum(wp.tile_map(wp.mul, delta, wp.tile_map(wp.sub, lam_delta, g)))[0]
        )
        rr = wp.tile_zeros(shape=(1, 1), dtype=wp.float32)
        wp.tile_matmul(wp.tile_transpose(r), r, rr)
        costs_out[batch_idx] = wp.float32(0.5) * rr[0, 0]

    solve.__name__ = solve.__qualname__ = f"_lm_solve_{R}x{D}"
    kernel = wp.kernel(enable_backward=False, module="unique")(solve)
    _KERNEL_CACHE[key] = kernel
    return kernel


def _accum_kernel_chunked(D: int, C: int):  # pragma: no cover (CUDA only)
    """Accumulate `JᵀJ`/`Jᵀr`/cost one CxD block at a time to bound shared memory; `_cholesky_kernel` solves."""
    key = ("accum_chunked", D, C)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    tangent_dim, chunk_size = wp.constant(D), wp.constant(C)

    def accumulate(  # pragma: no cover (a Warp kernel body)
        jacobians: wp.array4d(dtype=wp.float32),
        residuals_col: wp.array4d(dtype=wp.float32),
        num_chunks: wp.int32,
        JtJ: wp.array3d(dtype=wp.float32),
        Jtr: wp.array3d(dtype=wp.float32),
        costs: wp.array1d(dtype=wp.float32),
    ):
        batch_idx = wp.tid()
        H = wp.tile_zeros(shape=(tangent_dim, tangent_dim), dtype=wp.float32)
        g = wp.tile_zeros(shape=(tangent_dim, 1), dtype=wp.float32)
        rr = wp.tile_zeros(shape=(1, 1), dtype=wp.float32)
        for c in range(num_chunks):
            J_chunk = wp.tile_load(jacobians[batch_idx, c], shape=(chunk_size, tangent_dim))
            r_chunk = wp.tile_load(residuals_col[batch_idx, c], shape=(chunk_size, 1))
            Jt_chunk = wp.tile_transpose(J_chunk)
            wp.tile_matmul(Jt_chunk, J_chunk, H)
            wp.tile_matmul(Jt_chunk, r_chunk, g)
            wp.tile_matmul(wp.tile_transpose(r_chunk), r_chunk, rr)
        wp.tile_store(JtJ[batch_idx], H)
        wp.tile_store(Jtr[batch_idx], g)
        costs[batch_idx] = wp.float32(0.5) * rr[0, 0]

    accumulate.__name__ = accumulate.__qualname__ = f"_lm_accum_chunked_c{C}x{D}"
    kernel = wp.kernel(enable_backward=False, module="unique")(accumulate)
    _KERNEL_CACHE[key] = kernel
    return kernel


@wp.kernel
def _accum64_kernel(  # pragma: no cover (a Warp kernel body)
    jacobians: wp.array3d(dtype=wp.float32),
    residuals: wp.array2d(dtype=wp.float32),
    rows: int,
    JtJ: wp.array3d(dtype=wp.float64),
    Jtr: wp.array3d(dtype=wp.float64),
    costs: wp.array1d(dtype=wp.float32),
):
    # entry (k, l) of [J r]ᵀ[J r]'s lower triangle over `rows` rows, in float64: JᵀJ, then Jᵀr (k == D), then rᵀr
    b, chunk, pair = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    D = jacobians.shape[2]
    k = int((wp.sqrt(float(8 * pair + 1)) - 1.0) * 0.5)  # row k holds pairs k(k+1)/2 to k(k+1)/2 + k
    while k * (k + 1) // 2 > pair:
        k -= 1
    while (k + 1) * (k + 2) // 2 <= pair:
        k += 1
    l = pair - k * (k + 1) // 2
    total = wp.float64(0.0)
    for j in range(chunk * rows, wp.min(chunk * rows + rows, jacobians.shape[1])):
        x, y = float(residuals[b, j]), float(residuals[b, j])
        if k < D:
            x = float(jacobians[b, j, k])
        if l < D:
            y = float(jacobians[b, j, l])
        total += wp.float64(x) * wp.float64(y)
    if k < D:
        wp.atomic_add(JtJ, b, k, l, total)
    elif l < D:
        wp.atomic_add(Jtr, b, l, 0, total)
    else:
        wp.atomic_add(costs, b, wp.float32(wp.float64(0.5) * total))


@wp.func
def _cholesky64_solve(  # pragma: no cover (a Warp function body)
    JtJ: wp.array3d(dtype=wp.float64), g: wp.array3d(dtype=wp.float64), b: int, lam: wp.float64
):
    # (JᵀJ+λI)δ = -g in place, JᵀJ into its factor and g into δ; a direction dependent at float32's precision steps 0
    D = JtJ.shape[1]
    for k in range(D):
        s = JtJ[b, k, k] + lam
        for p in range(k):
            s -= JtJ[b, k, p] * JtJ[b, k, p]
        d = wp.float64(1e300)
        if s - lam > wp.float64(1e-14) * JtJ[b, k, k]:  # the pivot without its damping
            d = wp.sqrt(s)
        JtJ[b, k, k] = d
        for r in range(k + 1, D):
            t = JtJ[b, r, k]
            for p in range(k):
                t -= JtJ[b, r, p] * JtJ[b, k, p]
            JtJ[b, r, k] = t / d
    for k in range(D):
        t = -g[b, k, 0]
        for p in range(k):
            t -= JtJ[b, k, p] * g[b, p, 0]
        g[b, k, 0] = t / JtJ[b, k, k]
    for back in range(D):
        k = D - 1 - back
        t = g[b, k, 0]
        for p in range(k + 1, D):
            t -= JtJ[b, p, k] * g[b, p, 0]
        g[b, k, 0] = t / JtJ[b, k, k]


@wp.kernel(enable_backward=False)
def _cholesky64_tiled_kernel(  # pragma: no cover (a Warp kernel body)
    JtJ: wp.array3d(dtype=wp.float64),
    Jtr: wp.array3d(dtype=wp.float64),
    lm_lambda: wp.array1d(dtype=wp.float32),
    factor: wp.array3d(dtype=wp.float64),
    step: wp.array3d(dtype=wp.float64),
):
    # many DOFs: JᵀJ+λI = L Lᵀ into `factor` by 16x16 tiles, a thread block a problem, then L Lᵀ δ = -Jᵀr into `step`
    b = wp.tid()
    D, lam = JtJ.shape[1], wp.float64(lm_lambda[b])
    nb = (D + 15) // 16
    for j in range(nb):
        A = wp.tile_load(JtJ[b], shape=(16, 16), offset=(16 * j, 16 * j))
        for k in range(j):
            L_jk = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * j, 16 * k))
            wp.tile_matmul(-L_jk, wp.tile_transpose(L_jk), A)
        for d in range(16):  # padding: 1 on the diagonal
            if 16 * j + d < D:
                A[d, d] = A[d, d] + lam
            else:
                A[d, d] = wp.float64(1.0)
        L_jj = wp.tile_cholesky(A)
        wp.tile_store(factor[b], L_jj, offset=(16 * j, 16 * j))
        for r in range(j + 1, nb):
            A_rj = wp.tile_load(JtJ[b], shape=(16, 16), offset=(16 * r, 16 * j))
            for k in range(j):
                L_rk = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * r, 16 * k))
                L_jk2 = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * j, 16 * k))
                wp.tile_matmul(-L_rk, wp.tile_transpose(L_jk2), A_rj)
            L_rj = wp.tile_transpose(wp.tile_lower_solve(L_jj, wp.tile_transpose(A_rj)))
            wp.tile_store(factor[b], L_rj, offset=(16 * r, 16 * j))
    for j in range(nb):  # L z = -Jᵀr
        rhs = -wp.tile_load(Jtr[b], shape=(16, 1), offset=(16 * j, 0))
        for k in range(j):
            L_jk3 = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * j, 16 * k))
            z_k = wp.tile_load(step[b], shape=(16, 1), offset=(16 * k, 0))
            wp.tile_matmul(-L_jk3, z_k, rhs)
        L_d = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * j, 16 * j))
        for d in range(16):
            if 16 * j + d >= D:
                L_d[d, d] = wp.float64(1.0)
        wp.tile_store(step[b], wp.tile_lower_solve(L_d, rhs), offset=(16 * j, 0))
    for back in range(nb):  # Lᵀ δ = z
        j = nb - 1 - back
        rhs2 = wp.tile_load(step[b], shape=(16, 1), offset=(16 * j, 0))
        for r in range(j + 1, nb):
            L_rj2 = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * r, 16 * j))
            d_r = wp.tile_load(step[b], shape=(16, 1), offset=(16 * r, 0))
            wp.tile_matmul(-wp.tile_transpose(L_rj2), d_r, rhs2)
        L_d2 = wp.tile_load(factor[b], shape=(16, 16), offset=(16 * j, 16 * j))
        for d in range(16):
            if 16 * j + d >= D:
                L_d2[d, d] = wp.float64(1.0)
        wp.tile_store(step[b], wp.tile_upper_solve(wp.tile_transpose(L_d2), rhs2), offset=(16 * j, 0))


@wp.kernel
def _cholesky64_kernel(  # pragma: no cover (a Warp kernel body)
    JtJ: wp.array3d(dtype=wp.float64),
    Jtr: wp.array3d(dtype=wp.float64),
    factor: wp.array3d(dtype=wp.float64),
    step: wp.array3d(dtype=wp.float64),
    lm_lambda: wp.array1d(dtype=wp.float32),
    delta_out: wp.array2d(dtype=wp.float32),
    pred_out: wp.array1d(dtype=wp.float32),
):
    # the tiles' step, unless a pivot shows a dependent direction: then JᵀJ factored again here, pivoted
    b = wp.tid()
    D, lam = JtJ.shape[1], wp.float64(lm_lambda[b])
    pivoted = bool(False)
    for k in range(D):
        if not (factor[b, k, k] * factor[b, k, k] - lam > wp.float64(1e-14) * JtJ[b, k, k]):  # (or NaN)
            pivoted = True
    if pivoted:  # in place
        for k in range(D):
            step[b, k, 0] = Jtr[b, k, 0]
        _cholesky64_solve(JtJ, step, b, lam)
    pred = wp.float64(0.0)  # 0.5 δᵀ(λδ - Jᵀr)
    for k in range(D):
        delta_out[b, k] = wp.float32(step[b, k, 0])
        pred += step[b, k, 0] * (lam * step[b, k, 0] - Jtr[b, k, 0])
    pred_out[b] = wp.float32(wp.float64(0.5) * pred)


def _cholesky64_small_kernel(D: int):
    """Few DOFs, a thread a problem: `_cholesky64_solve` with JᵀJ in registers, then the step's prediction."""
    key = ("chol64", D)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    tangent_dim = wp.constant(D)
    Matrix, Vector = wp.types.matrix(shape=(D, D), dtype=wp.float64), wp.types.vector(length=D, dtype=wp.float64)

    def solve(  # pragma: no cover (a Warp kernel body)
        JtJ: wp.array3d(dtype=wp.float64),
        Jtr: wp.array3d(dtype=wp.float64),
        lm_lambda: wp.array1d(dtype=wp.float32),
        delta_out: wp.array2d(dtype=wp.float32),
        pred_out: wp.array1d(dtype=wp.float32),
    ):
        b = wp.tid()
        lam = wp.float64(lm_lambda[b])
        L, z, inverse = Matrix(), Vector(), Vector()  # inverse: 1 / L's diagonal (float64 division is slow)
        for k in range(tangent_dim):
            z[k] = -Jtr[b, k, 0]
            for l in range(k + 1):
                L[k, l] = JtJ[b, k, l]
        for k in range(tangent_dim):  # JᵀJ + λI = L Lᵀ and L z = -Jᵀr; a direction dependent at float32's steps 0
            s = L[k, k] + lam
            for p in range(k):
                s -= L[k, p] * L[k, p]
            inverse[k] = wp.float64(0.0)
            if s - lam > wp.float64(1e-14) * L[k, k]:  # the pivot without its damping
                inverse[k] = wp.float64(1.0) / wp.sqrt(s)
            for r in range(k + 1, tangent_dim):
                t = L[r, k]
                for p in range(k):
                    t -= L[r, p] * L[k, p]
                L[r, k] = t * inverse[k]
            t = z[k]
            for p in range(k):
                t -= L[k, p] * z[p]
            z[k] = t * inverse[k]
        pred = wp.float64(0.0)
        for back in range(tangent_dim):  # Lᵀ δ = z, and 0.5 δᵀ(λδ - Jᵀr)
            k = tangent_dim - 1 - back
            t = z[k]
            for p in range(k + 1, tangent_dim):
                t -= L[p, k] * z[p]
            z[k] = t * inverse[k]
            delta_out[b, k] = wp.float32(z[k])
            pred += z[k] * (lam * z[k] - Jtr[b, k, 0])
        pred_out[b] = wp.float32(wp.float64(0.5) * pred)

    solve.__name__ = solve.__qualname__ = f"_lm_chol64_{D}"
    kernel = wp.kernel(enable_backward=False, module="unique")(solve)
    _KERNEL_CACHE[key] = kernel
    return kernel


def _accum_kernel(R: int, D: int):
    """Add JᵀJ/Jᵀr/cost; tile rows and columns when a full normal block exceeds shared-memory budget."""
    fits = (R + D + 2) * D + 2 * R <= _LM_FUSED_MAX_ENTRIES
    key = ("accum", R, D) if fits else ("accum_blocks", min(R, _LM_SOLVE_CHUNK))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    if fits:
        residual_dim, tangent_dim = wp.constant(R), wp.constant(D)

        def accumulate(  # pragma: no cover (a Warp kernel body)
            jacobians: wp.array3d(dtype=wp.float32),
            residuals_col: wp.array3d(dtype=wp.float32),
            JtJ: wp.array3d(dtype=wp.float32),
            Jtr: wp.array3d(dtype=wp.float32),
            costs: wp.array1d(dtype=wp.float32),
        ):
            batch_idx = wp.tid()
            J = wp.tile_load(jacobians[batch_idx], shape=(residual_dim, tangent_dim))
            r = wp.tile_load(residuals_col[batch_idx], shape=(residual_dim, 1))
            Jt = wp.tile_transpose(J)
            H = wp.tile_load(JtJ[batch_idx], shape=(tangent_dim, tangent_dim))
            wp.tile_matmul(Jt, J, H)
            wp.tile_store(JtJ[batch_idx], H)
            g = wp.tile_load(Jtr[batch_idx], shape=(tangent_dim, 1))
            wp.tile_matmul(Jt, r, g)
            wp.tile_store(Jtr[batch_idx], g)
            rr = wp.tile_zeros(shape=(1, 1), dtype=wp.float32)
            wp.tile_matmul(wp.tile_transpose(r), r, rr)
            costs[batch_idx] = costs[batch_idx] + wp.float32(0.5) * rr[0, 0]
    else:
        chunk_size, block_size = wp.constant(min(R, _LM_SOLVE_CHUNK)), wp.constant(16)

        def accumulate(  # pragma: no cover (a Warp kernel body)
            jacobians: wp.array3d(dtype=wp.float32),
            residuals_col: wp.array3d(dtype=wp.float32),
            JtJ: wp.array3d(dtype=wp.float32),
            Jtr: wp.array3d(dtype=wp.float32),
            costs: wp.array1d(dtype=wp.float32),
        ):
            batch_idx = wp.tid()
            row_blocks = (jacobians.shape[1] + chunk_size - 1) // chunk_size
            column_blocks = (jacobians.shape[2] + block_size - 1) // block_size
            rr = wp.tile_zeros(shape=(1, 1), dtype=wp.float32)
            for row in range(row_blocks):
                r = wp.tile_load(residuals_col[batch_idx], shape=(chunk_size, 1), offset=(row * chunk_size, 0))
                wp.tile_matmul(wp.tile_transpose(r), r, rr)
                for i in range(column_blocks):
                    Ji = wp.tile_load(
                        jacobians[batch_idx], shape=(chunk_size, block_size), offset=(row * chunk_size, i * block_size)
                    )
                    Jt_i = wp.tile_transpose(Ji)
                    g = wp.tile_load(Jtr[batch_idx], shape=(block_size, 1), offset=(i * block_size, 0))
                    wp.tile_matmul(Jt_i, r, g)
                    wp.tile_store(Jtr[batch_idx], g, offset=(i * block_size, 0))
                    for j in range(column_blocks):
                        Jj = wp.tile_load(
                            jacobians[batch_idx],
                            shape=(chunk_size, block_size),
                            offset=(row * chunk_size, j * block_size),
                        )
                        H = wp.tile_load(
                            JtJ[batch_idx], shape=(block_size, block_size), offset=(i * block_size, j * block_size)
                        )
                        wp.tile_matmul(Jt_i, Jj, H)
                        wp.tile_store(JtJ[batch_idx], H, offset=(i * block_size, j * block_size))
            costs[batch_idx] = costs[batch_idx] + wp.float32(0.5) * rr[0, 0]

    accumulate.__name__ = accumulate.__qualname__ = f"_lm_accum_{R}x{D}" if fits else f"_lm_accum_blocks_{chunk_size}"
    kernel = wp.kernel(enable_backward=False, module="unique")(accumulate)
    _KERNEL_CACHE[key] = kernel
    return kernel


@wp.func
def lm_accepted(cost: float, cost_new: float, pred: float, rho_min: float, gain_eps: float) -> bool:
    """LM's gain-ratio test: a predicted decrease, the actual one at least `rho_min` of it."""
    accepted = pred > 0.0
    if accepted:
        accepted = (cost - cost_new) / (pred + gain_eps) >= rho_min
    return accepted


@wp.func
def lm_damping(lam: float, accepted: bool, factor: float, lo: float, hi: float) -> float:
    """LM's damping after a step: down by `factor` once accepted (not below `lo`), else up (within [lo, hi])."""
    return wp.where(accepted, wp.max(lam / factor, lo), wp.clamp(lam * factor, lo, hi))


def _accept_kernel(R: int):  # pragma: no cover (CUDA only)
    """Fused accept/reject on proposed residuals: inlines `0.5‖r_prop‖²`, rho check, λ update, cost write, in one."""
    key = ("accept", R)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    residual_dim = wp.constant(R)

    def accept(  # pragma: no cover (a Warp kernel body)
        costs: wp.array1d(dtype=wp.float32),
        r_prop: wp.array2d(dtype=wp.float32),
        pred: wp.array1d(dtype=wp.float32),
        rho_min: wp.float32,
        gain_ratio_epsilon: wp.float32,
        lam_factor: wp.float32,
        lam_lo: wp.float32,
        lam_hi: wp.float32,
        lam: wp.array1d(dtype=wp.float32),
        accepted_out: wp.array1d(dtype=wp.int32),
    ):
        batch_idx = wp.tid()
        rr = wp.float32(0.0)
        for i in range(residual_dim):
            v = r_prop[batch_idx, i]
            rr += v * v
        cost_new = wp.float32(0.5) * rr
        accepted = lm_accepted(costs[batch_idx], cost_new, pred[batch_idx], rho_min, gain_ratio_epsilon)
        accepted_out[batch_idx] = wp.where(accepted, 1, 0)
        lam[batch_idx] = lm_damping(lam[batch_idx], accepted, lam_factor, lam_lo, lam_hi)
        if accepted:
            costs[batch_idx] = cost_new

    accept.__name__ = accept.__qualname__ = f"_lm_accept_r{R}"
    kernel = wp.kernel(enable_backward=False, module="unique")(accept)
    _KERNEL_CACHE[key] = kernel
    return kernel


@wp.kernel(enable_backward=False)
def lm_accept_reject_cost_kernel(
    costs_curr: wp.array1d(dtype=wp.float32),
    costs_prop: wp.array1d(dtype=wp.float32),
    pred_reduction: wp.array1d(dtype=wp.float32),
    rho_min: wp.float32,
    gain_ratio_epsilon: wp.float32,
    lam_factor: wp.float32,
    lam_lo: wp.float32,
    lam_hi: wp.float32,
    lam: wp.array1d(dtype=wp.float32),
    accepted_out: wp.array1d(dtype=wp.int32),
):
    """Streaming-path accept/reject (reads precomputed proposed cost scalar)."""
    batch_idx = wp.tid()
    accepted = lm_accepted(
        costs_curr[batch_idx], costs_prop[batch_idx], pred_reduction[batch_idx], rho_min, gain_ratio_epsilon
    )
    accepted_out[batch_idx] = wp.where(accepted, 1, 0)
    lam[batch_idx] = lm_damping(lam[batch_idx], accepted, lam_factor, lam_lo, lam_hi)
    if accepted:
        costs_curr[batch_idx] = costs_prop[batch_idx]


@wp.func
def held_at_limit(x: float, lo: float, hi: float, g: float) -> bool:
    """An entry at a limit that the descent -g pushes past (projected Newton's active set)."""
    return (x <= lo + 1.0e-6 and g > 0.0) or (x >= hi - 1.0e-6 and g < 0.0)


@wp.kernel(enable_backward=False)
def _hold_columns_kernel(
    J: wp.array3d(dtype=wp.float32),
    r: wp.array2d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
    limits: wp.array2d(dtype=wp.float32),
    first_column: int,
):
    """A held entry's column out of the wide `J`, so its step is zero and the others solve without it."""
    b, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    c = first_column + j
    g = float(0.0)
    for k in range(J.shape[1]):
        g += J[b, k, c] * r[b, k]
    if held_at_limit(x[b, j], limits[j, 0], limits[j, 1], g):
        for k in range(J.shape[1]):
            J[b, k, c] = 0.0


@wp.kernel(enable_backward=False)
def _hold_jtj_kernel(
    H: wp.array3d(dtype=wp.float32),
    g: wp.array3d(dtype=wp.float32),
    x: wp.array2d(dtype=wp.float32),
    limits: wp.array2d(dtype=wp.float32),
    first_column: int,
):
    """A held entry's row and column out of `JᵀJ` and its entry out of `Jᵀr`."""
    b, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    c = first_column + j
    if held_at_limit(x[b, j], limits[j, 0], limits[j, 1], g[b, c, 0]):
        for k in range(H.shape[1]):
            H[b, c, k] = 0.0
            H[b, k, c] = 0.0
        g[b, c, 0] = 0.0


@wp.kernel(enable_backward=False)
def _mask_hessian_kernel(H: wp.array3d(dtype=wp.float32), mask: wp.array1d(dtype=wp.float32)):
    """Zero `JᵀJ` rows and columns for inactive DOFs (symmetric)."""
    batch_idx, i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    H[batch_idx, i, j] = H[batch_idx, i, j] * (mask[i] * mask[j])


# --- conjugate gradients on the sparse Jacobian -------------------------------
@wp.kernel
def sparse_jacobian_mv_parallel_kernel(
    values: wp.array2d(dtype=wp.float32),
    col_indices: wp.array1d(dtype=wp.int32),
    residual_nnz_offsets: wp.array1d(dtype=wp.int32),
    vec: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """`out = J vec`, one thread per residual row."""
    batch_idx, res_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    acc = wp.float32(0.0)
    for nz_idx in range(residual_nnz_offsets[res_idx], residual_nnz_offsets[res_idx + 1]):
        acc += values[batch_idx, nz_idx] * vec[batch_idx, col_indices[nz_idx]]
    out[batch_idx, res_idx] = acc


@wp.kernel
def zero_masked_jacobian_values_kernel(
    values: wp.array2d(dtype=wp.float32),
    col_indices: wp.array1d(dtype=wp.int32),
    active_dof_mask: wp.array1d(dtype=wp.float32),
):
    batch_idx, nz_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    values[batch_idx, nz_idx] = values[batch_idx, nz_idx] * active_dof_mask[col_indices[nz_idx]]


@wp.kernel
def batch_dot_parallel_kernel(
    vec_a: wp.array2d(dtype=wp.float32),
    vec_b: wp.array2d(dtype=wp.float32),
    out: wp.array1d(dtype=wp.float32),
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    wp.atomic_add(out, batch_idx, vec_a[batch_idx, dof_idx] * vec_b[batch_idx, dof_idx])


@wp.kernel
def init_cg_state_parallel_kernel(
    gradient: wp.array2d(dtype=wp.float32),
    r: wp.array2d(dtype=wp.float32),
    p: wp.array2d(dtype=wp.float32),
    rTr: wp.array1d(dtype=wp.float32),
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    val = -gradient[batch_idx, dof_idx]
    r[batch_idx, dof_idx] = val
    p[batch_idx, dof_idx] = val
    wp.atomic_add(rTr, batch_idx, val * val)


@wp.kernel
def update_x_and_r_parallel_kernel(
    x: wp.array2d(dtype=wp.float32),
    p: wp.array2d(dtype=wp.float32),
    r: wp.array2d(dtype=wp.float32),
    Ap: wp.array2d(dtype=wp.float32),
    alpha: wp.array1d(dtype=wp.float32),
    rTr_out: wp.array1d(dtype=wp.float32),
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    a = alpha[batch_idx]
    x_val = x[batch_idx, dof_idx] + a * p[batch_idx, dof_idx]
    r_val = r[batch_idx, dof_idx] - a * Ap[batch_idx, dof_idx]
    x[batch_idx, dof_idx] = x_val
    r[batch_idx, dof_idx] = r_val
    wp.atomic_add(rTr_out, batch_idx, r_val * r_val)


@wp.kernel
def compute_cg_ratio_kernel(
    num: wp.array1d(dtype=wp.float32),
    den: wp.array1d(dtype=wp.float32),
    eps: float,
    copy: int,  # 1: then den = num (beta's step moves new_rTr into rTr)
    out: wp.array1d(dtype=wp.float32),
):
    """CG's alpha = rTr / (pAp + eps) or beta = new_rTr / (rTr + eps)."""
    batch_idx = wp.tid()
    out[batch_idx] = num[batch_idx] / (den[batch_idx] + eps)
    if copy != 0:
        den[batch_idx] = num[batch_idx]


@wp.kernel
def add_lambda_parallel_kernel(
    vec: wp.array2d(dtype=wp.float32),
    lambda_values: wp.array1d(dtype=wp.float32),
    base: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    batch_idx, dof_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[batch_idx, dof_idx] = base[batch_idx, dof_idx] + lambda_values[batch_idx] * vec[batch_idx, dof_idx]


@wp.kernel
def _ell_kernel(
    H: wp.array2d(dtype=wp.float32),
    width: int,
    cols: wp.array1d(dtype=wp.int32),
    vec: wp.array2d(dtype=wp.float32),
    lam: wp.array1d(dtype=wp.float32),
    jtj_vec: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """`out = (JᵀJ + λI) vec` and `jtj_vec = JᵀJ vec`, JᵀJ stored ELL-style: CG on the fused terms' JᵀJ."""
    b, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    D, acc = vec.shape[1], float(0.0)
    for k in range(width):
        acc += H[b, k * D + i] * vec[b, cols[k * D + i]]
    jtj_vec[b, i] = acc
    out[b, i] = acc + lam[b] * vec[b, i]


@wp.kernel
def compute_predicted_reduction_fixed_kernel(
    delta: wp.array2d(dtype=wp.float32),
    gradient: wp.array2d(dtype=wp.float32),
    Av: wp.array2d(dtype=wp.float32),
    out: wp.array1d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    grad_dot = wp.float32(0.0)
    quad_dot = wp.float32(0.0)
    for i in range(delta.shape[1]):
        d = delta[batch_idx, i]
        grad_dot += d * gradient[batch_idx, i]
        quad_dot += d * Av[batch_idx, i]
    out[batch_idx] = -grad_dot - wp.float32(0.5) * quad_dot


@dataclass(frozen=True)
class LMOptimizerConfig(OptimizerConfig):
    lm_lambda: float = 1e-3
    """Initial damping."""
    lambda_factor: float = 2.0
    """Damping divides by this on accept and multiplies on reject."""
    lambda_min: float = 1e-5
    """Smallest damping."""
    lambda_max: float = 1e10
    """Largest damping."""
    rho_min: float = 1e-3
    """Minimum gain ratio rho to accept a step."""
    gain_ratio_epsilon: float = 1e-8
    """Stabilizer in the rho denominator; 0 uses the exact ratio."""
    linear_solver: Literal["cholesky", "cg", "torch_cholesky", "cholesky64"] = "cholesky"
    """Native Cholesky, matrix-free CG, Torch's float64 Cholesky, or JᵀJ and its Cholesky in float64 ("cholesky64")."""
    cg_max_iter: Optional[int] = None
    """CG iterations per step; None: max(4, min(64, tangent_dim // 4))."""
    cg_tol: float = 1e-6
    """Squared CG residual that stops early; checked on the host, so only without CUDA graphs."""
    cg_check_interval: int = 4
    """CG iterations between those host checks."""

    fused: Union[bool, Literal["auto"]] = False
    """Its iterations in one kernel if the factor fits, else its terms in one; can't fuse: raises ("auto": unfused)."""

    def build(
        self, terms: Sequence[Cost], device: wp_device_type, active_dof_mask: Optional[wp.array] = None
    ) -> "LMOptimizer":
        """Torch Cholesky uses eager steps; captured CG runs its fixed `cg_max_iter` iterations."""
        config = replace(self, cuda_graph_mode="none") if self.linear_solver == "torch_cholesky" else self
        return LMOptimizer(terms, config, device, active_dof_mask)


class LMOptimizer(Optimizer):
    """Levenberg-Marquardt solving each step by Cholesky on `JᵀJ` or CG on J; fused: one kernel (`lm/fused.py`)."""

    _config_type = LMOptimizerConfig
    _accumulate = "gauss_newton"
    _hold_limits = True  # steps hold entries at their limits (`QPOptimizer`'s QPs bound them instead)
    # its owner's `(f, args)`: `f(args, b)` (a `wp.func`) once each step problem b takes (fused: in its kernel)
    epilogue: Optional[Tuple[Any, Any]] = None
    _clamps: Optional[bool] = None  # whether its one-kernel build's variable clamps (None: no such build)

    def solve(self, var: VarValues, iteration_callback: Optional[Any] = None) -> Tuple[VarValues, wp.array]:
        """As `Optimizer.solve`; fused in one kernel without a callback: a launch each `early_stopping_interval`."""
        cfg = self.config
        if self._fused is None or iteration_callback is not None or cfg.cuda_graph_mode == "iter":
            return super().solve(var, iteration_callback)
        capturing = self._fused._backend.capturing(self.device)
        self.reset_fused(var)
        if not self.fused or self._step_launches or cfg.max_iter == 0:
            return super().solve(var, iteration_callback)
        from robokit.opt.lm.fused import launch  # (that module builds on this one)

        self._start(var)
        # as unfused: the batch stops once every cost is at most `cost_tol` at a check; a whole-solve graph never
        graph = cfg.cuda_graph_mode == "full" and self.device.is_cuda
        interval = cfg.early_stopping_interval if not capturing and not graph else 0
        for i in range(0, cfg.max_iter, interval or cfg.max_iter):
            launch(self, var, min(interval or cfg.max_iter, cfg.max_iter - i))
            if interval > 0 and bool(np.all(self.costs.numpy() <= cfg.cost_tol)):
                break
        return var, self.costs

    def step_many(self, var: VarValues, num_steps: int) -> None:
        """`num_steps` iterations, fused in one launch (no early stop between them)."""
        if not self.fused or self._step_launches or num_steps <= 1:
            return super().step_many(var, num_steps)
        from robokit.opt.lm.fused import launch  # (that module builds on this one)

        launch(self, var, 0 if self._warming else num_steps)  # (a capture's warmup: its kernel loaded, no step taken)
        self._iter += num_steps

    def _baked(self, var: VarValues) -> tuple:
        """As `Optimizer`'s, with its epilogue: its function (held: its id no other's) and its args' contents."""
        return (*super()._baked(var), self.epilogue and (self.epilogue[0], struct_key(self.epilogue[1])))

    def _ensure_built(self, var: VarValues, rebuild: bool = False) -> None:
        """As `Optimizer`'s, built anew when its variable starts or stops clamping (CUDA's one kernel holds none)."""
        if self._clamps is not None and self._built and self.fused:
            clamps = var.fused_var().clamp_limits(fused=True) is not None
            rebuild, self._clamps = rebuild or clamps != self._clamps, clamps
        super()._ensure_built(var, rebuild)

    def _build_fused(self, var: VarValues) -> None:
        """Fused: the normal equations solved exactly (dense or band Cholesky), in one kernel where its factor fits."""
        f = self._fused
        if self.config.linear_solver == "cholesky64":  # (its kernels' normal equations are float32)
            from robokit.opt.fused.cost import FusionError  # (that module builds on this one)

            raise FusionError("can't fuse: linear_solver='cholesky64' (fused=False runs it unfused)")
        f.build(var)
        f.fused = True
        bands = [t.get_entry_band(term_layout) for t, term_layout in f._fused_terms[2]]  # (None: dense)
        self._entry_band = None if None in bands or not bands else max(bands)
        # one kernel when its dense factor holds there (to 64 threads), unclamped; else (a band) its own launches
        clamps = self._clamps if self._clamps is not None else var.fused_var().clamp_limits(fused=True) is not None
        if f._policy.band is not None or f._width > 64 or clamps:
            f._step_launches = f._backend.step_launches  # (the CPU's clamps in its kernel)
        # where that picks CUDA's one kernel (it holds no limits), the solving variable's (`_ensure_built`'s) kept
        self._clamps = clamps if f._backend.step_launches and f._policy.band is None and f._width <= 64 else None

    def _build(self, var: VarValues) -> None:
        """Its buffers: the one kernel's (fused), else its launches', with the fused terms' JᵀJ past a block."""
        B, D, device = var.batch_size, var.tangent_dim, self.device
        if self.fused and not self._step_launches:  # (no unfused buffers)
            self.total_tangent_dim = D
            self.max_batch_size = self.batch_size = B
            self._fused_mode = True
            self.lm = wp.empty((B,), dtype=wp.float32, device=device)
            self.costs, self.accept_mask = wp.zeros((B,), device=device), wp.zeros((B,), dtype=wp.int32, device=device)
            self._fused._backend.allocate(self._fused, B, D)  # (the CPU's JᵀJ and -Jᵀr rows)
            return
        self._build_launches(var)
        if not self._step_launches:
            return
        # its launches on the fused kernel's JᵀJ: dense (a band's tiles), or CG's ELL one
        self._fused_solve = self._fused_accept = self._chunked_accum = None  # (they need J itself)
        p = self._fused._policy
        bw = p.band + p.shape.entries + p.shape.shared if p.band is not None else D - 1
        if self.config.linear_solver == "cg":  # its one-kernel CG on the ELL JᵀJ, the fused kernel's entries
            if self._jtj_ell is None:  # (no sparse rows' pattern: every column, a dense JᵀJ as ELL)
                self._jtj_ell = [D, wp.from_numpy(np.repeat(np.arange(D), D).astype(np.int32), device=device)]
            width, cols, r = self._jtj_ell[0], self._jtj_ell[1].numpy(), np.arange(D)
            table = np.full(D * (2 * bw + 1), -1, np.int64)  # (row, column - row + bw)'s entry
            for place in range(width):  # (a padding place repeats the row's diagonal: the first kept)
                c = cols[place * D + r]
                at = r * (2 * bw + 1) + np.clip(c - r + bw, 0, 2 * bw)
                ok = (np.abs(c - r) <= bw) & (table[at] < 0)
                table[at[ok]] = place * D + r[ok]
            self._fused._jtj_slots = (wp.from_numpy(table.astype(np.int32), device=device), bw)
            if self._jtj_assembly is None:  # its CG on J itself: on the fused JᵀJ
                self._jtj_values = wp.zeros((B, width * D), device=device)

    def _build_launches(self, var: VarValues) -> None:
        """Its own launches' buffers and kernels (unfused, or past a block beside the fused terms')."""
        cfg, B, D, device = self.config, var.batch_size, var.tangent_dim, self.device
        if cfg.linear_solver not in ("cholesky", "cg", "torch_cholesky", "cholesky64"):
            raise ValueError("linear_solver must be 'cholesky', 'cg', 'torch_cholesky' or 'cholesky64'.")
        if self._active_dof_mask is not None and self._active_dof_mask.shape != (D,):
            raise ValueError("active_dof_mask must have shape (total_tangent_dim,).")
        if cfg.linear_solver == "cholesky64" and (
            self._active_dof_mask is not None or any(v.clamp_limits() is not None for v in var.values())
        ):
            raise ValueError("linear_solver='cholesky64' supports neither active_dof_mask nor clamped variables.")
        zf = lambda s, dt=wp.float32: wp.zeros(s, dtype=dt, device=device)
        self._jtj_assembly = None  # JᵀJ assembled from sparse rows, for CG with a fixed iteration count
        self._jtj_ell: Any = None  # its ELL pattern (width, columns); CG on J itself: a fused JᵀJ's
        self._split_graphs: Dict[int, tuple] = {}  # batch size -> (propose, accept) graphs around eager hooks
        self.total_tangent_dim = D
        self.max_batch_size = self.batch_size = B
        self._proposed_var = var.clone()
        self.delta, self.lm = zf((B, D)), wp.empty((B,), dtype=wp.float32, device=device)
        self.costs, self.proposed_costs, self.pred_reduction = zf((B,)), zf((B,)), zf((B,))
        self.accept_mask = zf((B,), wp.int32)
        self._accept_args = (cfg.rho_min, cfg.gain_ratio_epsilon, cfg.lambda_factor, cfg.lambda_min, cfg.lambda_max)
        # Streaming terms run eager prepare/on_step hooks outside captured graphs, forcing split capture.
        self._stream_terms: List[EagerCost] = [t for t in self.terms if isinstance(t, EagerCost)]
        self._fused_mode = len(self._stream_terms) == 0
        self._task_stop = False
        self._wide_J = self._wide_r = self._wide_pr = None
        self._fused_solve = self._fused_accept = self._chunked_accum = None
        if cfg.linear_solver == "cg":
            if not self.terms:
                raise TypeError("linear_solver='cg' needs at least one term.")
            self._build_terms(var)
            self._build_jacobian(var, B)  # merged sparse rows when every term is a SparseCost, else a dense J
            if self._sparse_jac and not self._sparse_rows_sorted:
                raise ValueError("linear_solver='cg' needs each SparseCost to emit its rows in non-decreasing order.")
            if not self._sparse_jac:
                self._dense_jv_kernel = _jtr_kernel(self.total_residual_dim, D, jv=True)
            self.gradient, self.jx = zf((B, D)), zf((B, self.total_residual_dim))
            self.jt_jx, self.cg_r, self.cg_p, self.cg_Ap = zf((B, D)), zf((B, D)), zf((B, D)), zf((B, D))
            self.cg_rTr, self.cg_new_rTr, self.cg_pAp, self.cg_alpha, self.cg_beta = (zf((B,)) for _ in range(5))
            self.cg_max_iter = cfg.cg_max_iter if cfg.cg_max_iter is not None else max(4, min(64, D // 4))
            # fixed iterations on CUDA: one-kernel CG on assembled JᵀJ (same iterates); few long problems keep the card
            fixed = cfg.cuda_graph_mode != "none" or cfg.early_stopping_interval == 0
            if not (self._sparse_jac and device.is_cuda):
                return
            row_starts, cols = self._sparse_row_starts.numpy(), self._sparse_cols.numpy().astype(np.int64)
            nnz = np.diff(row_starts)
            max_cols = 32 if nnz.max(initial=0) <= 32 else 64
            if nnz.max(initial=0) > max_cols:
                return
            # JᵀJ's pattern: the column pairs some row shares, both triangles, as CSR
            each = [cols[a:e] for a, e in zip(row_starts[:-1], row_starts[1:]) if e > a]
            keys = np.unique(np.concatenate([(c[:, None] * D + c[None]).ravel() for c in each] or [[]]))
            keys = keys.astype(np.int64)

            key_rows = keys // D
            place = np.arange(len(keys)) - np.searchsorted(keys, key_rows * D)  # an entry's place in its row
            width = int(place.max(initial=0)) + 1
            ell_cols = np.tile(np.arange(D), width)  # padding entries read the row's own column, times zero
            ell_cols[place * D + key_rows] = keys % D

            def slot(r: np.ndarray, c: np.ndarray) -> np.ndarray:
                key = np.asarray(r, np.int64) * D + c
                i = np.minimum(np.searchsorted(keys, key), max(len(keys) - 1, 0))
                return np.where(keys[i] == key, place[i] * D + key // D, -1) if len(keys) else np.full(key.shape, -1)

            self._jtj_ell = [width, wp.from_numpy(ell_cols.astype(np.int32), device=device)]
            if not (fixed and (B >= 4 or D <= 4096)):  # CG on J itself (its pattern: a fused JᵀJ's)
                return
            self._jtj_values = zf((B, width * D))
            # off CUDA a block is one thread, so every row adds entry by entry
            tables = _build_jtj_tables(row_starts, cols, max_cols, 6 if device.is_cuda else len(row_starts), slot)
            first, count, group_cols, ncols, group_slots, local, sparse, pair_start, pairs = tables
            int32_array = lambda x: wp.from_numpy(
                np.ascontiguousarray(x, dtype=np.int32), dtype=wp.int32, device=device
            )
            dense_args = [int32_array(local), self._sparse_row_starts]
            dense_args += [int32_array(x) for x in (first, count, group_cols, ncols, group_slots)] if len(first) else []
            sparse_args = [int32_array(sparse), int32_array(pair_start), int32_array(pairs)] if len(sparse) else []
            kernels = _get_jtj_kernels(max_cols, max(int(nnz.max()), 1))
            self._jtj_assembly = (*kernels, len(first), dense_args, sparse_args)
            return

        precision = wp.float64 if cfg.linear_solver == "cholesky64" else wp.float32
        self.hessian, self.gradient = zf((B, D, D), precision), zf((B, D, 1), precision)
        if cfg.linear_solver == "cholesky64":  # JᵀJ's tiled factor and the step, beside the normal equations
            self._factor, self._step = zf((B, D, D), precision), zf((B, D, 1), precision)
        bandwidth = D - 1
        if self.terms and self.is_all_sparse:  # the widest column span of any sparse row bounds JᵀJ's band
            bandwidth = 0
            for task in self.terms:
                pattern = task.compute_sparse_jacobian_pattern(var)
                rows, cols = pattern.row_indices.numpy(), pattern.col_indices.numpy()
                low = np.full(task.residual_dim, D, dtype=np.int32)
                high = np.zeros(task.residual_dim, dtype=np.int32)
                np.minimum.at(low, rows, cols)
                np.maximum.at(high, rows, cols)
                bandwidth = max(bandwidth, int(np.max(high - low, initial=0)))
        self._cholesky_kernel = _cholesky_kernel(D, bandwidth)

        # Default terms fill the wide residual/Jacobian buffers at these row offsets; others stream their own.
        self._default_terms: List[ResidualCost] = []
        self._default_offsets: List[int] = []
        ao = 0
        for t in self.terms:
            if type(t).accumulate_normal_equations is ResidualCost.accumulate_normal_equations:
                self._default_terms.append(t)
                self._default_offsets.append(ao)
                ao += t.residual_dim
        has_stream = len(self._default_terms) < len(self.terms)
        # Fast path activates only when CUDA + every term is default (no streaming override).
        is_cuda = device is not None and device.is_cuda
        chunk_rows = min(ao, _LM_SOLVE_CHUNK)
        fast = (
            is_cuda
            and cfg.linear_solver not in ("torch_cholesky", "cholesky64")
            and not has_stream
            and (chunk_rows + D + 2) * D + 2 * chunk_rows <= _LM_FUSED_MAX_ENTRIES
        )
        self._use_streams = (
            all(t.parallel_safe for t in self.terms)
            and fast
            and len(self.terms) > 1
            and (len(self.terms) < 6 or B >= 128)
        )
        self._term_streams = [wp.Stream(device) for _ in self.terms] if self._use_streams else []
        self._term_events = [wp.Event(device) for _ in self.terms] if self._use_streams else []
        # _R_accum_buf is the padded row count the solve kernel sees (chunked path); `ao` is the true count.
        self._R_accum_buf = ao
        self._chunk_nc = 0
        if fast and ao > 0:
            if (ao + D + 2) * D + 2 * ao > _LM_FUSED_MAX_ENTRIES:
                self._R_accum_buf = -(-ao // _LM_SOLVE_CHUNK) * _LM_SOLVE_CHUNK
                self._chunk_nc = self._R_accum_buf // _LM_SOLVE_CHUNK
                self._chunked_accum = _accum_kernel_chunked(D, _LM_SOLVE_CHUNK)
            else:
                self._fused_solve = _solve_kernel(ao, D)
            self._wide_r = wp.zeros((B, self._R_accum_buf), dtype=wp.float32, device=device)
            self._wide_J = wp.zeros((B, self._R_accum_buf, D), dtype=wp.float32, device=device)
        if fast and ao > 0:
            self._wide_pr = wp.zeros((B, ao), dtype=wp.float32, device=device)
            self._fused_accept = _accept_kernel(ao)

    def _start(self, var: VarValues) -> None:
        var.invalidate()
        self.lm.fill_(self.config.lm_lambda)
        if self.config.max_iter == 0 or self._iteration_callback is not None:  # else the first step scores the start
            self._compute_costs(var, self.costs)

    def _compute_costs(self, var: VarValues, costs: wp.array):
        if self.fused:  # (one kernel: no unfused buffers, its costs fused too)
            self._fused.evaluate(var, costs, None, zero=True)
            return
        if self.config.linear_solver == "cg":  # the same reduction scores current and proposed residuals
            self._precompute_terms(var, need_gradient=False)
            self._fill_jacobian(var, self.residuals, need_jacobian=False)
            self._reduce_cost_gradient(self.residuals, costs, None)
            return
        costs.zero_()
        self._accumulate_normal_equations(var, costs)

    def _accumulate_normal_equations(
        self, var: VarValues, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ) -> None:
        """Every term's cost, and with `JtJ` and `Jtr` its normal equations, added to them (fused: one kernel)."""
        if self._step_launches:
            self._fused.evaluate(
                var, costs, Jtr.reshape((Jtr.shape[0], Jtr.shape[1])) if Jtr is not None else None, JtJ
            )
            return
        for task in self.terms:
            task.accumulate_normal_equations(var, costs=costs, JtJ=JtJ, Jtr=Jtr)

    _BATCH_BUFFERS = (
        "_proposed_var",
        "hessian",
        "gradient",
        "_factor",
        "_step",
        "delta",
        "lm",
        "costs",
        "proposed_costs",
        "pred_reduction",
        "accept_mask",
        "_wide_r",
        "_wide_J",
        "_wide_pr",
        "residuals",
        "jacobians",
        "_sparse_jac_values",
        "jx",
        "jt_jx",
        "cg_r",
        "cg_p",
        "cg_Ap",
        "cg_rTr",
        "cg_new_rTr",
        "cg_pAp",
        "cg_alpha",
        "cg_beta",
        "_jtj_values",
    )

    def _capture(self, var: VarValues, mode: str) -> None:
        """Eager terms (hec's mask alignment) run hooks between propose and accept, so those get two graphs."""
        if self._fused_mode:
            return super()._capture(var, mode)
        if mode != "iter":
            raise ValueError("terms with eager hooks need cuda_graph_mode='iter'")
        # Warmup fills damping before eager terms permit scoring; reset scores after prepare.
        device, live = self.device, self.batch_size
        initial_var = var.clone()
        var.invalidate()
        self.lm.fill_(self.config.lm_lambda)
        with warming([self]):  # (so the first solve's effects are a replay's alone)
            self._step_body(var)
        wp.synchronize()
        self.accept_mask.fill_(1)
        var.accept(self.accept_mask, initial_var)
        wp.synchronize()
        var.invalidate()
        self.lm.fill_(self.config.lm_lambda)
        self._iter = 0
        for t in self._stream_terms:
            t.prepare(var, False, 0)
        with wp.ScopedCapture(device=device) as cap:
            self._propose_body(var)
        propose = cap.graph
        for t in self._stream_terms:
            t.prepare(self._proposed_var, True, 0)
        with wp.ScopedCapture(device=device) as cap:
            self._accept_body(var)
        self._split_graphs[live] = (propose, cap.graph)
        self._graphs[(live, mode)] = None  # captured, but `step` must run `_step_body` for the hooks

    def _run_terms(self, terms: List[ResidualCost], offsets: List[int], fn: Callable[[ResidualCost, int], None]):
        """Run `fn(term, offset)` per term, using per-term streams when available."""
        if not self._term_streams:
            for term, off in zip(terms, offsets):
                fn(term, off)
            return
        main = wp.get_stream(self.device)
        init = main.record_event()
        for term, off, stream, evt in zip(terms, offsets, self._term_streams, self._term_events):
            stream.wait_event(init)
            with wp.ScopedStream(stream):
                fn(term, off)
            stream.record_event(evt)
        for evt in self._term_events[: len(terms)]:
            main.wait_event(evt)

    def _apply_linear_operator(self, vec: wp.array, out: wp.array):
        """`out = (JᵀJ + λI) vec` from the filled Jacobian (fused: its ELL JᵀJ); leaves `JᵀJ vec` in `jt_jx`."""
        B, device = self.batch_size, self.device
        if self._step_launches:
            inputs, outputs = [self._jtj_values, *self._jtj_ell, vec, self.lm], [self.jt_jx, out]
            wp.launch(_ell_kernel, dim=vec.shape, inputs=inputs, outputs=outputs, device=device)
            return
        if self._sparse_jac:
            wp.launch(
                sparse_jacobian_mv_parallel_kernel,
                dim=(B, self.total_residual_dim),
                inputs=[self._sparse_jac_values, self._sparse_cols, self._sparse_row_starts, vec],
                outputs=[self.jx],
                device=device,
            )
            self.jt_jx.zero_()
            self._sparse_jtr(self.jx, self.jt_jx, None, 1)
        else:  # the tiled products the dense pipeline already uses for Jᵀr
            wp.launch_tiled(
                self._dense_jv_kernel,
                dim=[B],
                inputs=[self.jacobians, vec],
                outputs=[self.jx],
                block_dim=TILE_THREADS,
                device=device,
            )
            wp.launch_tiled(
                self._dense_jtr_kernel,
                dim=[B],
                inputs=[self.jacobians, self.jx],
                outputs=[self.jt_jx],
                block_dim=TILE_THREADS,
                device=device,
            )
        wp.launch(
            add_lambda_parallel_kernel,
            dim=(B, self.total_tangent_dim),
            inputs=[vec, self.lm, self.jt_jx],
            outputs=[out],
            device=device,
        )

    def _compute_sparse_delta(self, skip_early_stop: bool):
        """Solve `(JᵀJ + λI) δ = -g` by CG, then the undamped Gauss-Newton reduction `-gᵀδ - ½δᵀJᵀJδ`."""
        B, D, device = self.batch_size, self.total_tangent_dim, self.device
        self.delta.zero_()
        self.cg_rTr.zero_()
        wp.launch(
            init_cg_state_parallel_kernel,
            dim=(B, D),
            inputs=[self.gradient],
            outputs=[self.cg_r, self.cg_p, self.cg_rTr],
            device=device,
        )
        for cg_iter in range(self.cg_max_iter):
            self._apply_linear_operator(self.cg_p, self.cg_Ap)
            self.cg_pAp.zero_()
            wp.launch(
                batch_dot_parallel_kernel,
                dim=(B, D),
                inputs=[self.cg_p, self.cg_Ap],
                outputs=[self.cg_pAp],
                device=device,
            )
            wp.launch(
                compute_cg_ratio_kernel,
                dim=B,
                inputs=[self.cg_rTr, self.cg_pAp, _CG_EPS, 0],
                outputs=[self.cg_alpha],
                device=device,
            )
            self.cg_new_rTr.zero_()
            wp.launch(
                update_x_and_r_parallel_kernel,
                dim=(B, D),
                inputs=[self.delta, self.cg_p, self.cg_r, self.cg_Ap, self.cg_alpha],
                outputs=[self.cg_new_rTr],
                device=device,
            )
            if not skip_early_stop and cg_iter % self.config.cg_check_interval == 0 and cg_iter > 0:
                if self.cg_new_rTr.numpy().max() < self.config.cg_tol:
                    break
            wp.launch(
                compute_cg_ratio_kernel,
                dim=B,
                inputs=[self.cg_new_rTr, self.cg_rTr, _CG_EPS, 1],
                outputs=[self.cg_beta],
                device=device,
            )
            # p = r + beta p
            wp.launch(
                add_lambda_parallel_kernel,
                dim=(B, D),
                inputs=[self.cg_p, self.cg_beta, self.cg_r],
                outputs=[self.cg_p],
                device=device,
            )
        self._apply_linear_operator(self.delta, self.cg_Ap)
        wp.launch(
            compute_predicted_reduction_fixed_kernel,
            dim=B,
            inputs=[self.delta, self.gradient, self.jt_jx],
            outputs=[self.pred_reduction],
            device=device,
        )

    def _assemble_jtj(self, var: VarValues) -> None:
        """The terms' cost and Jᵀr, and JᵀJ (`_jtj_values`, ELL) for the one-kernel CG, else J itself for CG on J."""
        if self._step_launches:  # (fused: all three from its kernel)
            self._fused.evaluate(var, self.costs, self.gradient, self._jtj_values, zero=True)
            return
        B = self.batch_size
        self._precompute_terms(var, need_gradient=True)
        self._fill_jacobian(var, self.residuals, need_jacobian=True)
        if self._active_dof_mask is not None:  # frozen columns leave J, JᵀJ and Jᵀr, so their step is zero
            if self._sparse_jac:
                wp.launch(
                    zero_masked_jacobian_values_kernel,
                    dim=self._sparse_jac_values.shape,
                    inputs=[self._sparse_jac_values, self._sparse_cols, self._active_dof_mask],
                    device=self.device,
                )
            else:
                self._mask_gradient(self.jacobians.reshape((B * self.total_residual_dim, self.total_tangent_dim)))
        if self._jtj_assembly is None:
            self._reduce_cost_gradient(self.residuals, self.costs, self.gradient)
            return
        _launch_strided_cost(self.residuals, self.costs)
        dense, sparse, groups, dense_args, sparse_args = self._jtj_assembly
        H, g = self._jtj_values, self.gradient
        H.zero_()
        g.zero_()
        values, res = self._sparse_jac_values, self.residuals
        if groups:
            wp.launch_tiled(
                dense, dim=[B, groups], inputs=[values, res, *dense_args, H, g], block_dim=32, device=self.device
            )
        if sparse_args:
            wp.launch(
                sparse,
                dim=(B, sparse_args[0].shape[0]),
                inputs=[values, res, self._sparse_cols, self._sparse_row_starts, *sparse_args, H, g],
                device=self.device,
            )

    def _propose_body(self, var: VarValues):
        B = self.batch_size
        # values clamped to limits: Cholesky steps hold those the descent pushes past them (projected Newton)
        held, col = None, 0
        for v in var.values() if self._hold_limits else ():
            limits = v.clamp_limits()
            if limits is not None:  # the clamped values are its last tangent entries
                held = (limits[0], limits[1], col + v.tangent_dim - limits[0].shape[-1])
                break
            col += v.tangent_dim
        if self.config.linear_solver == "cg":  # JᵀJ and Jᵀr assembled from the sparse rows, then CG in one kernel
            self._assemble_jtj(var)
            if self._jtj_assembly is None:  # else CG on J itself; captured solves use their fixed iteration budget
                cfg = self.config
                self._compute_sparse_delta(cfg.cuda_graph_mode != "none" or cfg.early_stopping_interval == 0)
            else:
                H, g = self._jtj_values, self.gradient
                wp.launch_tiled(
                    _sparse_cg_kernel,
                    dim=[B],
                    inputs=[H, *self._jtj_ell, g, self.lm, self.cg_max_iter, _CG_EPS, self.cg_r, self.cg_p, self.cg_Ap],
                    outputs=[self.delta, self.pred_reduction],
                    block_dim=1024 if B < 128 else 256,  # few problems: more threads each
                    device=self.device,
                )
        elif self._fused_solve is not None or self._chunked_accum is not None:
            for term in self.terms:
                term.precompute(var, need_gradient=True)
            # Analytic Jacobian kernels write only their row-slice, so zero wide_J once; residuals overwrite theirs.
            self._wide_J.zero_()

            def _fn(t, o):
                t.compute_weighted_residual(var, out_residual=self._wide_r, row_offset=o)
                t.compute_weighted_jacobian(var, out_jacobian=self._wide_J, row_offset=o)

            self._run_terms(self._default_terms, self._default_offsets, _fn)
            # Mask Jacobian columns for frozen DOFs BEFORE forming JᵀJ/Jᵀr so they don't leak into the active-DOF step.
            self._mask_gradient(self._wide_J.reshape((B * self._R_accum_buf, self.total_tangent_dim)))
            if held is not None:
                wp.launch(
                    _hold_columns_kernel,
                    dim=(B, held[0].shape[1]),
                    inputs=[self._wide_J, self._wide_r, *held],
                    device=self.device,
                )
            if self._chunked_accum is not None:
                # many residuals: accumulate JᵀJ in row-blocks, then solve the small DxD system
                Dd = self.total_tangent_dim
                J4 = self._wide_J.reshape((B, self._chunk_nc, _LM_SOLVE_CHUNK, Dd))
                r4 = self._wide_r.reshape((B, self._chunk_nc, _LM_SOLVE_CHUNK, 1))
                wp.launch_tiled(
                    self._chunked_accum,
                    dim=[B],
                    inputs=[J4, r4, self._chunk_nc],
                    outputs=[self.hessian, self.gradient, self.costs],
                    block_dim=TILE_THREADS,
                    device=self.device,
                )
                wp.launch_tiled(
                    self._cholesky_kernel,
                    dim=[B],
                    inputs=[self.hessian, self.gradient, self.lm],
                    outputs=[self.delta, self.pred_reduction],
                    block_dim=TILE_THREADS,
                    device=self.device,
                )
            else:
                r_col = self._wide_r.reshape((B, self._R_accum_buf, 1))
                wp.launch_tiled(
                    self._fused_solve,
                    dim=[B],
                    inputs=[self._wide_J, r_col, self.lm],
                    outputs=[self.costs, self.delta, self.pred_reduction],
                    block_dim=TILE_THREADS,
                    device=self.device,
                )
        else:
            self.hessian.zero_()
            self.gradient.zero_()
            self.costs.zero_()
            self._accumulate_normal_equations(var, self.costs, self.hessian, self.gradient)
            # mask JᵀJ rows/cols and Jᵀr entries for frozen DOFs
            if self._active_dof_mask is not None:
                D = self.total_tangent_dim
                wp.launch(
                    _mask_hessian_kernel,
                    dim=(B, D, D),
                    inputs=[self.hessian, self._active_dof_mask],
                    device=self.device,
                )
                self._mask_gradient(self.gradient.reshape((B, D)))
            if held is not None:
                wp.launch(
                    _hold_jtj_kernel,
                    dim=(B, held[0].shape[1]),
                    inputs=[self.hessian, self.gradient, *held],
                    device=self.device,
                )
            if self.config.linear_solver == "torch_cholesky":
                import torch

                stream = (
                    torch.cuda.ExternalStream(wp.get_stream(self.device).cuda_stream, device=self.device.ordinal)
                    if self.device.is_cuda
                    else None
                )
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    matrix = wp.to_torch(self.hessian).double()
                    gradient = wp.to_torch(self.gradient).double()
                    damping = wp.to_torch(self.lm)
                    matrix.diagonal(dim1=-2, dim2=-1).add_(damping[:, None])
                    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
                    delta = torch.cholesky_solve(-gradient, factor)[..., 0]
                    delta = torch.where((info == 0)[:, None], delta, 0.0).float()
                    wp.to_torch(self.delta).copy_(delta)
                    wp.to_torch(self.pred_reduction).copy_(
                        0.5 * (delta * (damping[:, None] * delta - wp.to_torch(self.gradient)[..., 0])).sum(-1)
                    )
            elif self.config.linear_solver == "cholesky64":  # few DOFs a thread each; many by tiles, then a check
                normal, out = [self.hessian, self.gradient], [self.delta, self.pred_reduction]
                if self.total_tangent_dim <= 16:
                    kernel = _cholesky64_small_kernel(self.total_tangent_dim)
                    wp.launch(kernel, dim=B, inputs=[*normal, self.lm], outputs=out, device=self.device)
                else:
                    wp.launch_tiled(
                        _cholesky64_tiled_kernel,
                        dim=[B],
                        inputs=[*normal, self.lm],
                        outputs=[self._factor, self._step],
                        block_dim=2 * TILE_THREADS,
                        device=self.device,
                    )
                    inputs = [*normal, self._factor, self._step, self.lm]
                    wp.launch(_cholesky64_kernel, dim=B, inputs=inputs, outputs=out, device=self.device)
            else:
                wp.launch_tiled(
                    self._cholesky_kernel,
                    dim=[B],
                    inputs=[self.hessian, self.gradient, self.lm],
                    outputs=[self.delta, self.pred_reduction],
                    block_dim=TILE_THREADS,
                    device=self.device,
                )
        self._constrain_step(var)
        self._proposed_var.repeats = var.repeats  # (per-element data: the current's rows)
        var.integrate(self.delta, out=self._proposed_var, tangent_mask=self._active_dof_mask)

    def _constrain_step(self, var: VarValues):
        """Constrain `delta`, the step just solved, before it is taken (`QPOptimizer`)."""

    def _accept_body(self, var: VarValues):
        B, device = self.batch_size, self.device
        out = [self.lm, self.accept_mask]
        if self._fused_accept is not None:
            for term in self.terms:
                term.precompute(self._proposed_var, need_gradient=False)
            pv = self._proposed_var

            def _fn(t, o):
                t.compute_weighted_residual(pv, out_residual=self._wide_pr, row_offset=o)

            self._run_terms(self._default_terms, self._default_offsets, _fn)
            args = [self.costs, self._wide_pr, self.pred_reduction, *self._accept_args]
            wp.launch(self._fused_accept, dim=B, inputs=args, outputs=out, device=device)
        else:
            self._compute_costs(self._proposed_var, self.proposed_costs)
            args = [self.costs, self.proposed_costs, self.pred_reduction, *self._accept_args]
            wp.launch(lm_accept_reject_cost_kernel, dim=B, inputs=args, outputs=out, device=device)
        var.accept(self.accept_mask, self._proposed_var)
        if self.epilogue is not None:  # its owner's, on each step taken
            f, f_args = self.epilogue
            key = ("epilogue", f)  # (the function itself, held: one factory's functions share `f.key`)
            if key not in _KERNEL_CACHE:

                def epilogue(a: f_args._cls, accepted: wp.array1d(dtype=wp.int32), live: int):
                    b = wp.tid()
                    if live != 0 and accepted[b] != 0:
                        f(a, b)

                epilogue.__name__ = epilogue.__qualname__ = f"_lm_epilogue_{zlib.crc32(repr(key).encode()):x}"
                _KERNEL_CACHE[key] = wp.kernel(enable_backward=False, module="unique")(epilogue)
            inputs = [f_args, self.accept_mask, int(not self._warming)]  # (a capture's warmup: loaded, unrun)
            wp.launch(_KERNEL_CACHE[key], dim=B, inputs=inputs, device=device)

    def _step_body(self, var: VarValues) -> None:
        if self.fused and not self._step_launches:  # one kernel
            from robokit.opt.lm.fused import launch  # (that module builds on this one)

            launch(self, var, 0 if self._warming else 1)  # (a capture's warmup: its kernel loaded, no step taken)
            return
        if self._fused_mode:
            self._propose_body(var)
            self._accept_body(var)
            return
        # a warmup replays neither graph: one recorded before (another var or setting) runs its own epilogue
        propose, accept = (None, None) if self._warming else self._split_graphs.get(self.batch_size, (None, None))
        for t in self._stream_terms:
            t.prepare(var, False, self._iter)
        if propose is not None:
            wp.capture_launch(propose)
        else:
            self._propose_body(var)
        for t in self._stream_terms:
            t.prepare(self._proposed_var, True, self._iter)
        if accept is not None:
            wp.capture_launch(accept)
        else:
            self._accept_body(var)
        stop = False
        for t in self._stream_terms:
            stop = t.on_step(self.accept_mask, self._iter, self.costs) or stop
        self._task_stop = stop
