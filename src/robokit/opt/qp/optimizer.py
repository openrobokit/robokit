# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
"""LM whose steps are QPs: hard terms stay `<= 0` to first order, within the variables' limits."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Union

import warp as wp

from robokit.opt.lm.optimizer import (
    LMOptimizer,
    LMOptimizerConfig,
    _mask_hessian_kernel,
    lm_accepted,
    lm_damping,
)
from robokit.opt.optimizer import Cost, EagerCost, ResidualCost
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import wp_device_type


f64 = wp.float64
_MAX_STEPS = wp.constant(1000)  # the QP's active-set steps
_UNBOUNDED = wp.constant(1e30)  # stands in for an infinite bound
_REGISTER_BYTES = 576  # `solve_qp_func`'s largest n x n matrix in registers, 12 x 12 float32 (beyond: GPU memory)
_KERNEL_CACHE: Dict[tuple, Any] = {}


# --- device code ------------------------------------------------------------
@wp.func
def compute_cholesky_func(
    H: wp.array2d(dtype=f64), mu: f64, free: wp.array(dtype=int), factor: wp.array2d(dtype=f64)
) -> int:
    """Factor `H + mu I` on the free rows and columns, identity elsewhere; return 0 unless positive definite."""
    for i in range(H.shape[0]):
        for j in range(i + 1):
            if free[i] == 0 or free[j] == 0:
                factor[i, j] = f64(0.0)
                if i == j:
                    factor[i, j] = f64(1.0)
            else:
                s = H[i, j]
                if i == j:
                    s += mu
                for m in range(j):
                    s -= factor[i, m] * factor[j, m]
                if i == j:
                    if not (s > f64(0.0)):
                        return 0
                    factor[i, i] = wp.sqrt(s)
                else:
                    factor[i, j] = s / factor[j, j]
    return 1


@wp.func
def compute_triangular_solve_func(factor: wp.array2d(dtype=f64), b: wp.array(dtype=f64), n: int, transpose: int):
    """Overwrite `b[:n]` with `L^-1 b`, or `L^-T b` if `transpose`, for `L` the lower triangle of `factor[:n, :n]`."""
    for k in range(n):
        i = wp.where(transpose == 0, k, n - 1 - k)
        s = b[i]
        if transpose == 0:
            for j in range(i):
                s -= factor[i, j] * b[j]
        else:
            for j in range(i + 1, n):
                s -= factor[j, i] * b[j]
        b[i] = s / factor[i, i]


def solve_qp_func(n: int, dtype: type = f64) -> Any:
    """Build the Warp func solving an `n`-variable QP by Goldfarb-Idnani in `dtype`, a small one in registers.

    Args:
        n: The variables; up to `_REGISTER_BYTES` per n x n matrix, the func works in registers, else in its scratch.
        dtype: The scalar type the func solves in, and of its `mu` and array arguments but `H`, `g`, `C` and `r`.

    Returns:
        solve: The func `(H, g, mu, C, r, m, lower, upper, x, free, active, factor, basis, gram, vecs) -> status`.
        H, g, mu: Its objective `x^T (H + mu I) x / 2 + g^T x`, `H` (n, n) and `g` (n,) arrays of any float type.
        C, r, m: Its constraints `r + C x <= 0`, the first m rows of float arrays (m, n) and (m,); zero rows skipped.
        lower, upper: Its bounds, (n,) arrays; -1e30 and 1e30 for none.
        x: The minimizer, (n,).
        free, active: 1 where no bound binds; the binding constraints (`j` row j, `m + i` lower i, `m + n + i` upper i).
        factor, basis, gram, vecs: Scratch, (n, n) each and (5, n); `vecs[0]` the binding constraints' multipliers.
        status: 1 solved; -1 infeasible; 0 if `H + mu I` isn't positive definite, rounding broke a row or steps ran out.
    """
    key = ("qp", n, dtype)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    N, LAST, local = wp.constant(n), wp.constant(n - 1), n * n * wp.types.type_size_in_bytes(dtype) <= _REGISTER_BYTES
    mat, vec = wp.types.matrix(shape=(n, n), dtype=dtype), wp.types.vector(length=n, dtype=dtype)
    ivec = wp.types.vector(length=n, dtype=int)
    tol = 1e-10 if dtype == f64 else 1e-6  # a violation to take, relative to its bound
    eps = 1e-14 if dtype == f64 else 1e-7  # a direction's length, squared, relative
    slack = 100.0 * tol  # a violation the solution may keep, relative to its bound
    big = 1e38  # no step

    def solve(
        H: Any,
        g: Any,
        mu: dtype,
        C: wp.array2d(dtype=float),
        r: wp.array(dtype=float),
        m: int,
        lower: wp.array(dtype=dtype),
        upper: wp.array(dtype=dtype),
        x: wp.array(dtype=dtype),
        free: wp.array(dtype=int),
        active: wp.array(dtype=int),
        factor: wp.array2d(dtype=dtype),
        basis: wp.array2d(dtype=dtype),
        gram: wp.array2d(dtype=dtype),
        vecs: wp.array2d(dtype=dtype),
    ) -> int:
        # in registers, n-sized values are indexed by unrolled loops only (count-sized ones needn't)
        if wp.static(local):
            L, Bs, G, xs, lo, hi = mat(), mat(), mat(), vec(), vec(), vec()
            u, step, v, z, inverse, fr, act = vec(), vec(), vec(), vec(), vec(), ivec(), ivec()
            for i in range(N):
                lo[i] = lower[i]
                hi[i] = upper[i]
        else:
            L, Bs, G, xs, lo, hi = factor, basis, gram, x, lower, upper
            u, step, v, z, inverse, fr, act = vecs[0], vecs[1], vecs[2], vecs[3], vecs[4], free, active
        for i in range(N):
            fr[i] = 1
            act[i] = -1
        for i in range(N):  # factor H + mu I: L, Bs and G for factor, basis (the taken normals' L^-1 n) and gram
            for j in range(i):
                s = dtype(H[i, j])
                for k in range(j):
                    s -= L[i, k] * L[j, k]
                L[i, j] = s * inverse[j]
            s = dtype(H[i, i]) + mu
            for k in range(i):
                s -= L[i, k] * L[i, k]
            if not (s > dtype(0.0)):
                return 0
            L[i, i] = wp.sqrt(s)
            inverse[i] = dtype(1.0) / L[i, i]
        for i in range(N):  # the unconstrained minimum, -L^-T L^-1 g
            s = -dtype(g[i])
            for j in range(i):
                s -= L[i, j] * xs[j]
            xs[i] = s * inverse[i]
        for i in range(LAST, -1, -1):
            s = xs[i] + dtype(0.0)
            for j in range(N):
                if j > i:
                    s -= L[j, i] * xs[j]
            xs[i] = s * inverse[i]
        count, p, status, added = int(0), int(-1), int(0), dtype(0.0)
        for _ in range(_MAX_STEPS):
            if p < 0:  # take the most violated constraint, by `n^T x - b`
                worst = dtype(0.0)
                for j in range(m):
                    s, norm = -dtype(r[j]), dtype(0.0)
                    for k in range(N):
                        s -= dtype(C[j, k]) * xs[k]
                        norm += dtype(C[j, k]) * dtype(C[j, k])
                    for a in range(count):
                        if act[a] == j:
                            norm = dtype(0.0)
                    if norm > dtype(0.0) and s < -dtype(tol) * (dtype(1.0) + wp.abs(dtype(r[j]))) and s < worst:
                        worst, p = s, j
                for i in range(N):
                    if fr[i] == 1:
                        s = xs[i] - lo[i]
                        if s < -dtype(tol) * (dtype(1.0) + wp.abs(lo[i])) and s < worst:
                            worst, p = s, m + i
                        s = hi[i] - xs[i]
                        if s < -dtype(tol) * (dtype(1.0) + wp.abs(hi[i])) and s < worst:
                            worst, p = s, m + N + i
                if p < 0:
                    status = 1
                    break
                added = dtype(0.0)
            s, length = dtype(0.0), dtype(0.0)  # constraint p as `n^T x >= b`: s = n^T x - b, and v = L^-1 n
            if p < m:
                s = -dtype(r[p])
            for i in range(N):
                e = dtype(0.0)
                if p < m:
                    e = -dtype(C[p, i])
                if i == p - m:
                    e = dtype(1.0)
                    s = s - lo[i]
                if i == p - m - N:
                    e = dtype(-1.0)
                    s = s + hi[i]
                s = s + e * xs[i]
                for j in range(i):
                    e -= L[i, j] * v[j]
                v[i] = e * inverse[i]
                length += v[i] * v[i]
            # step = (B B^T)^-1 B v, B the taken constraints' L^-1 n as rows
            for a in range(count):
                e = dtype(0.0)
                for i in range(N):
                    e += Bs[a, i] * v[i]
                for c in range(a):
                    e -= G[a, c] * step[c]
                step[a] = e / G[a, a]
            if count < N:  # the row this constraint's factor would take
                for a in range(count):
                    G[count, a] = step[a]
            for k in range(count):
                row = count - 1 - k
                e = step[row] + dtype(0.0)
                for c in range(row + 1, count):
                    e -= G[c, row] * step[c]
                step[row] = e / G[row, row]
            dot = dtype(0.0)  # z = L^-T (v - B^T step), the primal direction, and n^T z = |v - B^T step|^2
            for i in range(N):
                e = v[i] + dtype(0.0)
                for a in range(count):
                    e -= step[a] * Bs[a, i]
                z[i] = e
                dot += e * e
            for i in range(LAST, -1, -1):
                e = z[i] + dtype(0.0)
                for j in range(N):
                    if j > i:
                        e -= L[j, i] * z[j]
                z[i] = e * inverse[i]
            partial, drop = dtype(big) + dtype(0.0), int(-1)  # the longest step keeping every multiplier >= 0
            for a in range(count):
                if step[a] > dtype(0.0) and u[a] / step[a] < partial:
                    partial, drop = u[a] / step[a], a
            full = dtype(big) + dtype(0.0)  # the step onto the constraint, if independent of the taken ones
            if count < N and dot > dtype(eps) * length:
                full = -s / dot
            t = wp.min(partial, full)
            if t >= dtype(big):  # infeasible
                status = -1
                break
            if full < dtype(big):
                for i in range(N):
                    xs[i] = xs[i] + t * z[i]
            for a in range(count):
                u[a] = u[a] - t * step[a]
            added += t
            if full <= partial:  # the constraint binds: take it
                for i in range(N):
                    Bs[count, i] = v[i]
                    if p >= m and i == (p - m) % N:
                        fr[i] = 0
                G[count, count] = wp.sqrt(dot)
                u[count] = added
                act[count] = p
                count += 1
                p = -1
            else:  # a multiplier reached 0: drop its constraint
                dropped = act[drop]
                for i in range(N):
                    if dropped >= m and i == (dropped - m) % N:
                        fr[i] = 1
                for a in range(drop, count - 1):
                    u[a] = u[a + 1]
                    act[a] = act[a + 1]
                    for i in range(N):
                        Bs[a, i] = Bs[a + 1, i]
                count -= 1
                act[count] = -1
                for a in range(count):  # factor B B^T again
                    for c in range(a + 1):
                        e = dtype(0.0)
                        for i in range(N):
                            e += Bs[a, i] * Bs[c, i]
                        for h in range(c):
                            e -= G[a, h] * G[c, h]
                        if a == c:
                            G[a, a] = wp.sqrt(wp.max(e, dtype(1e-30)))
                        else:
                            G[a, c] = e / G[c, c]
        if status == 1:  # rounding (float32, ill-conditioned) can leave a taken constraint broken: then fail
            for j in range(m):
                s = -dtype(r[j])
                for k in range(N):
                    s -= dtype(C[j, k]) * xs[k]
                if s < -dtype(slack) * (dtype(1.0) + wp.abs(dtype(r[j]))):
                    status = 0
            for i in range(N):
                if xs[i] < lo[i] - dtype(slack) * (dtype(1.0) + wp.abs(lo[i])):
                    status = 0
                if xs[i] > hi[i] + dtype(slack) * (dtype(1.0) + wp.abs(hi[i])):
                    status = 0
        if wp.static(local):
            for i in range(N):
                x[i] = xs[i]
                vecs[0, i] = u[i]
                free[i] = fr[i]
                active[i] = act[i]
        return status

    solve.__name__ = solve.__qualname__ = f"_solve_qp_{n}_{dtype.__name__}"
    func = wp.func(solve)
    _KERNEL_CACHE[key] = func
    return func


@wp.kernel
def _check_rows_kernel(
    rows: wp.array3d(dtype=float),
    offsets: wp.array2d(dtype=float),
    delta: wp.array2d(dtype=float),
    jacobian: wp.array3d(dtype=float),
    residual: wp.array2d(dtype=float),
    clamped: wp.array2d(dtype=float),
    limits: wp.array2d(dtype=float),
    first_column: int,
    sums: wp.array2d(dtype=float),
    moved_rows: wp.array3d(dtype=float),
    moved_offsets: wp.array2d(dtype=float),
    hessian: wp.array3d(dtype=float),
    gradient: wp.array3d(dtype=float),
):
    """Check hard row `t` after LM's step, moving it to `moved_rows` unless all zero; form `JᵀJ` entry `t` if asked.

    Args:
        rows: The hard terms' Jacobian, shape (B, M, n); zeroed for the next step.
        offsets: Their residuals, shape (B, M).
        delta: LM's steps, shape (B, n).
        jacobian: The soft terms' fused rows `J`, shape (B, R, n); None if LM formed `JᵀJ`.
        residual: Their `r`, shape (B, R).
        clamped: The clamped values (`clamp_limits`), shape (B, K); None for none.
        limits: Their limits, shape (K, 2); a step past them is broken too.
        first_column: Their first tangent entry.
        sums: Violation, moved rows' violation stepped, rows or limits broken, unmoved rows' violation, moved rows.
        moved_rows: The rows a step moves, first, shape (B, M, n).
        moved_offsets: Their residuals, shape (B, M).
        hessian: `JᵀJ`, shape (B, n, n), formed from `jacobian` if given.
        gradient: `Jᵀr`, shape (B, n, 1), formed from `jacobian` if given.
    """
    b, t = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    n = delta.shape[1]
    if jacobian.shape[0] > 0 and t < n * n:  # the fused solve leaves J, not JᵀJ
        i, j = t // n, t % n
        h, g = float(0.0), float(0.0)
        for k in range(residual.shape[1]):
            h += jacobian[b, k, i] * jacobian[b, k, j]
            g += jacobian[b, k, i] * residual[b, k]
        hessian[b, i, j] = h
        if j == 0:
            gradient[b, i, 0] = g
    e = t - first_column
    if clamped.shape[0] > 0 and t < n and e >= 0 and e < clamped.shape[1]:  # a step past a limit: the QP bounds it
        if not (delta[b, t] >= limits[e, 0] - clamped[b, e] and delta[b, t] <= limits[e, 1] - clamped[b, e]):
            wp.atomic_add(sums, b, 2, 1.0)
    if t >= offsets.shape[1]:
        return
    j = t
    r, s, norm = offsets[b, j], float(offsets[b, j]), float(0.0)  # (s a copy: `s = r; s += ...` changes r)
    for i in range(n):
        c = rows[b, j, i]
        s += c * delta[b, i]
        norm += c * c
    if r > 0.0:
        wp.atomic_add(sums, b, 0, r)
    if norm == 0.0:  # no step moves it: its violation stays
        if r > 0.0:
            wp.atomic_add(sums, b, 3, r)
        return
    if s > 0.0:
        wp.atomic_add(sums, b, 1, s)
    if not (s <= 0.0):  # (NaN too)
        wp.atomic_add(sums, b, 2, 1.0)
    k = int(wp.atomic_add(sums, b, 4, 1.0))
    for i in range(n):
        moved_rows[b, k, i] = rows[b, j, i]
        rows[b, j, i] = 0.0
    moved_offsets[b, k] = r


def _constrain_step_kernel(n: int, dtype: type) -> Any:
    """Build the kernel that keeps LM's step if it meets the hard rows, else solves the step's QP in `dtype`."""
    key = ("constrain", n, dtype)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    T, N, solve = dtype, wp.constant(n), solve_qp_func(n, dtype)
    vec = wp.types.vector(length=n, dtype=dtype)

    def constrain_step(  # pragma: no cover (a Warp kernel body)
        hessian: wp.array3d(dtype=float),
        gradient: wp.array2d(dtype=float),
        damping: wp.array(dtype=float),
        rows: wp.array3d(dtype=float),
        offsets: wp.array2d(dtype=float),
        sums: wp.array2d(dtype=float),
        clamped: wp.array2d(dtype=float),
        limits: wp.array2d(dtype=float),
        first_column: int,
        mats: wp.array4d(dtype=T),
        vecs: wp.array3d(dtype=T),
        ints: wp.array3d(dtype=int),
        penalty: wp.array(dtype=float),
        costs: wp.array(dtype=float),
        delta: wp.array2d(dtype=float),
        pred: wp.array(dtype=float),
    ):
        """Keep LM's step if it meets the hard rows, else solve the step QP; add the penalized violation to the cost.

        Args:
            hessian: The soft terms' `JᵀJ`, shape (B, n, n).
            gradient: Their `Jᵀr`, shape (B, n).
            damping: LM's damping, shape (B,).
            rows: The hard rows a step moves, shape (B, M, n).
            offsets: Their residuals, shape (B, M).
            sums: From `_check_rows_kernel`, shape (B, 5); zeroed for the next step.
            clamped: The clamped values (`clamp_limits`), shape (B, K); None for none.
            limits: Their limits, shape (K, 2).
            first_column: Their first tangent entry.
            mats: Scratch, shape (B, 3, n, n).
            vecs: Scratch, shape (B, 8, n): the QP's, then the lower and upper bounds and the step.
            ints: Scratch, shape (B, 2, n).
            penalty: The violation's weight, shape (B,); raised past twice the hard rows' multipliers.
            costs: The soft cost, shape (B,); the penalized violation is added.
            delta: LM's step, shape (B, n); the QP's, if that one breaks a hard row or a limit.
            pred: LM's predicted decrease, shape (B,); of the penalized cost.
        """
        b = wp.tid()
        violation, linearized, feasible = T(sums[b, 0]), T(sums[b, 1] + sums[b, 3]), int(sums[b, 2] == 0.0)
        m, unmoved = int(sums[b, 4]), T(sums[b, 3])
        for k in range(5):  # zero for the next step's check
            sums[b, k] = 0.0
        for i in range(N):
            if wp.isnan(delta[b, i]):  # no factor
                feasible = 0
        rho = T(penalty[b])
        if feasible == 1:  # LM's step: its prediction, and the violation it removes
            costs[b] += float(rho * violation)
            pred[b] += float(rho * (violation - linearized))
            return
        lower, upper, x = vecs[b, 5], vecs[b, 6], vecs[b, 7]
        for i in range(N):
            lower[i] = T(-_UNBOUNDED)
            upper[i] = T(_UNBOUNDED)
            j = i - first_column
            if clamped.shape[0] > 0 and j >= 0 and j < clamped.shape[1]:
                lower[i] = T(limits[j, 0]) - T(clamped[b, j])
                upper[i] = T(limits[j, 1]) - T(clamped[b, j])
        status = solve(
            hessian[b], gradient[b], T(damping[b]), rows[b], offsets[b], m, lower, upper, x, ints[b, 0], ints[b, 1],
            mats[b, 0], mats[b, 1], mats[b, 2], vecs[b],
        )  # fmt: skip
        step = vec()
        for i in range(N):
            if status != 0:  # (a failed QP takes no step, as LM does without a factor; an infeasible one, its last)
                step[i] = x[i]
        model, multiplier, linearized = T(0.0), T(0.0), unmoved + T(0.0)
        for i in range(N):
            s = T(gradient[b, i])
            for j in range(N):
                s += T(0.5) * T(hessian[b, i, j]) * step[j]
            model += s * step[i]  # g^T x + x^T H x / 2
            delta[b, i] = float(step[i])
        for j in range(m):
            s = T(offsets[b, j])
            for i in range(N):
                s += T(rows[b, j, i]) * step[i]
            linearized += wp.max(s, T(0.0))
        for a in range(N):  # (a failed QP may leave a past solve's active set)
            if status != 0 and ints[b, 1, a] >= 0 and ints[b, 1, a] < m:
                multiplier = wp.max(multiplier, vecs[b, 0, a])
        rho = wp.max(rho, T(2.0) * multiplier)  # pyright: ignore[reportCallIssue]  # exact: above every multiplier
        penalty[b] = float(rho)
        costs[b] += float(rho * violation)
        pred[b] = float(rho * (violation - linearized) - model)

    constrain_step.__name__ = constrain_step.__qualname__ = f"_constrain_step_{n}_{dtype.__name__}"
    kernel = wp.kernel(enable_backward=False, module="unique")(constrain_step)
    _KERNEL_CACHE[key] = kernel
    return kernel


@wp.kernel
def _add_violation_kernel(
    residuals: wp.array2d(dtype=float), penalty: wp.array(dtype=float), costs: wp.array(dtype=float)
):
    """Add an element's penalized violation of its hard terms, `penalty * sum(max(r, 0))`, to its cost."""
    b = wp.tid()
    s = float(0.0)
    for j in range(residuals.shape[1]):
        s += wp.max(residuals[b, j], 0.0)
    costs[b] += penalty[b] * s


@wp.kernel
def _accept_kernel(
    costs: wp.array(dtype=float),
    residuals: wp.array2d(dtype=float),
    hard: wp.array2d(dtype=float),
    penalty: wp.array(dtype=float),
    pred: wp.array(dtype=float),
    rho_min: float,
    gain_ratio_epsilon: float,
    lam_factor: float,
    lam_lo: float,
    lam_hi: float,
    lam: wp.array(dtype=float),
    accepted_out: wp.array(dtype=int),
):
    """LM's accept on the proposed soft residuals' cost plus the hard terms' penalized violation."""
    b = wp.tid()
    rr, violation = float(0.0), float(0.0)
    for i in range(residuals.shape[1]):
        rr += residuals[b, i] * residuals[b, i]
    for j in range(hard.shape[1]):
        violation += wp.max(hard[b, j], 0.0)
    cost_new = 0.5 * rr + penalty[b] * violation
    accepted = lm_accepted(costs[b], cost_new, pred[b], rho_min, gain_ratio_epsilon)
    accepted_out[b] = wp.where(accepted, 1, 0)
    lam[b] = lm_damping(lam[b], accepted, lam_factor, lam_lo, lam_hi)
    if accepted:
        costs[b] = cost_new


# --- optimizer --------------------------------------------------------------
@dataclass(frozen=True)
class QPOptimizerConfig(LMOptimizerConfig):
    constraint_penalty: float = 1.0
    """Starting weight of the hard terms' violation in the cost; it grows past twice their largest multiplier."""

    def build(
        self, terms: Sequence[Cost], device: wp_device_type, active_dof_mask: Optional[wp.array] = None
    ) -> "QPOptimizer":
        """The optimizer a `PopulationSolver` steps with this config, unfused (its QPs don't fuse)."""
        return QPOptimizer(terms, replace(self, fused=False), device, active_dof_mask)


class QPOptimizer(LMOptimizer):
    """LM whose step is a QP when LM's breaks a constraint: hard terms' residuals stay `<= 0` to first order.

    Example:
        >>> from enum import Enum
        >>> import numpy as np
        >>> from robokit.opt import VarValues, VectorVar
        >>> from robokit.opt.optimizer import ResidualCost
        >>> class Key(Enum):
        ...     X = 0
        >>> class Affine(ResidualCost):  # A x + c
        ...     var_key = Key.X
        ...
        ...     def __init__(self, A, c, hard=False):
        ...         self.A, self.c, self.hard = np.float32(A), np.float32(c), hard
        ...
        ...     residual_dim = property(lambda self: len(self.c))
        ...
        ...     def compute_weighted_residual(self, var, *, out_residual, row_offset=0):
        ...         r = out_residual.numpy()
        ...         r[:, row_offset : row_offset + len(self.c)] = var.get(self.var_key).x.numpy() @ self.A.T + self.c
        ...         out_residual.assign(r)
        ...
        ...     def compute_weighted_jacobian(self, var, *, out_jacobian, row_offset=0):
        ...         J = out_jacobian.numpy()
        ...         J[:, row_offset : row_offset + len(self.c)] = self.A
        ...         out_jacobian.assign(J)
        >>> limits = wp.array([[-10.0, 10.0], [-10.0, 0.5]], dtype=float)
        >>> x = VectorVar(wp.zeros((1, 2), dtype=float), limits=limits)
        >>> distance = Affine(np.eye(2), [-2.0, -2.0])  # to (2, 2)
        >>> under = Affine([[1.0, 1.0]], [-2.0], hard=True)  # x0 + x1 <= 2
        >>> optimizer = QPOptimizer([distance, under], QPOptimizerConfig(max_iter=20))
        >>> solution = optimizer.solve(VarValues({Key.X: x}))[0].get(Key.X).x.numpy()
        >>> np.round(solution, 4)
        array([[1.5, 0.5]], dtype=float32)
    """

    _config_type = QPOptimizerConfig
    _accumulate = None  # (its QPs don't fuse)
    _takes_hard_terms = True
    _BATCH_BUFFERS = (*LMOptimizer._BATCH_BUFFERS, "penalty", "_hard_r", "_hard_J", "_qp_sums", "_qp_rows")
    _BATCH_BUFFERS += ("_qp_offsets", "_qp_mats", "_qp_vecs", "_qp_ints", "_qp_H", "_qp_g", "_qp_costs")

    def __init__(
        self,
        terms: Union[Cost, Sequence[Cost]],
        config: Optional[QPOptimizerConfig] = None,
        device: Optional[wp_device_type] = None,
        active_dof_mask: Optional[wp.array] = None,
    ):
        super().__init__(terms, config, device, active_dof_mask)
        self._hard: List[ResidualCost] = [t for t in self.terms if t.hard]
        self.terms = [t for t in self.terms if not t.hard]  # LM steps on the soft terms
        self._hold_limits = not self._hard  # the QPs bound the limits, exactly
        for t in self._hard:  # their rows come from a dense Jacobian, with no eager hooks
            cls = type(t)
            dense = isinstance(t, ResidualCost) and not isinstance(t, EagerCost)
            dense = dense and (
                cls.compute_weighted_jacobian is not ResidualCost.compute_weighted_jacobian
                or cls.compute_weighted_jacobian_analytic is not ResidualCost.compute_weighted_jacobian_analytic
            )
            if not dense:
                raise ValueError(f"{cls.__name__} can't be hard: QPOptimizer needs a dense Jacobian, no eager hooks")

    def _build(self, var: VarValues) -> None:
        cfg = self.config
        if cfg.linear_solver != "cholesky" or cfg.fused:
            raise ValueError("QPOptimizer needs linear_solver='cholesky' and fused=False")
        super()._build(var)
        if self._hard:
            self._fused_accept = None  # the accept scores the hard terms' violation too
        B, D, device = var.batch_size, var.tangent_dim, self.device
        M = sum(t.residual_dim for t in self._hard)
        self.penalty = wp.zeros(B, dtype=float, device=device)
        if not self._hard:  # LM's steps: no QP scratch
            return
        self._hard_stream = None  # on CUDA a stream beside LM's terms, unless a term reads another's results
        if device.is_cuda and all(t.parallel_safe for t in [*self.terms, *self._hard]):
            self._hard_stream, self._hard_event = wp.Stream(device), wp.Event(device)
        self._hard_r = wp.zeros((B, M), dtype=float, device=device)
        self._hard_J = wp.zeros((B, M, D), dtype=float, device=device)
        self._qp_sums = wp.zeros((B, 5), dtype=float, device=device)
        self._qp_rows, self._qp_offsets = wp.zeros_like(self._hard_J), wp.zeros_like(self._hard_r)
        # the step QPs' scalar: float32 on CUDA, where float64 runs 1/64 as fast on consumer GPUs
        self._qp_dtype = wp.float32 if device.is_cuda else f64
        self._qp_mats = wp.zeros((B, 3, D, D), dtype=self._qp_dtype, device=device)
        self._qp_vecs = wp.zeros((B, 8, D), dtype=self._qp_dtype, device=device)
        self._qp_ints = wp.zeros((B, 2, D), dtype=int, device=device)
        # past 47 entries LM factors JᵀJ in place (banded tiles), so the QP forms it again
        self._qp_H = self._qp_g = self._qp_costs = None
        if D > 47 and self._fused_solve is None:
            self._qp_H, self._qp_g = wp.zeros((B, D, D), dtype=float, device=device), wp.zeros((B, D, 1), device=device)
            self._qp_costs = wp.zeros(B, dtype=float, device=device)

    def _start(self, var: VarValues) -> None:
        self.penalty.fill_(self.config.constraint_penalty)
        super()._start(var)

    def _compute_costs(self, var: VarValues, costs: wp.array):
        """The soft terms' cost plus the hard terms' penalized violation."""
        super()._compute_costs(var, costs)
        if not self._hard:
            return
        offset = 0
        for term in self._hard:
            term.precompute(var, need_gradient=False)
            term.compute_weighted_residual(var, out_residual=self._hard_r, row_offset=offset)
            offset += term.residual_dim
        inputs = [self._hard_r, self.penalty]
        wp.launch(_add_violation_kernel, self.batch_size, inputs=inputs, outputs=[costs], device=self.device)

    def _accept_body(self, var: VarValues):
        if not self._hard or self._wide_pr is None:  # LM's accept, with `_compute_costs`
            return super()._accept_body(var)
        proposed = self._proposed_var  # LM's fused accept, scoring the hard terms too
        self._evaluate_hard(proposed, need_jacobian=False)
        for term in self.terms:
            term.precompute(proposed, need_gradient=False)

        def _fn(t: ResidualCost, o: int):
            t.compute_weighted_residual(proposed, out_residual=self._wide_pr, row_offset=o)

        self._run_terms(self._default_terms, self._default_offsets, _fn)
        self._join_hard()
        inputs = [self.costs, self._wide_pr, self._hard_r, self.penalty, self.pred_reduction, *self._accept_args]
        outputs = [self.lm, self.accept_mask]
        wp.launch(_accept_kernel, self.batch_size, inputs=inputs, outputs=outputs, device=self.device)
        var.accept(self.accept_mask, proposed)

    def _evaluate_hard(self, var: VarValues, need_jacobian: bool):
        """The hard terms' rows at `var`, on CUDA on their own stream beside LM's terms until `_join_hard`."""
        for term in self._hard:  # (on the main stream: the terms share the state it prepares)
            term.precompute(var, need_gradient=need_jacobian)
        main = wp.get_stream(self.device) if self._hard_stream is not None else None
        if main is not None:
            self._hard_stream.wait_event(main.record_event())
        with wp.ScopedStream(self._hard_stream) if main is not None else nullcontext():
            offset = 0  # (`_hard_J` is zero: the check zeroes it)
            for term in self._hard:
                term.compute_weighted_residual(var, out_residual=self._hard_r, row_offset=offset)
                if need_jacobian:
                    term.compute_weighted_jacobian(var, out_jacobian=self._hard_J, row_offset=offset)
                offset += term.residual_dim
            if need_jacobian and offset and self._active_dof_mask is not None:  # frozen entries out of the rows
                self._mask_gradient(self._hard_J.reshape((self.batch_size * offset, self.total_tangent_dim)))
        if main is not None:
            self._hard_stream.record_event(self._hard_event)

    def _join_hard(self):
        if self._hard_stream is not None:
            wp.get_stream(self.device).wait_event(self._hard_event)

    def _propose_body(self, var: VarValues):
        if self._hard:
            self._evaluate_hard(var, need_jacobian=True)
        super()._propose_body(var)

    def _constrain_step(self, var: VarValues):
        if not self._hard:  # LM's step
            return
        B, D, device = self.batch_size, self.total_tangent_dim, self.device
        offset = sum(t.residual_dim for t in self._hard)
        self._join_hard()
        clamped, limits, column = None, None, 0
        for v in var.values():
            bounds = v.clamp_limits()
            if bounds is not None:  # the clamped values are its last tangent entries
                clamped, limits = bounds
                column += v.tangent_dim - clamped.shape[1]
                break
            column += v.tangent_dim
        hessian, gradient = self.hessian, self.gradient
        jacobian = self._wide_J if self._fused_solve is not None else None  # the fused solve leaves J, not JᵀJ
        residual = self._wide_r if jacobian is not None else None
        inputs = [self._hard_J, self._hard_r, self.delta, jacobian, residual]  # (it forms JᵀJ too, if not formed)
        inputs += [clamped, limits, column]
        outputs = [self._qp_sums, self._qp_rows, self._qp_offsets, hessian, gradient]
        threads = max(offset, D, D * D if jacobian is not None else 0)
        wp.launch(_check_rows_kernel, (B, threads), inputs=inputs, outputs=outputs, device=device)
        inputs = [hessian, gradient.reshape((B, D)), self.lm, self._qp_rows, self._qp_offsets, self._qp_sums]
        inputs += [clamped, limits, column]
        outputs = [self._qp_mats, self._qp_vecs, self._qp_ints, self.penalty, self.costs, self.delta]
        outputs.append(self.pred_reduction)

        if self._qp_H is not None:  # LM factored JᵀJ in place: form it again
            inputs[0], inputs[1] = self._qp_H, self._qp_g.reshape((B, D))
            self._qp_H.zero_()
            self._qp_g.zero_()
            self._accumulate_normal_equations(var, self._qp_costs, self._qp_H, self._qp_g)
            if self._active_dof_mask is not None:
                mask = [self._qp_H, self._active_dof_mask]
                wp.launch(_mask_hessian_kernel, (B, D, D), inputs=mask, device=device)
                self._mask_gradient(self._qp_g.reshape((B, D)))
        kernel = _constrain_step_kernel(D, self._qp_dtype)  # (a warp per block: the QPs spread over the SMs)
        wp.launch(kernel, B, inputs=inputs, outputs=outputs, device=device, block_dim=32)
