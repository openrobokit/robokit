# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# The kernel is the vector-free L-BFGS of Chen et al. 2014.
import zlib
from dataclasses import dataclass, replace
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.opt.optimizer import (
    Cost,
    FrameGradientMap,
    GradientCost,
    Optimizer,
    OptimizerConfig,
)
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import group_sum, row_sum32, row_sync, warp_row_sum32, warp_shuffle, wp_device_type


@dataclass(frozen=True)
class LBFGSOptimizerConfig(OptimizerConfig):
    early_stopping_interval: int = 0
    """Off by default: without host checks, a folded line search defers each step into the next direction launch."""
    history_len: int = 10
    """Curvature pairs kept for the two-loop recursion."""
    h0_scale: float = 1.0
    """Initial inverse-Hessian scale when there is no history or `normalize_direction` is on (else Barzilai-Borwein)."""
    line_search_alphas: tuple = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 5e-1, 1.0)
    """Trial step sizes, evaluated in parallel."""
    wolfe_c1: float = 1e-4
    """Sufficient-decrease constant."""
    wolfe_c2: float = 0.9
    """Curvature constant (approx_wolfe)."""
    line_search: Literal["armijo", "approx_wolfe"] = "armijo"
    """`armijo` takes the largest passing trial; `approx_wolfe` also checks curvature and needs folded gradients."""
    normalize_direction: bool = False
    """Normalize directions so trial steps are lengths; H0 then uses `h0_scale` instead of Barzilai-Borwein."""
    gradient_mode: Literal["analytic_jacobian", "autodiff", "analytic_gradient"] = "analytic_jacobian"
    """`analytic_jacobian` reduces Jᵀr over a shared J, `autodiff` uses the tape, `analytic_gradient` term kernels."""
    fold_line_search_gradient: bool = False
    """Fold trial gradients to skip a recompute; needs analytic_gradient or all-sparse analytic_jacobian terms."""

    fused: Union[bool, Literal["auto"]] = False
    """Costs in one fused kernel a launch (each trial's); a term that can't fuse raises ("auto": runs unfused)."""

    def build(
        self, terms: Sequence[Cost], device: wp_device_type, active_dof_mask: Optional[wp.array] = None
    ) -> "LBFGSOptimizer":
        """Runs without a per-iteration graph: each step branches on the host iteration count."""
        return LBFGSOptimizer(terms, replace(self, cuda_graph_mode="none"), device, active_dof_mask)


_KERNEL_CACHE: Dict[tuple, Any] = {}
_TRIAL_SMEM, _MATRIX_SMEM = 4096, 2048  # floats of a row's trial gradients the direction launch maps, then its map


# Block shared float `slot` of a row's trial gradients and frame map: written with `x` when `store`, then read (CUDA).
@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __shared__ float robokit_lbfgs_trials[4096 + 2048];
    if (store) robokit_lbfgs_trials[slot] = x;
    return robokit_lbfgs_trials[slot];
#else
    return x;
#endif
"""
)
def _trial_smem(slot: int, store: int, x: float) -> float: ...


@wp.struct
class _InLaunch:
    """The direction launch's other work: trial gradients through a frame map."""

    projection: wp.array2d(dtype=wp.float32)  # (frames, frames), `FrameGradientMap.matrix`
    projection_width: int
    projection_offset: int


@wp.struct
class _History:
    """The rows' curvature history: their pairs (s, y), each pair's s . y and rho, and the ring's count and start."""

    s_history: wp.array3d(dtype=wp.float32)  # (B, Mc, Dc)
    y_history: wp.array3d(dtype=wp.float32)  # (B, Mc, Dc)
    sy_history: wp.array3d(dtype=wp.float32)  # (B, Mc, Mc) s . y of the slots' pairs, row older than column
    rho_history: wp.array2d(dtype=wp.float32)  # (B, Mc)
    history_count: wp.array1d(dtype=wp.int32)  # (B,)
    history_start: wp.array1d(dtype=wp.int32)  # (B,)


class LBFGSOptimizer(Optimizer):
    _autodiff_masks = True
    _trials = True  # (fused: its line search's trials scored in one launch)

    @staticmethod
    def _direction_funcs(
        tangent_dim: int, history_len: int, threads: int, h0_scale: float, normalize: bool, alone: bool = True
    ) -> Any:
        """The history's load and the direction from it, a row on `threads` threads (its fused problem's too)."""
        key = ("direction", tangent_dim, history_len, threads, h0_scale, normalize, alone)
        rows = row_sum32 if alone else warp_row_sum32  # (not `alone`: a warp of a problem's several, each alike)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        # each thread keeps every threads-th element, its history newest first and each pair's rho, in registers
        batched = threads >= 32  # whole warps: lane h carries pair h, the dots in two row sums; else the textbook loops
        if batched and history_len > 15:  # pairs unroll: at most 15, within Warp's default `max_unroll` (16)
            raise ValueError("history_len takes at most 15 pairs on CUDA")
        dims, pairs, chunks, unit = tangent_dim, history_len, -(-tangent_dim // threads), int(normalize)  # unit steps
        lane_vector = wp.types.vector(length=chunks, dtype=wp.float32)
        history_vector = wp.types.vector(length=pairs, dtype=wp.float32)
        history_rows = wp.types.matrix(shape=(pairs, chunks), dtype=wp.float32)
        sums32 = wp.types.vector(length=32, dtype=wp.float32)

        @wp.func
        def _load_history(
            batch_idx: int,
            thread: int,
            count: int,
            start: int,
            gradient: wp.array2d(dtype=wp.float32),
            gradient_prev: wp.array2d(dtype=wp.float32),
            last_step: wp.array2d(dtype=wp.float32),
            s_history: wp.array3d(dtype=wp.float32),
            y_history: wp.array3d(dtype=wp.float32),
            rho_history: wp.array2d(dtype=wp.float32),
        ):
            """Load each thread's every Lc-th history element, the pairs' rho (newest first), its gradients and step."""
            s_rows = history_rows()
            y_rows = history_rows()
            rho = history_vector()
            g = lane_vector()
            step = lane_vector()  # as `integrate` reported it (possibly shortened by variable limits)
            g_prev = lane_vector()
            for i in range(wp.static(pairs)):
                slot = (start + count - 1 - i + pairs) % pairs
                rho[i] = wp.where(i < count, rho_history[batch_idx, slot], 0.0)
                for chunk_idx in range(wp.static(chunks)):
                    valid = thread + threads * chunk_idx < dims and i < count
                    dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                    s_rows[i, chunk_idx] = wp.where(valid, s_history[batch_idx, slot, dim_idx], 0.0)
                    y_rows[i, chunk_idx] = wp.where(valid, y_history[batch_idx, slot, dim_idx], 0.0)
            for chunk_idx in range(wp.static(chunks)):
                dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                valid = thread + threads * chunk_idx < dims
                g[chunk_idx] = wp.where(valid, gradient[batch_idx, dim_idx], 0.0)
                g_prev[chunk_idx] = wp.where(valid, gradient_prev[batch_idx, dim_idx], 0.0)
                step[chunk_idx] = wp.where(valid, last_step[batch_idx, dim_idx], 0.0)
            return s_rows, y_rows, rho, g, step, g_prev

        @wp.func
        def _direction(
            batch_idx: int,
            thread: int,
            count: int,
            start: int,
            g: lane_vector,
            step: lane_vector,
            change: lane_vector,
            s_rows: history_rows,
            y_rows: history_rows,
            rho: history_vector,
            s_history: wp.array3d(dtype=wp.float32),
            y_history: wp.array3d(dtype=wp.float32),
            sy_history: wp.array3d(dtype=wp.float32),
            rho_history: wp.array2d(dtype=wp.float32),
            history_count: wp.array1d(dtype=wp.int32),
            history_start: wp.array1d(dtype=wp.int32),
        ):
            """The previous step's pair (s, y) joins the history when s . y > 0; then the direction -H g and g . d."""
            pair_idx = thread % 32  # the history pair this thread carries through the scalar two-loop, newest first
            if wp.static(not batched):  # s . y alone: the textbook loops take their dots one at a time
                total = group_sum(wp.dot(step, change), threads)
                y_dot_s = total
                own_old_sy = float(0.0)
            else:  # s . y, s . g, and each older s_i . y; each older s_i . g, in one row sum
                dots = sums32()
                dots[0] = wp.dot(step, change)
                dots[1] = wp.dot(step, g)
                for i in range(wp.static(pairs)):
                    dots[2 + i] = wp.dot(s_rows[i], g)
                    dots[2 + pairs + i] = wp.dot(s_rows[i], change)
                total = rows(dots, threads)
                y_dot_s = warp_shuffle(total, 0)
                own_old_sy = warp_shuffle(total, 2 + pairs + pair_idx)  # s_h . y of older pair h
            new = y_dot_s > 1.0e-8 and wp.isfinite(y_dot_s)  # the pair becomes the newest
            if new:  # this thread's rows and rho shift one older; stored as the newest, with its s_i . y column
                write_idx = (start + count) % pairs
                if wp.static(batched or threads == 1):  # (fused problems sharing a warp: stored after their loop)
                    for chunk_idx in range(wp.static(chunks)):
                        if thread + threads * chunk_idx < dims:
                            s_history[batch_idx, write_idx, thread + threads * chunk_idx] = step[chunk_idx]
                            y_history[batch_idx, write_idx, thread + threads * chunk_idx] = change[chunk_idx]
                    if thread < count and thread < pairs - 1:  # the older pairs kept: s_i . y in the new pair's column
                        sy_history[batch_idx, (start + count - 1 - thread) % pairs, write_idx] = own_old_sy
                    if thread == 0:
                        rho_history[batch_idx, write_idx] = 1.0 / y_dot_s
                for j in range(wp.static(pairs - 1)):
                    i = pairs - 1 - j
                    s_rows[i] = s_rows[i - 1]
                    y_rows[i] = y_rows[i - 1]
                    rho[i] = rho[i - 1]
                s_rows[0] = step
                y_rows[0] = change
                rho[0] = 1.0 / y_dot_s
                if count < pairs:
                    count += 1
                else:
                    start = (start + 1) % pairs
                if thread == 0 and wp.static(batched or threads == 1):
                    history_count[batch_idx] = count
                    history_start[batch_idx] = start
            q = g
            if wp.static(not batched):
                alpha = history_vector()
                for i in range(wp.static(pairs)):
                    alpha[i] = rho[i] * group_sum(wp.dot(s_rows[i], q), threads)
                    q = q - alpha[i] * y_rows[i]
                y_y = group_sum(wp.dot(y_rows[0], y_rows[0]), threads)
                bb = unit == 0 and count > 0 and y_y > 1.0e-12
                q = wp.where(bb, 1.0 / (rho[0] * y_y), h0_scale) * q
                for j in range(wp.static(pairs)):
                    i = pairs - 1 - j
                    q = q + (alpha[i] - rho[i] * group_sum(wp.dot(y_rows[i], q), threads)) * s_rows[i]
                slope = -group_sum(wp.dot(g, q), threads)
            else:
                # lane h: s_h . y_j for newer j (the first loop's, before step h), s_j . y_h for older j (the second's)
                cross = history_vector()
                slot_h = (start + count - 1 - wp.min(pair_idx, pairs - 1) + pairs) % pairs
                own_new_sy = warp_shuffle(total, 1 + pairs + pair_idx)
                for j in range(wp.static(pairs)):
                    slot_j = (start + count - 1 - j + pairs) % pairs
                    newer = j < pair_idx
                    stored = sy_history[batch_idx, wp.where(newer, slot_h, slot_j), wp.where(newer, slot_j, slot_h)]
                    fresh = wp.where(j == 0, own_new_sy, warp_shuffle(total, 1 + pairs + j))  # (new: from the row sum)
                    entry = wp.where(new and (j == 0 or pair_idx == 0), fresh, stored)
                    cross[j] = wp.where(pair_idx < count and j < count, entry, 0.0)

                # First L-BFGS loop runs newest to oldest: alpha_i = rho_i s_i · (g - newer alpha_j y_j).
                s_g = warp_shuffle(total, wp.where(new, 1, 2) + pair_idx)  # s_h . g
                alpha = history_vector()
                for i in range(wp.static(pairs)):
                    alpha[i] = rho[i] * warp_shuffle(s_g, i)
                    s_g -= alpha[i] * cross[i]
                for i in range(wp.static(pairs)):
                    q = q - alpha[i] * y_rows[i]

                # y_i · q, g · q, and newest y · y / s · y for Barzilai-Borwein H0 (normalized steps stay lengths)
                dots = sums32()
                for i in range(wp.static(pairs)):
                    dots[i] = wp.dot(y_rows[i], q)
                dots[pairs] = wp.dot(y_rows[0], y_rows[0])
                dots[pairs + 1] = wp.dot(s_rows[0], y_rows[0])
                dots[pairs + 2] = wp.dot(g, q)
                y_q = rows(dots, threads)
                y_y = warp_shuffle(y_q, pairs)
                bb = unit == 0 and count > 0 and y_y > 1.0e-12
                gamma = wp.where(bb, warp_shuffle(y_q, pairs + 1) / y_y, h0_scale)

                # second loop, oldest to newest: beta_i = rho_i y_i . (gamma q + sum of older (alpha_j - beta_j) s_j)
                coefficient = history_vector()  # alpha_i - beta_i
                s_r = float(0.0)
                slope = -gamma * warp_shuffle(y_q, pairs + 2)  # g . d = -gamma g . q - sum of coefficient_i s_i . g
                for j in range(wp.static(pairs)):
                    i = pairs - 1 - j
                    coefficient[i] = alpha[i] - rho[i] * warp_shuffle(gamma * y_q + s_r, i)
                    s_r += coefficient[i] * cross[i]
                    slope -= coefficient[i] * warp_shuffle(total, wp.where(new, 1, 2) + i)
                q = gamma * q
                for i in range(wp.static(pairs)):
                    q = q + coefficient[i] * s_rows[i]
            q = -q
            if unit != 0:
                norm = wp.sqrt(group_sum(wp.dot(q, q), threads))
                if norm > 1.0e-12:
                    q = q / norm
                    slope = slope / norm
            return q, slope, count, start, s_rows, y_rows, rho

        _KERNEL_CACHE[key] = (_load_history, _direction)
        return _KERNEL_CACHE[key]

    @classmethod
    def _build_kernel(
        cls,
        tangent_dim: int,
        history_len: int,
        num_alphas: int,
        threads: int,
        fold_gradient: bool,
        approx_wolfe: bool,
        zero_trials: bool,
        wolfe_c1: float,
        wolfe_c2: float,
        h0_scale: float,
        normalize_direction: bool = False,
        projection_frames: int = 0,
        projection_band: int = 0,
    ) -> wp.Kernel:
        """A vector-free L-BFGS kernel per tangent size, history length and row threads."""
        key = (tangent_dim, history_len, num_alphas, threads, fold_gradient, approx_wolfe, zero_trials)
        key += (wolfe_c1, wolfe_c2, h0_scale, normalize_direction, projection_frames, projection_band)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        _load_history, _direction = cls._direction_funcs(
            tangent_dim, history_len, threads, h0_scale, normalize_direction
        )
        dims, threads = wp.constant(tangent_dim), wp.constant(threads)
        # fixed once the solver is built: the kernel and its stages read them as constants
        fold_gradient, approx_wolfe, zero_trials = (
            wp.constant(int(fold_gradient)),
            wp.constant(int(approx_wolfe)),
            wp.constant(int(zero_trials)),
        )
        wolfe_c1, wolfe_c2 = wp.constant(float(wolfe_c1)), wp.constant(float(wolfe_c2))
        chunks = wp.constant((dims + threads - 1) // threads)
        lane_vector = wp.types.vector(length=chunks, dtype=wp.float32)
        sums32 = wp.types.vector(length=32, dtype=wp.float32)
        trials = wp.constant(num_alphas)
        line_search_vector = wp.types.vector(length=trials, dtype=wp.float32)
        trial_rows = wp.types.matrix(shape=(trials, chunks), dtype=wp.float32)
        projected = wp.constant(int(projection_frames))  # > 0: trial gradients mapped here (`FrameGradientMap`)
        band = wp.constant(int(projection_band))  # the map's half-bandwidth in frames

        @wp.func
        def _trial_gradient(extra: _InLaunch, raw: wp.array2d(dtype=wp.float32), e: int, trial: int, dim: int) -> float:
            """Trial `e`'s gradient at `dim`; when `projected`, through the frame map from the block's shared copy."""
            value = raw[e, dim]
            if projected != 0:
                width, offset = extra.projection_width, extra.projection_offset
                frame, dof = dim // width, dim % width - offset
                if frame < projected:
                    value = float(0.0)
                    if dof >= 0:
                        row, at = trial * dims + offset + dof, _TRIAL_SMEM + frame * (2 * band + 1) + band - frame
                        for k in range(wp.max(0, frame - band), wp.min(projected, frame + band + 1)):  # (zeros past)
                            value += _trial_smem(at + k, 0, 0.0) * _trial_smem(row + k * width, 0, 0.0)
            return value

        @wp.func
        def _select_best_step(
            batch_idx: int,
            thread: int,
            step_sizes: line_search_vector,
            mask: wp.array1d(dtype=wp.float32),
            expanded_costs: wp.array1d(dtype=wp.float32),
            expanded_gradient: wp.array2d(dtype=wp.float32),
            candidate_velocities: wp.array2d(dtype=wp.float32),
            slope_out: wp.array1d(dtype=wp.float32),
            last_step: wp.array2d(dtype=wp.float32),
            gradient: wp.array2d(dtype=wp.float32),
            gradient_prev: wp.array2d(dtype=wp.float32),
            costs: wp.array1d(dtype=wp.float32),
            winner_idx: wp.array1d(dtype=wp.int32),
            best_costs: wp.array1d(dtype=wp.float32),
            improved: wp.array1d(dtype=wp.int32),
            extra: _InLaunch,
        ):
            """All row threads select the pending trial, move its gradient, and compare its score with the best."""
            base = batch_idx * trials
            if projected != 0:  # the row's trial gradients and the frame map into shared memory
                for idx in range(thread, trials * dims, threads):
                    _trial_smem(idx, 1, expanded_gradient[base + idx // dims, idx % dims])
                for idx in range(thread, projected * (2 * band + 1), threads):  # the map's band, a frame's row each
                    f, c = idx // (2 * band + 1), idx // (2 * band + 1) - band + idx % (2 * band + 1)
                    x = extra.projection[f, wp.clamp(c, 0, projected - 1)]
                    _trial_smem(_TRIAL_SMEM + idx, 1, wp.where(c >= 0 and c < projected, x, 0.0))
                row_sync()
            trial_values = trial_rows()  # each trial's gradient at this thread's dims, loaded once
            if approx_wolfe != 0 or fold_gradient != 0:
                for trial_idx in range(trials):
                    for chunk_idx in range(chunks):
                        dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                        trial_values[trial_idx, chunk_idx] = _trial_gradient(
                            extra, expanded_gradient, base + trial_idx, trial_idx, dim_idx
                        )
            cost_curr = costs[batch_idx]
            trial_costs = line_search_vector()
            for trial_idx in range(trials):
                trial_costs[trial_idx] = expanded_costs[base + trial_idx]
            slopes = sums32()
            # loads outside branches, from indices kept in range, so each issues without waiting on the last
            if approx_wolfe != 0:  # gradient . direction at each trial
                for trial_idx in range(trials):
                    for chunk_idx in range(chunks):
                        dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                        e = base + trial_idx
                        dot = trial_values[trial_idx, chunk_idx] * candidate_velocities[e, dim_idx]
                        slopes[trial_idx] += wp.where(thread + threads * chunk_idx < dims, dot, 0.0)
                slopes[0] = row_sum32(slopes)
            # Select the largest passing trial: approx Wolfe falls back to the smallest; Armijo falls back to no step.
            accept = wp.where(approx_wolfe != 0, 0, -1)
            accepted_cost = wp.where(approx_wolfe != 0, trial_costs[0], cost_curr)
            slope_0 = wp.where(approx_wolfe != 0, warp_shuffle(slopes[0], 0) / step_sizes[0], slope_out[batch_idx])
            reference = accepted_cost
            for trial_idx in range(trials):
                slope = (
                    wp.where(threads > 1, warp_shuffle(slopes[0], trial_idx), slopes[trial_idx]) / step_sizes[trial_idx]
                )
                sufficient = trial_costs[trial_idx] <= reference + wolfe_c1 * step_sizes[trial_idx] * slope_0
                curvature = wp.where(approx_wolfe != 0, slope >= wolfe_c2 * slope_0, slope_0 < 0.0)
                if sufficient and curvature:
                    accept = trial_idx
                    accepted_cost = trial_costs[trial_idx]
            winner = wp.where(accept >= 0, base + accept, -1)
            new_cost = accepted_cost
            row_sync()  # every thread read the current cost before it is replaced
            for chunk_idx in range(chunks):
                dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                step_d = wp.where(winner >= 0, candidate_velocities[wp.max(winner, 0), dim_idx], 0.0)
                gradient_d = gradient[batch_idx, dim_idx]
                new_gradient = gradient_d
                if fold_gradient != 0:
                    new_gradient = wp.where(
                        winner >= 0, trial_values[wp.max(accept, 0), chunk_idx] * mask[dim_idx], gradient_d
                    )
                if thread + threads * chunk_idx < dims:
                    last_step[batch_idx, dim_idx] = step_d
                    if fold_gradient != 0:
                        gradient_prev[batch_idx, dim_idx] = gradient_d
                        gradient[batch_idx, dim_idx] = new_gradient
                    if zero_trials != 0:
                        for trial_idx in range(trials):
                            expanded_gradient[base + trial_idx, dim_idx] = 0.0
            if thread == 0:
                winner_idx[batch_idx] = winner
                costs[batch_idx] = new_cost
                improved[batch_idx] = wp.where(new_cost < best_costs[batch_idx], 1, 0)  # the host then keeps it
                best_costs[batch_idx] = wp.min(new_cost, best_costs[batch_idx])
                if zero_trials != 0:
                    for trial_idx in range(trials):
                        expanded_costs[base + trial_idx] = 0.0

        @wp.func
        def _write_candidates(
            batch_idx: int,
            thread: int,
            q: lane_vector,
            slope: float,
            step_sizes: line_search_vector,
            mask: wp.array1d(dtype=wp.float32),
            search_direction: wp.array2d(dtype=wp.float32),
            candidate_velocities: wp.array2d(dtype=wp.float32),
            slope_out: wp.array1d(dtype=wp.float32),
        ):
            """The direction and each line-search trial's step."""
            for chunk_idx in range(chunks):
                dim_idx = wp.min(thread + threads * chunk_idx, dims - 1)
                masked = q[chunk_idx] * mask[dim_idx]
                if thread + threads * chunk_idx < dims:
                    search_direction[batch_idx, dim_idx] = q[chunk_idx]
                    for trial_idx in range(trials):
                        candidate_velocities[batch_idx * trials + trial_idx, dim_idx] = step_sizes[trial_idx] * masked
            if thread == 0:
                slope_out[batch_idx] = slope  # g . direction, for the Armijo line search

        def _lbfgs_iteration(  # pragma: no cover (a Warp kernel body)
            last_step: wp.array2d(dtype=wp.float32),  # (B, Dc)
            gradient: wp.array2d(dtype=wp.float32),  # (B, Dc)
            gradient_prev: wp.array2d(dtype=wp.float32),  # (B, Dc)
            history: _History,
            alphas: wp.array1d(dtype=wp.float32),  # (S,) line-search step sizes
            mask: wp.array1d(dtype=wp.float32),  # (Dc,) locked tangent dims don't move
            select_first: int,  # first take the pending line search's step
            direction: int,  # 0: the step alone
            expanded_costs: wp.array1d(dtype=wp.float32),  # (B * S,)
            expanded_gradient: wp.array2d(dtype=wp.float32),  # (B * S, Dc), approx_wolfe or folding only
            search_direction: wp.array2d(dtype=wp.float32),  # (B, Dc)
            slope_out: wp.array1d(dtype=wp.float32),  # (B,) the step's slope in (Armijo), the new one out
            candidate_velocities: wp.array2d(dtype=wp.float32),  # (B * S, Dc) each line-search trial's step
            costs: wp.array1d(dtype=wp.float32),  # (B,) the current cost in; the winner's out when folding
            winner_idx: wp.array1d(dtype=wp.int32),  # (B,) expanded-batch index of the winner, -1: no step
            best_costs: wp.array1d(dtype=wp.float32),  # (B,) the lowest cost seen
            improved: wp.array1d(dtype=wp.int32),  # (B,) 1 where this iterate is the new lowest
            extra: _InLaunch,
        ):
            tid = wp.tid()
            batch_idx, thread = tid // threads, tid % threads
            step_sizes = line_search_vector()
            for trial_idx in range(trials):
                step_sizes[trial_idx] = alphas[trial_idx]
            if select_first != 0:
                _select_best_step(
                    batch_idx,
                    thread,
                    step_sizes,
                    mask,
                    expanded_costs,
                    expanded_gradient,
                    candidate_velocities,
                    slope_out,
                    last_step,
                    gradient,
                    gradient_prev,
                    costs,
                    winner_idx,
                    best_costs,
                    improved,
                    extra,
                )
            if direction == 0:
                return

            count = history.history_count[batch_idx]
            start = history.history_start[batch_idx]
            s_rows, y_rows, rho, g, step, g_prev = _load_history(
                batch_idx,
                thread,
                count,
                start,
                gradient,
                gradient_prev,
                last_step,
                history.s_history,
                history.y_history,
                history.rho_history,
            )
            q, slope, count, start, s_rows, y_rows, rho = _direction(
                batch_idx,
                thread,
                count,
                start,
                g,
                step,
                g - g_prev,
                s_rows,
                y_rows,
                rho,
                history.s_history,
                history.y_history,
                history.sy_history,
                history.rho_history,
                history.history_count,
                history.history_start,
            )
            _write_candidates(
                batch_idx,
                thread,
                q,
                slope,
                step_sizes,
                mask,
                search_direction,
                candidate_velocities,
                slope_out,
            )

        # Warp keys the kernel by qualname: name it by config, not build order, so every process hits its kernel cache
        _lbfgs_iteration.__qualname__ = f"_lbfgs_iteration_{zlib.crc32(repr(key).encode()):x}"
        _KERNEL_CACHE[key] = wp.kernel(enable_backward=False, module="unique")(_lbfgs_iteration)
        return _KERNEL_CACHE[key]

    def _tiled_search_direction(self, var: VarValues, select_first: bool = False, direction: bool = True):
        """Update the curvature history, compute the direction and build the line-search trials in one launch."""
        wp.launch(
            self._search_direction_kernel,
            dim=self.batch_size * self._threads,
            inputs=[
                self.last_step_dq,
                self.gradient,
                self.gradient_prev,
                self._history,
                self.line_search_alphas,
                self._mask,
                int(select_first),
                int(direction),
                self._expanded_costs,
                self._expanded_gradient,
            ],
            outputs=[
                self.search_direction,
                self.initial_slope,
                self._candidate_velocities,
                self.costs,
                self._winner_expanded_idx,
                self.best_costs,
                self._best_improved,
                self._extra,
            ],
            block_dim=self._threads,
            device=self.device,
        )

    _config_type = LBFGSOptimizerConfig

    def _build(self, var: VarValues):
        config, device = self.config, self.device
        D, M = var.tangent_dim, config.history_len
        approx_wolfe = config.line_search == "approx_wolfe"
        self._threads = min(-(-D // 32) * 32, 256) if device.is_cuda else 1
        jac_mode = config.gradient_mode == "analytic_jacobian"
        all_sparse = self.is_all_sparse
        self._build_terms(var, residuals_require_grad=(config.gradient_mode == "autodiff"))

        B = self.max_batch_size
        n_line_search = self.n_line_search = len(config.line_search_alphas)
        zf = lambda s, dt=wp.float32: wp.zeros(s, dtype=dt, device=device)
        self.gradient, self.gradient_prev, self.search_direction, self.last_step_dq = (zf((B, D)) for _ in range(4))
        # locked tangent dims (reduced-DOF subset + lock_frames) never move; all ones without a mask
        self._mask = self._active_dof_mask if self._active_dof_mask is not None else wp.ones(D, device=device)
        self._best_var = var.clone()  # the lowest-cost iterate, which the solve returns
        self._side_stream = wp.Stream(device) if device.is_cuda else None  # where a deferred step's direction runs
        self.best_costs, self._best_improved, self.initial_slope = zf((B,)), zf((B,), wp.int32), zf((B,))

        # L-BFGS history
        self.s_history, self.y_history, self.rho_history = zf((B, M, D)), zf((B, M, D)), zf((B, M))
        self.sy_history, self.history_count, self.history_start = zf((B, M, M)), zf((B,), wp.int32), zf((B,), wp.int32)
        self._history = _History()  # the direction launch's one argument (a smaller batch: the arrays' first rows)
        for name in ("s_history", "y_history", "sy_history", "rho_history", "history_count", "history_start"):
            setattr(self._history, name, getattr(self, name))

        # line search buffers (parallel expanded-batch evaluation)
        self.line_search_alphas = wp.from_numpy(
            np.array(config.line_search_alphas, dtype=np.float32), dtype=wp.float32, device=device
        )
        expanded_batch = B * n_line_search
        # fold needs an expanded-batch gradient: analytic_gradient, sparse analytic_jacobian, or its fused kernel
        self._fold = self._step_launches or (
            config.fold_line_search_gradient
            and (config.gradient_mode == "analytic_gradient" or (jac_mode and all_sparse))
        )
        if approx_wolfe and not self._fold:
            raise ValueError("approx_wolfe line search needs the folded line-search gradient.")
        # Clear each sparse trial after reading so the next search accumulates its cost and gradient once.
        self._zero_trials = device.is_cuda and self._fold and jac_mode and all_sparse
        self._expanded_indices = wp.from_numpy(
            np.repeat(np.arange(B), n_line_search).astype(np.int32), dtype=wp.int32, device=device
        )
        self._expanded_var = var.gather(self._expanded_indices)
        self._expanded_proposed_var = self._expanded_var.clone()
        # on CUDA, the direction launch maps the trials' gradients
        gmap = self.gradient_projection if isinstance(self.gradient_projection, FrameGradientMap) else None
        frames = gmap.matrix.shape[0] if gmap is not None and self._fold and device.is_cuda else 0
        nonzero = np.argwhere(gmap.matrix.numpy() != 0.0) if frames else np.zeros((1, 2))
        band = int(np.abs(nonzero[:, 0] - nonzero[:, 1]).max(initial=0))  # the map's half-bandwidth in frames
        fits = frames * (2 * band + 1) <= _MATRIX_SMEM and n_line_search * D <= _TRIAL_SMEM
        self._projected = frames if fits else 0
        self._extra = _InLaunch()
        # fused: its trials' kernel takes the deferred step, into the other of two iterates (`_start`)
        moving = var.fused_var()
        self._other_var = moving.clone() if self._step_launches and moving is not None else None
        # windows: their trials read a copy of the steps, as their halos read a neighbor's while it writes them taken
        self._trial_steps = zf((expanded_batch, D)) if self._step_launches and self._fused._window[2] > 1 else None
        self._trials_args: Dict[tuple, Any] = {}  # (`_get_fused_trials`' by their arrays, the structs kept alive)
        if self._projected:
            self._extra.projection, self._extra.projection_width = cast(FrameGradientMap, gmap).matrix, gmap.width
            self._extra.projection_offset = gmap.offset
        self._search_direction_kernel = self._build_kernel(
            D,
            M,
            n_line_search,
            self._threads,
            self._fold,
            approx_wolfe,
            self._zero_trials,
            config.wolfe_c1,
            config.wolfe_c2,
            config.h0_scale,
            normalize_direction=config.normalize_direction,
            projection_frames=self._projected,
            projection_band=band,
        )
        self._expanded_residuals = zf((expanded_batch, self.total_residual_dim))
        self._expanded_costs, self._candidate_velocities = zf((expanded_batch,)), zf((expanded_batch, D))
        # Winner index is always stored; allocate expanded gradients only for folded line search.
        self._winner_expanded_idx = zf((B,), wp.int32)
        self._expanded_gradient = zf((expanded_batch, D)) if self._fold else None
        if config.gradient_mode == "autodiff":
            self._autodiff_tape = wp.Tape()
            self._autodiff_velocity = wp.zeros((B, D), dtype=wp.float32, device=device, requires_grad=True)
            self._autodiff_proposed_var = var.integrate(self._autodiff_velocity, tangent_mask=self._active_dof_mask)
        elif config.gradient_mode == "analytic_jacobian":
            self._build_jacobian(var, expanded_batch if self._fold else B)
        else:  # analytic_gradient; the closures capture buffers, not `self` (see _compute_cost_and_gradient)
            costs, gradient = self.costs, self.gradient
            expanded_costs, expanded_gradient = self._expanded_costs, self._expanded_gradient  # None: cost only
            self._cost_grad_fns, self._expanded_cost_grad_fns = [], []
            for t in [] if self._step_launches else self.terms:  # (fused: its kernel's instead)
                assert isinstance(t, GradientCost)
                fn = t.compute_weighted_cost_and_gradient
                self._cost_grad_fns.append(lambda offset, var, _fn=fn: _fn(var, out_cost=costs, out_gradient=gradient))
                self._expanded_cost_grad_fns.append(
                    lambda offset, var, _fn=fn: _fn(var, out_cost=expanded_costs, out_gradient=expanded_gradient)
                )

    def _get_fused_trials(self, var: VarValues, move: Optional[tuple]) -> Any:
        """Its trials in the fused kernel (`Around`): the deferred `move` first, then each row's step, as taken back.

        Args:
            var: the start, each row's problem's.
            move: `(step, source, into, best, improved)`: `source` moved, stored in `into` (`best` where `improved`).
        """
        from robokit.opt.fused._evaluator import AROUND_FIELDS, Around  # (that module builds on the optimizers')
        from robokit.opt.fused.cost import _KERNEL_CACHE

        ev, M, APART = self._fused, move is not None, self._trial_steps is not None
        moved = (move[2].precompute_func()[1], move[3].precompute_func()[1]) if move is not None else ()  # (stored)
        pending = (move[0], move[4]) if move is not None else (ev._dummy["f2"], ev._dummy_slots)
        arrays = (self._trial_steps if APART else self._candidate_velocities, *pending)
        held = (*((a.ptr, a.shape) for a in arrays), *map(id, moved), id(move and move[1]))
        hit = self._trials_args.get(held)
        if hit is not None:
            return hit[0]
        args, P = cast(Any, var.fused_var()).precompute_func()[1], ev._scored
        key = ("trials", args._cls.key, P, M, *(("apart",) if APART else ()))
        if key not in _KERNEL_CACHE:
            Moved, name = (args._cls if M else int), f"_lbfgs_trials_{zlib.crc32(repr(key).encode()):x}"
            fields = {"steps": wp.array2d(dtype=wp.float32), "pending": wp.array2d(dtype=wp.float32)}
            fields.update(into=Moved, best=Moved, improved=wp.array1d(dtype=wp.int32), **AROUND_FIELDS)
            if APART:
                fields["taken"] = wp.array2d(dtype=wp.float32)  # (the steps as taken: the candidates, in place)
            Trials = wp.struct(
                type(name, (), {"__annotations__": fields, "__module__": __name__, "__qualname__": name})
            )

            def hooks(x: Any) -> Tuple[Any, Any]:
                def before(m: Trials, v: x.Row) -> x.Row:
                    # the deferred step first, its problem's first trial storing the moved values; then row's own
                    r = x.row(v)
                    if wp.static(M):
                        v = x.step(v, m.pending, r // P)
                        if r % P == 0:
                            x.store(v, m.into, r // P)
                            if m.improved[r // P] != 0:
                                x.store(v, m.best, r // P)
                    return x.step(v, m.steps, r)

                def after(m: Trials, v: x.Row):
                    x.taken(v, m.steps, x.row(v))  # the steps as taken

                def after_apart(m: Trials, v: x.Row):
                    x.taken(v, m.taken, x.row(v))

                return before, (after_apart if APART else after)

            _KERNEL_CACHE[key] = (Trials, hooks)
        Trials, hooks = _KERNEL_CACHE[key]
        m = Trials()
        m.steps = arrays[0]
        m.pending, m.improved = pending
        if APART:
            m.taken = self._candidate_velocities
        if move is not None:
            m.into, m.best = moved[0], moved[1]
        if len(self._trials_args) > 16:  # (callers handing over new arrays every solve)
            self._trials_args.clear()
        self._trials_args[held] = Around(key, P, move and move[1], m, hooks, held), moved
        return self._trials_args[held][0]

    def _evaluate_line_search_costs(
        self, var: VarValues, expanded_batch: int, side: Optional[wp.Stream], move: Optional[tuple] = None
    ) -> None:
        """Each line-search trial stepped from `var`, then its costs (and, when folding, gradient).

        Args:
            var: the start; each trial's move as taken is kept (the winner's is the next curvature pair).
            expanded_batch: the trials' rows, the batch's problems times the line search's trials.
            side: the direction's stream, waited for.
            move: the fused kernel's deferred step, taken first (`FusedEvaluator.evaluate`).
        """
        if self._step_launches:  # each trial stepped from `var` in the fused kernel (zeroed unless cleared)
            if side is not None:
                wp.wait_stream(side)
            if self._trial_steps is not None:
                wp.copy(self._trial_steps, self._candidate_velocities)
            around = self._get_fused_trials(var, move)
            self._fused.evaluate(
                var, self._expanded_costs, self._expanded_gradient, zero=not self._zero_trials, around=around
            )
            return
        var.gather(self._expanded_indices[:expanded_batch], out=self._expanded_var)
        if side is not None:
            wp.wait_stream(side)
        self._expanded_var.integrate(
            self._candidate_velocities,
            out=self._expanded_proposed_var,
            tangent_mask=self._active_dof_mask,
            out_velocity=self._candidate_velocities,
        )
        self._precompute_terms(self._expanded_proposed_var, need_gradient=self._fold)
        if self.config.gradient_mode == "analytic_gradient":
            self._expanded_costs.zero_()
            if self._fold:  # also the gradient here, so the winner's can be gathered (skips the recompute pass)
                self._expanded_gradient.zero_()
            self._parallel_for_objectives(self._expanded_cost_grad_fns, self._expanded_proposed_var)
            return
        self._fill_jacobian(self._expanded_proposed_var, self._expanded_residuals, need_jacobian=self._fold)
        self._reduce_cost_gradient(
            self._expanded_residuals,
            self._expanded_costs,
            self._expanded_gradient if self._fold else None,
            accumulate=self._zero_trials,
            var=self._expanded_proposed_var,
        )

    def _start(self, var: VarValues) -> None:
        # In folded mode, update position in the next direction launch; it first needs the winner's gradient.
        self._defer_step = (
            self._fold
            and self.config.cuda_graph_mode != "iter"
            and self.config.early_stopping_interval == 0
            and self._iteration_callback is None
        )
        var.invalidate()
        self._expanded_proposed_var.repeats = self.n_line_search * var.repeats  # each element's trials in a row
        # the iterates: `var`'s fused variable on even steps, its copy on odd ones (the trials' kernel moves one on)
        moving = var.fused_var()
        if self._other_var is not None and moving is not None:  # its rows and step limits as `var`'s (this solve's)
            self._other_var.copy_settings(moving)
        self._iterates = (moving, self._other_var) if self._defer_step and self._other_var and moving else None
        self._compute_cost_and_gradient(var)
        self.history_count.zero_()
        self.history_start.zero_()
        self.rho_history.zero_()  # empty slots stay no-ops in the fixed-length two-loop
        self.last_step_dq.zero_()  # so the first history update sees s = 0 and records nothing
        self.gradient_prev.zero_()
        self.best_costs.fill_(1.0e30)
        self._best_improved.fill_(1)  # before any line search, the starting point is the best there is
        self._best_var.invalidate()  # it keeps the values alone, so `accept` copies nothing else

    def _step_body(self, var: VarValues) -> None:
        take_step = self._defer_step and self._iter > 0
        if self.__dict__.get("_best_view", (None, 0))[:2] != (self._best_var, self.batch_size):  # (its args kept)
            self._best_view = (self._best_var, self.batch_size, self._best_var.view(self.batch_size))
        best = self._best_view[2]  # return the lowest-cost iterate, not the last
        iterates = self._iterates if take_step else None  # the trials' kernel takes the step (`_start`)
        moved = iterates is not None
        # the previous step's curvature pair, then the direction + slope (steepest descent when history is empty)
        side = self._side_stream if take_step and not moved else None
        if take_step and not moved:  # take the pending trial; the direction then runs beside the iterate's move
            self._tiled_search_direction(var, select_first=True, direction=False)
        with wp.ScopedStream(side):
            self._tiled_search_direction(var, select_first=moved)
        if take_step and not moved:
            var.integrate(self.last_step_dq, out=var, tangent_mask=self._active_dof_mask)
        if self._defer_step and not moved:  # keep each step's iterate, the last's before its selection
            best.accept(self._best_improved, var)
        if not self._fold:  # save gradient for next iteration's history update (folding saves it with the winner's)
            wp.copy(self.gradient_prev, self.gradient)

        if iterates is not None:  # the trials stepped from the last iterate moved by the pending step, stored into this
            into = iterates[self._iter % 2]
            move = (self.last_step_dq, iterates[1 - self._iter % 2], into, best.fused_var(), self._best_improved)
            self._evaluate_line_search_costs(var, self.batch_size * self.n_line_search, None, move)
            into.invalidate()
            best.invalidate()
        else:
            self._evaluate_line_search_costs(var, self.batch_size * self.n_line_search, side)
        if self._fold and self.gradient_projection is not None and not self._projected:  # (else in the next launch)
            self.gradient_projection(self._expanded_gradient)
        if not self._defer_step or self._iter == self._num_steps - 1:  # take the winning trial
            self._tiled_search_direction(var, select_first=True, direction=False)
            iterate, kept = (
                (var, best) if self._iterates is None else (self._iterates[self._iter % 2], best.fused_var())
            )
            iterate.integrate(self.last_step_dq, out=iterate, tangent_mask=self._active_dof_mask)
            kept.accept(self._best_improved, iterate)
        if not self._fold:
            self._compute_cost_and_gradient(var)
        if self._iter == self._num_steps - 1:
            self._best_improved.fill_(1)
            var.invalidate()
            var.accept(self._best_improved, best)
            wp.copy(self.costs, self.best_costs)

    _BATCH_BUFFERS = (
        "residuals",
        "costs",
        "gradient",
        "gradient_prev",
        "search_direction",
        "last_step_dq",
        "_expanded_var",
        "_best_var",
        "_other_var",
        "best_costs",
        "_best_improved",
        "initial_slope",
        "s_history",
        "y_history",
        "rho_history",
        "sy_history",
        "history_count",
        "history_start",
        "_winner_expanded_idx",
        "_autodiff_velocity",
        # the line-search batch: `n_line_search` entries per batch element
        "_expanded_proposed_var",
        "_expanded_residuals",
        "_expanded_costs",
        "_candidate_velocities",
        "_expanded_gradient",
    )
