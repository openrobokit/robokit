# pyright: reportArgumentType=false, reportIndexIssue=false, reportGeneralTypeIssues=false, reportOptionalCall=false
import copy
import zlib
from dataclasses import replace
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.opt.fused import FusedCost, FusedLayout, fused_func
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.var_values import VarValues


_KERNEL_CACHE: Dict[tuple, Any] = {}  # the composites' args structs and device functions, by their children's


@wp.kernel
def _threshold_score_kernel(
    rows: wp.array2d(dtype=wp.float32),
    thresholds: wp.array1d(dtype=wp.float32),
    num_candidates: int,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
    valid_count: wp.array1d(dtype=wp.int32),
):
    i = wp.tid()
    valid = int(1)
    score = float(0.0)
    for j in range(rows.shape[1]):
        if thresholds[j] < 0.0:
            score += rows[i, j] * rows[i, j]
        elif not (wp.abs(rows[i, j]) <= thresholds[j]):
            valid = int(0)
    if valid != 0:
        wp.atomic_add(valid_count, i // num_candidates, 1)  # pyright: ignore[reportOperatorIssue]
        out_residual[i, row_offset] = wp.sqrt(score)
    else:
        out_residual[i, row_offset] = wp.inf


class CompositeCost(FusedCost):
    """Concatenate weighted residuals; with `thresholds`, rows that break a bound score infinity, the rest their norm.

    Example:
        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> term = CompositeCost([ConfigurationCost()], thresholds=[None])
        >>> term.residual_dim
        1
    """

    var_key: Enum = VarKey.ROBOT
    robot: Any = None  # (its children's: built ones keep theirs)

    def __init__(
        self,
        terms: Sequence[ResidualCost],
        *,
        thresholds: Optional[Sequence[Optional[Union[float, Sequence[float]]]]] = None,
        num_candidates: Union[int, Context] = 1,
    ):
        self.terms = list(terms)
        self.thresholds = None if thresholds is None else list(thresholds)
        self.num_candidates = cast(int, num_candidates)  # a placeholder until `resolve`
        if isinstance(num_candidates, int) and num_candidates < 1:
            raise ValueError("num_candidates must be positive")
        if thresholds is not None and len(thresholds) != len(terms):
            raise ValueError("thresholds must have one entry per term")
        self.SUPPORTS_CUDA_GRAPH = all(term.SUPPORTS_CUDA_GRAPH for term in terms)
        self._rows = None
        self.valid_count: Optional[wp.array] = None

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Build a copy of each unbuilt child, dropping one the context empties, and take the candidate count."""
        super().resolve(var_values, context)
        kept = []
        for term, threshold in zip(self.terms, self.thresholds or [None] * len(self.terms)):
            if term.robot is None:
                built = copy.copy(term)
                built.resolve(var_values, context)
                if term.active and not built.active:  # e.g. collision in a scene without geometry
                    continue
                term = built
            kept.append((term, threshold))
        thresholds = None if self.thresholds is None else [threshold for _, threshold in kept]
        CompositeCost.__init__(
            self, [term for term, _ in kept], thresholds=thresholds, num_candidates=self.num_candidates
        )

    @property
    def residual_dim(self) -> int:
        return 1 if self.thresholds is not None else sum(term.residual_dim for term in self.terms)

    @property
    def version(self) -> int:  # type: ignore[override]
        """Its children's (their arrays are its fused args')."""
        return sum(t.version for t in self.terms)

    @property
    def static_version(self) -> int:  # type: ignore[override]
        """Its children's (what its fused kernels are built from)."""
        return sum(t.static_version for t in self.terms)

    @property
    def row_bounds(self) -> bool:  # type: ignore[override]
        """Its children's, every one."""
        return all(isinstance(t, FusedCost) and t.row_bounds for t in self.terms)

    def get_reach(self, layout: FusedLayout) -> int:
        """Its children's most."""
        return max([t.get_reach(layout) for t in self.terms if isinstance(t, FusedCost)], default=0)

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Its children's, each after the last's."""
        need = [t.get_shared_memory(state, layout) for t in self.terms if isinstance(t, FusedCost)]
        return int(sum(n[0] for n in need)), int(sum(n[1] for n in need))

    def get_min_width(self, state: Any) -> int:
        """Its children's most."""
        return max([t.get_min_width(state) for t in self.terms if isinstance(t, FusedCost)], default=1)

    def compute_weighted_residual_and_jacobian_func(self, state: Any, layout: FusedLayout) -> Optional[Tuple[Any, ...]]:
        """Fused: the children's functions in turn; with thresholds, their score or infinity (a cost, no gradient)."""
        if not self.terms:  # (nothing to fuse: its scene-less children dropped)
            return None
        scored = self.thresholds is not None
        if scored:  # a selection score: its functions add its cost alone, whatever is asked
            if layout.blocks or any(t.get_scores() for t in self.terms if isinstance(t, FusedCost)):
                return None  # (a problem's score once: not each frame's; a nested score counts its own: unfused)
            layout = replace(layout, accumulate="cost")  # (the same shared-memory request list)
        # the children's shared memory: each child's request after the last's, within the composite's
        built, bounded, need, row = [], [], np.zeros(2, int), 0
        per_block, B = layout.per_block, () if scored else layout.bounds  # (unscored: its rows' bounds, if a score's)
        for term, threshold in zip(self.terms, self.thresholds or [None] * len(self.terms)):
            if term.device is None:
                term.init_buffers(state.device)
            bounds = tuple(B[(row + i) % len(B)] for i in range(len(B)))  # (its logical rows' from its first)
            if threshold is not None:  # a sequence repeats over its rows, e.g. (position, angle) per link
                bounds = tuple(float(b) for b in np.atleast_1d(np.asarray(threshold, np.float32)))
                if not all(b >= 0 for b in bounds):
                    raise ValueError("constraint thresholds must be nonnegative")
                if any(bounds) and not (isinstance(term, FusedCost) and term.row_bounds):
                    return None  # (rows past their logical bounds, e.g. one row index or a raw square: unfused)
            offset = tuple(int(o + per_block * n) for o, n in zip(layout.shared_offset, need))
            child, row = replace(layout, shared_offset=offset, bounds=bounds), row + term.residual_dim
            func = (
                term.compute_weighted_residual_and_jacobian_func(state, child) if isinstance(term, FusedCost) else None
            )
            if func is None:
                return None
            if func == ():  # (no rows)
                continue
            need += np.array(term.get_shared_memory(state, child), int)
            built.append(func)
            bounded.append(threshold is not None)
        if not built:
            return None if scored else ()  # (a score counts its problems: unfused)
        func, Parts = _get_composite_func(layout, built, tuple(bounded) if scored else None)
        parts = None
        for (_, a), Part in reversed(list(zip(built, Parts))):  # the children's args, nested as the function's parts
            part = Part()
            part.a = a
            if parts is not None:
                part.b = parts
            parts = part
        return func, parts

    def get_score_group(self) -> int:
        """With thresholds, a score: its valid problems counted a group of `num_candidates` (its evaluator's count)."""
        return int(self.num_candidates) if self.thresholds is not None else 0

    def get_scores(self) -> List[FusedCost]:
        """Itself, if a score; else its children's scores, in the order its function calls them."""
        if self.thresholds is not None:
            return [self]
        return [s for t in self.terms if isinstance(t, FusedCost) for s in t.get_scores()]

    def precompute(self, var_values: VarValues, need_gradient: bool = False):
        """Prepare every child term."""
        if self.thresholds is not None:
            if need_gradient:
                raise ValueError("Threshold scoring is for selection, not optimization")
            return  # prepare once, after invalidation in compute_weighted_residual
        for term in self.terms:
            term.precompute(var_values, need_gradient=need_gradient)

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        if self.thresholds is not None:
            batch = var_values.batch_size
            if batch % self.num_candidates:
                raise ValueError("batch size must be divisible by num_candidates")
            if self._rows is None or self._rows.shape[0] != batch:
                limits = []
                for term, threshold in zip(self.terms, self.thresholds):
                    bound = np.full(term.residual_dim, -1.0, dtype=np.float32)
                    if threshold is not None:  # a sequence repeats over the rows, e.g. (position, angle) per link
                        bound[:] = np.resize(np.asarray(threshold, dtype=np.float32), term.residual_dim)
                        if np.any(bound < 0) or np.any(np.isnan(bound)):
                            raise ValueError("constraint thresholds must be nonnegative")
                    limits.extend(bound)
                self._limits = wp.array(limits, dtype=wp.float32, device=var_values.device)
                self._rows = wp.empty((batch, len(limits)), dtype=wp.float32, device=var_values.device)
                self._count = wp.zeros(batch // self.num_candidates, dtype=wp.int32, device=var_values.device)
            if out_residual is None:
                out_residual = wp.empty((batch, 1), dtype=wp.float32, device=var_values.device)
                row_offset = 0
            var_values.invalidate()  # constraints must inspect the final values, including fresh derived state
            offset = 0
            for term in self.terms:
                term.precompute(var_values, need_gradient=False)
                term.compute_weighted_residual(var_values, out_residual=self._rows, row_offset=offset)
                offset += term.residual_dim
            self.valid_count = self._count  # its own (a fused scorer's evaluator lends it a row of its own count)
            self.valid_count.zero_()
            wp.launch(
                _threshold_score_kernel,
                dim=batch,
                inputs=[self._rows, self._limits, self.num_candidates, row_offset],
                outputs=[out_residual, self.valid_count],
                device=var_values.device,
            )
            return out_residual
        if out_residual is None:
            raise ValueError("out_residual is required.")
        for term in self.terms:
            term.compute_weighted_residual(var_values, out_residual=out_residual, row_offset=row_offset)
            row_offset += term.residual_dim
        return out_residual


def _get_composite_args(children: Tuple[Any, ...]) -> list:
    """The children's args structs nested in pairs (the first holds the rest)."""
    key = ("args", tuple(c.key for c in children))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    name, types = f"_CompositeArgs_{zlib.crc32(repr(key).encode()):x}", []
    for i in range(len(children) - 1, -1, -1):  # child i's args (a), the next's nest (b)
        A, B = children[i], types[0] if types else None

        class Part:
            a: A  # pyright: ignore[reportInvalidTypeForm]
            if B is not None:
                b: B  # pyright: ignore[reportInvalidTypeForm]

        Part.__name__ = Part.__qualname__ = f"{name}_{i}"
        types.insert(0, wp.struct(Part))
    _KERNEL_CACHE[key] = types
    return types


def _get_composite_func(layout: FusedLayout, built: list, bounded: Optional[Tuple[bool, ...]]) -> Tuple[Any, ...]:
    """`(func, part structs)`: children `built` ((func, args) each) in turn; `bounded`: their score or inf."""
    key = ("composite", layout.shared_sizes, layout.num_entries, layout.width, layout.accumulate, layout.bounds)
    key += (layout.thread_type.key, tuple((f.key, a._cls.key) for f, a in built), bounded)
    key += ((layout.problem_threads or 0), (layout.threads or 0), layout.copy_offset)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    Sums, SharedVec4, SharedInt = layout.Sums, layout.shared_vec4, layout.shared_int
    ThreadState, name = layout.thread_type, f"_composite_{zlib.crc32(repr(key).encode()):x}"
    total_of, types = layout.total(), _get_composite_args(tuple(a._cls for _, a in built))

    def chain(i: int) -> Any:  # a function on children i on, their args nested in `types[i]`
        child, rest, Part = built[i][0], chain(i + 1) if i + 1 < len(built) else None, types[i]
        BOUND = bool(bounded and bounded[i])  # (its rows count its broken bounds: `add` bounds each, not a score)

        if bounded is None:

            @fused_func(layout, *key, i)
            def concatenated(
                p: Part,
                k: layout.thread_type,
                s: layout.Sums,
                shared_vec4: layout.shared_vec4,
                shared_int: layout.shared_int,
            ) -> layout.Sums:
                s = child(p.a, k, s, shared_vec4, shared_int)
                if wp.static(rest is not None):  # (a call, not wp.static(rest): None, Warp resolves it at codegen)
                    s = rest(p.b, k, s, shared_vec4, shared_int)
                return s

            return concatenated

        def totals(p: Part, k: ThreadState, shared_vec4: SharedVec4, shared_int: SharedInt) -> wp.vec2:
            t = child(p.a, k, Sums(), shared_vec4, shared_int)
            total = total_of(t, k)  # the problem's: (score, broken bounds)
            v = wp.where(wp.static(BOUND), wp.vec2(0.0, total), wp.vec2(total, 0.0))
            if wp.static(rest is not None):
                v += rest(p.b, k, shared_vec4, shared_int)
            return v

        totals.__name__ = totals.__qualname__ = f"{name}_part{i}"
        return wp.func(totals)

    parts = chain(0)
    if bounded is None:
        _KERNEL_CACHE[key] = (parts, types)
        return _KERNEL_CACHE[key]

    add, VD, Args = layout.add(), wp.types.vector(layout.columns, wp.float32), types[0]  # the score: a row

    @fused_func(layout, *key)
    def func(
        p: Args, k: layout.thread_type, s: layout.Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int
    ) -> layout.Sums:
        v = parts(p, k, shared_vec4, shared_int)
        valid = v[1] == 0.0  # (no row past its bound; NaN is not): its score finite, its own count's
        s.valid = s.valid * 2 + wp.where(valid, 1, 0)  # (shifted in: its evaluator counts each score by its own)
        return add(s, k, wp.where(valid, wp.sqrt(v[0]), wp.inf), VD())

    _KERNEL_CACHE[key] = (func, types)
    return _KERNEL_CACHE[key]
