# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportOptionalSubscript=false
# pyright: reportIncompatibleMethodOverride=true
"""The CPU backend: a problem on one thread holding every entry, its JᵀJ and -Jᵀr rows in memory (float64)."""

import zlib
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import warp as wp

from robokit.opt.fused._evaluator import FusedBackend
from robokit.opt.fused.cost import _INLINE, _KERNEL_CACHE, RES, Entry, FusedLayout, Item, bound, fused_func
from robokit.opt.fused.team import Place, Shape, Team, TeamPolicy
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import vector_constant


class CPUFusedBackend(FusedBackend):
    """A problem a thread: every term's rows on every entry (`x` the variable's whole problem), Cholesky in place."""

    name = "cpu"
    step_launches = False  # (its clamps, rejected steps and solves all in its one kernel)

    def inline(self, item: bool) -> Dict[str, bool]:
        """Warp's inline option for a term's function (`item`: an item's, called per item: not inlined)."""
        return {} if item else _INLINE

    def columns(self, layout: FusedLayout) -> int:
        """A derivative's columns: every entry."""
        return layout.num_entries + layout.shared_dim

    def points(self, layout: FusedLayout) -> Any:
        """`link_points`' sums: a point's derivative, 3 rows by every entry."""
        return wp.types.matrix((3, self.columns(layout)), wp.float32)

    def sums(self, layout: Optional[FusedLayout]) -> Any:
        """The sums: ‖r‖², and its problem's rows of JᵀJ (lower triangle) and -Jᵀr in memory."""
        if "problem_sums" not in _KERNEL_CACHE:

            class ProblemSums:
                # each problem's JᵀJ, its lower triangle (float64: summed in any order)
                JtJ: wp.array3d(dtype=wp.float64)
                neg_Jtr: wp.array2d(dtype=wp.float64)  # each problem's -Jᵀr
                row: int  # this problem's
                rr: float  # Σ r²
                valid: int  # the scores' validity, a bit each, shifted in as scored (the last score's lowest)

            _KERNEL_CACHE["problem_sums"] = wp.struct(ProblemSums)
        return _KERNEL_CACHE["problem_sums"]

    def owned(self, layout: FusedLayout) -> int:
        """The entries a lane adds rows of alone (`own`): every entry."""
        return layout.num_entries

    def own(self, layout: FusedLayout, parts: int = 1) -> Any:
        """``own(x, j) -> (e, q)``: entry j and its value (one share: `parts` ignored)."""
        key = ("own", self.name, layout.num_entries, layout.thread_type.key)
        if key not in _KERNEL_CACHE:
            Thread = layout.thread_type

            def own(x: Thread, j: int):  # (every entry on, its one frame, every item)
                en = Entry()  # (not `e`: Warp hashes `e.x` as `warp.e`)
                en.index = j
                en.on = 1
                en.parts = 1
                return en, x.q[j]

            own.__name__ = own.__qualname__ = f"_fused_own_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(own, **_INLINE)
        return _KERNEL_CACHE[key]

    def add(self, layout: FusedLayout, columns: Optional[Tuple[int, ...]] = None, spread: bool = False) -> Any:
        """``add(s, x, r, dr[, cols[, row] | e]) -> s``: `dr` on every entry (`cols`, `columns`, `spread` ignored)."""
        key = ("add", self.name, layout.num_entries, layout.shared_dim, layout.accumulate, layout.fold_into)
        key += (layout.thread_type.key, layout.bounds)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        Sums, Thread, NQ, accumulate = layout.Sums, layout.thread_type, layout.num_entries, layout.accumulate
        GRAD, GN, name = (
            accumulate != "cost",
            accumulate == "gauss_newton",
            f"_fused_add_{zlib.crc32(repr(key).encode()):x}",
        )
        D, SHARED, at = NQ + layout.shared_dim, layout.shared_dim, bound(layout.bounds)  # (a score's row: bounded)
        VD, M3D = wp.types.vector(D, wp.float32), wp.types.matrix((3, D), wp.float32)

        def add_at(s: Sums, k: Thread, r: float, dr: VD, cols: int, row: int) -> Sums:  # logical row `row`
            r = at(r, row)
            s.rr += r * r
            if wp.static(GRAD):
                for a in range(D):
                    da = dr[a]
                    if da != 0.0:  # (a joint's own row: its column alone)
                        s.neg_Jtr[s.row, a] = s.neg_Jtr[s.row, a] - wp.float64(da) * wp.float64(r)
                        if wp.static(GN):
                            for c in range(a + 1):
                                s.JtJ[s.row, a, c] = s.JtJ[s.row, a, c] + wp.float64(da) * wp.float64(dr[c])
            return s

        def add_point_at(s: Sums, k: Thread, r: wp.vec3, dr: M3D, cols: int, row: int) -> Sums:  # three rows at once
            r = wp.vec3(at(r[0], row), at(r[1], row + 1), at(r[2], row + 2))
            s.rr += r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
            if wp.static(GRAD):
                for a in range(D):
                    d0, d1, d2 = wp.float64(dr[0, a]), wp.float64(dr[1, a]), wp.float64(dr[2, a])
                    if d0 != wp.float64(0.0) or d1 != wp.float64(0.0) or d2 != wp.float64(0.0):
                        g = d0 * wp.float64(r[0]) + d1 * wp.float64(r[1]) + d2 * wp.float64(r[2])
                        s.neg_Jtr[s.row, a] = s.neg_Jtr[s.row, a] - g
                        if wp.static(GN):
                            for c in range(a + 1):
                                e0, e1, e2 = wp.float64(dr[0, c]), wp.float64(dr[1, c]), wp.float64(dr[2, c])
                                s.JtJ[s.row, a, c] = s.JtJ[s.row, a, c] + (d0 * e0 + d1 * e1 + d2 * e2)
            return s

        for f in (add_at, add_point_at):
            f.__name__ = f.__qualname__ = f"{name}_{f.__name__}"
        row, point = wp.func(add_at, **_INLINE), wp.func(add_point_at, **_INLINE)  # (inlined: no copy of the sums)

        def add(s: Sums, k: Thread, r: float, dr: VD) -> Sums:
            return row(s, k, r, dr, 0, 0)

        def add_point(s: Sums, k: Thread, r: wp.vec3, dr: M3D) -> Sums:
            return point(s, k, r, dr, 0, 0)

        def add_cols(s: Sums, k: Thread, r: float, dr: VD, cols: int) -> Sums:  # (zero columns skipped already)
            return row(s, k, r, dr, cols, 0)

        def add_point_cols(s: Sums, k: Thread, r: wp.vec3, dr: M3D, cols: int) -> Sums:
            return point(s, k, r, dr, cols, 0)

        def add_rows(s: Sums, k: Thread, r: float, dr: VD, cols: int, row_: int) -> Sums:
            return row(s, k, r, dr, cols, row_)

        def add_points(s: Sums, k: Thread, r: wp.vec3, dr: M3D, cols: int, row_: int) -> Sums:
            return point(s, k, r, dr, cols, row_)

        def add_own(s: Sums, k: Thread, r: float, dr: float, en: Entry) -> Sums:  # entry en's row: its diagonal
            r = at(r, en.index)  # (its logical row: its entry)
            s.rr += r * r
            if wp.static(GRAD):
                c = SHARED + en.index
                d = wp.float64(dr * k.mask[c])
                s.neg_Jtr[s.row, c] = s.neg_Jtr[s.row, c] - d * wp.float64(r)
                if wp.static(GN):
                    s.JtJ[s.row, c, c] = s.JtJ[s.row, c, c] + d * d
            return s

        funcs = (add, add_point, add_cols, add_point_cols, add_rows, add_points, add_own)
        for f in funcs:
            f.__name__ = f.__qualname__ = name
        _KERNEL_CACHE[key] = wp.func(funcs[0], **_INLINE)  # (inlined: no copy of the sums a call)
        for f in funcs[1:]:
            _KERNEL_CACHE[key].add_overload(wp.func(f, **_INLINE))
        return _KERNEL_CACHE[key]

    def item_chunk(self, layout: FusedLayout, n: int) -> int:
        """Items staged at a time: none (one thread adds each kept row at once)."""
        return 0

    def stage(
        self, layout: FusedLayout, value: Any, n: int, Args: Any, static: tuple, width: int = 1
    ) -> Tuple[Any, Any]:
        """``(stage, get)``: the `n` values into the thread's own copy, read back (each once)."""
        Thread, AT4 = layout.thread_type, layout.shared_offset[0]
        names = repr((value.__module__, value.__qualname__, n, width, static, layout.key))
        if ("stage", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`: each parses and marks its module)
            return _KERNEL_CACHE["stage", names, Args]
        tag = zlib.crc32(names.encode())
        value.__annotations__.update(p=Args, k=Thread)
        value.__name__ = value.__qualname__ = f"_stage_value_cpu_{tag:x}"
        value_f = wp.func(value, **_INLINE)

        def stage(p: Args, k: Thread, ctx: Any, shared_vec4: layout.shared_vec4):
            for i in range(n):
                if wp.static(width == 1):
                    shared_vec4[AT4 + i] = value_f(p, k, ctx, i)
                else:
                    rows = value_f(p, k, ctx, i)
                    for r in range(width):
                        shared_vec4[AT4 + i * width + r] = wp.vec4(rows[r, 0], rows[r, 1], rows[r, 2], rows[r, 3])

        def get(p: Args, k: Thread, ctx: Any, shared_vec4: layout.shared_vec4, i: int) -> wp.vec4:
            return shared_vec4[AT4 + i]

        stage.__name__ = stage.__qualname__ = f"_stage_cpu_{tag:x}"
        get.__name__ = get.__qualname__ = f"_stage_get_cpu_{tag:x}"
        _KERNEL_CACHE["stage", names, Args] = wp.func(stage, **_INLINE), wp.func(get, **_INLINE)
        return _KERNEL_CACHE["stage", names, Args]

    def item_rows(
        self,
        layout: FusedLayout,
        setup: Any,
        scan: Any,
        row: Any,
        n: int,
        Args: Any,
        static: tuple,
        most: int = 0,
        stage: Optional[Tuple[Any, int]] = None,
        least: Optional[Tuple[Any, int]] = None,
        columns: Optional[Tuple[int, ...]] = None,
        local: bool = False,
        partial: bool = False,
        root_sum_square: bool = False,
        per_block: bool = False,
        rows_per_item: int = 1,
    ) -> Any:
        """Item rows on one thread (its one block): values staged, each item scanned, its kept row added (`most`)."""
        if partial or root_sum_square:  # (a chain's rows: the CPU runs no chain)
            raise NotImplementedError("item_rows: `partial` and `root_sum_square` are a chain's (CUDA)")
        Thread, Sums, add, AT4 = layout.thread_type, layout.Sums, layout.add(columns), layout.shared_offset[0]
        (value, M), (key, PM) = (stage or (None, 0))[:2], least or (None, 0)  # (a stage's reach: a chain's)
        MOST, MV, RPI = most or n, max(M, 1), rows_per_item  # (item i's rows from i RPI)
        funcs = {"setup": setup, "scan": scan, "row": row, "key": key}
        names = (
            *(f and (f.__module__, f.__qualname__) for f in (*funcs.values(), value)),
            n,
            most,
            M,
            PM,
            columns,
            local,
            static,
            layout.key,
            RPI,
        )
        names = repr(names)
        if ("item_rows", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`: each parses and marks its module)
            return _KERNEL_CACHE["item_rows", names, Args]
        tag = zlib.crc32(names.encode())
        for name, f in funcs.items():
            if f is not None:
                f.__annotations__.update(p=Args, k=Thread)
                f.__name__ = f.__qualname__ = f"_item_{name}_cpu_{tag:x}"
                funcs[name] = wp.func(f, **_INLINE)
        setup_f, row_f, EVERY = funcs["setup"], funcs["row"], scan is None
        scan_f, key_f = (funcs[f] or setup_f for f in ("scan", "key"))  # (absent: never called)
        stage_f = self.stage(layout, value, M, Args, static)[0] if M else setup_f

        def item_key(p: Args, k: Thread, c: Item, j: int, v: Any):  # a kept item's candidate j
            kk, ix = key_f(p, k, c.i, c.a, c.b, v, j)
            return kk, ix

        least_f = self.least(layout, item_key, PM, 1, Args, f"item_{tag:x}") if PM else setup_f

        def rows(p: Args, k: Thread, s: Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int) -> Sums:
            ctx = setup_f(p, k)  # (the problem's, once)
            v = wp.tile_view(shared_vec4, offset=(AT4,), shape=(MV,))  # its staged values
            if wp.static(M > 0):
                stage_f(p, k, ctx, shared_vec4)
            if wp.static(EVERY):  # every item a row
                for i in range(n):
                    res, dr = row_f(p, k, i, wp.vec4(0.0), wp.vec4(0.0), v)
                    s = add(s, k, res, dr, 0, i * RPI)
            else:
                kept = int(0)
                for i in range(n):
                    on, a, b = scan_f(p, k, ctx, i, v)
                    if on and kept < MOST:
                        kept += 1
                        if wp.static(PM > 0):  # its least key's index (`least_rows`'; none: no row)
                            it = Item()
                            it.i = i
                            it.a = a
                            it.b = b
                            pick, picked = least_f(p, k, it, v)
                            if picked > 0:
                                res, dr = row_f(p, k, i, a, b, v, pick[0])
                                s = add(s, k, res, dr, 0, i * RPI)
                        else:
                            res, dr = row_f(p, k, i, a, b, v)
                            s = add(s, k, res, dr, 0, i * RPI)
            return s

        _KERNEL_CACHE["item_rows", names, Args] = fused_func(layout, "item_rows", tag)(rows)  # (a term calls it)
        return _KERNEL_CACHE["item_rows", names, Args]

    def least(self, layout: FusedLayout, key: Any, n: int, K: int, Args: Any, name: str, copies: bool = False) -> Any:
        """``least(p, k, c, v) -> (indices, kept)``: the `K` least ``key(p, k, c, j, v)``, j < `n` (CUDA's)."""
        Thread, VK, VI = layout.thread_type, wp.types.vector(K, wp.float32), wp.types.vector(K, wp.int32)
        key.__annotations__.update(p=Args, k=Thread)
        key.__name__ = key.__qualname__ = f"_least_key_{name}_cpu"
        key_f = wp.func(key, **_INLINE)

        def least(p: Args, k: Thread, c: Any, v: Any):
            low, at = VK(), VI()  # the K least: keys (ascending), their indices
            for a in range(K):
                low[a] = 1e9
                at[a] = -1
            for j in range(n):
                kk, ki = key_f(p, k, c, j, v)
                if kk < low[K - 1] or (
                    kk == low[K - 1] and ki < at[K - 1]
                ):  # in, then bubbled up to its place (a tie: the earlier first)
                    low[K - 1] = kk
                    at[K - 1] = ki
                    for a in range(K - 2, -1, -1):
                        if low[a + 1] < low[a] or (low[a + 1] == low[a] and at[a + 1] < at[a]):
                            lo, ix = low[a], at[a]
                            low[a] = low[a + 1]
                            at[a] = at[a + 1]
                            low[a + 1] = lo
                            at[a + 1] = ix
            kept = int(0)
            for a in range(K):
                kept += wp.where(at[a] >= 0, 1, 0)
            return at, kept

        least.__name__ = least.__qualname__ = f"_least_{name}_cpu"
        return wp.func(least, **_INLINE)

    def least_rows(
        self,
        layout: FusedLayout,
        setup: Any,
        scan: Any,
        row: Any,
        n: int,
        K: int,
        Args: Any,
        static: tuple,
        stage: Optional[Tuple[Any, int]] = None,
    ) -> Any:
        """The `K` items of least key, a row each, on one thread."""
        Thread, Sums, add = layout.thread_type, layout.Sums, layout.add()
        (value, M), AT4 = stage or (None, 0), layout.shared_offset[0]
        names = ([(f.__module__, f.__qualname__) for f in (setup, scan, row)], n, K, static, layout.key)
        names = repr((*names, value and (value.__module__, value.__qualname__), M))
        if ("least_rows", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`)
            return _KERNEL_CACHE["least_rows", names, Args]
        tag = zlib.crc32(names.encode())
        for f, name in ((setup, "setup"), (scan, "scan"), (row, "row")):
            f.__annotations__.update(p=Args, k=Thread)
            f.__name__ = f.__qualname__ = f"_least_{name}_cpu_{tag:x}"
        setup_f, scan_f, row_f = wp.func(setup, **_INLINE), wp.func(scan, **_INLINE), wp.func(row, **_INLINE)
        stage_f = self.stage(layout, value, M, Args, static)[0] if M else setup_f  # (absent: never called)

        def key(p: Args, k: Thread, c: Any, j: int, v: Any):  # item j's
            if wp.static(M > 0):
                kk, ix = scan_f(p, k, c, j, v)
            else:
                kk, ix = scan_f(p, k, c, j)
            return kk, ix

        least_f = self.least(layout, key, n, K, Args, f"rows_{tag:x}")

        def rows(p: Args, k: Thread, s: Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int) -> Sums:
            ctx = setup_f(p, k)  # (the problem's, once)
            if wp.static(M > 0):
                v = wp.tile_view(shared_vec4, offset=(AT4,), shape=(M,))  # its staged values
                stage_f(p, k, ctx, shared_vec4)
                least, kept = least_f(p, k, ctx, v)
            else:
                least, kept = least_f(p, k, ctx, 0)
            for r in range(K):
                if r < kept:
                    if wp.static(M > 0):
                        res, dr, lr = row_f(p, k, ctx, least[r], v)
                        s = add(s, k, res, dr, 0, lr)  # (its logical row: the term's)
                    else:
                        res, dr, lr = row_f(p, k, ctx, least[r])
                        s = add(s, k, res, dr, 0, lr)
            return s

        _KERNEL_CACHE["least_rows", names, Args] = fused_func(layout, "least_rows", tag)(rows)
        return _KERNEL_CACHE["least_rows", names, Args]  # (built: a term calls it, or returns it)

    def add_quadratic(self, layout: FusedLayout) -> Any:
        """``add_quadratic(s, x, i, j, v[, shared_vec4]) -> s``: N[i, j] += v in the problem's rows (`FusedLayout`'s).

        Returns:
            The function: i, j its rows' entries or `RES`; an `Entry`'s (its joints after the shared six; one frame).
        """
        key = ("add_quadratic", self.name, layout.num_entries, layout.shared_dim, layout.accumulate)
        key += (layout.thread_type.key,)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        Sums, Thread, NQ, SHARED = layout.Sums, layout.thread_type, layout.num_entries, layout.shared_dim
        GRAD, GN = layout.accumulate != "cost", layout.accumulate == "gauss_newton"  # (as `add`: the sums it has)
        SharedVec4 = layout.shared_vec4

        def add_quadratic(s: Sums, k: Thread, i: int, j: int, v: float) -> Sums:
            if i == RES:
                s.rr += v
            elif j == RES:
                if wp.static(GRAD):
                    s.neg_Jtr[s.row, i] = s.neg_Jtr[s.row, i] - wp.float64(v)
            elif wp.static(GN):
                s.JtJ[s.row, i, j] = s.JtJ[s.row, i, j] + wp.float64(v)
            return s

        quadratic = wp.func(add_quadratic, **_INLINE)

        def add_cost(s: Sums, k: Thread, e: Entry, v: float) -> Sums:  # ‖r‖² (one share)
            s.rr += v
            return s

        def add_entry(s: Sums, k: Thread, e: Entry, j: int, v: float) -> Sums:  # its -Jᵀr (j RES), masked
            c = wp.where(e.index < NQ, SHARED + e.index, e.index - NQ)  # (its row: the shared six first)
            return quadratic(s, k, c, j, k.mask[c] * v)

        def add_pair(s: Sums, k: Thread, e: Entry, f: Entry, v: float, shared_vec4: SharedVec4) -> Sums:
            r = wp.where(e.index < NQ, SHARED + e.index, e.index - NQ)
            c = wp.where(f.index < NQ, SHARED + f.index, f.index - NQ)
            if c <= r:  # (the lower triangle: a symmetric N's rows given whole; masked as `add_element`)
                s = quadratic(s, k, r, c, k.mask[r] * k.mask[c] * v)
            return s

        def add_element(s: Sums, k: Thread, e: Entry, g: wp.vec4, h: wp.mat44) -> Sums:
            for m in range(4):  # (each entry calls it: its element's rows here at once, masked as `add_entry`)
                r = SHARED + e.index + m
                if e.index + m < NQ:
                    s = quadratic(s, k, r, RES, k.mask[r] * g[m])
                    for n in range(m + 1):
                        c = SHARED + e.index + n
                        s = quadratic(s, k, r, c, k.mask[r] * k.mask[c] * h[n, m])
            return s

        name = f"_fused_add_quadratic_{zlib.crc32(repr(key).encode()):x}"
        funcs = (add_quadratic, add_cost, add_entry, add_pair, add_element)
        for f in funcs:
            f.__name__ = f.__qualname__ = name
        _KERNEL_CACHE[key] = wp.func(funcs[0], **_INLINE)  # (inlined: constant indices fold to one store)
        for f in funcs[1:]:
            _KERNEL_CACHE[key].add_overload(wp.func(f, **_INLINE))
        return _KERNEL_CACHE[key]

    def total(self, layout: FusedLayout) -> Any:
        """``total(s, k) -> float``: the problem's ‖r‖² (its one thread's)."""
        key = ("total", self.name, layout.thread_type.key)
        if key not in _KERNEL_CACHE:
            Sums, Thread = layout.Sums, layout.thread_type

            def total(s: Sums, k: Thread) -> float:
                return s.rr

            total.__name__ = total.__qualname__ = f"_fused_total_cpu_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(total, **_INLINE)
        return _KERNEL_CACHE[key]

    def host_view(self, array: wp.array) -> Any:
        """`array`'s memory as a NumPy view (written in place, no copy launched)."""
        return array.numpy()

    def kernel_options(self, options: Dict[str, Any]) -> None:
        """A kernel's module options: Warp's default unrolling (its compile short)."""
        options["max_unroll"] = 16

    def capturing(self, device: Any) -> bool:
        """Whether its stream is capturing a graph: never."""
        return False

    def integrate(self, ev: Any, state: Any) -> Tuple[Any, Any]:
        """The variable's step function and its args (the CPU's)."""
        funcs, args = state.fused_cpu_funcs()
        return funcs[3], args

    def allocate(self, ev: Any, B: int, D: int) -> None:
        """`B` problems' rows: JᵀJ and -Jᵀr (float64)."""
        ev._scratch[B] = (
            wp.empty((B, D, D), dtype=wp.float64, device=ev.device),
            wp.empty((B, D), dtype=wp.float64, device=ev.device),
        )

    def team_policy(self, shape: Shape, scratch: Sequence[Tuple[int, int]]) -> TeamPolicy:
        """The CPU team policy: a problem on one lane holding every entry, its terms' shared memory in turn."""
        offsets = np.concatenate([np.zeros((1, 2), int), np.cumsum(np.array(scratch, int).reshape(-1, 2), 0)])
        places = tuple(Place((int(offsets[i, 0]), int(offsets[i, 1])), 0) for i in range(len(scratch)))
        sizes = (max(1, int(offsets[-1, 0])), max(1, int(offsets[-1, 1])))
        D = shape.entries + shape.shared
        return TeamPolicy(shape, Team(1, 1, 1, 1), 1, None, 0, sizes, places, tuple(range(D)), 1)

    def build(
        self,
        ev: Any,
        var: VarValues,
        terms: List[Any],
        state: Any,
        entries: FusedLayout,
        shape: Shape,
        moving: list,
        no: Callable,
    ) -> TeamPolicy:
        """The fused problem: each term built once on one lane; raises ValueError (`no`) if one can't."""
        cpu = state.fused_cpu_funcs()
        if cpu is None or moving or ev._trials:
            return no("its variable (or scored rows, moving data) has no CPU device functions")
        K, *var_funcs = cpu[0]
        term_layout = replace(entries, width=0, threads=1, problem_threads=1, per_block=1)  # (one lane)
        term_layout = replace(term_layout, accumulate=ev._accumulate, thread_type=K, var_values=var)
        need = np.array([t.get_shared_memory(state, term_layout) for t in terms], int).reshape(-1, 2)
        offsets = np.concatenate([np.zeros((1, 2), int), np.cumsum(need, 0)])  # (a problem's, each term's)
        term_layout.shared_sizes = (max(1, int(offsets[-1, 0])), max(1, int(offsets[-1, 1])))
        funcs, fused = [], []
        for i, t in enumerate(terms):
            term_layout.shared_offset = (int(offsets[i, 0]), int(offsets[i, 1]))
            jacobian, cost = ev._get_term_funcs(t, state, term_layout)
            if jacobian is None or cost is None:
                return no(f"{type(t).__name__} has no CPU device functions")
            if jacobian:  # (a term without rows: none)
                funcs.append((jacobian[1]._cls, jacobian[0], cost[0]))
                fused.append((t, replace(term_layout)))
        if not funcs:
            return no("no term has rows")
        ev._width = ev._problem_threads = ev._block = 1
        ev._window, ev._step_launches, ev._cpu_funcs = (1, 0, 1), False, var_funcs
        ev._load, ev._precompute, _, ev._store, _ = var_funcs
        ev._state = ev._precompute  # (the CPU's `precompute` gives the terms' `x`)
        ev._policy = self.team_policy(shape, [tuple(n) for n in need])
        ev._var_keys = tuple(f.key for f in var_funcs)
        ev._term_funcs = ev._get_chained_terms(funcs, term_layout)
        ev._fused_terms, ev._term_args = (term_layout, funcs, fused), {}
        ev._launches, ev._cost_launches, ev._cost_kernels = {}, {}, {}
        ev._scratch = {}  # each batch size's rows (`CPUFusedBackend.allocate`)
        ev._dummy = {"f1": wp.zeros(1, device=ev.device), "f2": wp.zeros((1, 1), device=ev.device)}
        ev._dummy.update(
            lims=wp.zeros((1, 2), device=ev.device), jtr=wp.zeros((1, 1), dtype=wp.float64, device=ev.device)
        )
        ev._dummy["jtj"] = wp.zeros((1, 1, 1), dtype=wp.float64, device=ev.device)
        ev._dummy["i2"] = wp.zeros((1, 1), dtype=wp.int32, device=ev.device)  # (no score's counts)
        return ev._policy

    def cost(
        self,
        ev: Any,
        var: VarValues,
        costs: wp.array,
        gradient: Optional[wp.array],
        hessian: Optional[wp.array],
        zero: bool,
        around: Optional[Any],
    ) -> None:
        """The terms' cost (and gradient), a problem a thread (no JᵀJ, nothing around its terms)."""
        grad, hess = gradient is not None, hessian is not None
        if hess or around is not None:
            raise ValueError("on the CPU, the fused cost has no JᵀJ and nothing around its terms")
        args, B, D = var.fused_var().fused_cpu_funcs()[1], var.batch_size, ev._policy.tangent_dim
        kernel = ev._cost_kernels.get((grad, zero))
        if kernel is None:
            (load, precompute, *_), (CostArgs, jacobian_terms, residual_terms) = ev._cpu_funcs, ev._term_funcs
            Sums, (S4, SI), GROUPS = self.sums(None), ev._policy.scratch, ev._score_groups  # (each score's groups)
            GV, S = vector_constant(GROUPS), len(GROUPS)

            def cost_cpu(
                var: args._cls,
                terms: CostArgs,
                mask: wp.array1d(dtype=wp.float32),
                has_mask: int,
                costs: wp.array1d(dtype=wp.float32),
                gradient: wp.array2d(dtype=wp.float32),
                jtj: wp.array3d(dtype=wp.float64),
                jtr: wp.array2d(dtype=wp.float64),
                batch_size: int,
                valid_count: wp.array2d(dtype=wp.int32),  # each score's valid problems a group (a row a score)
            ):
                b = wp.tid()
                k = precompute(var, load(var, b, batch_size, mask, has_mask))
                shared_vec4 = wp.tile_zeros(shape=(S4,), dtype=wp.vec4, storage="shared")
                shared_int = wp.tile_zeros(shape=(SI,), dtype=wp.int32, storage="shared")
                s = Sums()
                s.JtJ = jtj
                s.neg_Jtr = jtr
                s.row = b
                if wp.static(grad):
                    for i in range(D):
                        jtr[b, i] = wp.float64(0.0)
                    s = jacobian_terms(terms, k, s, shared_vec4, shared_int)
                    for i in range(D):
                        gradient[b, i] = gradient[b, i] - wp.float32(jtr[b, i]) * k.mask[i]
                else:
                    s = residual_terms(terms, k, s, shared_vec4, shared_int)
                total = 0.5 * s.rr
                if wp.static(zero):
                    costs[b] = total
                else:
                    costs[b] = costs[b] + total
                if wp.static(len(GROUPS) > 0):  # a problem valid for a score (none of its rows past a bound), once
                    for j in range(wp.static(len(GROUPS))):  # (each its own groups and bit: the last score's lowest)
                        if (s.valid >> (S - 1 - j)) & 1 != 0 and b // GV[j] < valid_count.shape[1]:
                            wp.atomic_add(valid_count, j, b // GV[j], 1)

            key = ev._kernel_key("cost_cpu", grad, zero, *(("count", GROUPS) if GROUPS else ()))
            kernel = ev._cost_kernels[(grad, zero)] = ev._build_fused_kernel(key, cost_cpu)
        if grad and B not in ev._scratch:
            self.allocate(ev, B, D)
        rows = ev._scratch[B] if grad else (ev._dummy["jtj"], ev._dummy["jtr"])  # (a cost alone: no rows)
        mask, terms = ev._active_dof_mask, ev._get_term_args(var)
        inputs = [args, terms, mask if mask is not None else ev._dummy["f1"], int(mask is not None), costs]
        inputs += [gradient if gradient is not None else ev._dummy["f2"], *rows, B]
        inputs += [ev.valid_count if ev._score_groups else ev._dummy["i2"]]
        key = (
            grad,
            zero,
            id(args),
            id(terms),
            *((a.ptr, a.shape) if isinstance(a, wp.array) else a for a in inputs[2:]),
        )
        cmd = ev._cost_launches.get(key, (None,))[0]
        if cmd is None:
            if len(ev._cost_launches) > 64:  # callers that hand over new arrays every call
                ev._cost_launches.clear()
            cmd = wp.launch(kernel, B, inputs, device=ev.device, record_cmd=True)
            ev._cost_launches[key] = (cmd, args, terms)  # (the structs kept alive: their ids key the launch)
        cmd.launch()
