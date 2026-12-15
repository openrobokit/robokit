# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportOptionalSubscript=false
# pyright: reportIncompatibleMethodOverride=true
# pyright: reportOptionalCall=false
# pyright: reportAssignmentType=false
"""The CUDA backend: a problem on a team of lanes, lane j holding entry j's row of JᵀJ in registers."""

import zlib
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import warp as wp

from robokit.opt.fused._evaluator import FusedBackend
from robokit.opt.fused.cost import (
    _INLINE,
    _KERNEL_CACHE,
    HERE,
    RES,
    Entry,
    FusedCost,
    FusedLayout,
    Item,
    _has_lane,
    bound,
    fused_func,
    lanes,
)
from robokit.opt.fused.team import Limits, Needs, Place, Shape, Team, TeamPolicy
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import (
    across_copies,
    float_bits,
    group_all,
    group_bits,
    group_copy,
    group_count,
    group_least,
    group_max,
    group_range,
    group_shuffle,
    group_slot,
    group_sum,
    group_sync,
    int_bits,
    lowest_bit,
    popcount,
    put,
    vector_constant,
    warp_max,
    warp_shuffle,
    wp_mat37,
    wp_vec6,
    wp_vec7,
)


class CUDAFusedBackend(FusedBackend):
    """A problem on a team of lanes (`team_policy`): lane j's derivative along entry j, its JᵀJ row in registers."""

    name = "cuda"
    step_launches = True  # (bands, wide teams and clamps: the optimizer's launches)

    def inline(self, item: bool) -> Dict[str, bool]:
        """Warp's inline option for a term's function (`item`: an item's, a constant: inlined)."""
        return _INLINE if item else {}

    def columns(self, layout: FusedLayout) -> int:
        """A derivative's columns: this lane's entry, then the shared six."""
        return 7

    def points(self, layout: FusedLayout) -> Any:
        """`link_points`' sums: three columns of sums."""
        return wp.mat33

    def sums(self, layout: FusedLayout) -> Any:
        """A lane's share of ‖r‖², -Jᵀr and JᵀJ (`FusedCost.get_sums`)."""
        return FusedCost.get_sums(layout.num_entries)

    def owned(self, layout: FusedLayout) -> int:
        """The entries a lane adds rows of alone (`own`): its own."""
        return min(layout.num_entries, 1)

    def own(self, layout: FusedLayout, parts: int = 1) -> Any:
        """``own(x, j) -> (e, q)``: this lane's entry (its frame its block; `parts`: its share its copy), its value."""
        (G, TC, _, N, OFF), F = layout.team, layout.blocks
        P = min(parts, N)  # (the shares: one a copy)
        key = ("own", self.name, layout.num_entries, layout.thread_type.key, F, G, TC, N, OFF, P)
        if key not in _KERNEL_CACHE:
            Thread, NQ = layout.thread_type, layout.num_entries

            def own(x: Thread, j: int):  # (past the entries: the last's index, its rows added as 0)
                en = Entry()  # (not `e`: Warp hashes `e.x` as `warp.e`)
                en.index = wp.min(x.thread, NQ - 1)
                en.on = wp.where(x.thread < NQ, 1, 0)
                if wp.static(F > 0):  # a chain's: its block, none past the blocks or on a halo block
                    en.frame = wp.min(x.block, F - 1)
                    en.on = wp.where(x.block < F and x.own != 0, en.on, 0)
                en.parts = P
                if wp.static(P > 1):  # (one: the term's first copy's)
                    en.part = group_copy(G, TC, N, OFF)
                    en.on = wp.where(en.part < P, en.on, 0)
                return en, x.q

            own.__name__ = own.__qualname__ = f"_fused_own_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(own, **_INLINE)
        return _KERNEL_CACHE[key]

    def add(self, layout: FusedLayout, columns: Optional[Tuple[int, ...]] = None, spread: bool = False) -> Any:
        """``add(s, x, r, dr[, cols[, row] | e]) -> s``: a row on one copy (a `row`'s `cols` within `columns`')."""
        G, TC, _, N, OFF = layout.team
        ONE = N > 1 and not spread
        key = ("add", self.name, layout.num_entries, layout.shared_dim, layout.accumulate, layout.fold_into)
        key += (layout.thread_type.key, columns, layout.blocks, layout.bounds)  # (a chain counts a row once a block)
        key += (G, TC, N, OFF) if ONE else ()
        COLS = -1 if columns is None else lanes(sum(1 << int(j) for j in columns))  # (a constant: JᵀJ's lanes)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        Sums, Thread, accumulate = layout.Sums, layout.thread_type, layout.accumulate
        GRAD, GN, name = (
            accumulate != "cost",
            accumulate == "gauss_newton",
            f"_fused_add_{zlib.crc32(repr(key).encode()):x}",
        )
        inner, at = FusedCost._get_accumulate_func(layout, accumulate, spread), bound(layout.bounds)  # (score: bounded)

        def add(s: Sums, k: Thread, r: float, dr: float) -> Sums:
            return inner(s, k, at(r, 0), dr, wp_vec6(), COLS)

        def add_cols(s: Sums, k: Thread, r: float, dr: float, cols: int) -> Sums:
            return inner(s, k, at(r, 0), dr, wp_vec6(), cols)

        def add_at(s: Sums, k: Thread, r: float, dr: float, cols: int, row: int) -> Sums:  # logical row `row`
            return inner(s, k, at(r, row), dr, wp_vec6(), cols & COLS)

        def add_row(s: Sums, k: Thread, r: float, dr: wp_vec7) -> Sums:  # its entry, the shared six's
            return inner(s, k, at(r, 0), dr[0], wp_vec6(dr[1], dr[2], dr[3], dr[4], dr[5], dr[6]), COLS)

        def add_row_cols(s: Sums, k: Thread, r: float, dr: wp_vec7, cols: int) -> Sums:
            return inner(s, k, at(r, 0), dr[0], wp_vec6(dr[1], dr[2], dr[3], dr[4], dr[5], dr[6]), cols)

        def add_row_at(s: Sums, k: Thread, r: float, dr: wp_vec7, cols: int, row: int) -> Sums:
            return inner(s, k, at(r, row), dr[0], wp_vec6(dr[1], dr[2], dr[3], dr[4], dr[5], dr[6]), cols & COLS)

        def add_base(s: Sums, k: Thread, r: float, dr: wp_vec6) -> Sums:  # the shared six's alone (no entry's)
            return inner(s, k, at(r, 0), 0.0, dr, 0)

        def add_base_at(s: Sums, k: Thread, r: float, dr: wp_vec6, cols: int, row: int) -> Sums:  # (logical `row`)
            return inner(s, k, at(r, row), 0.0, dr, 0)

        def add_point(s: Sums, k: Thread, r: wp.vec3, dr: wp_mat37) -> Sums:  # a row at a time (logical rows 0-2)
            for i in range(3):
                jb = wp_vec6(dr[i, 1], dr[i, 2], dr[i, 3], dr[i, 4], dr[i, 5], dr[i, 6])
                s = inner(s, k, at(r[i], i), dr[i, 0], jb, COLS)
            return s

        def add_point_cols(s: Sums, k: Thread, r: wp.vec3, dr: wp_mat37, cols: int) -> Sums:
            for i in range(3):
                jb = wp_vec6(dr[i, 1], dr[i, 2], dr[i, 3], dr[i, 4], dr[i, 5], dr[i, 6])
                s = inner(s, k, at(r[i], i), dr[i, 0], jb, cols)
            return s

        def add_point_at(s: Sums, k: Thread, r: wp.vec3, dr: wp_mat37, cols: int, row: int) -> Sums:
            for i in range(3):
                jb = wp_vec6(dr[i, 1], dr[i, 2], dr[i, 3], dr[i, 4], dr[i, 5], dr[i, 6])
                s = inner(s, k, at(r[i], row + i), dr[i, 0], jb, cols & COLS)
            return s

        def add_own(s: Sums, k: Thread, r: float, dr: float, en: Entry) -> Sums:  # branch-free: terms interleave
            mine = en.on != 0  # (`own`'s: its entry, frame and share on)
            if wp.static(ONE):  # (its share's copy)
                mine = mine and group_copy(G, TC, N, OFF) == en.part
            r = wp.where(mine, at(r, en.index), 0.0)  # (its logical row, its entry; selected: another's NaN adds none)
            s.rr += r * r
            if wp.static(GRAD):
                dr = wp.where(mine, dr, 0.0)
                s.neg_Jtr_q -= k.mask * dr * r
                if wp.static(GN):
                    s.JtJ_qq_diag += k.mask * k.mask * dr * dr
            return s

        funcs = (add, add_cols, add_at, add_row, add_row_cols, add_row_at, add_base, add_base_at, add_point)
        funcs += (add_point_cols,)
        funcs += (add_point_at, add_own)
        for f in funcs:
            f.__name__ = f.__qualname__ = name
        _KERNEL_CACHE[key] = wp.func(funcs[0], **_INLINE)  # (inlined: no copy of the sums a call)
        for f in funcs[1:]:
            _KERNEL_CACHE[key].add_overload(wp.func(f, **_INLINE))
        return _KERNEL_CACHE[key]

    def item_chunk(self, layout: FusedLayout, n: int) -> int:
        """Items staged at a time: up to 64 a slot and ~1024 a block's slots (a wider policy, fewer: less memory)."""
        return max(1, min(n, 64, max(8, 1024 // max(1, layout.per_block))))

    def stage(
        self,
        layout: FusedLayout,
        value: Any,
        n: int,
        Args: Any,
        static: tuple,
        width: int = 1,
        stride: int = 0,
    ) -> Tuple[Any, Any]:
        """``(stage, get)``: `n` values over the team's lanes into its slot (`stride` vec4s), one writer each."""
        Thread, (G, TC, W, _, _), AT4, S = layout.thread_type, layout.team, layout.shared_offset[0], stride or n * width
        TRASH = layout.shared_sizes[0] - 1  # (the block's last vec4, no term's: padding lanes' writes)
        names = repr((value.__module__, value.__qualname__, n, S, width, static, layout.key))
        if ("stage", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`: each parses and marks its module)
            return _KERNEL_CACHE["stage", names, Args]
        tag = zlib.crc32(names.encode())
        value.__annotations__.update(p=Args, k=Thread)
        value.__name__ = value.__qualname__ = f"_stage_value_{tag:x}"
        value_f = wp.func(value, **_INLINE)

        def stage(p: Args, k: Thread, ctx: Any, shared_vec4: layout.shared_vec4):
            at = AT4 + group_slot(k.first_thread + k.thread, G, TC, W) * S
            ur = group_range(k, n, G // TC, W, group_copy(G, TC, G // TC, 0))  # the team's lanes, every copy's
            for m in range((n + ur[1] - 1) // ur[1]):  # (every lane alike: a padding lane writes the block's trash)
                mine = ur[0] + m * ur[1] < n
                i = wp.min(ur[0] + m * ur[1], n - 1)
                if wp.static(width == 1):  # (a synced tile store on every lane: an unsynced one outlines the value)
                    shared_vec4[wp.where(mine, at + i, TRASH)] = value_f(p, k, ctx, i)
                else:
                    rows = value_f(p, k, ctx, i)
                    for r in range(width):
                        x = wp.vec4(rows[r, 0], rows[r, 1], rows[r, 2], rows[r, 3])
                        shared_vec4[wp.where(mine, at + i * width + r, TRASH)] = x
            group_sync(G)

        def get(p: Args, k: Thread, ctx: Any, shared_vec4: layout.shared_vec4, i: int) -> wp.vec4:
            return shared_vec4[AT4 + group_slot(k.first_thread + k.thread, G, TC, W) * S + i]

        stage.__name__ = stage.__qualname__ = f"_stage_{tag:x}"
        get.__name__ = get.__qualname__ = f"_stage_get_{tag:x}"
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
        """Item rows on a team: values staged, items spread over its lanes, kept rows compacted, each on every lane."""
        if per_block:
            return self._block_item_rows(
                layout, setup, scan, row, n, Args, static, most, stage, columns, local, partial, root_sum_square
            )
        if partial or root_sum_square or (stage is not None and len(stage) > 2):
            raise NotImplementedError("item_rows: `partial`, `root_sum_square` and a stage's reach take `per_block`")
        Thread, Sums, add = layout.thread_type, layout.Sums, self.add(layout, columns, spread=True)  # (a row a copy)
        COLS = -1 if columns is None else lanes(sum(1 << int(j) for j in columns))  # (`add`'s, a row's index given)
        (G, TC, W, N, OFF), (AT4, ATI), CH = layout.team, layout.shared_offset, most or self.item_chunk(layout, n)
        (value, M), (key, PM), RPI = stage or (None, 0), least or (None, 0), rows_per_item  # (item i's rows from i RPI)
        NC, IT, MV = (1 if most else -(-n // CH)), (n if most else CH), max(M, 1)
        ROWS = (CH + 1) * (scan is not None)
        S4, EVERY = M + 2 * ROWS, scan is None  # (every item a row: none kept, none staged)
        # a few items on one copy's lanes within a warp, one each: kept rows shuffled from their lanes (no staging)
        LANES = not EVERY and not most and G == TC == W <= 32 and n <= min(8, W)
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
                f.__name__ = f.__qualname__ = f"_item_{name}_{tag:x}"
                funcs[name] = wp.func(f, **_INLINE)
        setup_f, row_f = funcs["setup"], funcs["row"]
        scan_f, key_f = (funcs[f] or setup_f for f in ("scan", "key"))  # (absent: never called)
        stage_f = self.stage(layout, value, M, Args, static, stride=S4)[0] if M else setup_f  # (its values first)

        def item_key(p: Args, k: Thread, c: Item, j: int, v: Any):  # a kept item's candidate j
            kk, ix = key_f(p, k, c.i, c.a, c.b, v, j)
            return kk, ix

        least_f = self.least(layout, item_key, PM, 1, Args, f"item_{tag:x}") if PM else setup_f  # (one copy's lanes)

        def rows(p: Args, k: Thread, s: Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int) -> Sums:
            ctx = setup_f(p, k)  # (the problem's, once)
            slot = group_slot(k.first_thread + k.thread, G, TC, W)
            a4, ai = AT4 + slot * S4 + M, ATI + slot * ROWS  # its kept rows and items (past them: zeros)
            v = wp.tile_view(shared_vec4, offset=(a4 - M,), shape=(MV,))  # its staged values
            ur = group_range(k, CH, G // TC, W, group_copy(G, TC, G // TC, 0))  # the team's lanes, every copy's
            first, step = ur[0], ur[1]
            if wp.static(M > 0):  # each value once, then read by every lane
                stage_f(p, k, ctx, shared_vec4)
            if wp.static(EVERY):  # item i's row on copy i % N
                cp = group_copy(G, TC, N, OFF)
                for m in range(int((n + N - 1) // N)):  # (int: a loop, not unrolled)
                    i = wp.min(m * N + cp, n - 1)
                    res, dr = row_f(p, k, i, wp.vec4(0.0), wp.vec4(0.0), v)
                    on = m * N + cp < n  # (selected, not scaled: a rejected row's NaN or inf adds nothing)
                    s = add(s, k, wp.where(on, res, type(res)(0.0)), wp.where(on, dr, type(dr)(0.0)), COLS, i * RPI)
            elif wp.static(LANES):  # item t on lane t, then row r from lane r on every lane (unrolled: only if kept)
                i = wp.min(first, n - 1)
                on, a, b = False, wp.vec4(0.0), wp.vec4(0.0)
                if wp.static(local):  # (a lane without an item skips it)
                    if first < n:
                        on, a, b = scan_f(p, k, ctx, i, v)
                else:  # every lane alike (its shuffles)
                    on, a, b = scan_f(p, k, ctx, i, v)
                bits = group_bits(wp.where(first < n and on, 1, 0), W)
                for r in range(wp.static(n)):
                    src, kept = k.first_thread + r, (bits >> r) & 1 != 0
                    a_r = wp.vec4(
                        warp_shuffle(a[0], src),
                        warp_shuffle(a[1], src),
                        warp_shuffle(a[2], src),
                        warp_shuffle(a[3], src),
                    )
                    b_r = wp.vec4(
                        warp_shuffle(b[0], src),
                        warp_shuffle(b[1], src),
                        warp_shuffle(b[2], src),
                        warp_shuffle(b[3], src),
                    )
                    if group_all(wp.where(kept, 0, 1), W) == 0:  # kept on a team of the warp (lanes alike: shuffles)
                        a_r, b_r = wp.where(kept, a_r, wp.vec4(0.0)), wp.where(kept, b_r, wp.vec4(0.0))
                        if wp.static(PM > 0):  # its least key's index (none: no row)
                            it = Item()
                            it.i = r
                            it.a = a_r
                            it.b = b_r
                            pick, _ = least_f(p, k, it, v)
                            res, dr = row_f(p, k, r, a_r, b_r, v, wp.max(pick[0], 0))
                            kept = kept and pick[0] >= 0
                        else:
                            res, dr = row_f(p, k, r, a_r, b_r, v)
                        # selected, not scaled: another team's row, evaluated here on zeros, may be NaN or inf
                        res, dr = wp.where(kept, res, type(res)(0.0)), wp.where(kept, dr, type(dr)(0.0))
                        s = add(s, k, res, dr, COLS, r * RPI)
            else:
                # IT items at a time (most: every item, its first CH kept), their kept rows staged then added
                for chunk in range(wp.static(NC)):
                    base = chunk * IT
                    nc = wp.min(IT, n - base)
                    kept = int(0)
                    for m in range((IT + step - 1) // step):
                        i = wp.min(base + first + m * step, n - 1)
                        on, a, b = False, wp.vec4(0.0), wp.vec4(0.0)
                        if wp.static(local):  # (a lane without an item skips it)
                            if first + m * step < nc:
                                on, a, b = scan_f(p, k, ctx, i, v)
                        else:  # every lane alike (its shuffles)
                            on, a, b = scan_f(p, k, ctx, i, v)
                        on = first + m * step < nc and on
                        ct = group_count(wp.where(on, 1, 0), G)
                        if on and kept + ct[0] < CH:
                            put(shared_vec4, a4 + 2 * (kept + ct[0]), a)
                            put(shared_vec4, a4 + 2 * (kept + ct[0]) + 1, b)
                            put(shared_int, ai + kept + ct[0], i)
                        kept += ct[1]
                    kept = wp.min(kept, CH)
                    group_sync(G)
                    cp = group_copy(G, TC, N, OFF)  # row r on copy r % N
                    for m in range((group_max(kept, W) + N - 1) // N):  # every lane alike (rows' shuffles), 0 past them
                        r = wp.min(m * N + cp, CH)
                        on = m * N + cp < kept
                        i, a, b = shared_int[ai + r], shared_vec4[a4 + 2 * r], shared_vec4[a4 + 2 * r + 1]
                        if not on:  # (past its rows: a valid item, zero inputs, never stale scratch)
                            i, a, b = 0, wp.vec4(0.0), wp.vec4(0.0)
                        if wp.static(PM > 0):  # its least key's index (`least_rows`'; none: no row)
                            it = Item()
                            it.i = i
                            it.a = a
                            it.b = b
                            pick, _ = least_f(p, k, it, v)
                            res, dr = row_f(p, k, i, a, b, v, wp.max(pick[0], 0))
                            on = on and pick[0] >= 0
                        else:
                            res, dr = row_f(p, k, i, a, b, v)
                        # selected, not scaled: a row past its rows, evaluated on zeros, may be NaN or inf
                        res, dr = wp.where(on, res, type(res)(0.0)), wp.where(on, dr, type(dr)(0.0))
                        s = add(s, k, res, dr, COLS, i * RPI)
                    if wp.static(NC > 1):
                        group_sync(G)  # (its rows read before the next chunk's overwrite them)
            return s

        _KERNEL_CACHE["item_rows", names, Args] = fused_func(layout, "item_rows", tag)(rows)  # (a term calls it)
        return _KERNEL_CACHE["item_rows", names, Args]

    def _block_item_rows(
        self,
        layout: FusedLayout,
        setup: Any,
        scan: Any,
        row: Any,
        n: int,
        Args: Any,
        static: tuple,
        most: int,
        stage: Optional[tuple],
        columns: Optional[Tuple[int, ...]],
        local: bool,
        partial: bool,
        root_sum_square: bool,
    ) -> Any:
        """A chain's item rows: a block's items over its lanes on each copy, kept rows from their lanes' registers."""
        Thread, Sums, add = layout.thread_type, layout.Sums, self.add(layout, columns, spread=True)  # (a row a copy)
        (G, TC, W, N, OFF), AT4, F = layout.team, layout.shared_offset[0], layout.blocks
        value, M, R = (*stage, 0)[:3] if stage is not None else (None, 0, 0)
        RSS = root_sum_square and layout.accumulate == "gauss_newton"  # (‖r‖² and Jᵀr alike: each row added)
        PART = partial and layout.accumulate != "cost"  # derivative-only rows (a cost alone: none)
        NR, MV = -(-n // (W if most else N * W)), max(1, (2 * R + 1) * M)  # (`most`: in order on the first copy)
        if not F or W > 32:
            raise NotImplementedError("item_rows(per_block=True): a chain's blocks of up to 32 lanes")
        cols = -1 if columns is None else sum(1 << int(j) for j in columns)  # (an extra lane: its entry's)
        cols |= sum(1 << (layout.num_entries + i) for i, a in enumerate(layout.fold_into) if (cols >> a) & 1)
        COLS = lanes(cols)
        names = (*(f and (f.__module__, f.__qualname__) for f in (setup, scan, row, value)), n, most, M, R, columns)
        names = repr((*names, local, partial, root_sum_square, static, layout.key))
        if ("block_item_rows", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`)
            return _KERNEL_CACHE["block_item_rows", names, Args]
        tag = zlib.crc32(names.encode())
        funcs = {"setup": setup, "scan": scan, "row": row}
        for name, f in funcs.items():
            if f is not None:
                f.__annotations__.update(p=Args, k=Thread)
                f.__name__ = f.__qualname__ = f"_block_{name}_{tag:x}"
                funcs[name] = wp.func(f, **_INLINE)
        setup_f, row_f = funcs["setup"], funcs["row"]
        scan_f = funcs["scan"] or setup_f  # (absent: never called)
        stage_f = setup_f  # (no values: never called)
        if M:  # a block's values in its slot, `R` blocks' past the slots on each side (their reads in bounds)
            at = replace(layout, shared_offset=(AT4 + R * M, layout.shared_offset[1]))
            stage_f = self.stage(at, value, M, Args, static, stride=M)[0]
        Row = wp.types.vector(length=layout.columns, dtype=wp.float32)
        across = across_copies(G, TC, 4 * (-(-(1 + layout.columns) // 4)))
        Flat = wp.types.vector(length=4 * (-(-(1 + layout.columns) // 4)), dtype=wp.float32)

        def rows(p: Args, k: Thread, s: Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int) -> Sums:
            ctx = setup_f(p, k)  # (the block's, once)
            v = wp.tile_view(
                shared_vec4, offset=(AT4 + group_slot(k.first_thread + k.thread, G, TC, W) * M,), shape=(MV,)
            )
            if wp.static(M > 0):  # each value once, then read by every lane
                stage_f(p, k, ctx, shared_vec4)
            cp = group_copy(G, TC, N, OFF)  # item (t + m W) N + cp on the block's lane t
            mine = k.block < F and k.own != 0  # (a window's halo block: no rows of its own)
            r2, rj, kept = float(0.0), Row(), int(0)  # (root_sum_square: Σ r², Σ r J; `most`: the rows kept)
            for m in range(int(NR)):  # (a loop, not unrolled)
                ii = (k.thread + m * W) * N + cp
                if wp.static(most > 0):  # item t + m W on the first copy's lane t
                    ii = wp.where(cp == 0, k.thread + m * W, n)
                has = ii < n and mine
                i = wp.min(ii, n - 1)
                kp, a, b = wp.static(0 if partial else scan is None), wp.vec4(0.0), wp.vec4(0.0)  # (no scan: all)
                if wp.static(scan is not None and local):  # (a lane without an item skips it)
                    if has:
                        kp, a, b = scan_f(p, k, ctx, i, v)
                elif wp.static(scan is not None):  # every lane alike (its shuffles)
                    kp, a, b = scan_f(p, k, ctx, i, v)
                on = has and kp != wp.static(0 if partial else False)
                if wp.static(partial and not PART):  # (a cost alone: whole rows)
                    on = has and kp == 1
                bits, part = group_bits(wp.where(on, 1, 0), W), int(0)
                if wp.static(PART):
                    part = group_bits(wp.where(on and kp == 2, 1, 0), W)  # (their residuals not counted)
                for _r in range(warp_max(popcount(bits))):  # its kept items, lowest lane first: a row each, every lane
                    t, take = wp.where(bits != 0, lowest_bit(bits), 0), bits != 0
                    if wp.static(most > 0):  # (past the first `most`: none)
                        take = take and kept < most
                        kept += wp.where(bits != 0, 1, 0)
                    bits = bits & (bits - 1)
                    src = k.first_thread + t
                    it = warp_shuffle(i, src)
                    at4 = wp.vec4(
                        warp_shuffle(a[0], src),
                        warp_shuffle(a[1], src),
                        warp_shuffle(a[2], src),
                        warp_shuffle(a[3], src),
                    )
                    bt4 = wp.vec4(
                        warp_shuffle(b[0], src),
                        warp_shuffle(b[1], src),
                        warp_shuffle(b[2], src),
                        warp_shuffle(b[3], src),
                    )
                    res, dr = row_f(p, k, it, at4, bt4, v)
                    # selected, not scaled: a block's row past its kept ones (another's ran) may be NaN or inf
                    res, dr = wp.where(take, res, type(res)(0.0)), wp.where(take, dr, type(dr)(0.0))
                    if wp.static(columns is not None):
                        dr[0] = wp.where(_has_lane(COLS, k.thread), dr[0], 0.0)
                    if wp.static(RSS):
                        r2 += res * res
                        rj += res * dr
                    else:
                        rr = s.rr
                        s = add(s, k, res, dr)
                        if wp.static(PART):
                            if (part >> t) & 1 != 0:  # (its derivative alone)
                                s.rr = rr
            if wp.static(RSS):  # the copies' sums, then the one row on one copy
                if wp.static(N > 1):
                    x = Flat()
                    x[0] = r2
                    for c in range(wp.static(layout.columns)):
                        x[1 + c] = rj[c]
                    x = across(x, 0) * wp.where(cp == 0, 1.0, 0.0)
                    r2 = x[0]
                    for c in range(wp.static(layout.columns)):
                        rj[c] = x[1 + c]
                r = wp.sqrt(r2)
                s = add(s, k, r, rj * wp.where(r > 0.0, 1.0 / r, 0.0))
            return s

        _KERNEL_CACHE["block_item_rows", names, Args] = fused_func(layout, "block_item_rows", tag)(rows)
        return _KERNEL_CACHE["block_item_rows", names, Args]  # (built: a term calls it, or returns it)

    def least(self, layout: FusedLayout, key: Any, n: int, K: int, Args: Any, name: str, copies: bool = False) -> Any:
        """``least(p, k, c, v) -> (indices, kept)``: the `K` least ``key(p, k, c, j, v) -> (key, index)``, j < `n`.

        Args:
            layout: Its team (`copies`: candidates over every copy's lanes, merged; else its copy's alone).
            key: A candidate's key and index (ties: the earlier index; keys of 1e9 and above: none, index -1).
            n: The candidates.
            K: The least kept, ascending (past `kept`: -1).
            Args: The term's `@wp.struct`.
            name: Its function's name (a build each).
            copies: Its candidates spread over the copies too (`least_rows`'), not one copy's (an item's row).
        """
        (G, TC, W, NT, _), Thread = layout.team, layout.thread_type
        N = NT if copies else 1
        key.__annotations__.update(p=Args, k=Thread)
        key.__name__ = key.__qualname__ = f"_least_key_{name}"
        key_f = wp.func(key, **_INLINE)
        across = across_copies(G, TC) if N > 1 else key_f  # (absent: never called)
        VK, VI = wp.types.vector(K, wp.float32), wp.types.vector(K, wp.int32)
        U = min(2, -(-n // (N * W)))  # a lane's candidates a trip, keyed before any goes in (one trip: no wasted key)
        UK, UI = wp.types.vector(U, wp.float32), wp.types.vector(U, wp.int32)

        def least(p: Args, k: Thread, c: Any, v: Any):
            low, at = VK(), VI()  # this lane's K least: keys (ascending), their indices
            for a in range(K):
                low[a] = 1e9
                at[a] = -1
            cs = int(0)  # its copy's candidates
            if wp.static(N > 1):
                cs = group_copy(G, TC, N, 0)
            vr = group_range(k, n, N, W, cs)  # the candidates over its lanes (and copies)
            u0, us = vr[0], vr[1]
            for m in range(((n + us - 1) // us + U - 1) // U):
                keys, ids = UK(), UI()
                for h in range(U):  # (every lane alike: the key's shuffles)
                    kk, ki = key_f(p, k, c, wp.min(u0 + (U * m + h) * us, n - 1), v)
                    keys[h] = kk
                    ids[h] = ki
                for h in range(U):
                    kk, ki = keys[h], ids[h]
                    if u0 + (U * m + h) * us < n and (
                        kk < low[K - 1] or (kk == low[K - 1] and ki < at[K - 1])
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
            pick, kept = VI(), int(0)  # the group's K least: each the least of its lanes' next
            for r in range(K):
                lo, ix = low[0], at[0]
                if wp.static(N > 1):  # each lane's least over its copies' (the greatest negated key, ties: the least)
                    x = across(wp.vec4(-lo, int_bits(ix), 0.0, 0.0), 1)  # (the index's bits: exact past 2^24)
                    lo, ix = -x[0], float_bits(x[1])
                b = group_least(lo, ix, W)
                pick[r] = b
                kept += wp.where(b >= 0, 1, 0)
                if b >= 0 and b == at[0]:  # (its lane's: the next one up)
                    for a in range(K - 1):
                        low[a] = low[a + 1]
                        at[a] = at[a + 1]
                    low[K - 1] = 1e9
                    at[K - 1] = -1
            return pick, kept

        least.__name__ = least.__qualname__ = f"_least_{name}"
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
        """The `K` items of least key, a row each: items spread over a block's lanes and copies, the least merged."""
        Thread, Sums, add, (G, TC, W, N, OFF) = (
            layout.thread_type,
            layout.Sums,
            self.add(layout, spread=True),
            layout.team,
        )
        (value, M), AT4 = stage or (None, 0), layout.shared_offset[0]
        names = ([(f.__module__, f.__qualname__) for f in (setup, scan, row)], n, K, static, layout.key)
        names = repr((*names, value and (value.__module__, value.__qualname__), M))
        if ("least_rows", names, Args) in _KERNEL_CACHE:  # (before any `wp.func`)
            return _KERNEL_CACHE["least_rows", names, Args]
        tag = zlib.crc32(names.encode())
        for f, name in ((setup, "setup"), (scan, "scan"), (row, "row")):
            f.__annotations__.update(p=Args, k=Thread)
            f.__name__ = f.__qualname__ = f"_least_{name}_{tag:x}"
        setup_f, scan_f, row_f = wp.func(setup, **_INLINE), wp.func(scan, **_INLINE), wp.func(row, **_INLINE)
        stage_f = self.stage(layout, value, M, Args, static)[0] if M else setup_f  # (absent: never called)

        def key(p: Args, k: Thread, c: Any, j: int, v: Any):  # item j's
            if wp.static(M > 0):
                kk, ix = scan_f(p, k, c, j, v)
            else:
                kk, ix = scan_f(p, k, c, j)
            return kk, ix

        least_f = self.least(layout, key, n, K, Args, f"rows_{tag:x}", copies=True)

        def rows(p: Args, k: Thread, s: Sums, shared_vec4: layout.shared_vec4, shared_int: layout.shared_int) -> Sums:
            ctx = setup_f(p, k)  # (the problem's, once)
            cp = int(0)  # its copy: its rows'
            if wp.static(N > 1):
                cp = group_copy(G, TC, N, OFF)
            if wp.static(M > 0):  # each value once, then read by every lane (its block's slot)
                at4 = AT4 + group_slot(k.first_thread + k.thread, G, TC, W) * M
                v = wp.tile_view(shared_vec4, offset=(at4,), shape=(M,))
                stage_f(p, k, ctx, shared_vec4)
                least, kept = least_f(p, k, ctx, v)
            else:
                least, kept = least_f(p, k, ctx, 0)
            for m in range((group_max(kept, W) + N - 1) // N):  # row r on copy r % N, every lane alike, 0 past them
                r = m * N + cp
                if wp.static(M > 0):
                    res, dr, lr = row_f(p, k, ctx, wp.max(least[wp.min(r, K - 1)], 0), v)
                else:
                    res, dr, lr = row_f(p, k, ctx, wp.max(least[wp.min(r, K - 1)], 0))
                on = r < kept  # (selected, not scaled: a row past them may be NaN or inf)
                s = add(s, k, wp.where(on, res, type(res)(0.0)), wp.where(on, dr, type(dr)(0.0)), -1, lr)
            return s

        _KERNEL_CACHE["least_rows", names, Args] = fused_func(layout, "least_rows", tag)(rows)
        return _KERNEL_CACHE["least_rows", names, Args]  # (built: a term calls it, or returns it)

    def add_quadratic(self, layout: FusedLayout) -> Any:
        """`FusedLayout.add_quadratic` on one copy (the term's, an `Entry`'s share's): registers, a chain's band."""
        F, BW = layout.blocks, layout.band or 0
        key = ("add_quadratic", self.name, layout.num_entries, layout.shared_dim, layout.thread_type.key, F)
        key += (layout.accumulate, layout.band, layout.window, layout.threads, layout.width, layout.problem_threads)
        key += (layout.shared_sizes, layout.band_at, layout.copy_offset)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        Sums, Thread, NQ, SharedVec4 = layout.Sums, layout.thread_type, layout.num_entries, layout.shared_vec4
        GN, BAND = layout.accumulate == "gauss_newton", F > 0 and layout.band is not None
        DS, W, T, FB = NQ + layout.shared_dim, layout.width, layout.threads, layout.window[0]
        G, OFF = (layout.problem_threads or T), layout.copy_offset
        N = G // T  # (copies: each piece on one)
        band = FusedCost.get_band_func(layout) if BAND else None
        Band7 = wp.types.vector(length=7, dtype=wp.float32)  # an element's row: columns e - 3 to e + 3
        shuffle = group_shuffle(NQ)  # an element's entries' lanes (past a warp: the block's, as `entry`)

        def mine(k: Thread, part: int) -> bool:  # share `part`'s copy
            if wp.static(N > 1):
                return group_copy(G, T, N, OFF) == part
            return True

        def add_piece(s: Sums, k: Thread, i: int, j: int, v: float) -> Sums:
            if i == RES:
                s.rr += v
            elif j == RES:
                if i == HERE:
                    s.neg_Jtr_q -= v
                else:
                    s.neg_Jtr_b[i - NQ] = s.neg_Jtr_b[i - NQ] - v
            elif i == HERE:
                if j < NQ:
                    s.JtJ_qq[j] = s.JtJ_qq[j] + v  # (not +=: Warp 1.10 rejects it on a struct's vector entry)
                else:
                    s.JtJ_qb[j - NQ] = s.JtJ_qb[j - NQ] + v
            else:  # the shared block's lower triangle: this lane's share
                s.JtJ_bb[(i - NQ) * (i - NQ + 1) // 2 + j - NQ] = s.JtJ_bb[(i - NQ) * (i - NQ + 1) // 2 + j - NQ] + v
            return s

        mine.__name__ = mine.__qualname__ = f"_fused_mine_{zlib.crc32(repr(key).encode()):x}"
        add_piece.__name__ = add_piece.__qualname__ = f"_fused_piece_{zlib.crc32(repr(key).encode()):x}"
        mine_f, quadratic = wp.func(mine, **_INLINE), wp.func(add_piece, **_INLINE)

        def add_quadratic(s: Sums, k: Thread, i: int, j: int, v: float) -> Sums:  # (the term's first copy)
            return quadratic(s, k, i, j, wp.where(mine_f(k, 0), v, 0.0))

        def add_cost(s: Sums, k: Thread, e: Entry, v: float) -> Sums:  # ‖r‖², e's share (where e is on)
            s.rr += wp.where(e.on != 0 and mine_f(k, e.part), v, 0.0)
            return s

        def add_entry(s: Sums, k: Thread, e: Entry, j: int, v: float) -> Sums:  # its -Jᵀr (j RES), masked
            return quadratic(s, k, HERE, j, wp.where(e.on != 0 and mine_f(k, e.part), k.mask * v, 0.0))

        def add_pair(s: Sums, k: Thread, e: Entry, f: Entry, v: float, shared_vec4: SharedVec4) -> Sums:
            if wp.static(BAND and GN):  # the band's row e (its window's own blocks; a lower entry within the band)
                own = (k.first_thread % T) // W - int(band(0, 0, 0.0, shared_vec4)) + e.frame - k.block
                row, col = e.frame * DS + e.index, f.frame * DS + f.index
                ours = e.on != 0 and e.index < DS and e.frame < F and col <= row and col >= row - BW
                ours = ours and own >= 0 and own < FB
                if ours and mine_f(k, e.part):  # (its share's copy)
                    at = ((k.first_thread // G) * FB + own) * DS + e.index  # its row (its problem's)
                    band(2, 4 + at * (BW + 1) + BW - row + col, v, shared_vec4)
            elif wp.static(GN):  # (no band: this lane's row, its static columns; e's and f's masks, f's from its lane)
                m = k.mask * shuffle(k.mask, k.first_thread + wp.min(f.index, NQ - 1))
                v = wp.where(e.on != 0 and mine_f(k, e.part), m * v, 0.0)
                for c in range(wp.static(NQ)):
                    s.JtJ_qq[c] = s.JtJ_qq[c] + wp.where(c == f.index, v, 0.0)
            return s

        def add_element(s: Sums, k: Thread, e: Entry, g: wp.vec4, h: wp.mat44) -> Sums:
            # entry e's row: element e - m's m-th (m < 4) from its lane, columns e - 3 to e + 3, then in registers
            if wp.static(N > 1):  # (its share's copy: elements arrive from lanes of one copy)
                g = wp.where(mine_f(k, e.part), g, wp.vec4())
                h = wp.where(mine_f(k, e.part), h, wp.mat44())
            if wp.static(GN):  # masked as `add`'s: h[m, n] by entries e + m's and e + n's masks (each from its lane)
                mm = wp.vec4(k.mask, 0.0, 0.0, 0.0)
                for m in range(1, 4):
                    mm[m] = shuffle(k.mask, k.first_thread + wp.min(e.index + m, NQ - 1))
                h = wp.cw_mul(h, wp.outer(mm, mm))
            grow, row = float(0.0), Band7()
            for m in range(4):
                source = k.first_thread + wp.max(e.index - m, 0)
                on = wp.where(e.index >= m and e.on != 0, 1.0, 0.0)  # (its row where e is on)
                grow += on * shuffle(g[m], source)
                if wp.static(GN):
                    for n in range(4):
                        v = shuffle(h[wp.min(m, n), wp.max(m, n)], source)  # (unrolled: constant indices)
                        row[3 - m + n] = row[3 - m + n] + on * v
            s.neg_Jtr_q -= k.mask * grow  # (its row's mask: this lane's)
            if wp.static(GN):
                for c in range(wp.static(NQ)):  # (static columns: the row stays in registers)
                    v = float(0.0)
                    for d in range(7):
                        v = wp.where(c - e.index + 3 == d, row[d], v)
                    s.JtJ_qq[c] = s.JtJ_qq[c] + v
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
        """``total(s, k) -> float``: the problem's ‖r‖² from a lane's sums (its lanes' and copies' summed)."""
        G, TC, W, N, _ = layout.team
        key = ("total", self.name, W, layout.num_entries, G, TC, layout.thread_type.key)  # (`k`: its type)
        if key not in _KERNEL_CACHE:
            Sums, Thread = layout.Sums, layout.thread_type
            across = across_copies(G, TC) if N > 1 else None

            def total(s: Sums, k: Thread) -> float:
                t = group_sum(s.rr, W) + s.rr_shared
                if wp.static(N > 1):  # (every copy's rows)
                    t = across(wp.vec4(t, 0.0, 0.0, 0.0), 0)[0]
                return t

            total.__name__ = total.__qualname__ = f"_fused_total_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(total, **_INLINE)
        return _KERNEL_CACHE[key]

    def host_view(self, array: wp.array) -> Any:
        """None: device memory has no host view (`assign` copies)."""
        return None

    def kernel_options(self, options: Dict[str, Any]) -> None:
        """A kernel's module options: every constant range unrolled (as set)."""

    def capturing(self, device: Any) -> bool:
        """Whether its stream is capturing a graph."""
        return wp.get_stream(device).is_capturing

    def integrate(self, ev: Any, state: Any) -> Tuple[Any, Any]:
        """The variable's step function at its lanes, and its args."""
        return state.integrate_func(ev._width)

    def entries(self, ev: Any, state: Any, VarArgs: Any) -> Any:
        """The evaluator's operations on a row's variable over its logical entries (`Around.hooks`' `x`), at its lanes.

        Returns:
            Row: a row's variable (opaque: its value, step taken, lanes' entries).
            row: ``row(v) -> int``, its row (a problem's `Around.rows` in turn).
            step: ``step(v, steps, r) -> v``: moved by ``steps[r, e]`` along each tangent entry e, the step taken kept.
            taken: ``taken(v, steps, r)``: ``steps[r, e]``, each entry's step as taken (written once).
            store: ``store(v, into, p)``: its values into problem p of `into` (a variable's args; written once).
        """
        p, integrate, store = ev._policy, self.integrate(ev, state)[0], ev._store
        S = -(-p.tangent_dim // p.stride)  # a lane's entries (slots)
        key = ("entries", VarArgs.key, S, integrate.key, store.key)
        if key not in _KERNEL_CACHE:
            Slots, SlotInts = wp.types.vector(S, wp.float32), wp.types.vector(S, wp.int32)
            name = f"_fused_entries_{zlib.crc32(repr(key).encode()):x}"
            fields = {"var": VarArgs, "value": ev._load.func.__annotations__["return"], "taken": Slots}
            fields.update(at=SlotInts, row=int, live=bool, thread=int, first_thread=int)
            fields.update(mask=wp.array1d(dtype=wp.float32), has_mask=int, clamp=int)
            fields["clamp_lims"] = wp.array2d(dtype=wp.float32)
            Row = wp.struct(type(name, (), {"__annotations__": fields, "__module__": __name__, "__qualname__": name}))

            def row(v: Row) -> int:
                return v.row

            def step(v: Row, steps: wp.array2d(dtype=wp.float32), r: int) -> Row:
                d = Slots()
                for k in range(wp.static(S)):  # (a lane's entries: `at`, -1 none)
                    if v.at[k] >= 0:
                        d[k] = steps[r, v.at[k]]
                value, taken = integrate(
                    v.var, v.value, d, v.mask, v.has_mask, v.clamp, v.clamp_lims, v.thread, v.first_thread
                )
                v.value = value
                v.taken = taken
                return v

            def taken(v: Row, steps: wp.array2d(dtype=wp.float32), r: int):
                for k in range(wp.static(S)):
                    if v.live and v.at[k] >= 0:
                        steps[r, v.at[k]] = v.taken[k]

            def store_(v: Row, into: VarArgs, p: int):
                if v.live:
                    store(into, p, v.thread, v.value)

            for f in (row, step, taken, store_):
                f.__name__ = f.__qualname__ = f"{name}_{f.__name__}"
            funcs = [wp.func(f, **_INLINE) for f in (row, step, taken, store_)]
            _KERNEL_CACHE[key] = type(name, (), dict(zip(("row", "step", "taken", "store"), funcs), Row=Row, key=key))
        return _KERNEL_CACHE[key]

    def allocate(self, ev: Any, B: int, D: int) -> None:
        """Nothing: its rows in registers."""

    def team_policy(
        self, shape: Shape, needs: Sequence[Needs], gauss_newton: bool, batch: int, limits: Limits, one_copy: bool
    ) -> TeamPolicy:
        """The CUDA team policy: the narrowest block width every term takes, copies and windows fitting shared memory.

        Args:
            shape: The variable's.
            needs: Each term's.
            gauss_newton: JᵀJ asked for (a chain's band staged).
            batch: The launch's rows (its problems' scored rows).
            limits: The device's.
            one_copy: Data moving on integrate: one copy a problem.

        Returns:
            The policy; raises ValueError (its reason) when none fits.
        """
        F, D = shape.blocks, shape.entries + shape.shared
        band = (max(n.reach for n in needs) + 1) * D - 1 if F and gauss_newton else None
        top = min(
            [shape.width or max(32, (1 << max(0, shape.entries - 1).bit_length()))] + [n.max_width for n in needs]
        )
        # the variable's lanes, widened (to `top`) for terms owning one link, contact or pair a lane (a chain's: fixed)
        need = 1 << max(0, shape.entries + len(shape.folds) - 1).bit_length()
        width = shape.width or max(need, min(top, (1 << max(0, max(n.min_width for n in needs) - 1).bit_length())))
        copies, windows, halo, limit, cap = 0, 0, 0, 0, 0 if one_copy else 1 << 16
        while width <= top:
            full = shape.threads or width  # the problem's lanes: its blocks', else the width's
            if not copies:  # the lanes the GPU wants (rule 3): in a launch block, else in windows of whole blocks
                items = max([n.items(width) for n in needs] + [0])
                # N: a term's most items, up to `cap` // T and 256 lanes an SM; a copy's footprint 256 past a warp
                n = min(items, cap // full, 256 * limits.sms // (batch * (256 if 32 < full <= 1024 else full)))
                if full <= 32:  # (shared copies: a power of 2 in a block)
                    n = 1 << max(0, min(n, 1024 // full).bit_length() - 1)
                wanted = max(full, max(1, n) * full)
                halo, windows = (max(n.reach for n in needs), F) if F else (0, 0)
                if F and wanted > limits.block:  # windows: the wanted lanes' blocks, or the SMs' a launch fills
                    fit = max(1, limits.block // width - 2 * halo)  # (the most one launch block holds)
                    blocks = max(-(-wanted // limits.block), limits.sms // batch)
                    windows = min(F, fit, -(-F // blocks))
                copies = wanted // full
            h = halo if F and windows < F else 0  # (one window: no halo)
            T = full if not F or windows == F else -(-min(F, windows + 2 * h) * width // 32) * 32  # a window's lanes
            if F or T > 32:  # (a warp's or less: a power of 2 in a block already)
                copies = max(1, min(copies, limits.block // T))
            G, NW = copies * T, -(-F // windows) if F else 1
            block = max(32, G)
            launch_blocks = -(-batch * NW * G // block)
            limit = max(
                48 * 1024, limits.shared // -(-launch_blocks // limits.sms) - 4 * T - 4096
            )  # (less static arrays')
            team = Team(width, T, G, block // width if T <= 32 else T // width, (windows or 1, h, NW))
            need = np.array([n.scratch(team) for n in needs], int).reshape(-1, 2) * team.slots
            offsets = np.concatenate([np.zeros((1, 2), int), np.cumsum(need, 0)])  # the terms', each after the last's
            staged = 0  # a chain's band rows after the terms' (each problem's own blocks, a launch block's)
            if band is not None:
                staged = 1 + -(-max(1, 32 // G) * (windows or 1) * D * (band + 1) // 4)
            scratch = (int(offsets[-1, 0]) + staged + 1, max(1, int(offsets[-1, 1])))  # (+1: `stage`'s trash)
            copies_memory = 16 * block if G > max(32, T) else 0  # (`across_copies` in a block's shared memory)
            if 16 * scratch[0] + 4 * scratch[1] + 4 * 32 * min(width, 32) + copies_memory <= limit:
                first = np.cumsum([0] + [max(1, n.items(width)) for n in needs])  # each term's items from its copy on
                places = tuple(
                    Place((int(offsets[i, 0]), int(offsets[i, 1])), int(first[i]) % copies) for i in range(len(needs))
                )
                order, stride = np.asarray(shape.order, np.int32), shape.threads or T
                if NW > 1:  # windows: a window's lanes from its first block's, `stride` past the last's
                    slots = len(order) // stride
                    stride = max(stride, max(0, (NW - 1) * windows - h) * width + T)
                    order = np.pad(
                        order.reshape(slots, -1), ((0, 0), (0, stride - len(order) // slots)), constant_values=-1
                    )
                return TeamPolicy(shape, team, block, band, 4 * int(offsets[-1, 0]), scratch, places,
                            tuple(int(i) for i in order.ravel()), stride)  # fmt: skip
            if copies > 1:  # past the memory: fewer copies, then fewer blocks a window (rule 5), then wider blocks
                copies //= 2
            elif F and windows > 1:
                windows //= 2
            else:
                width, copies = width * 2, 0
        raise ValueError(f"not every term has device functions (in up to {limit // 1024} KiB of shared memory)")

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
        """The fused problem at its team policy, each term built once; raises ValueError (`no`) if none fits."""
        needs = [t.get_needs(state, entries, state.term_max_width) for t in terms]
        # shared memory (rule 5): the device's opt-in maximum, shared by the blocks an SM runs (48 KiB at least)
        most = getattr(ev.device, "max_shared_memory_per_block", None)  # (Warp 1.10: its runtime's query)
        most = most or wp._src.context.runtime.core.wp_cuda_get_max_shared_memory(ev.device.context)
        try:
            limits = Limits(most, ev.device.sm_count, ev._most_block)
            p = self.team_policy(
                shape,
                needs,
                ev._accumulate == "gauss_newton",
                var.batch_size * ev._scored,
                limits,
                one_copy=bool(moving),
            )
        except ValueError as e:
            return no(str(e))
        team = p.team
        term_layout = replace(
            entries,
            width=team.width,
            accumulate=ev._accumulate,
            # what the state function returns: the terms type `k` with it (Warp 1.9-1.14: `Any` the tiles)
            thread_type=state.precompute_func(evaluate_jacobians=True)[0].func.__annotations__["return"],
            var_values=var,
            threads=team.threads,  # a copy's threads: a window's (rule 3)
            problem_threads=team.size,  # its copies' (rule 3)
            per_block=team.slots,  # (a composite's children's offsets)
            window=team.window,
            band=p.band,
            band_at=p.band_at,
            shared_sizes=p.scratch,  # views of the kernel's tiles (Warp 1.9-1.14 pass tile arguments by value)
        )
        funcs, fused = [], []  # each term built once, at its place
        for t, place in zip(terms, p.places):
            at = replace(term_layout, shared_offset=place.scratch, copy_offset=place.first_copy)
            jacobian, cost = ev._get_term_funcs(t, state, at)
            if jacobian is None or cost is None:
                return no(f"not every term has device functions ({type(t).__name__} has none at its team policy)")
            if jacobian:  # (a term without rows: none)
                funcs.append((jacobian[1]._cls, jacobian[0], cost[0]))
                fused.append((t, at))  # the term and its layout, to rebuild its args
        if not funcs:
            return no("not every term has device functions (no term has rows)")
        ev._policy = p
        ev._width, ev._problem_threads, ev._block, ev._window = team.threads, team.size, p.block, team.window
        # one window on one block: an iteration in one kernel; else the optimizer's launches, its terms in one
        ev._step_launches = team.window[2] > 1 or bool(moving)  # (moving data: its optimizer's)
        load, store, precompute = state.load_func(), state.store_func(), state.precompute_func()  # (at its width)
        ev._load, ev._store, ev._precompute = load[0], store[0], precompute[0]
        ev._state, _ = state.precompute_func(evaluate_jacobians=True)  # the terms' thread state
        ev._var_keys = (ev._load.key, ev._store.key, ev._precompute.key, ev._state.key)
        ev._gradient, ev._hessian = ev._get_rows_funcs(term_layout)  # the terms' Jᵀr and JᵀJ rows
        ev._term_funcs = ev._get_entry_sums_funcs(ev._get_chained_terms(funcs, term_layout), term_layout)
        ev._fused_terms = (term_layout, funcs, fused)  # to build their args for each variables' data
        ev._term_args: Dict[tuple, Any] = {}  # each live data's, so a capture finds what warm-up built
        ev._launches: Dict[tuple, Any] = {}
        ev._cost_launches: Dict[tuple, Any] = {}  # (`_compute_fused_cost_and_gradient`'s recorded launches)
        ev._cost_kernels: Dict[bool, Any] = {}
        shapes = {"f1": 1, "f2": (1, 1), "lims": (1, 2)}  # (lims read only when clamping)
        ev._dummy = {k: wp.zeros(n, dtype=wp.float32, device=ev.device) for k, n in shapes.items()}
        ev._dummy_slots = wp.zeros(1, dtype=wp.int32, device=ev.device)
        ev._dummy_count = wp.zeros((1, 1), dtype=wp.int32, device=ev.device)  # (no score's counts)
        ev._jtj_slots = (ev._dummy_slots, 0)  # (JᵀJ's ELL slots: a CG's)
        ev._order = wp.array(
            np.asarray(p.order, np.int32), device=ev.device
        )  # the variable's entry of each fused entry
        return p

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
        """The terms' cost (and gradient, JᵀJ) in one kernel, a minimizer's `Around` before and after them."""
        grad, hess = gradient is not None, hessian is not None
        p = ev._policy
        state_var = var.fused_var()
        _, args = (around.source if around is not None and around.source is not None else state_var).precompute_func()
        P, AROUND = around.rows if around is not None else 0, around is not None  # (P 0: the rows are var's problems)
        ELL = hessian is not None and hessian.ndim == 2  # JᵀJ's storage: ELL slots, else dense rows
        moves = (*around.key, P, self.integrate(ev, state_var)[0].key) if AROUND else ()  # (its rows, its step's cap)
        kernel = ev._cost_kernels.get((grad, hess, zero, ELL, moves))
        if kernel is None:
            if hess and ev._accumulate != "gauss_newton":
                raise ValueError(f"the fused terms add no JᵀJ (accumulate={ev._accumulate!r}, not 'gauss_newton')")
            threads, (CostArgs, jacobian_terms, residual_terms) = ev._width, ev._term_funcs
            key = ev._kernel_key("cost", grad, hess, *(("set",) * zero), *(("ell",) if ELL else ()))
            key += moves
            before = after = None  # (the minimizer's hooks on the evaluator's `entries`)
            AroundArgs = Row = int
            if AROUND:
                x = self.entries(ev, state_var, args._cls)
                before, after = around.hooks(x)
                for f, n in ((before, "before"), (after, "after")):
                    f.__name__ = f.__qualname__ = f"_fused_around_{zlib.crc32(repr(key).encode()):x}_{n}"
                before, after, AroundArgs = wp.func(before, **_INLINE), wp.func(after, **_INLINE), around.args._cls
                Row = x.Row
            D, slots, PR = p.tangent_dim, -(-p.tangent_dim // p.stride), max(1, P)  # a thread's entries; its rows
            SlotInts = wp.types.vector(length=slots, dtype=wp.int32)
            shared_vec4_size, shared_int_size = p.scratch[:2]
            G, block, STRIDE = p.team.size, ev._block, p.stride  # its copies' threads
            (FB, H, NW), W, F = ev._window, p.team.width, p.shape.blocks  # its windows
            problems_per_warp, Sums = max(1, 32 // G), FusedCost.get_sums(p.shape.entries)
            load, precompute, state, compute_gradient = ev._load, ev._precompute, ev._state, ev._gradient
            GROUPS = ev._score_groups  # each score's: each valid problem counted once, in groups of its own
            key += ("count", GROUPS) if GROUPS else ()
            GV, S = vector_constant(GROUPS), len(GROUPS)  # (constants: its unrolled loop's divisions and bits)
            hessian_rows, BAND = ev._hessian, p.band is not None  # a chain's JᵀJ: past a block, in its band
            band: Any = None  # (Warp 1.10 reads every closure cell, the unused ones too)

            def jtj_put(
                hessian: wp.array2d(dtype=wp.float32),
                b: int,
                r: int,
                o: int,
                v: float,
                mask: wp.array1d(dtype=wp.float32),
                has_mask: int,
                dense_dim: int,
                ell_slots: wp.array1d(dtype=wp.int32),
                slot_band: int,
                twice: int,
            ):
                # JᵀJ's (r, o), frozen rows and columns out, in its storage: set, or (`twice`: a band's) added both ways
                if has_mask != 0:
                    v = v * mask[r] * mask[o]
                ro, orr = r * dense_dim + o, o * dense_dim + r
                if wp.static(ELL):
                    ro = ell_slots[r * (2 * slot_band + 1) + o - r + slot_band]
                    orr = ell_slots[o * (2 * slot_band + 1) + r - o + slot_band]
                if twice != 0:
                    if ro >= 0:  # (added: a chain's copies each their share)
                        wp.atomic_add(hessian, b, ro, v)
                    if orr >= 0 and orr != ro:
                        wp.atomic_add(hessian, b, orr, v)
                elif ro >= 0:
                    hessian[b, ro] = v

            jtj_put.__name__ = jtj_put.__qualname__ = f"_fused_jtj_put_{int(ELL)}"
            jtj_put = wp.func(jtj_put, **_INLINE)
            DS, BW, SL = 0, 0, 1
            if BAND:
                band = FusedCost.get_band_func(ev._fused_terms[0])  # (its term layout)
                DS, BW = p.shape.entries + p.shape.shared, p.band
                SL = -(-DS // W)

            def cost(
                var: args._cls,
                terms: CostArgs,
                mask: wp.array1d(dtype=wp.float32),
                has_mask: int,
                order: wp.array1d(dtype=wp.int32),
                around: AroundArgs,  # (the minimizer's, before and after the terms; its `AROUND_FIELDS` ours)
                costs: wp.array1d(dtype=wp.float32),
                gradient: wp.array2d(dtype=wp.float32),
                hessian: wp.array2d(dtype=wp.float32),  # dense (row * dense_dim + column), or ELL (`slots`)
                columns: int,  # JᵀJ's columns a row writes: the band's, or every entry's (loops, not unrolled)
                dense_dim: int,
                ell_slots: wp.array1d(dtype=wp.int32),  # ELL: (row, column - row + slot_band)'s entry, -1 none
                slot_band: int,  # 0: dense
                batch_size: int,
                valid_count: wp.array2d(dtype=wp.int32),  # each score's valid problems a group (a row a score)
            ):
                warp_index, thread_in_warp = wp.tid()  # pyright: ignore[reportAssignmentType]
                local = thread_in_warp % threads
                row = warp_index * wp.static(max(32, G)) + thread_in_warp  # (the launch's rows, a block's several)
                first_local = (row - local) % wp.static(block)  # its copy's first thread, in its block
                window = warp_index % NW  # its window: blocks from w F_b - h, those from w F_b its own
                b = (warp_index // NW) * problems_per_warp + thread_in_warp // G
                f0 = wp.max(0, window * FB - H)
                thread, first_thread = f0 * W + local, first_local - f0 * W  # (as the problem's: its blocks' threads)
                own = thread // W >= window * FB and thread // W < wp.min(window * FB + FB, F)
                real = b < batch_size  # (before the clamp: a padding team's row writes nothing)
                ours = real and (own or wp.static(F == 0))  # (every copy its band's share: rule 4)
                live = ours
                if wp.static(G > threads):  # (copies: the first copy's adds)
                    live = live and thread_in_warp % G < threads
                b = wp.min(b, batch_size - 1)
                value, at = load(var, b // PR, thread), SlotInts()  # (row b's problem's)
                for k in range(wp.static(slots)):  # each slot's entry of the variable, -1 none
                    at[k] = wp.where(k * STRIDE + thread < D, order[wp.min(k * STRIDE + thread, D - 1)], -1)
                if wp.static(AROUND):  # row b's variable, the minimizer's before the terms
                    v = Row()
                    v.var = var
                    v.value = value
                    v.at = at
                    v.row = b
                    v.live = live
                    v.thread = thread
                    v.first_thread = first_thread
                    v.mask = mask
                    v.has_mask = has_mask
                    v.clamp = around.clamp
                    v.clamp_lims = around.clamp_lims
                    v = before(around, v)
                    value = v.value
                shared_vec4 = wp.tile_zeros(shape=(shared_vec4_size,), dtype=wp.vec4, storage="shared")
                shared_int = wp.tile_zeros(shape=(shared_int_size,), dtype=wp.int32, storage="shared")
                pre = precompute(var, thread, first_thread, value)
                thread_state = state(var, b // PR, batch_size // PR, thread, first_thread, mask, has_mask, value, pre)
                if wp.static(NW > 1):  # (a halo block: its rows not added here)
                    thread_state.own = wp.where(own, 1, 0)
                f, lane, copy = thread // W, local % W, (thread_in_warp % G) // threads  # (a band: block, lane, copy)
                own_first = window * FB - f0  # the window's first own block, of its blocks
                row_at = ((first_local // G) * FB + local // W - own_first) * DS + lane  # (its problem's, copies alike)
                if wp.static(
                    hess and BAND
                ):  # this thread's band rows zeroed (its first copy) before the terms add theirs
                    if local == 0:
                        band(1, 0, float(own_first), shared_vec4)
                    for k in range(wp.static(SL)):
                        if k * W + lane < DS and own:
                            for c in range(copy, columns, wp.static(G // threads)):  # (its copy's columns)
                                band(1, 4 + (row_at + k * W) * (BW + 1) + c, 0.0, shared_vec4)
                    group_sync(G)
                sums = Sums()
                if wp.static(grad or hess):  # (JᵀJ alone: the rows' derivatives too)
                    sums = jacobian_terms(terms, thread_state, Sums(), shared_vec4, shared_int)
                else:
                    sums = residual_terms(terms, thread_state, Sums(), shared_vec4, shared_int)
                group_sync(G)  # (every lane done with the terms' scratch before anything else touches shared memory)
                rr = sums.rr
                if wp.static(NW > 1):  # a window's own blocks, its problem's shared rows on the first
                    rr = wp.where(own, rr, 0.0) + wp.where(window == 0 and local == 0, sums.rr_shared, 0.0)
                total = 0.5 * (group_sum(rr, threads) + wp.where(wp.static(NW > 1), 0.0, sums.rr_shared))
                if local == 0 and real and thread_in_warp % G < threads:
                    if wp.static(NW > 1):  # (zeroed before)
                        wp.atomic_add(costs, b, total)
                    elif wp.static(zero):
                        costs[b] = total
                    else:
                        costs[b] = costs[b] + total
                    if wp.static(len(GROUPS) > 0):  # a problem valid for a score (none of its rows past a bound)
                        for j in range(wp.static(len(GROUPS))):  # (its own groups and bit: the last score's lowest)
                            if ours and (sums.valid >> (S - 1 - j)) & 1 != 0 and b // GV[j] < valid_count.shape[1]:
                                wp.atomic_add(valid_count, j, b // GV[j], 1)
                if wp.static(AROUND):  # (every copy read its own before the sums met)
                    after(around, v)
                if wp.static(grad):
                    g = compute_gradient(sums, thread, first_thread)
                    for k in range(wp.static(slots)):  # fused entry k * threads + thread: the variable's at[k]
                        if live and at[k] >= 0:
                            m = float(1.0)
                            if has_mask != 0:
                                m = mask[at[k]]
                            gradient[b, at[k]] = gradient[b, at[k]] + g[k] * m
                if wp.static(hess):  # this thread's rows of JᵀJ (a band: its lower band, and its transpose)
                    A = hessian_rows(sums, thread, first_thread)
                    if wp.static(BAND):
                        group_sync(G)  # every term's band adds done (every copy's)
                        for k in range(wp.static(SL)):
                            if k * W + lane < DS and f < F and ours:
                                i = f * DS + k * W + lane  # its row of JᵀJ
                                r = int(order[k * STRIDE + thread])
                                for c in range(copy, columns, wp.static(G // threads)):  # its copy's of its lower band
                                    j = i - BW + c
                                    if j >= 0:
                                        v = band(0, 4 + (row_at + k * W) * (BW + 1) + c, 0.0, shared_vec4)
                                        if j >= f * DS:
                                            v += A[k, j - f * DS]
                                        o = int(order[((j % DS) // W) * STRIDE + (j // DS) * W + (j % DS) % W])
                                        jtj_put(hessian, b, r, o, v, mask, has_mask, dense_dim, ell_slots, slot_band, 1)
                    else:
                        for k in range(wp.static(slots)):
                            if live and at[k] >= 0:
                                for c in range(columns):
                                    if order[c] >= 0:
                                        r, o, v = int(at[k]), int(order[c]), A[k, c]  # (values: slots unroll)
                                        jtj_put(hessian, b, r, o, v, mask, has_mask, dense_dim, ell_slots, slot_band, 0)

            kernel = ev._cost_kernels[(grad, hess, zero, ELL, moves)] = ev._build_fused_kernel(key, cost)
        mask, B, terms = ev._active_dof_mask, var.batch_size * max(1, P), ev._get_term_args(var)
        if ev._window[2] > 1 and zero:  # (windows add their costs)
            costs.zero_()
        inputs = [args, terms, mask if mask is not None else ev._dummy["f1"], int(mask is not None), ev._order]
        held = ()
        if AROUND:  # the variable's step limits (its trials' steps clamp) in the minimizer's args' `AROUND_FIELDS`
            limits = state_var.clamp_limits(fused=True)
            lims = limits[1] if limits is not None else ev._dummy["lims"]
            if around.args.clamp_lims is not lims:
                around.args.clamp, around.args.clamp_lims = int(limits is not None), lims
            held = (around.key, *around.held, lims.ptr, lims.shape)
        inputs += [around.args if AROUND else 0]
        dense = hessian is not None and hessian.ndim == 3
        outputs = [costs, gradient if gradient is not None else ev._dummy["f2"]]
        outputs += [hessian.reshape((hessian.shape[0], -1)) if hessian is not None else ev._dummy["f2"]]
        outputs += [p.band + 1 if p.band is not None else p.tangent_dim]
        outputs += [hessian.shape[-1] if dense else 0, *(ev._jtj_slots if ELL else (ev._dummy_slots, 0))]
        outputs += [B, ev.valid_count if ev._score_groups else ev._dummy_count]
        # a recorded launch replays while its arrays and values are unchanged (as `_launch`'s)
        key = (grad, hess, P, zero, id(args), id(terms), *held)
        key += tuple((a.ptr, a.shape, a.strides) if isinstance(a, wp.array) else a for a in inputs[2:-1] + outputs)
        cmd = ev._cost_launches.get(key, (None,))[0]
        if cmd is None:
            if len(ev._cost_launches) > 64:  # callers that hand over new arrays every call
                ev._cost_launches.clear()
            G = ev._problem_threads
            dim = [-(-B // max(1, 32 // G)) * ev._window[2], max(32, G)]
            kw = {"block_dim": ev._block}
            cmd = wp.launch(kernel, dim, inputs, outputs, device=ev.device, record_cmd=True, **kw)
            ev._cost_launches[key] = (cmd, args, terms, around)  # (the structs kept alive: their ids key the launch)
        cmd.launch()
