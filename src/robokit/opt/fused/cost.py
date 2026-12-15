# pyright: reportArgumentType=false, reportOptionalSubscript=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalOperand=false
# pyright: reportRedeclaration=false
"""Fused terms' building blocks: their layout, sums, device functions and the primitives they call."""

import inspect
import zlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Tuple

import warp as wp

from robokit.opt.fused.team import Needs, Team
from robokit.opt.optimizer import ResidualCost
from robokit.utils.warp_utils import (
    Native,
    block_shuffle,
    group_copy,
    group_shuffle,
    vector_constant,
    warp_shuffle,
    wp_vec6,
    wp_vec21,
)


if TYPE_CHECKING:
    from robokit.opt.fused._evaluator import FusedBackend


_KERNEL_CACHE: Dict[
    tuple, Any
] = {}  # the terms' sums and functions, the kernels and args structs, by what they're built from
_INLINE = {"inline": True} if "inline" in inspect.signature(wp.func).parameters else {}  # (Warp 1.19+)


Accumulate = Literal["cost", "gradient", "gauss_newton"]  # what the terms add up: ‖r‖², then Jᵀr, then JᵀJ too
RES = -1  # `add_quadratic`'s residual row and column: N = [J r]ᵀ[J r]'s last (N[RES, RES] = ‖r‖², N[i, RES] = Jᵀr)
HERE = -2  # `add_quadratic`'s row: this lane's own entry (CUDA's lane row)


def lanes(mask: int) -> int:
    """A lane mask (bits) as `add`'s `cols`, an int32: lanes 0-30 its bits, every later lane its sign bit.

    Example:
        >>> lanes(0b101), lanes(-1), lanes(1 << 40)
        (5, -1, -2147483648)
    """
    return (mask & 0x7FFFFFFF) - (1 << 31 if mask >> 31 else 0)


@wp.func
def _has_lane(cols: int, j: int) -> bool:
    """Whether lane mask `cols` (`lanes`) holds lane `j`."""
    if j < 31:
        return (cols >> j) & 1 != 0
    return cols < 0


@wp.func
def _lane_bit(j: int) -> int:
    """Lane `j`'s bit in a lane mask (`lanes`)."""
    if j < 31:
        return 1 << j
    return -2147483647 - 1


def bound(bounds: Tuple[float, ...]) -> Any:
    """``bound(r, row) -> float``: a score's logical row `row` as 1 past its bound, else 0 (no `bounds`: `r`)."""
    key = ("bound", bounds)
    if key not in _KERNEL_CACHE:
        B, L = vector_constant(bounds, wp.float32), len(bounds)

        def bounded(r: float, row: int) -> float:
            if wp.static(L == 0):  # (no bounds: the row itself)
                return r
            b = B[0]
            for j in range(1, wp.static(max(L, 1))):  # row % L's, constants (no indexed load)
                b = wp.where(row % L == j, B[j], b)
            return wp.where(wp.abs(r) <= b, 0.0, 1.0)  # (NaN: past it)

        bounded.__name__ = bounded.__qualname__ = f"_fused_bound_{zlib.crc32(repr(key).encode()):x}"
        _KERNEL_CACHE[key] = wp.func(bounded, **_INLINE)
    return _KERNEL_CACHE[key]


class FusionError(ValueError):
    """A problem that can't fuse: a term, variable or optimizer without device functions there."""


@wp.struct
class Item:
    """A kept item (`item_rows`'): its index and its two vec4s, what its `least` keys read."""

    i: int
    a: wp.vec4
    b: wp.vec4


@wp.struct
class Entry:
    """A variable entry (`own`'s): its index in its frame, its frame, and the share of the term's items it adds."""

    index: int  # its index in its frame: a joint, then the shared six
    frame: int  # its frame (a chain's block; 0: none)
    on: int  # 1: its rows are added here; 0: none (past the entries or frames, a window's halo frame, or no share)
    part: int  # its rows' share: the term's copy adding them (`own(parts)`'s: its items part, part + parts, ...)
    parts: int


# Jᵀr adds each row with one rounding, as the unfused tile matmul does (Warp builds without FMA contraction)
@wp.func_native("return fmaf(a, b, c);")
def _fma(a: float, b: float, c: float) -> float: ...


@dataclass
class FusedLayout:
    """What a term's device functions are built for: the variable's entries on threads, its sums and shared memory."""

    num_entries: int  # the variable's entries, a thread each
    shared_dim: int = 0  # the entries every thread shares: 0 or 6
    fold_into: Tuple[
        int, ...
    ] = ()  # each extra thread's entry, its Jacobian column folded into it (threads after the entries')
    blocks: int = 0  # a chain's blocks (0: one block)
    width: int = 0  # a block's lanes W (one element's: a power of 2 holding its entries); 0: one lane holds all
    threads: int = 0  # a copy's lanes T: a window's blocks' (one block: its width)
    problem_threads: int = 0  # a problem's threads G: N copies of its T threads
    window: Tuple[int, int, int] = (1, 0, 1)  # a window's own blocks, its halo blocks on each side and the windows
    per_block: int = 0  # the W-thread groups a block holds (the terms' shared-memory slots)
    band: Optional[int] = None  # a chain's staged JᵀJ half-bandwidth (None: no band)
    band_at: int = 0  # the band's first float among the shared vec4s
    accumulate: Accumulate = (
        "gauss_newton"  # what the functions add: "cost" ‖r‖², "gradient" also -Jᵀr, "gauss_newton" also JᵀJ
    )
    thread_type: Any = None  # the variable's `Fused` type, the functions' `x` (`k`)
    shared_sizes: Tuple[int, int] = (1, 1)  # the shared vec4s and ints every term's share
    shared_offset: Tuple[int, int] = (0, 0)  # this term's first shared vec4 and int
    copy_offset: int = 0  # this term's first copy: its own rows' (`add`'s), its items' from it on
    var_values: Any = None  # the variables (the zero-tangent ones: data a term may read)
    bounds: Tuple[float, ...] = ()  # a score's: logical row i past `bounds[i % len]` adds 1, within it 0 (`add`'s)
    backend: Optional["FusedBackend"] = None  # where it runs (`FusedBackend.of`'s): its sums, `add` and lanes

    @property
    def columns(self) -> int:
        """A derivative's columns (`link_pose`'s): its backend's `columns`."""
        return self.backend.columns(self)

    @property
    def Points(self) -> Any:
        """`link_points`' sums: its backend's `points`."""
        return self.backend.points(self)

    @property
    def Sums(self) -> Any:
        """The `@wp.struct` a lane adds its share of ‖r‖², -Jᵀr and JᵀJ into: its backend's `sums`."""
        return self.backend.sums(self)

    @property
    def shared_vec4(self) -> Any:
        """The type of the block's shared vec4s (`shared_sizes[0]` of them; a view of the kernel's tile)."""
        key = ("shared", wp.vec4, self.shared_sizes[0])  # (one type a size: the functions' and kernels' alike)
        if key not in _KERNEL_CACHE:
            _KERNEL_CACHE[key] = wp.tile(dtype=wp.vec4, shape=(key[2],), storage="shared", owner=False)
        return _KERNEL_CACHE[key]

    @property
    def shared_int(self) -> Any:
        """The type of the block's shared ints (`shared_sizes[1]` of them; a view of the kernel's tile)."""
        key = ("shared", wp.int32, self.shared_sizes[1])
        if key not in _KERNEL_CACHE:
            _KERNEL_CACHE[key] = wp.tile(dtype=wp.int32, shape=(key[2],), storage="shared", owner=False)
        return _KERNEL_CACHE[key]

    @property
    def team(self) -> Tuple[int, int, int, int, int]:
        """`(G, T, W, N, OFF)`: the team ops' widths (a problem's lanes, a copy's, a block's), copies and first copy."""
        G, T, N, OFF = FusedCost._get_stride(self)
        return G, T, self.width or 1, N, OFF

    @property
    def owned(self) -> int:
        """The entries a lane adds rows of alone (`own`): its backend's `owned`."""
        return self.backend.owned(self)

    def own(self, parts: int = 1) -> Any:
        """``own(x, j) -> (e, q)``: this lane's j-th entry (j < `owned`), an `Entry`, and its value (`add`'s).

        Args:
            parts: Its rows' shares, each once a problem: share ``e.part`` of ``e.parts`` (up to `parts`) here.
        """
        return self.backend.own(self, parts)

    def add(self, columns: Optional[Tuple[int, ...]] = None) -> Any:
        """``add(s, x, r, dr[, cols[, row] | e]) -> s``: `r`, `dr` into s; `columns`: `dr`'s only entries (`bound`)."""
        return self.backend.add(self, columns)

    def total(self) -> Any:
        """``total(s, k) -> float``: the problem's ‖r‖² from this thread's sums: its backend's `total`."""
        return self.backend.total(self)

    def item_rows(
        self,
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
        """``rows(p, k, s, shared_vec4, shared_int) -> s``: item i's row where `scan` keeps it: its backend's.

        Args:
            setup: ``setup(p, k) -> ctx``, once a problem.
            scan: ``scan(p, k, ctx, i, v) -> (keep, a, b)``: item i (i < `n`) kept, its two vec4s (None: all, zeros).
            row: ``row(p, k, i, a, b, v[, j]) -> (r, J)``: a kept item's row (`j`: its `least` winner's index).
            n: The items (none: no rows).
            Args: The term's `@wp.struct`.
            static: The term's `fused_static` (what its functions are built from: a build each).
            most: At most the first `most` kept items, in order (0: every one; `per_block`: a block's).
            stage: ``(value, m[, reach])``: ``value(p, k, ctx, j)``, j < m, a problem's; block d's v[(d + reach) m + j].
            least: ``(key, m)``: an item's least pick (no `per_block`), ``key(p, k, i, a, b, v, j) -> (key, index)``.
            columns: The only entries the rows' `J` moves (`add`'s; `per_block` rows drop the others').
            local: `scan` reads no other lane's values (no kinematics): a lane without an item skips it.
            partial: `scan`'s keep an int: 1 its row, 2 its row's derivative alone (its residual not counted), 0 none.
            root_sum_square: A problem's kept rows as one: r = sqrt(Σ r_i²), J = Σ r_i J_i / r (JᵀJ's alone differs).
            per_block: On a chain, a problem is a block: its items, staged values and rows (`J` a `columns` vector).
            rows_per_item: Item i's first logical row (a score's bound) is i * `rows_per_item` (a vec3 `r`: three).
        """
        if scan is None and (most or least is not None):
            raise ValueError("item_rows: `most` and `least` pick among scanned items (give a `scan`)")
        if per_block and least is not None:
            raise ValueError("item_rows: `least` takes no `per_block` (a chain's rows pick no least)")
        if (partial or root_sum_square) and (scan is None or most or least is not None or partial == root_sum_square):
            raise ValueError(
                "item_rows: `partial` or `root_sum_square` (not both) takes a `scan`, no `most` or `least`"
            )
        if n == 0:  # no items: no rows (nothing staged, scanned or added; item n - 1 is none to read)

            def no_rows(p: Args, k: Any, s: self.Sums) -> self.Sums:
                return s

            return fused_func(self, "no_item_rows")(no_rows)
        return self.backend.item_rows(
            self, setup, scan, row, n, Args, static, most, stage, least, columns, local, partial, root_sum_square,
            per_block, rows_per_item,
        )  # fmt: skip

    def stage(self, value: Any, n: int, Args: Any, static: tuple, width: int = 1) -> Tuple[Any, Any]:
        """``(stage, get)``: ``stage(p, k, ctx, shared_vec4)`` stages ``value(p, k, ctx, i)`` for i < `n`.

        Args:
            value: ``value(p, k, ctx, i)``: item i's values (math only).
            n: The items.
            Args: The term's `@wp.struct`.
            static: The term's `fused_static` (a build each).
            width: The vec4s an item's `value` returns (above 1: a `width` x 4 matrix, read as values i * width + r).

        Returns:
            stage: Each value written once a problem, synced (`shared_memory(n, 0)`).
            get: ``get(p, k, ctx, shared_vec4, i) -> vec4``: value i on any lane.
        """
        return self.backend.stage(self, value, n, Args, static, width=width)

    def least_rows(
        self,
        setup: Any,
        scan: Any,
        row: Any,
        n: int,
        K: int,
        Args: Any,
        static: tuple,
        stage: Optional[Tuple[Any, int]] = None,
    ) -> Any:
        """``rows(p, k, s, shared_vec4, shared_int) -> s``: rows for the `K` least `scan` keys, a block's.

        Args:
            setup: ``setup(p, k) -> ctx``, once a problem.
            scan: ``scan(p, k, ctx, i[, v]) -> (key, index)``: item i's key (ties by index, distinct across items).
            row: ``row(p, k, ctx, index[, v]) -> (r, J, row)``: a picked index's row and its logical row (a score's).
            n: The items (none: no rows).
            K: The rows (keys of 1e9 and above: none).
            Args: The term's `@wp.struct`.
            static: The term's `fused_static` (a build each).
            stage: ``(value, m)``: ``value(p, k, ctx, j) -> vec4`` for j < m, once a block; `scan`, `row` read v[j].
        """
        if n == 0:  # no items: `item_rows`' no rows
            return self.item_rows(setup, scan, row, 0, Args, static)
        return self.backend.least_rows(self, setup, scan, row, n, K, Args, static, stage)

    def item_rows_memory(
        self, n: int, most: int = 0, staged: int = 0, every: bool = False, reach: int = 0, per_block: bool = False
    ) -> Tuple[int, int]:
        """`item_rows`' shared memory: `staged` values, `n` items' kept rows (a chunk or `most`; none `every`).

        Args:
            n: The items.
            most: `item_rows`' `most`.
            staged: The values staged.
            every: Every item a row (no `scan`).
            reach: `per_block`: the neighbor blocks a block reads on each side (their values past the slots).
            per_block: `item_rows`' `per_block`: a block's values, its rows in registers.
        """
        if per_block:
            return self.shared_memory(staged, 0)[0] + -(-2 * reach * staged // max(1, self.per_block)), 0
        rows = 0 if every else (most or self.backend.item_chunk(self, n)) + 1
        return self.shared_memory(staged + 2 * rows, rows)

    def add_quadratic(self) -> Any:
        """``add_quadratic(s, x, ...) -> s``: N[i, j] += v, N = [J r]ᵀ[J r] (the backend's), by its arguments.

        Returns:
            indices: ``(s, x, i, j, v)``, i `HERE` (this lane's entry), a shared entry or `RES`; j an entry or `RES`.
            cost: ``(s, x, e, v)``, ‖r‖² += v, e's share (`own`'s).
            entry: ``(s, x, e, RES, v)``, -Jᵀr += v on `own`'s entry e (its mask applied), where e is on.
            pair: ``(s, x, e, f, v, shared_vec4)``, N[e, f] += v, `Entry`s of any frames, masked (every lane: e's row).
            element: ``(s, x, e, g, h)``, `own`'s e: N[e+m, RES] += g[m], N[e+m, e+n] += h[m, n] (m, n < 4), masked.
        """
        return self.backend.add_quadratic(self)

    @property
    def key(self) -> tuple:
        """What a function built for it depends on: every field (its variable and backend by name)."""
        data = ("var_values", "backend", "thread_type")
        return (self.backend.name, self.thread_type.key, *(v for k, v in vars(self).items() if k not in data))

    def shared_memory(self, n4: int, ni: int) -> Tuple[int, int]:
        """`get_shared_memory` for `n4` vec4s and `ni` ints a problem (`slot`'s): a W-thread group's share."""
        T = self.threads or self.width
        N = (self.problem_threads or T) // T if 0 < T <= 32 else 1  # (a problem's copies share its slot)
        return -(-n4 // N), -(-ni // N)


def fused_func(layout: FusedLayout, *key: Any, item: bool = False) -> Callable[[Callable], Any]:
    """``@fused_func(layout, *key)``: ``f(args, x, sums) -> sums`` as a term's fused `wp.func`, typed by its hints.

    Args:
        layout: The layout it is built for: `x` a ``layout.thread_type``, `sums` and the return ``layout.Sums``.
        key: What else the function is built from (its closure's values), so each build is made and named once.
        item: ``f(args, x, sums, i, ...)``, item i's rows: inlined on CUDA (i a constant), a call on the CPU.

    Returns:
        A decorator; `args` is the term's `@wp.struct`, and `f` reading shared memory takes `shared_vec4`, `shared_int`.
    """

    def build(f: Callable) -> Any:
        params, hints = f.__code__.co_varnames[: f.__code__.co_argcount], f.__annotations__  # (its arguments)
        if not all(name in hints for name in (*params, "return")):
            raise TypeError(f"{f.__qualname__}: every argument and the return need a type hint")
        Args, Var = hints[params[0]], layout.thread_type  # (`x`: its variable's lane type on its backend)
        full = (key, Args.key, layout.key, item, FusedCost._get_stride(layout))  # (its `add`'s bounds too)
        if (full, Args) in _KERNEL_CACHE:  # (Args itself: a reloaded module's is another type)
            return _KERNEL_CACHE[full, Args]
        f.__annotations__[params[1]] = Var
        name = f"_fused_{f.__name__}_{zlib.crc32(repr(full).encode()):x}"
        f.__name__ = f.__qualname__ = name + ("_term" if len(params) == 3 else "")
        inline = layout.backend.inline(item)
        func = wp.func(f, **inline)
        if len(params) == 3:  # (the optimizer's signature: the shared memory too)
            task, Sums, SharedVec4, SharedInt = func, layout.Sums, layout.shared_vec4, layout.shared_int

            def func_(p: Args, k: Var, s: Sums, shared_vec4: SharedVec4, shared_int: SharedInt) -> Sums:
                return task(p, k, s)

            func_.__name__ = func_.__qualname__ = name
            func = wp.func(func_, **inline)
        _KERNEL_CACHE[full, Args] = func
        return func

    return build


@wp.func
def entry(x: Any, i: int):
    """Entry `i`'s value and derivative along this thread's entry (1 on thread `i`, else 0); `x` a Var's `Fused`."""
    v = x.q
    if x.wide != 0:
        v = block_shuffle(x.q, x.first_thread + i)
    else:
        v = warp_shuffle(x.q, x.first_thread + i)
    return v, wp.where(x.thread == i, x.mask, 0.0)


class FusedCost(ResidualCost):
    """A device-run residual term: its functions, the sums they add, its shared memory at ``layout.shared_offset``."""

    max_width: Optional[int] = (
        None  # lanes its functions' collectives may span (None: its variable's, `Shape.max_width`)
    )
    row_bounds: bool = False  # its rows reach a score's bounds by their unfused logical rows (no raw `add_quadratic`)

    def get_min_width(self, state: Any) -> int:
        """The lanes a block needs: its functions own one link, contact or pair a lane (1: any)."""
        return 1

    def get_needs(self, state: Any, entries: "FusedLayout", max_width: int) -> Needs:
        """What it needs of a team policy (`team_policy`) before any build: items, scratch, reach, widths."""

        def scratch(team: Team) -> Tuple[int, int]:
            at = replace(
                entries, width=team.width, threads=team.threads, problem_threads=team.size, per_block=team.slots
            )
            return self.get_shared_memory(state, replace(at, window=team.window))

        def items(width: int) -> int:
            return self.get_item_count(state, width)

        return Needs(items, scratch, self.get_reach(entries), self.get_min_width(state), self.max_width or max_width)

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items at `width` threads W: a hint for the copies a problem runs on (`_get_stride`); 0: none."""
        return 0

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Shared memory at `layout`: (vec4s, ints) a W-thread group, before its functions are built; (0, 0): none."""
        return 0, 0

    def fused_args(self, state: Any, layout: FusedLayout) -> Any:
        """Its function's `@wp.struct` args at `layout` (its arrays and scalars); None: none here; (): no rows."""
        return None

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """What its device function specializes on besides `layout` (a mask, a mode): hashable values."""
        return ()

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        """``f(args, k, sums) -> sums``: its rows' device function, typed by its hints (built once a layout)."""
        raise NotImplementedError(f"{type(self).__name__} has no device functions")

    def compute_weighted_residual_and_jacobian_func(self, state: Any, layout: FusedLayout) -> Optional[Tuple[Any, ...]]:
        """Fused: ``(residuals, args)`` from `fused_args`, `fused_static` and `fused_residuals`; None: not here."""
        args = self.fused_args(state, layout)
        if args is None or args == ():
            return args
        static = self.fused_static(state, layout)
        residuals = self.fused_residuals(layout, static)
        if not isinstance(residuals, wp.Function):  # (a primitive's rows come built)
            residuals = fused_func(layout, type(self).__qualname__, static, layout.key)(residuals)
        return residuals, args

    def get_score_group(self) -> int:
        """A score's: its valid problems counted in groups of this many (`FusedEvaluator.valid_count`); 0: none."""
        return 0

    def get_scores(self) -> List["FusedCost"]:
        """The scores its function counts, in the order it shifts their validity bits: itself, if a score."""
        return [self] if self.get_score_group() else []

    def get_entry_band(self, layout: FusedLayout) -> Optional[int]:
        """JᵀJ's half-bandwidth over the variable's entries that its rows couple (LM's in-kernel solve); None: dense."""
        return None

    def get_reach(self, layout: FusedLayout) -> int:
        """The blocks on each side of a block that its rows read (a chain's): a window's halo, and LM's band of JᵀJ."""
        return 0

    @staticmethod
    def get_sums(nq: int) -> Any:
        """The `@wp.struct` of a thread's share of JᵀJ, Jᵀr and ‖r‖², for `nq` entries (q, a thread each) and six (b).

        Example:
            >>> sorted(FusedCost.get_sums(7).vars)
            ['JtJ_bb', 'JtJ_qb', 'JtJ_qq', 'JtJ_qq_diag', 'neg_Jtr_b', 'neg_Jtr_q', 'rr', 'rr_shared', 'valid']
        """
        if ("sums", nq) not in _KERNEL_CACHE:
            VQ = wp.types.vector(length=nq, dtype=wp.float32)

            class Sums:
                JtJ_qq: VQ  # JᵀJ's entry block: this thread's row
                JtJ_qq_diag: float  # JᵀJ's diagonal entry from this thread's own entry's residuals
                neg_Jtr_q: float  # -Jᵀr on this thread's entry
                JtJ_qb: wp_vec6  # JᵀJ's entry-shared block: this thread's row
                JtJ_bb: wp_vec21  # JᵀJ's shared block, lower triangle: this thread's share
                neg_Jtr_b: wp_vec6  # -Jᵀr on the shared entries: this thread's share
                rr: float  # Σ r²: this thread's share
                rr_shared: float  # Σ r² of the residuals every thread evaluates alike, counted once
                valid: int  # the scores' validity, a bit each, shifted in as scored (the last score's lowest)

            Sums.__name__ = Sums.__qualname__ = f"Sums{nq}"
            _KERNEL_CACHE["sums", nq] = wp.struct(Sums)
        return _KERNEL_CACHE["sums", nq]

    @staticmethod
    def _get_block_func(layout: FusedLayout) -> Any:
        """``block(s, t, on, thread) -> s``: a chain block's sums `t` (a term's on `s`) where `on`, else `s`.

        Returns:
            The function; shared rows counted on the block's first thread, one copy's (the term's first) kept.
        """
        nq, (G, T, N, OFF) = layout.num_entries, FusedCost._get_stride(layout)
        key = ("block", nq, (G, T, N, OFF) if N > 1 else ())
        if key not in _KERNEL_CACHE:
            Sums = FusedCost.get_sums(nq)

            def block(s: Sums, t: Sums, on: bool, thread: int) -> Sums:
                if wp.static(N > 1):  # (another copy's: none)
                    on = on and group_copy(G, T, N, OFF) == 0
                r = Sums()
                r.JtJ_qq = wp.where(on, t.JtJ_qq, s.JtJ_qq)
                r.JtJ_qq_diag = wp.where(on, t.JtJ_qq_diag, s.JtJ_qq_diag)
                r.neg_Jtr_q = wp.where(on, t.neg_Jtr_q, s.neg_Jtr_q)
                r.JtJ_qb = wp.where(on, t.JtJ_qb, s.JtJ_qb)
                r.JtJ_bb = wp.where(on, t.JtJ_bb, s.JtJ_bb)
                r.neg_Jtr_b = wp.where(on, t.neg_Jtr_b, s.neg_Jtr_b)
                r.rr = wp.where(on, t.rr + wp.where(thread == 0, t.rr_shared - s.rr_shared, 0.0), s.rr)
                r.rr_shared = s.rr_shared
                return r

            block.__name__ = block.__qualname__ = f"_fused_block_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(block)
        return _KERNEL_CACHE[key]

    @staticmethod
    def _get_accumulate_func(layout: FusedLayout, accumulate: Accumulate, spread: bool = False) -> Any:
        """``accumulate(s, k, res, jc, jb, cols) -> s``: a residual all lanes run alike, column `jc`, root `jb`.

        Args:
            layout: The layout it is built for.
            accumulate: What it adds: "cost" ‖r‖², "gradient" also -Jᵀr, "gauss_newton" also JᵀJ.
            spread: Its rows already on one copy each (a primitive's); else added on the term's first copy alone.

        Returns:
            The function; `cols`: the lanes `jc` is on (`lanes`), a constant at each call (-1: all), LM adding theirs.
        """
        ThreadState, FOLDS, F = layout.thread_type, tuple(layout.fold_into), layout.blocks
        G, T, N, OFF = FusedCost._get_stride(layout)
        ONE = N > 1 and not spread  # (copies: the row on one)
        key = ("accumulate", layout.num_entries, layout.shared_dim > 0, accumulate, FOLDS, F)
        key += (ThreadState.key, (G, T, N, OFF) if ONE else ())  # (a function for each variable's thread state)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        NQ, SHARED, LM = layout.num_entries, layout.shared_dim > 0, accumulate == "gauss_newton"
        Sums, fold = FusedCost.get_sums(NQ), FusedCost._get_fold_func(layout)
        shuffle = group_shuffle(NQ + len(FOLDS))  # the entries' and extra threads (the key's)
        FOLD = vector_constant(FOLDS or (0,))

        def shared_accumulate(s: Sums, k: ThreadState, res: float, jc: float, jb: wp_vec6, cols: int) -> Sums:
            mine = True
            if wp.static(ONE):  # (another copy's: none)
                mine = group_copy(G, T, N, OFF) == 0
                res = wp.where(mine, res, 0.0)
                jc = wp.where(mine, jc, 0.0)
            if wp.static(F > 0):  # a chain's row: its block's, counted on its first lane (none past the blocks)
                s.rr += wp.where(k.thread == 0 and k.block < F, res * res, 0.0)
            else:
                s.rr_shared += res * res
            if wp.static(accumulate != "cost"):
                if wp.static(len(FOLDS) > 0):
                    jc = fold(jc, k.thread, k.first_thread)
                if wp.static(LM):
                    columns = cols  # the JᵀJ columns it moves: an extra lane's on the entry it folds into
                    for i in range(wp.static(len(FOLDS))):
                        if _has_lane(cols, NQ + i):
                            columns = columns | _lane_bit(FOLD[i])
                    for j in range(wp.static(NQ)):
                        if _has_lane(columns, j):  # (a constant: folded)
                            # not +=: Warp 1.10 rejects it on a struct's vector entry, 1.8 drops it
                            s.JtJ_qq[j] = s.JtJ_qq[j] + jc * shuffle(jc, k.first_thread + j)
                s.neg_Jtr_q = _fma(-jc, res, s.neg_Jtr_q)
                if wp.static(SHARED):
                    # residuals every thread runs alike: the root on thread 0
                    jz = jb * wp.where(k.thread == 0 and mine, 1.0, 0.0)
                    s.neg_Jtr_b -= jz * res
                    if wp.static(LM):
                        s.JtJ_qb += jc * jb
                        for c in range(6):
                            for r in range(c, 6):
                                s.JtJ_bb[r * (r + 1) // 2 + c] = s.JtJ_bb[r * (r + 1) // 2 + c] + jz[r] * jb[c]
            return s

        crc = zlib.crc32(repr(key).encode())
        shared_accumulate.__name__ = shared_accumulate.__qualname__ = f"_fused_accumulate_{crc:x}"
        _KERNEL_CACHE[key] = wp.func(shared_accumulate, **_INLINE)  # (inlined: an unused derivative dropped)
        return _KERNEL_CACHE[key]

    @staticmethod
    def get_band_func(layout: FusedLayout, at: Optional[int] = None) -> Any:
        """``band(op, i, v, shared_vec4) -> x``: shared float `at` + `i`, read (op 0), set to `v` (1) or added `v` (2).

        Args:
            layout: The layout whose shared vec4s it reads.
            at: The first float; None: the band's (``layout.band_at``, the last vec4s).
        """
        n, at = layout.shared_sizes[0], layout.band_at if at is None else at
        if ("band", n, at) not in _KERNEL_CACHE:
            SharedVec4 = wp.tile(dtype=wp.vec4, shape=(n,), storage="shared", owner=False)
            snippet = f"""
    float* values = (float*)shared_vec4.data.ptr + {at};
    if (op == 1) values[i] = v;
    if (op == 2) atomicAdd(values + i, v);  // (copies add theirs alike)
    return values[i];
"""

            @Native.func_native(snippet, f"_fused_band_{n}_{at}")
            def band(op: int, i: int, v: float, shared_vec4: SharedVec4) -> float: ...

            _KERNEL_CACHE["band", n, at] = band
        return _KERNEL_CACHE["band", n, at]

    @staticmethod
    def _get_columns(layout: FusedLayout, mask: int) -> int:
        """The entries (bits) `mask`'s threads move: an extra thread moves the entry it folds into.

        Example:
            >>> bin(FusedCost._get_columns(FusedLayout(3, fold_into=(1,)), 0b1001))
            '0b11'
        """
        nq = layout.num_entries
        columns = mask & ((1 << nq) - 1)
        for i, a in enumerate(layout.fold_into):
            columns |= ((mask >> (nq + i)) & 1) << a
        return columns

    @staticmethod
    def _get_stride(layout: FusedLayout) -> Tuple[int, int, int, int]:
        """A problem's copies (rule 3): a term's rows from copy `offset` on (`group_copy`).

        Returns:
            G, T, N, offset: The problem's threads, a copy's, its copies (1: none) and the term's first.
        """
        G, T = (layout.problem_threads or layout.width), (layout.threads or layout.width)
        return G, T, G // T, layout.copy_offset

    @staticmethod
    def _get_fold_func(layout: FusedLayout) -> Any:
        """``fold(x, thread, first_thread) -> x``: a thread's Jacobian column plus its extra threads' (0 on theirs)."""
        NQ, FOLDS = layout.num_entries, tuple(layout.fold_into)
        key, shuffle = ("fold", NQ, FOLDS), group_shuffle(NQ + len(FOLDS))  # (their threads: the key's)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]

        FOLD = vector_constant(FOLDS)

        def fold(x: float, thread: int, first_thread: int) -> float:
            y = wp.where(thread < NQ, x, 0.0)
            for i in range(wp.static(len(FOLDS))):
                v = shuffle(x, first_thread + NQ + i)
                if thread == FOLD[i]:
                    y += v
            return y

        fold.__name__ = fold.__qualname__ = f"_fused_fold_{zlib.crc32(repr(key).encode()):x}"
        _KERNEL_CACHE[key] = wp.func(fold)
        return _KERNEL_CACHE[key]


__all__ = [
    "HERE",
    "RES",
    "Accumulate",
    "Entry",
    "FusedCost",
    "FusedLayout",
    "FusionError",
    "Item",
    "bound",
    "entry",
    "fused_func",
    "lanes",
]
