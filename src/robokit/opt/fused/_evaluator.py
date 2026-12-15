# pyright: reportArgumentType=false, reportOptionalSubscript=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportInvalidTypeForm=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalOperand=false
# pyright: reportRedeclaration=false
"""The fused evaluator: the terms in one kernel on their variable, run by its device's backend."""

import functools
import inspect
import weakref
import zlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, NoReturn, Optional, Protocol, Sequence, Tuple, cast

import warp as wp

from robokit.opt.fused.cost import _KERNEL_CACHE, Accumulate, FusedCost, FusedLayout, FusionError
from robokit.opt.fused.team import Shape, TeamPolicy
from robokit.opt.optimizer import EagerCost, ResidualCost, stale, term_versions
from robokit.opt.var_values import VarValues
from robokit.utils.warp_utils import across_copies, group_shuffle, group_sum


_CUDA_FUSED = tuple(int(x) for x in wp.__version__.split(".")[:2]) >= (1, 13)  # (older: nvcc rejects its tile views)


class FusedBackend(Protocol):
    """Where a fused problem runs (`of` its device): its terms' primitives, its sums, its kernels and their launches."""

    @staticmethod
    def of(device: Any) -> "FusedBackend":
        """Its device's backend (`CUDAFusedBackend` or `CPUFusedBackend`): the one place a problem reads its device."""
        from robokit.opt.fused.cpu import CPUFusedBackend  # (the backends build on this module)
        from robokit.opt.fused.cuda import CUDAFusedBackend

        return CUDAFusedBackend() if wp.get_device(device).is_cuda else CPUFusedBackend()

    # (not here: CUDA's `entries`, its own `cost`'s alone: the CPU's cost has no `Around` to call it)
    name: str  # its device kind (`"cuda"`, `"cpu"`): the kernels' and functions' keys
    step_launches: bool  # whether the optimizer launches its steps' clamps and solves itself

    def inline(self, item: bool) -> Dict[str, bool]:
        """Warp's inline option for a term's function (`item`: an item's)."""
        ...

    def columns(self, layout: FusedLayout) -> int:
        """A derivative's columns (`FusedLayout.columns`)."""
        ...

    def points(self, layout: FusedLayout) -> Any:
        """`link_points`' sums (`FusedLayout.Points`)."""
        ...

    def sums(self, layout: FusedLayout) -> Any:
        """The `@wp.struct` a lane adds its share of ‖r‖², -Jᵀr and JᵀJ into (`FusedLayout.Sums`)."""
        ...

    def owned(self, layout: FusedLayout) -> int:
        """The entries a lane adds rows of alone (`FusedLayout.owned`)."""
        ...

    def own(self, layout: FusedLayout, parts: int = 1) -> Any:
        """``own(x, j) -> (e, q)``: a lane's j-th entry and its value (`FusedLayout.own`)."""
        ...

    def add(self, layout: FusedLayout, columns: Optional[Tuple[int, ...]] = None, spread: bool = False) -> Any:
        """``add(s, x, r, dr[, cols[, row] | e]) -> s``: a row into the sums (`FusedLayout.add`)."""
        ...

    def item_chunk(self, layout: FusedLayout, n: int) -> int:
        """Items staged at a time (`FusedLayout.item_rows`' `most`)."""
        ...

    def stage(
        self, layout: FusedLayout, value: Any, n: int, Args: Any, static: tuple, width: int = 1
    ) -> Tuple[Any, Any]:
        """``(stage, get)``: `n` values staged, then read back (`FusedLayout.stage`)."""
        ...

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
        """Item rows: values staged, each item scanned, its kept row added (`FusedLayout.item_rows`)."""
        ...

    def least(self, layout: FusedLayout, key: Any, n: int, K: int, Args: Any, name: str, copies: bool = False) -> Any:
        """``least(p, k, c, v) -> (indices, kept)``: the `K` least ``key(p, k, c, j, v)``, j < `n`."""
        ...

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
        """The `K` items of least key, a row each (`FusedLayout.least_rows`)."""
        ...

    def add_quadratic(self, layout: FusedLayout) -> Any:
        """`FusedLayout.add_quadratic`: N[i, j] += v in the problem's rows."""
        ...

    def total(self, layout: FusedLayout) -> Any:
        """``total(s, k) -> float``: the problem's ‖r‖² (`FusedLayout.total`)."""
        ...

    def host_view(self, array: wp.array) -> Any:
        """`array`'s memory as a NumPy view, None if it has none (`assign` copies)."""
        ...

    def kernel_options(self, options: Dict[str, Any]) -> None:
        """A kernel's module options set in place."""
        ...

    def capturing(self, device: Any) -> bool:
        """Whether `device`'s stream is capturing a graph."""
        ...

    def integrate(self, ev: Any, state: Any) -> Tuple[Any, Any]:
        """The variable's step function and its args."""
        ...

    def allocate(self, ev: Any, B: int, D: int) -> None:
        """`B` problems' rows of `D` entries, where they're kept outside registers."""
        ...

    def team_policy(self, shape: Shape, *args: Any, **kwargs: Any) -> TeamPolicy:
        """Its `TeamPolicy` for `shape`, from its own `build`'s further inputs (each backend's own)."""
        ...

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
        """The fused problem at its team policy, each term built once; raises ValueError (`no`) if it can't."""
        ...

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
        """The terms' cost (and gradient, JᵀJ where it has them) in one kernel."""
        ...


# the evaluator's fields ending a minimizer's `Around.args` struct (the variable's step limits; set by `evaluate`)
AROUND_FIELDS = {"clamp": int, "clamp_lims": wp.array2d(dtype=wp.float32)}


@dataclass(frozen=True)
class Around:
    """A minimizer's device code around the terms in the evaluator's cost kernel (`FusedEvaluator.evaluate`)."""

    key: tuple  # what `hooks` builds from (the kernel's)
    rows: int  # each problem's rows, as the evaluator's `scored` (0: the problem's own)
    source: Any  # the variable the rows' values load from (None: `var`), the terms' data `var`'s
    args: Any  # their `@wp.struct`, passed to both, its last fields `AROUND_FIELDS` (the evaluator's)
    # ``hooks(x) -> (before, after)``: ``before(m, v) -> v``, ``after(m, v)`` on row v by x, logical entries' operations
    hooks: Callable[[Any], Tuple[Callable, Callable]]
    held: tuple  # what its recorded launch is keyed by: its arrays' and the structs' it writes through


class FusedEvaluator:
    """The terms in one kernel on their variable's binding (Ceres' evaluator): built once, an evaluation a launch."""

    _most_block = 512  # a block's threads at most (rule 3)
    _window = (1, 0, 1)  # a chain's blocks a window F_b, its halo h and its windows NW (one: the problem's)

    def __init__(
        self,
        terms: List[Any],
        device: Any,
        accumulate: Accumulate,
        active_dof_mask: Optional[wp.array] = None,
        auto: bool = False,
        graphs: bool = False,
        scored: Optional[int] = None,
    ):
        """`accumulate` its sums; `auto`: unfused if it can't fuse; `graphs`: captured; `scored`: trials a problem."""
        self.terms, self.device, self._accumulate, self._active_dof_mask = terms, device, accumulate, active_dof_mask
        self.auto, self._graphs_on, self._scored, self._trials = auto, graphs, scored or 1, scored is not None
        self.fused = False  # built (a PopulationSolver may score first)
        self._step_launches = False  # past one block: the optimizer's own launches, the terms' outputs in one kernel
        self._term_args: Dict[Any, Any] = {}
        self._versions: List[Any] = []
        self._score_groups: Tuple[int, ...] = ()  # each score's (`FusedCost.get_score_group`): its counts' groups
        self._counted: List[Any] = []  # each scored term and its row of `valid_count` (given it when scored)
        self.valid_count: Optional[wp.array] = None  # a row a score: each group's valid problems, the last evaluation's

    @functools.cached_property
    def _backend(self) -> FusedBackend:
        """Where it runs: its device's backend (`FusedBackend.of`), looked up once."""
        return FusedBackend.of(self.device)

    @staticmethod
    def _get_rows_funcs(layout: FusedLayout) -> Tuple[Any, Any]:
        """The sums' Jᵀr and JᵀJ as rows: fused entry k * width + thread in slot (row) k.

        Returns:
            gradient: ``gradient(s, thread, first_thread) -> g``.
            hessian: ``hessian(s, thread, first_thread) -> A``.
        """
        NQ, SHARED, W = layout.num_entries, layout.shared_dim, layout.width
        key = ("rows", NQ, SHARED, W)
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        D, Sums, shuffle = NQ + SHARED, FusedCost.get_sums(NQ), group_shuffle(W)
        Slots, Rows = wp.types.vector(-(-D // W), wp.float32), wp.types.matrix((-(-D // W), D), wp.float32)

        def gradient(s: Sums, thread: int, first_thread: int) -> Slots:
            # an entry's from its own thread, the shared six (entries NQ to NQ + 5) summed over the threads (a block's)
            thread = thread % W
            g = Slots()
            g[0] = wp.where(thread < NQ, -s.neg_Jtr_q, 0.0)
            if wp.static(SHARED > 0):
                neg_Jtr_b = group_sum(s.neg_Jtr_b, W)
                for c in range(6):
                    if thread == (NQ + c) % W:
                        g[(NQ + c) // W] = -neg_Jtr_b[c]  # pyright: ignore[reportIndexIssue]  # (Warp 1.10's stubs)
            return g

        def hessian(s: Sums, thread: int, first_thread: int) -> Rows:
            # an entry's row from its thread; a shared row's entry columns: the entries' shared ones (a block's)
            first_thread = first_thread + thread - thread % W
            thread = thread % W
            A = Rows()
            for j in range(wp.static(NQ)):
                A[0, j] = s.JtJ_qq[j] + wp.where(thread == j, s.JtJ_qq_diag, 0.0)
            if wp.static(SHARED > 0):
                for c in range(6):
                    A[0, NQ + c] = s.JtJ_qb[c]
                for j in range(wp.static(NQ)):
                    column = shuffle(s.JtJ_qb, first_thread + j)
                    for c in range(6):
                        if thread == (NQ + c) % W:
                            A[(NQ + c) // W, j] = column[c]
                JtJ_bb = group_sum(s.JtJ_bb, W)
                for c in range(6):
                    if thread == (NQ + c) % W:
                        for d in range(6):
                            A[(NQ + c) // W, NQ + d] = JtJ_bb[wp.max(c, d) * (wp.max(c, d) + 1) // 2 + wp.min(c, d)]  # pyright: ignore[reportIndexIssue]  # (Warp 1.10's stubs)
            return A

        for f in (gradient, hessian):
            f.__name__ = f.__qualname__ = f"_fused_{f.__name__}_{NQ}_{SHARED}_{W}"
        _KERNEL_CACHE[key] = (wp.func(gradient), wp.func(hessian))
        return _KERNEL_CACHE[key]

    @staticmethod
    def _get_entry_sums_funcs(funcs: Tuple[Any, Any, Any], layout: FusedLayout) -> Tuple[Any, Any, Any]:
        """Costs' (args, jacobian, residual) functions, thread t's sums over every copy's (`across_copies`).

        Args:
            funcs: the terms' (args struct, Jacobian func, residual func).
            layout: their layout, its copies `_get_stride`'s (none: the functions themselves).
        """
        Args, (G, T, _, _) = funcs[0], FusedCost._get_stride(layout)
        NQ, FB = layout.num_entries, layout.shared_dim > 0
        if G == T:
            return funcs
        K, Sums = layout.thread_type, FusedCost.get_sums(NQ)
        SharedVec4, SharedInt = layout.shared_vec4, layout.shared_int

        def build(func: Any, ACC: str) -> Any:
            key = ("entry_sums", func.key, Args.key, K.key, G, T, NQ, FB, ACC)
            if key in _KERNEL_CACHE:
                return _KERNEL_CACHE[key]
            GN, GRAD = ACC == "gauss_newton", ACC != "cost"
            F4 = -(-(2 + (NQ + 2 + 27 * FB if GN else 1) * GRAD + 6 * FB * GRAD) // 4)  # the sums' vec4s it adds
            X, Flat = 3 + 6 * FB if GRAD else 2, wp.types.vector(length=4 * F4, dtype=wp.float32)  # JᵀJ's first float
            across = across_copies(G, T, 4 * F4)

            def entry_sums(p: Args, k: K, s: Sums, shared_vec4: SharedVec4, shared_int: SharedInt) -> Sums:
                t = func(p, k, s, shared_vec4, shared_int)
                v = Flat()  # its sums flat: r², then Jᵀr's, then JᵀJ's
                v[0] = t.rr
                v[1] = t.rr_shared
                if wp.static(GRAD):
                    v[2] = t.neg_Jtr_q
                    if wp.static(FB):
                        for c in range(6):
                            v[3 + c] = t.neg_Jtr_b[c]
                if wp.static(GN):
                    v[X] = t.JtJ_qq_diag
                    for j in range(wp.static(NQ)):
                        v[X + 1 + j] = t.JtJ_qq[j]
                    if wp.static(FB):
                        for c in range(6):
                            v[X + 1 + NQ + c] = t.JtJ_qb[c]
                        for c in range(21):
                            v[X + 7 + NQ + c] = t.JtJ_bb[c]
                v = across(v, 0)  # over the copies, at once
                t.rr = v[0]
                t.rr_shared = v[1]
                if wp.static(GRAD):
                    t.neg_Jtr_q = v[2]
                    if wp.static(FB):
                        for c in range(6):
                            t.neg_Jtr_b[c] = v[3 + c]
                if wp.static(GN):
                    t.JtJ_qq_diag = v[X]
                    for j in range(wp.static(NQ)):
                        t.JtJ_qq[j] = v[X + 1 + j]
                    if wp.static(FB):
                        for c in range(6):
                            t.JtJ_qb[c] = v[X + 1 + NQ + c]
                        for c in range(21):
                            t.JtJ_bb[c] = v[X + 7 + NQ + c]
                return t

            entry_sums.__name__ = entry_sums.__qualname__ = f"_fused_entry_sums_{zlib.crc32(repr(key).encode()):x}"
            _KERNEL_CACHE[key] = wp.func(entry_sums)
            return _KERNEL_CACHE[key]

        return Args, build(funcs[1], layout.accumulate), build(funcs[2], "cost") if funcs[2] is not None else None

    @staticmethod
    def _get_term_funcs(t: FusedCost, state: Any, layout: FusedLayout, residual: bool = True) -> Tuple[Any, Any]:
        """A term's fused `(func, args)` adding -Jᵀr (and JᵀJ) and (`residual`) its ‖r‖²'s on `state`; None: unfused."""
        jacobian = t.compute_weighted_residual_and_jacobian_func(state, layout)
        if jacobian == ():  # (no rows)
            return (), ()
        cost_layout = replace(layout, accumulate="cost")  # (its ‖r‖² alone)
        cost = (
            t.compute_weighted_residual_and_jacobian_func(state, cost_layout)
            if jacobian is not None and residual
            else None
        )
        return jacobian, cost

    @staticmethod
    def _get_chained_terms(terms: Sequence[Tuple[Any, Any, Any]], layout: FusedLayout) -> Tuple[Any, Any, Any]:
        """Every term's (args struct, Jacobian, residual func) as one, nested in pairs: the kernel takes one struct.

        Example:
            >>> FusedEvaluator._get_chained_terms([("args", "jacobian", "residual")], None)  # one term is itself
            ('args', 'jacobian', 'residual')
        """
        if len(terms) == 1:
            return terms[0]
        (args0, *funcs0), (args1, *funcs1) = terms[0], FusedEvaluator._get_chained_terms(terms[1:], layout)
        key = (args0.key, args1.key, *(f.key for f in funcs0 + funcs1), layout.shared_sizes)  # (its args: the same)
        if key not in _KERNEL_CACHE:
            name, Sums = f"_terms_{zlib.crc32(repr(key).encode()):x}", layout.Sums
            SharedVec4, SharedInt, ThreadState = layout.shared_vec4, layout.shared_int, layout.thread_type
            fields = {"__annotations__": {"a": args0, "b": args1}, "__module__": __name__, "__qualname__": name}
            CostArgs = wp.struct(type(name, (), fields))

            def pair(first: Any, rest: Any, tag: str) -> Any:
                def both(p: CostArgs, k: ThreadState, s: Sums, shared_vec4: SharedVec4, shared_int: SharedInt) -> Sums:
                    return rest(p.b, k, first(p.a, k, s, shared_vec4, shared_int), shared_vec4, shared_int)

                both.__name__ = both.__qualname__ = f"{name}_{tag}"
                return wp.func(both, **layout.backend.inline(False))

            _KERNEL_CACHE[key] = (CostArgs, *(pair(f, r, tag) for f, r, tag in zip(funcs0, funcs1, "lc")))
        return _KERNEL_CACHE[key]

    def _kernel_key(self, kind: str, *extra: Any) -> tuple:
        """A fused kernel's key (hashed in its name): its kind, layout, threads and terms' functions, then `extra`."""
        funcs = tuple(
            f.key for f in self._term_funcs if f is not None
        )  # (its args struct, Jacobian and cost functions)
        return (kind, self._backend.name, self._policy, self._var_keys, *funcs, *extra)

    def _build_fused_kernel(self, key: tuple, f: Any) -> wp.Kernel:
        """`f` (a fused optimizer's iteration, ``key[0]`` its kind) as a kernel, named and cached by `key`."""
        if key in _KERNEL_CACHE:
            return _KERNEL_CACHE[key]
        f.__name__ = f.__qualname__ = f"_flm_{key[0]}_{zlib.crc32(repr(key).encode()):x}"
        # its block size: told so, nvcc gives small problems' loops their registers (a small GD ~20% faster at batch 1)
        block, params = self._block, inspect.signature(wp.kernel).parameters
        # constant ranges all unroll (not wp.static: a loop variable's has Warp generate code to hash); its block size
        options = {"max_unroll": 1 << 12, "fast_math": True, "block_dim": block}
        self._backend.kernel_options(options)
        given = {k: v for k, v in (("launch_bounds", (block, 1)), ("module_options", options)) if k in params}
        kernel = wp.kernel(enable_backward=False, module="unique", **given)(f)
        if "module_options" not in given:  # Warp 1.10: the options set before its hash
            kernel.module.options.update(options)
            kernel.module.mark_modified()
        _KERNEL_CACHE[key] = kernel
        return kernel  # pyright: ignore[reportReturnType]  # (Warp 1.10's stubs)

    def build(self, var: VarValues) -> Any:
        """The fused problem for `_accumulate`; raises ValueError, saying why, if a term can't fuse."""

        def no(reason: str) -> NoReturn:
            raise FusionError(f"can't fuse: {reason} (fused=False runs it unfused)")

        mask = self._active_dof_mask
        if mask is not None and mask.shape != (var.tangent_dim,):  # (as the unfused optimizers check)
            raise ValueError("active_dof_mask must have shape (total_tangent_dim,).")
        device = self.device
        if device.is_cuda and not _CUDA_FUSED:
            return no("Warp 1.13 or newer fuses on CUDA")
        terms: List[Any] = []  # (checked first: a term that can't fuse costs no device functions)
        for t in self.terms:
            if not t.active:
                continue
            if not isinstance(t, ResidualCost) or (isinstance(t, EagerCost) and self._graphs_on):
                return no(f"{type(t).__name__} has no device functions (it steps outside the iteration)")  # (eager)
            if t.device is None:  # as the terms do on first use
                t.init_buffers(device)
            if not isinstance(t, FusedCost) or t.var_key not in var or var.get(t.var_key).tangent_dim == 0:
                return no(f"{type(t).__name__} has no device functions")
            terms.append(t)
        if not terms:
            return no("no active terms")
        scored = [s for t in terms for s in t.get_scores()]  # (a wrapper's too): the cost kernel counts each by its bit
        if len(scored) > 31:  # (a problem's validity bits: one int's)
            return no(f"{len(scored)} scores (31 at most)")
        if tuple(int(x) for x in wp.__version__.split(".")[:2]) < (1, 10):  # (its shared tiles reach no function)
            return no("Warp 1.10 or newer fuses")
        state = var.fused_var()  # what it optimizes (its values read, written, precomputed); the rest, data
        if state is None or None in (state.load_func(), state.store_func(), state.precompute_func()):
            return no("no variable with a tangent and device functions (several: none as one)")
        moving = [v for v in var.values() if v.tangent_dim == 0 and v.moves]
        if moving and self._trials:  # a data variable moving on integrate (redrawn data), each trial's
            return no(f"{type(moving[0]).__name__} has no device functions for its trials' moves")
        backend = self._backend
        info = state.fused_layout()  # the variable's entries on lanes, and where each sits in its tangent
        order = info.pop("order")
        entries = FusedLayout(**info, backend=backend, accumulate=self._accumulate)  # what the terms' functions take
        shape = Shape(entries.num_entries, entries.shared_dim, order, entries.fold_into, entries.blocks)
        shape = replace(shape, width=entries.width, threads=entries.threads)
        policy = backend.build(self, var, terms, state, entries, shape, moving, no)
        self._score_groups = tuple(t.get_score_group() for t in scored)  # (each score its own groups, its own row)
        n, count = max(1, var.batch_size // min(self._score_groups, default=1)), self.valid_count
        if scored and (count is None or count.shape[0] != len(scored) or count.shape[1] < n):
            self.valid_count = wp.zeros((len(scored), n), dtype=wp.int32, device=device)
        rows, count = [max(1, var.batch_size // g) for g in self._score_groups], cast(wp.array, self.valid_count)
        self._counted = [(t, count[j, : rows[j]]) for j, t in enumerate(scored)]
        return policy

    def _get_term_args(self, var: VarValues) -> Any:
        """Every fused term's args, nested as `_get_chained_terms` nests their structs; built once a batch and data."""
        data = [v for v in var.values() if v.tangent_dim == 0]  # the zero-tangent variables the terms may read
        hit = self._term_args.get(key := (var.batch_size, *map(id, data)))  # (a term may check the batch)
        if hit is None or any(r() is not v for r, v in zip(hit[1], data)):
            layout, funcs, fused = self._fused_terms
            state, each, base = var.fused_var(), [], FusedCost.compute_weighted_residual_and_jacobian_func
            for t, at in fused:  # (`fused_args` alone; a wrapper's, nested: its function's)
                at = replace(at, var_values=var)
                own = type(t).compute_weighted_residual_and_jacobian_func is base
                each.append(
                    t.fused_args(state, at) if own else t.compute_weighted_residual_and_jacobian_func(state, at)[1]
                )
            terms = each[-1]
            for i in range(len(funcs) - 2, -1, -1):
                both = self._get_chained_terms(funcs[i:], layout)[0]()
                both.a, both.b = each[i], terms
                terms = both
            self._term_args = {k: h for k, h in self._term_args.items() if all(r() is not None for r in h[1])}
            self._term_args[key] = hit = (terms, [weakref.ref(v) for v in data])
        return hit[0]

    def evaluate(
        self,
        var: VarValues,
        costs: wp.array,
        gradient: Optional[wp.array],
        hessian: Optional[wp.array] = None,
        zero: bool = False,
        around: Optional[Around] = None,
    ) -> None:
        """Add the fused terms' cost (and gradient), as the unfused optimizer's terms do.

        Args:
            var: the values the terms read, its fused variable the one they step.
            costs: each row's cost, added (`zero`: set); each score counts those its own rows hold valid, `valid_count`.
            gradient: also their masked gradient Jᵀr.
            hessian: also their JᵀJ (with or without `gradient`; "gauss_newton" sums): set, a band's added.
            zero: into zeroed arrays (the costs set, not zeroed and added).
            around: the minimizer's code before and after the terms (its rows: `scored` a problem).
        """
        for a in (gradient, hessian):
            if zero and a is not None:
                a.zero_()
        if self._counted:  # its kernel counts each valid problem once a score; a scored term's count, its last scorer's
            cast(wp.array, self.valid_count).zero_()
            for t, count in self._counted:
                t.valid_count = count
        self._backend.cost(self, var, costs, gradient, hessian, zero, around)

    def snapshot(self) -> None:
        """Its terms' versions and which are on, as built."""
        self._versions = term_versions(self.terms)

    def outdated(self) -> Optional[str]:
        """What changed in its terms since `snapshot` (`stale`'s): None, "args" (`refresh`) or "build"."""
        return stale(self.terms, self._versions)

    def refresh(self) -> None:
        """Its terms' args built anew and its recorded launches dropped (a runtime field changed); kernels kept."""
        self._term_args, self._launches, self._cost_launches = {}, {}, {}
        self.snapshot()


__all__ = [
    "AROUND_FIELDS",
    "Around",
    "FusedBackend",
    "FusedEvaluator",
]
