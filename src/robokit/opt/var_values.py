# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
"""Define the `Var` protocol for optimization variables and `VarValues`, which combines leaves keyed by an Enum."""

import abc
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

import warp as wp
from typing_extensions import Self

from robokit.types import ArrayLike
from robokit.utils.warp_utils import gather, masked_copy, wp_device_type


class Var(abc.ABC):
    _repeats = 1
    moves = False  # a zero-tangent variable its `integrate` moves all the same (redrawn data)
    Fused: Any = None  # one thread's view of it, as fused terms' device functions take it (a `@wp.struct`)
    term_max_width = 1024  # the lanes its fused terms' collectives span, unless a term sets its own `max_width`

    @property
    def repeats(self) -> int:
        """Each element's copies in a row (a line search's trials, a population's candidates), for per-element data."""
        return self._repeats

    @repeats.setter
    def repeats(self, repeats: int) -> None:
        self._repeats = repeats

    @property
    @abc.abstractmethod
    def tangent_dim(self) -> int: ...

    @abc.abstractmethod
    def clone(self) -> Self: ...

    @abc.abstractmethod
    def view(self, batch_size: int, offset: int = 0) -> Self:
        """Elements `offset` to `offset + batch_size`, sharing storage."""
        ...

    @abc.abstractmethod
    def integrate(
        self,
        velocity: ArrayLike,
        out: Optional[Self] = None,
        tangent_mask: Optional[wp.array] = None,
        weight_decay: float = 0.0,
        out_velocity: Optional[ArrayLike] = None,
    ) -> Self:
        """Move by velocity; only shortened steps write `out_velocity`, which may alias the input velocity."""
        ...

    def difference(self, other: Self, out: Optional[ArrayLike] = None) -> ArrayLike:
        """`(batch, tangent_dim)` velocities that `integrate` moves each element by to reach `other`'s."""
        raise NotImplementedError(f"{type(self).__name__} has no difference")

    def invalidate(self):  # noqa: B027
        pass

    def copy_settings(self, other: Self):
        """Take `other`'s per-solve settings (its repeats and step limits), not its values: an alternate iterate's."""
        self.repeats = other.repeats

    def settings_key(self) -> tuple:
        """Its `copy_settings` settings, arrays by address: what a CUDA graph of its steps bakes in, not its values."""
        return (self._repeats,)

    # --- device interface (the fused optimizers, a CUDA warp's threads a problem): None, the default, means none ---
    def fused_layout(self) -> Dict[str, Any]:
        """Its fused entries, by default an entry a thread.

        Returns:
            num_entries: a thread each.
            shared_dim: every thread's alike.
            order: fused entry i as tangent entry ``order[i]``.
        """
        return {"num_entries": self.tangent_dim, "shared_dim": 0, "order": tuple(range(self.tangent_dim))}

    def load_func(self) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: ``load(args, problem, thread) -> value``, one thread's value; the same args."""
        return None

    def store_func(self) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: ``store(args, problem, thread, value)``, what the thread owns written back; the same args."""
        return None

    def precompute_func(self, evaluate_jacobians: bool = False) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: ``precompute(args, thread, first_thread, value) -> pre``.

        Args:
            evaluate_jacobians: its func returns the terms' state instead.
        """
        return None

    def integrate_func(self, width: int) -> Optional[Tuple[Any, Any]]:
        """`(func, args)`: a thread's value moved by a step, tangent entry i on thread i % `width`, like `integrate`."""
        return None

    def clamp_limits(self, fused: bool = False) -> Optional[Tuple[wp.array, wp.array]]:
        """Values each step clamps, its last tangent entries (`fused`: any), and their limits (entries, 2), or None."""
        return None

    def fused_cpu_funcs(self) -> Optional[Tuple[Tuple[Any, ...], Any]]:
        """`((Thread, load, precompute, integrate, store, ...), args)`: a problem a thread (the CPU's); None: none."""
        return None

    @property
    @abc.abstractmethod
    def batch_size(self) -> int: ...

    @property
    @abc.abstractmethod
    def device(self) -> wp_device_type: ...

    @abc.abstractmethod
    def gather(self, indices: ArrayLike, out: Optional[Self] = None) -> Self: ...

    @abc.abstractmethod
    def accept(self, accept_mask: ArrayLike, proposed: Self) -> Self:
        """Accept proposed values and derived state where accept_mask[i] == 1; leave other rows unchanged."""
        ...


class VarValues(Var):
    """Combine Vars into tangent-column blocks; preserve subclass step rules across copies and views."""

    def __init__(self, named_vars: Mapping[Enum, Var]):
        if not named_vars:
            raise ValueError("VarValues requires at least one variable")

        self._vars: Dict[Enum, Var] = dict(named_vars)
        self._offsets: Dict[Enum, int] = {}
        offset = 0
        for name, var in self._vars.items():
            self._offsets[name] = offset
            offset += var.tangent_dim
        self._tangent_dim = offset

        first_var = next(iter(self._vars.values()))
        self._batch_size = first_var.batch_size
        self._device = first_var.device

    @classmethod
    def from_var(cls, var: Var, key: Enum) -> "VarValues":
        return cls({key: var})

    def get(self, key: Enum) -> Var:
        return self._vars[key]

    def __contains__(self, key: Enum) -> bool:
        return key in self._vars

    def values(self):
        return self._vars.values()

    def fused_var(self) -> Optional[Var]:
        """The fused optimizers' one variable: the one with a tangent (None: none, or several)."""
        tangent = [v for v in self._vars.values() if v.tangent_dim > 0]
        return tangent[0] if len(tangent) == 1 else None

    def tangent_offset(self, key: Enum) -> int:
        return self._offsets[key]

    @property
    def additive_tangent(self) -> bool:
        """Whether `integrate` adds the tangent to the values, so samplers may write them directly (`_fusable`)."""
        return type(self).integrate is VarValues.integrate

    @property
    def tangent_dim(self) -> int:
        return self._tangent_dim

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> wp_device_type:
        return self._device

    def clone(self) -> "VarValues":
        return self._with_repeats(type(self)({name: var.clone() for name, var in self._vars.items()}))

    def _with_repeats(self, out: "VarValues") -> "VarValues":
        """`out` (a clone or a move of this one) given this one's repeats, each var its own's."""
        for name, var in self._vars.items():
            out.get(name).repeats = var.repeats
        out._repeats = self._repeats
        return out

    def view(self, batch_size: int, offset: int = 0) -> "VarValues":
        return type(self)({name: var.view(batch_size, offset) for name, var in self._vars.items()})

    @Var.repeats.setter
    def repeats(self, repeats: int) -> None:
        self._repeats = repeats
        for var in self._vars.values():
            var.repeats = repeats

    def settings_key(self) -> tuple:
        return (self._repeats, *[var.settings_key() for var in self._vars.values()])

    def _get_velocity(self, name: Enum, velocity: ArrayLike):
        offset = self._offsets[name]
        dim = self._vars[name].tangent_dim
        if dim == 0:  # a zero-tangent var ignores the velocity; warp cannot slice a zero-width range
            return velocity
        if offset == 0 and dim == velocity.shape[1]:
            return velocity
        return velocity[:, offset : offset + dim]

    def _get_tangent_mask(self, name: Enum, tangent_mask: Optional[wp.array]):
        if tangent_mask is None:
            return None
        offset = self._offsets[name]
        dim = self._vars[name].tangent_dim
        if dim == 0:
            return None
        return tangent_mask[offset : offset + dim]

    def integrate(
        self,
        velocity: ArrayLike,
        out: Optional["VarValues"] = None,
        tangent_mask: Optional[wp.array] = None,
        weight_decay: float = 0.0,
        out_velocity: Optional[ArrayLike] = None,
    ) -> "VarValues":
        if out is not None:
            for name, var in self._vars.items():
                var.integrate(
                    self._get_velocity(name, velocity),
                    out=out.get(name),
                    tangent_mask=self._get_tangent_mask(name, tangent_mask),
                    weight_decay=weight_decay,
                    out_velocity=None if out_velocity is None else self._get_velocity(name, out_velocity),
                )
            return out
        integrated_vars = {}
        for name, var in self._vars.items():
            integrated_vars[name] = var.integrate(
                self._get_velocity(name, velocity),
                tangent_mask=self._get_tangent_mask(name, tangent_mask),
                weight_decay=weight_decay,
                out_velocity=None if out_velocity is None else self._get_velocity(name, out_velocity),
            )
        return self._with_repeats(type(self)(integrated_vars))

    def difference(self, other: "VarValues", out: Optional[ArrayLike] = None) -> ArrayLike:
        if out is None:
            out = wp.empty((self.batch_size, self.tangent_dim), dtype=wp.float32, device=self.device)
        for name, var in self._vars.items():
            if var.tangent_dim:
                var.difference(other.get(name), out=self._get_velocity(name, out))
        return out

    def gather(self, indices: ArrayLike, out: Optional["VarValues"] = None) -> "VarValues":
        if out is None:
            return type(self)({name: var.gather(indices) for name, var in self._vars.items()})
        for name, var in self._vars.items():
            var.gather(indices, out=out.get(name))
        return out

    def accept(self, accept_mask: ArrayLike, proposed: "VarValues") -> "VarValues":
        for name, var in self._vars.items():
            var.accept(accept_mask, proposed.get(name))
        return self

    def invalidate(self):
        for var in self._vars.values():
            var.invalidate()


@wp.kernel
def _integrate_vector_kernel(
    x: wp.array2d(dtype=wp.float32),
    velocity: wp.array2d(dtype=wp.float32),
    tangent_mask: wp.array1d(dtype=wp.float32),
    has_tangent_mask: wp.bool,
    weight_decay: float,
    write_applied: wp.bool,
    unit: float,
    max_step: float,
    limits: wp.array2d(dtype=wp.float32),
    has_limits: wp.bool,
    out: wp.array2d(dtype=wp.float32),
    out_velocity: wp.array2d(dtype=wp.float32),
):
    batch_idx, dim_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    mask = wp.float32(1.0)
    if has_tangent_mask:
        mask = tangent_mask[dim_idx]
    move = mask * (velocity[batch_idx, dim_idx] - weight_decay * x[batch_idx, dim_idx])
    move = wp.where(max_step > 0.0, wp.clamp(unit * move, -max_step, max_step), unit * move)
    value = x[batch_idx, dim_idx] + move
    if has_limits:
        value = wp.clamp(value, limits[dim_idx, 0], limits[dim_idx, 1])
        move = value - x[batch_idx, dim_idx]
    if write_applied:
        out_velocity[batch_idx, dim_idx] = move / unit
    out[batch_idx, dim_idx] = value


@wp.struct
class _VectorThread:  # a `VectorVar`'s fused device args, an entry a thread; a thread's copy holds its entry
    x: wp.array2d(dtype=wp.float32)
    thread: int  # (the names the terms' shared accumulate functions read)
    first_thread: int
    q: float  # this thread's entry
    mask: float  # this thread's entry's tangent mask
    wide: int  # 1: past 32 entries, the threads read each other through shared memory
    problem: int  # its row of `x`


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __shared__ float values[WP_TILE_BLOCK_DIM];  // each block thread's entry
    if (op == 1) {
        if (wide) __syncthreads(); else __syncwarp();  // (the last readers done)
        values[threadIdx.x] = v;
        if (wide) __syncthreads(); else __syncwarp();
    }
    return values[threadIdx.x - thread + j];
#else
    return v;
#endif
"""
)
def _vector_values(op: int, thread: int, j: int, v: float, wide: int) -> float:
    """Op 1: each lane's entry `v` staged (`wide`: lanes past a warp); then lane `j`'s, of the lanes `thread` is in."""
    ...  # noqa: PIE790


@wp.kernel
def _difference_vector_kernel(
    x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32), out: wp.array2d(dtype=wp.float32)
):
    batch_idx, dim_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[batch_idx, dim_idx] = y[batch_idx, dim_idx] - x[batch_idx, dim_idx]


class VectorVar(Var):
    """A batched vector optimization variable on Euclidean space.

    Example:
        >>> from enum import Enum
        >>> from robokit.opt import VarValues
        >>> class Key(Enum):
        ...     X = 0
        >>> var = VectorVar(wp.array([[1.0, 2.0]], dtype=wp.float32))
        >>> values = VarValues.from_var(var, Key.X)
        >>> result = values.integrate(wp.array([[0.5, -1.0]], dtype=wp.float32))
        >>> result.get(Key.X).x.numpy().tolist()
        [[1.5, 1.0]]
        >>> capped = VectorVar(wp.zeros((1, 2), dtype=wp.float32), unit=10.0, max_step=1.0)  # moves 10x, 1 at most
        >>> capped.integrate(wp.array([[0.0625, 1.0]], dtype=wp.float32)).x.numpy().tolist()
        [[0.625, 1.0]]
        >>> bounded = VectorVar(wp.zeros((1, 2), dtype=wp.float32), limits=wp.array([[0.0, 1.0]] * 2, dtype=float))
        >>> bounded.integrate(wp.array([[2.0, -1.0]], dtype=wp.float32)).x.numpy().tolist()  # clamped to the limits
        [[1.0, 0.0]]
    """

    Fused = _VectorThread  # one thread's view of it: its entry `q`, the thread's, as fused terms take it

    def __init__(self, x: wp.array, unit: float = 1.0, max_step: float = 0.0, limits: Optional[wp.array] = None):
        self.x = x
        # a move is `unit` times the velocity (terms scale their Jacobians by it), at most `max_step` when > 0
        self.unit, self.max_step = unit, max_step
        if limits is not None and unit != 1.0:
            raise ValueError("VectorVar limits need unit=1")
        if limits is not None and tuple(limits.shape) != (x.shape[1], 2):
            raise ValueError(f"VectorVar limits need shape {(x.shape[1], 2)}, but got {tuple(limits.shape)}")
        self.limits = limits  # (dim, 2) bounds each step clamps to, which `QPOptimizer` keeps exactly

    @property
    def x(self) -> wp.array:
        return self._x

    @x.setter
    def x(self, value: wp.array):
        if value.ndim != 2 or value.dtype != wp.float32:
            raise ValueError("VectorVar requires a 2D float32 Warp array")
        self._x = value.contiguous()

    @property
    def tangent_dim(self) -> int:
        return int(self._x.shape[1])

    @property
    def batch_size(self) -> int:
        return int(self._x.shape[0])

    @property
    def device(self) -> wp_device_type:
        return self._x.device

    def clone(self) -> "VectorVar":
        return VectorVar(wp.clone(self._x), self.unit, self.max_step, self.limits)

    def view(self, batch_size: int, offset: int = 0) -> "VectorVar":
        return VectorVar(self._x[offset : offset + batch_size], self.unit, self.max_step, self.limits)

    def integrate(
        self,
        velocity: ArrayLike,
        out: Optional["VectorVar"] = None,
        tangent_mask: Optional[wp.array] = None,
        weight_decay: float = 0.0,
        out_velocity: Optional[ArrayLike] = None,
    ) -> "VectorVar":
        if velocity.shape != self._x.shape:
            raise ValueError(f"Expected velocity shape {self._x.shape}, but got {velocity.shape}")
        if tangent_mask is not None and tangent_mask.shape != (self.tangent_dim,):
            raise ValueError(f"Expected tangent_mask shape {(self.tangent_dim,)}, but got {tangent_mask.shape}")
        if out is None:
            out = VectorVar(wp.empty_like(self._x, requires_grad=velocity.requires_grad or self._x.requires_grad))
            out.unit, out.max_step, out.limits = self.unit, self.max_step, self.limits
        wp.launch(
            _integrate_vector_kernel,
            dim=self._x.shape,
            inputs=[
                self._x,
                velocity,
                tangent_mask,
                tangent_mask is not None,
                weight_decay,
                out_velocity is not None,
                self.unit,
                self.max_step,
                self.limits,
                self.limits is not None,
            ],
            outputs=[out._x, out_velocity],
            device=self.device,
        )
        return out

    def difference(self, other: "VectorVar", out: Optional[ArrayLike] = None) -> ArrayLike:
        if out is None:
            out = wp.empty_like(self._x)
        wp.launch(
            _difference_vector_kernel, dim=self._x.shape, inputs=[self._x, other._x], outputs=[out], device=self.device
        )
        return out

    @wp.func
    def _load(args: _VectorThread, problem: int, thread: int) -> float:
        return args.x[problem, wp.min(thread, args.x.shape[1] - 1)]

    @wp.func
    def _store(args: _VectorThread, problem: int, thread: int, value: float):
        if thread < args.x.shape[1]:
            args.x[problem, thread] = value

    @wp.func
    def _precompute(args: _VectorThread, thread: int, first_thread: int, value: float) -> float:
        return value

    @wp.func
    def _state(a: _VectorThread, b: int, n: int, t: int, t0: int, w: Any, h: int, q: float, f: float) -> _VectorThread:
        m = wp.where(h != 0, w[wp.min(t, a.x.shape[1] - 1) * h], 1.0)  # its mask (`w`, if `h`)
        return _VectorThread(x=a.x, thread=t, first_thread=t0, q=q, mask=m, wide=int(a.x.shape[1] > 32), problem=b)

    @wp.func
    def _integrate(
        a: _VectorThread, q: float, step: Any, w: Any, h: int, clamp: int, lims: Any, t: int, t0: int
    ) -> Tuple[float, Any]:
        m = wp.where(h != 0, w[wp.min(t, a.x.shape[1] - 1) * h], 1.0)  # the masked step, as `integrate` takes it
        return q + m * step[0], step * m

    @wp.func
    def stage(k: _VectorThread):
        """The problem's entries made readable on any lane by `value` (every lane calls it: its own entry staged)."""
        _vector_values(1, k.thread, k.thread, k.q, k.wide)

    @wp.func
    def value(k: _VectorThread, j: int) -> float:
        """Entry `j` of the problem's vector, after `stage`, on any lane."""
        return _vector_values(0, k.thread, j, 0.0, k.wide)

    def load_func(self) -> Optional[Tuple[Any, Any]]:
        return self.precompute_func(func=0)

    def store_func(self) -> Optional[Tuple[Any, Any]]:
        return self.precompute_func(func=1)

    def integrate_func(self, width: int) -> Optional[Tuple[Any, Any]]:
        return self.precompute_func(func=4)

    def precompute_func(self, evaluate_jacobians: bool = False, func: int = 2) -> Optional[Tuple[Any, Any]]:
        if not 1 <= self.tangent_dim <= 1024 or (self.unit, self.max_step) != (1.0, 0.0) or self.limits is not None:
            return None
        if self.__dict__.get("_args_x") is not self._x:  # the same args while `x` is
            self._args, self._args_x = _VectorThread(), self._x
            self._args.x = self._x
        funcs = (VectorVar._load, VectorVar._store, VectorVar._precompute, VectorVar._state, VectorVar._integrate)
        return funcs[3 if evaluate_jacobians else func], self._args

    def copy_settings(self, other: "VectorVar"):
        super().copy_settings(other)
        self.unit, self.max_step, self.limits = other.unit, other.max_step, other.limits

    def settings_key(self) -> tuple:
        limits = None if self.limits is None else (self.limits.ptr, self.limits.shape)
        return (*super().settings_key(), self.unit, self.max_step, limits)

    def gather(self, indices: ArrayLike, out: Optional["VectorVar"] = None) -> "VectorVar":
        if out is None:
            return VectorVar(gather(self._x, indices), self.unit, self.max_step, self.limits)
        gather(self._x, indices, out._x)
        out.unit, out.max_step, out.limits = self.unit, self.max_step, self.limits  # (L-BFGS's trials step with them)
        return out

    def accept(self, accept_mask: ArrayLike, proposed: "VectorVar") -> "VectorVar":
        masked_copy(accept_mask, proposed._x, self._x)
        return self

    def clamp_limits(self, fused: bool = False) -> Optional[Tuple[wp.array, wp.array]]:
        return None if self.limits is None else (self._x, self.limits)


__all__ = ["Var", "VarValues", "VectorVar"]
