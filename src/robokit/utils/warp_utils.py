# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportRedeclaration=false
import inspect
from typing import Any, Optional, Sequence, Union

import numpy as np
import warp as wp
from warp.types import matrix, vector


# wp.Device is public in newer Warp; older versions (e.g. 1.10) only expose wp.context.Device.
wp_device_type = wp.Device if hasattr(wp, "Device") else wp.context.Device


def resolve_device(device: Optional[wp_device_type] = None) -> wp_device_type:
    """Resolve the device; None selects "cuda" (honoring ScopedDevice) when available, else CPU.

    Example:
        >>> resolve_device("cpu").is_cpu
        True
    """
    return wp.get_device(device if device is not None else ("cuda" if wp.is_cuda_available() else "cpu"))


class wp_vec6f(vector(length=6, dtype=wp.float32)):
    pass


class wp_vec7f(vector(length=7, dtype=wp.float32)):
    pass


class wp_mat66f(matrix(shape=(6, 6), dtype=wp.float32)):
    pass


wp_vec6 = wp_vec6f
wp_vec7 = wp_vec7f
wp_mat66 = wp_mat66f
wp_vec21 = vector(length=21, dtype=wp.float32)  # a 6x6 matrix's lower triangle, row by row
wp_vec1 = vector(length=1, dtype=wp.float32)  # a thread's one tangent entry (a fused variable's value or step)
wp_mat37 = matrix(shape=(3, 7), dtype=wp.float32)  # a point's derivative: this thread's entry, the shared six


def vector_constant(values: Sequence[Any], dtype: Any = wp.int32) -> Any:
    """`values` as a Warp vector a kernel captures as a constant, its unrolled loops indexing it (not `wp.static`).

    Example:
        >>> print(vector_constant((3, 1, 2)), vector_constant([0.5], wp.float32))
        [3, 1, 2] [0.5]
    """
    values = [*values] or [0]
    if dtype is wp.int32:  # (a mask's 32 bits past 2³¹ too)
        values = [(int(v) + (1 << 31)) % (1 << 32) - (1 << 31) for v in values]
    return vector(length=len(values), dtype=dtype)(*values)


# --- kernels (Warp 1.10 takes no launch_bounds: `group_sum`, in every fused kernel, bounds its module's) ---
_BOUND_KERNELS = (
    ""
    if "launch_bounds" in inspect.signature(wp.kernel).parameters
    else """
#if defined(__CUDA_ARCH__) && !defined(WP_KERNEL_BOUNDS)
#define WP_KERNEL_BOUNDS
#undef __global__
#define __global__ __location__(global) __launch_bounds__(WP_TILE_BLOCK_DIM)
#endif
"""
)


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    float v = x;
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
#else
    return x;
#endif
"""
)
def warp_sum(x: float) -> float:
    """The sum of `x` over the 32 lanes of a CUDA warp; `x` itself on CPU, where a kernel runs one lane per row."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    float v = x;
    for (int offset = (width < 32 ? width : 32) >> 1; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
    if (width > 32) {  // a group of whole warps: their sums through shared memory, every thread of the block here
        __shared__ float warp_sums[32];
        const int group = width;
        __syncthreads();
        if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = (threadIdx.x / group) * (group >> 5); i < (threadIdx.x / group + 1) * (group >> 5); ++i) v += warp_sums[i];
    }
    return v;
#else
    return x;
#endif
"""
    + _BOUND_KERNELS
)
def group_sum(x: float, width: int) -> float: ...


@wp.func
def group_sum(v: wp_vec6, width: int) -> wp_vec6:  # noqa: F811
    for i in range(6):
        v[i] = group_sum(v[i], width)
    return v


@wp.func
def group_sum(v: wp_vec21, width: int) -> wp_vec21:  # noqa: F811
    """The sum of `v` (a float, vec6 or vec21) over each aligned group of `width` threads (a power of two)."""
    for i in range(21):
        v[i] = group_sum(v[i], width)
    return v


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    float v = x;
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
#else
    return x;
#endif
"""
)
def warp_max(x: float) -> float:
    """The maximum of `x` over the 32 lanes of a CUDA warp; `x` itself on CPU, where a kernel runs one lane per row."""
    ...


# lane j's sum of v[j] over the block's warps as `t` (a lane's own on one warp: returned)
_ROW_SUM32 = """
    // each shuffle halves the values a lane carries, so lane j ends with its warp's sum of v[j]; each warp adds the warps'
    __shared__ float partial[(WP_TILE_BLOCK_DIM + 31) / 32][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float x[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) x[k] = v.c[k];
    #define ROBOKIT_HALVE(H)                                                                       \
        _Pragma("unroll") for (int k = 0; k < H; ++k) {                                            \
            const float keep = lane & H ? x[k + H] : x[k];                                         \
            x[k] = keep + __shfl_xor_sync(0xffffffff, lane & H ? x[k] : x[k + H], H);              \
        }
    ROBOKIT_HALVE(16) ROBOKIT_HALVE(8) ROBOKIT_HALVE(4) ROBOKIT_HALVE(2) ROBOKIT_HALVE(1)
    #undef ROBOKIT_HALVE
    if (blockDim.x <= 32) {  // one warp: no shared memory
        __syncwarp();
        return x[0];
    }
    __syncthreads();
    partial[warp][lane] = x[0];
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) t += partial[w][lane];
"""


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)"""
    + _ROW_SUM32
    + """    return t;
#else
    return v[0];
#endif
"""
)
def row_sum32(v: wp.types.vector(length=32, dtype=wp.float32)) -> float:
    """CUDA row sum of `v[j]` over the block's whole warps (lane j's identical bits for `warp_shuffle`), a barrier."""
    ...


@wp.func
def row_sum32(v: wp.types.vector(length=32, dtype=wp.float32), width: int) -> float:  # noqa: F811
    """`row_sum32` over each group of `width` threads: the block's."""
    return row_sum32(v)  # pyright: ignore[reportCallIssue, reportReturnType]


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)"""
    + _ROW_SUM32.split("    if (blockDim.x <= 32)", maxsplit=1)[0]
    + """    return x[0];
#else
    return v[0];
#endif
"""
)
def warp_row_sum32(v: wp.types.vector(length=32, dtype=wp.float32), width: int) -> float:
    """`row_sum32` over the CUDA warp alone, a group of `width` 32 threads in a larger block."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffff, x, lane);
#else
    return x;
#endif
"""
)
def warp_shuffle(x: float, lane: int) -> float:
    """`x` of the given lane of the CUDA warp; `x` itself on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffff, x, lane);
#else
    return x;
#endif
"""
)
def warp_shuffle(x: int, lane: int) -> int:  # noqa: F811
    ...


@wp.func
def warp_shuffle(v: wp.vec3, lane: int) -> wp.vec3:  # noqa: F811
    return wp.vec3(warp_shuffle(v[0], lane), warp_shuffle(v[1], lane), warp_shuffle(v[2], lane))


@wp.func
def warp_shuffle(v: wp_vec6, lane: int) -> wp_vec6:  # noqa: F811
    out = wp_vec6()
    for k in range(6):
        out[k] = warp_shuffle(v[k], lane)
    return out


@wp.func
def warp_shuffle(v: wp_vec7, lane: int) -> wp_vec7:  # noqa: F811
    """`x` of the given thread of the CUDA warp (a float, int, vec3, vec6 or vec7); `x` itself on CPU."""
    out = wp_vec7()
    for k in range(7):
        out[k] = warp_shuffle(v[k], lane)
    return out


_BLOCK_SHUFFLE = """
#if defined(__CUDA_ARCH__)
    __shared__ decltype(x) values[WP_TILE_BLOCK_DIM];
    __syncthreads();
    values[threadIdx.x] = x;
    __syncthreads();
    return values[lane];
#else
    return x;
#endif
"""


@wp.func_native(_BLOCK_SHUFFLE)
def block_shuffle(x: float, lane: int) -> float:
    """`x` of the given thread of the CUDA block, through shared memory (every thread of the block here); `x` on CPU."""
    ...


@wp.func_native(_BLOCK_SHUFFLE)
def block_shuffle(x: int, lane: int) -> int:  # noqa: F811
    ...


@wp.func
def block_shuffle(v: wp.vec3, lane: int) -> wp.vec3:  # noqa: F811
    return wp.vec3(block_shuffle(v[0], lane), block_shuffle(v[1], lane), block_shuffle(v[2], lane))


@wp.func
def block_shuffle(v: wp_vec6, lane: int) -> wp_vec6:  # noqa: F811
    out = wp_vec6()
    for k in range(6):
        out[k] = block_shuffle(v[k], lane)
    return out


@wp.func
def block_shuffle(v: wp_vec7, lane: int) -> wp_vec7:  # noqa: F811
    """`v` of block thread `lane` (a float, int, vec3, vec6 or vec7), an entry at a time (for Warp 1.10's natives)."""
    out = wp_vec7()
    for k in range(7):
        out[k] = block_shuffle(v[k], lane)
    return out


def group_shuffle(width: int) -> Any:
    """A problem's shuffle of `width` threads (lane: its first plus one): `warp_shuffle`, past a warp `block_shuffle`.

    Example:
        >>> group_shuffle(32) is warp_shuffle, group_shuffle(64) is block_shuffle
        (True, True)
    """
    return warp_shuffle if width <= 32 else block_shuffle


@wp.func_native(
    """
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return (int)__reduce_max_sync(0xffffffff, (unsigned)x);
#elif defined(__CUDA_ARCH__)
    unsigned v = (unsigned)x;  // before sm_80: a butterfly
    for (int m = 16; m > 0; m >>= 1) v = max(v, (unsigned)__shfl_xor_sync(0xffffffff, (int)v, m));
    return (int)v;
#else
    return x;
#endif
"""
)
def warp_max(x: int) -> int:  # noqa: F811
    """The maximum of `x` over the 32 threads of a CUDA warp (an int compared as unsigned); `x` itself on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __shared__ float values[32];
    __shared__ int threads[32];
    float v = x;
    int k = threadIdx.x;
    for (int offset = 16; offset > 0; offset >>= 1) {  // lane 0 ends with its warp's first thread of the largest
        const float other = __shfl_down_sync(0xffffffff, v, offset);
        const int other_k = __shfl_down_sync(0xffffffff, k, offset);
        if (other > v) { v = other; k = other_k; }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { values[threadIdx.x >> 5] = v; threads[threadIdx.x >> 5] = k; }
    __syncthreads();
    v = values[0];
    k = threads[0];
    for (int w = 1; w < (blockDim.x + 31) >> 5; ++w) if (values[w] > v) { v = values[w]; k = threads[w]; }
    return k;
#else
    return 0;
#endif
"""
)
def block_argmax(x: float) -> int:
    """The block's first thread holding the largest `x`, as `wp.tile_argmax` picks it (all call it); 0 on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return (int)__ballot_sync(0xffffffff, p != 0);
#else
    return p != 0;
#endif
"""
)
def warp_ballot(p: int) -> int:
    """The CUDA warp's threads where `p` is nonzero, as bits; ``p != 0`` on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    if (width > 32) {  // every thread of the block here
        __shared__ int top;
        __syncthreads();
        if (threadIdx.x == 0) top = x;
        __syncthreads();
        atomicMax(&top, x);
        __syncthreads();
        return top;
    }
    int v = x;
    for (int m = 16; m > 0; m >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, m));
    return v;
#else
    return x;
#endif
"""
)
def group_max(x: int, width: int) -> int:
    """The largest `x` over the warp, or the block when a group spans warps (`width` > 32); `x` itself on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    const unsigned b = __ballot_sync(0xffffffff, p != 0);
    const int lane = threadIdx.x & 31;
    if (width <= 32) {  // the group's lanes in its warp
        const int at = lane - lane % width, i = lane - at;
        const unsigned g = width == 32 ? b : (b >> at) & ((1u << width) - 1u);
        return wp::vec2i(__popc(g & ((1u << i) - 1u)), __popc(g));
    }
    __shared__ int counts[32];  // every thread of the block here: each warp's count
    __syncthreads();
    if (lane == 0) counts[threadIdx.x >> 5] = __popc(b);
    __syncthreads();
    const int w = threadIdx.x >> 5, w0 = w - (int)(threadIdx.x % width) / 32;
    int before = __popc(b & ((1u << lane) - 1u)), total = 0;
    for (int v = w0; v < w0 + width / 32; ++v) {
        total += counts[v];
        before += v < w ? counts[v] : 0;
    }
    return wp::vec2i(before, total);
#else
    return wp::vec2i(0, p != 0);
#endif
"""
)
def group_count(p: int, width: int) -> wp.vec2i:
    """The group's threads (`width`, aligned) with `p` nonzero: those before this one, and all; CPU: (0, p != 0)."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    float v = d;
    int k = i;
    for (int m = (width < 32 ? width : 32) >> 1; m > 0; m >>= 1) {  // within the warp, by halves
        const float ov = __shfl_xor_sync(0xffffffff, v, m);
        const int ok = __shfl_xor_sync(0xffffffff, k, m);
        if (ov < v || (ov == v && ok < k)) {
            v = ov;
            k = ok;
        }
    }
    if (width > 32) {  // every thread of the block here: the group's warps' least
        __shared__ float vs[32];
        __shared__ int ks[32];
        __syncthreads();
        if ((threadIdx.x & 31) == 0) {
            vs[threadIdx.x >> 5] = v;
            ks[threadIdx.x >> 5] = k;
        }
        __syncthreads();
        const int w0 = (int)(threadIdx.x - threadIdx.x % width) >> 5;
        v = vs[w0];
        k = ks[w0];
        for (int w = w0 + 1; w < w0 + width / 32; ++w) {
            if (vs[w] < v || (vs[w] == v && ks[w] < k)) {
                v = vs[w];
                k = ks[w];
            }
        }
    }
    return k;
#else
    return i;
#endif
"""
)
def group_least(d: float, i: int, width: int) -> int:
    """The `i` of the least `d` over the group's threads (`width`, aligned; ties: the least `i`); `i` on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    const unsigned b = __ballot_sync(0xffffffff, p != 0);
    const int lane = threadIdx.x & 31;
    if (width < 32)
        return (int)((b >> (lane - lane % width)) & ((1u << width) - 1u));
    if (width == 32)
        return (int)b;
    __shared__ unsigned bs[32];  // every thread of the block here: the group's first warp's
    __syncthreads();
    if (lane == 0) bs[threadIdx.x >> 5] = b;
    __syncthreads();
    return (int)bs[(threadIdx.x - threadIdx.x % width) >> 5];
#else
    return p != 0;
#endif
"""
)
def group_bits(p: int, width: int) -> int:
    """The group's threads (`width`, aligned; its first 32) with `p` nonzero, as bits; ``p != 0`` on CPU."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return width > 32 ? __syncthreads_and(p != 0) : __all_sync(0xffffffff, p != 0);
#else
    return p != 0;
#endif
"""
)
def group_all(p: int, width: int) -> int:
    """Whether `p` holds on every thread of the warp, or of the block when a group spans warps (`width` > 32)."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
"""
)
def warp_sync():
    """Wait for every thread of the CUDA warp."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __popc((unsigned)x);
#else
    int n = 0;
    for (int i = 0; i < 32; ++i) n += (x >> i) & 1;
    return n;
#endif
"""
)
def popcount(x: int) -> int:
    """The number of set bits of `x`."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __ffs(x) - 1;
#else
    for (int i = 0; i < 32; ++i) if (x & (1 << i)) return i;
    return -1;
#endif
"""
)
def lowest_bit(x: int) -> int:
    """The index of the lowest set bit of `x`, -1 for none."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
"""
)
def row_sync():
    """Wait for every thread of the row; memory written before is visible to every thread after."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    if (width > 32) __syncthreads(); else __syncwarp();
#endif
"""
)
def group_sync(width: int):
    """Wait for the warp's threads (the block's past a warp, `width` > 32); what they wrote before is visible after."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // the launch's rows: max(32, width) threads
    return ((int)(i % width) / threads + copies - offset) % copies;
#else
    return 0;
#endif
"""
)
def group_copy(width: int, threads: int, copies: int, offset: int) -> int:
    """This thread's copy among its group's `copies` of `threads` threads (`width` in all), from copy `offset` on."""
    ...


@wp.func
def group_range(x: Any, n: int, copies: int, lanes: int, copy: int) -> wp.vec3i:
    """(first, step, rounds): `n` items, ``first + m * step`` for m < rounds, on `x`'s lane of `copy` (CPU: 0, 1, n)."""
    step = copies * lanes
    return wp.vec3i(copy * lanes + wp.where(lanes > 1, x.thread, 0), step, (n + step - 1) // step)  # pyright: ignore[reportCallIssue]


@wp.func
def group_slot(t: int, scope: int, threads: int, width: int) -> int:
    """Lane `t`'s `width`-lane group's shared-memory slot: `threads // width` slots each `scope` lanes (0: one set)."""
    s = int(0)
    if scope > 0:
        s = t // scope * (threads // width)
    return s + t % threads // width


@wp.func_native("((decltype(v)*)t.data.ptr)[i] = v;")
def put(t: Any, i: int, v: Any):
    """Shared-memory tile `t`'s flat element `i` set to `v` (its dtype), unsynced: `group_sync` before reading."""
    ...


class Native:
    """`@Native.func_native(snippet, name)`: a native stub named `name` first (Warp reads its return type off it)."""

    @staticmethod
    def func_native(snippet: str, name: str) -> Any:
        def register(f: Any) -> Any:
            f.__name__ = f.__qualname__ = name
            return wp.func_native(snippet)(f)

        return register


@wp.func_native("union { int i; float f; } u; u.i = x; return u.f;")
def int_bits(x: int) -> float:
    """`x`'s bits as a float, to carry an int exactly where floats go (`float_bits` reads it back)."""
    ...


@wp.func_native("union { int i; float f; } u; u.f = x; return u.i;")
def float_bits(x: float) -> int:
    """`x`'s bits as an int (`int_bits`' inverse)."""
    ...


_COPIES: dict = {}  # `across_copies`' functions, by their sync, widths and length
# `across_copies`' combine: a sum, or (deepest) the greater first, ties by the second's bits as an int (`int_bits`)
_COMBINE = """
#define ROBOKIT_COMBINE(s, c) \
    if (!deepest) s = make_float4(s.x + c.x, s.y + c.y, s.z + c.z, s.w + c.w); \
    else if (c.x > s.x || (c.x == s.x && __float_as_int(c.y) >= 0 && \
                           (__float_as_int(s.y) < 0 || __float_as_int(c.y) < __float_as_int(s.y)))) s = c;
"""


@wp.func_native(
    "#if defined(__CUDA_ARCH__)"
    + _COMBINE
    + """
    if (op != 2) return v;
    float4 s = make_float4(v.c[0], v.c[1], v.c[2], v.c[3]);
    for (int offset = threads; offset < width; offset <<= 1) {  // a butterfly: every copy the same, bit for bit
        const float4 c = make_float4(__shfl_xor_sync(0xffffffff, s.x, offset), __shfl_xor_sync(0xffffffff, s.y, offset),
                                     __shfl_xor_sync(0xffffffff, s.z, offset), __shfl_xor_sync(0xffffffff, s.w, offset));
        ROBOKIT_COMBINE(s, c)
    }
    #undef ROBOKIT_COMBINE
    return wp::vec4(s.x, s.y, s.z, s.w);
#else
    return v;
#endif
"""
)
def _warp_copies(op: int, k: int, v: wp.vec4, width: int, threads: int, deepest: int) -> wp.vec4:
    """`across_copies`' four floats in a warp's shuffles, on reading them (op 2)."""
    ...


@wp.func_native(
    "#if defined(__CUDA_ARCH__)"
    + _COMBINE
    + """
    if (op != 2) return v;
    __shared__ float4 values[WP_TILE_BLOCK_DIM];
    __syncthreads();
    values[threadIdx.x] = make_float4(v.c[0], v.c[1], v.c[2], v.c[3]);
    __syncthreads();
    const int first = threadIdx.x - threadIdx.x % width + threadIdx.x % threads;  // copy 0's thread t
    float4 s = values[first];
    for (int i = threads; i < width; i += threads) {
        const float4 c = values[first + i];
        ROBOKIT_COMBINE(s, c)
    }
    #undef ROBOKIT_COMBINE
    return wp::vec4(s.x, s.y, s.z, s.w);
#else
    return v;
#endif
"""
)
def _block_copies(op: int, k: int, v: wp.vec4, width: int, threads: int, deepest: int) -> wp.vec4:
    """`across_copies`' four floats in a block's shared memory, read with op 2: one array for every call in a kernel."""
    ...


def across_copies(width: int, threads: int, n: int = 4) -> Any:
    """``f(v, deepest) -> v``: thread t's `n` floats over every copy's thread t, in copy order.

    Args:
        width: The copies' threads in all, in a block (a warp's or less: shuffles; more: the block's shared memory).
        threads: A copy's threads.
        n: The floats, four at a time: their sum, or (`deepest`) the four of greatest first (ties: least second >= 0).
    """
    sync = "warp" if width <= 32 else "block"
    key = (sync, width, threads, n)
    if key in _COPIES:
        return _COPIES[key]
    K, V = n // 4, wp.types.vector(length=n, dtype=wp.float32)
    native = _warp_copies if sync == "warp" else _block_copies

    def f(v: V, deepest: int) -> V:
        r = v
        for k in range(K):
            x = native(2, k, wp.vec4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]), width, threads, deepest)
            for c in range(4):
                r[4 * k + c] = x[c]
        return r

    f.__name__ = f.__qualname__ = f"_across_copies_{sync}_{width}_{threads}_{n}"
    _COPIES[key] = wp.func(f)
    return _COPIES[key]


@wp.kernel
def seed_rand_states_kernel(seed: wp.int32, out_rand_states: wp.array1d(dtype=wp.uint32)):
    """Give each batch element an independent RNG state derived from one seed."""
    tid = wp.tid()
    out_rand_states[tid] = wp.uint32(seed + tid * 1099087573)


_GATHER_2D_KERNELS: dict = {}  # by dtype


def _get_gather_2d_kernel(dtype: Any) -> Any:
    """A 2D gather named by its dtype: Warp's CPU replay finds kernels by name, so a generic one's dtypes would mix."""
    if dtype not in _GATHER_2D_KERNELS:

        def gather_2d(
            source: wp.array2d(dtype=dtype), indices: wp.array1d(dtype=wp.int32), out: wp.array2d(dtype=dtype)
        ):
            tid, j = wp.tid()  # pyright: ignore[reportAssignmentType]
            out[tid, j] = source[indices[tid], j]

        gather_2d.__name__ = gather_2d.__qualname__ = f"_gather_2d_{dtype.__name__}_kernel"
        _GATHER_2D_KERNELS[dtype] = wp.kernel(module="unique")(gather_2d)
    return _GATHER_2D_KERNELS[dtype]


@wp.kernel
def _gather_3d_kernel(
    source: wp.array3d(dtype=Any),
    indices: wp.array1d(dtype=wp.int32),
    out: wp.array3d(dtype=Any),
):
    tid, i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[tid, i, j] = source[indices[tid], i, j]


@wp.kernel
def _gather_4d_kernel(
    source: wp.array4d(dtype=Any),
    indices: wp.array1d(dtype=wp.int32),
    out: wp.array4d(dtype=Any),
):
    tid, i, j, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[tid, i, j, k] = source[indices[tid], i, j, k]


@wp.kernel
def _repeat_first_dim_1d_kernel(
    source: wp.array1d(dtype=Any),
    repeats: wp.int32,
    out: wp.array1d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid // int(repeats)  # pyright: ignore[reportOperatorIssue]
    out[tid] = source[src_idx]


@wp.kernel
def _repeat_first_dim_2d_kernel(
    source: wp.array2d(dtype=Any),
    repeats: wp.int32,
    out: wp.array2d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid // int(repeats)  # pyright: ignore[reportOperatorIssue]
    num_cols = out.shape[1]
    for j in range(num_cols):
        out[tid, j] = source[src_idx, j]


@wp.kernel
def _repeat_first_dim_3d_kernel(
    source: wp.array3d(dtype=Any),
    repeats: wp.int32,
    out: wp.array3d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid // int(repeats)  # pyright: ignore[reportOperatorIssue]
    dim1 = out.shape[1]
    dim2 = out.shape[2]
    for j in range(dim1):
        for k in range(dim2):
            out[tid, j, k] = source[src_idx, j, k]


@wp.kernel
def _repeat_first_dim_4d_kernel(
    source: wp.array4d(dtype=Any),
    repeats: wp.int32,
    out: wp.array4d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid // int(repeats)  # pyright: ignore[reportOperatorIssue]
    dim1 = out.shape[1]
    dim2 = out.shape[2]
    dim3 = out.shape[3]
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                out[tid, i, j, k] = source[src_idx, i, j, k]


@wp.kernel
def _tile_1d_kernel(
    source: wp.array1d(dtype=Any),
    repeats: wp.int32,
    out: wp.array1d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid % int(source.shape[0])  # pyright: ignore[reportOperatorIssue]
    out[tid] = source[src_idx]


@wp.kernel
def _tile_2d_kernel(
    source: wp.array2d(dtype=Any),
    repeats: wp.int32,
    out: wp.array2d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid % int(source.shape[0])  # pyright: ignore[reportOperatorIssue]
    num_cols = out.shape[1]
    for j in range(num_cols):
        out[tid, j] = source[src_idx, j]


@wp.kernel
def _tile_3d_kernel(
    source: wp.array3d(dtype=Any),
    repeats: wp.int32,
    out: wp.array3d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid % int(source.shape[0])  # pyright: ignore[reportOperatorIssue]
    dim1 = out.shape[1]
    dim2 = out.shape[2]
    for j in range(dim1):
        for k in range(dim2):
            out[tid, j, k] = source[src_idx, j, k]


@wp.kernel
def _tile_4d_kernel(
    source: wp.array4d(dtype=Any),
    repeats: wp.int32,
    out: wp.array4d(dtype=Any),
):
    tid = wp.tid()
    src_idx = tid % int(source.shape[0])  # pyright: ignore[reportOperatorIssue]
    dim1 = out.shape[1]
    dim2 = out.shape[2]
    dim3 = out.shape[3]
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                out[tid, i, j, k] = source[src_idx, i, j, k]


@wp.kernel
def _stack_1d_kernel(
    src: wp.array1d(dtype=Any),
    out: wp.array2d(dtype=Any),
    stack_idx: int,
    axis: int,
):
    i = wp.tid()
    if axis == 0:
        out[stack_idx, i] = src[i]
    else:
        out[i, stack_idx] = src[i]


@wp.kernel
def _stack_2d_kernel(
    src: wp.array2d(dtype=Any),
    out: wp.array3d(dtype=Any),
    stack_idx: int,
    axis: int,
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if axis == 0:
        out[stack_idx, i, j] = src[i, j]
    elif axis == 1:
        out[i, stack_idx, j] = src[i, j]
    else:
        out[i, j, stack_idx] = src[i, j]


@wp.kernel
def _stack_3d_kernel(
    src: wp.array3d(dtype=Any),
    out: wp.array4d(dtype=Any),
    stack_idx: int,
    axis: int,
):
    i, j, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    if axis == 0:
        out[stack_idx, i, j, k] = src[i, j, k]
    elif axis == 1:
        out[i, stack_idx, j, k] = src[i, j, k]
    elif axis == 2:
        out[i, j, stack_idx, k] = src[i, j, k]
    else:
        out[i, j, k, stack_idx] = src[i, j, k]


@wp.kernel
def _masked_copy_2d_kernel(
    mask: wp.array1d(dtype=wp.int32),
    source: wp.array2d(dtype=Any),
    out: wp.array2d(dtype=Any),
):
    tid, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mask[tid] == 1:
        out[tid, j] = source[tid, j]


@wp.kernel
def _masked_copy_3d_kernel(
    mask: wp.array1d(dtype=wp.int32),
    source: wp.array3d(dtype=Any),
    out: wp.array3d(dtype=Any),
):
    tid, i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mask[tid] == 1:
        out[tid, i, j] = source[tid, i, j]


@wp.kernel
def _masked_copy_kernel(
    mask: wp.array1d(dtype=wp.int32),
    source: wp.array4d(dtype=Any),
    out: wp.array4d(dtype=Any),
):
    tid, i, j, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mask[tid] == 1:
        out[tid, i, j, k] = source[tid, i, j, k]


# Overload the generic kernels for every dtype robokit uses up front.
for _kernel in [k for k in list(globals().values()) if isinstance(k, wp.Kernel) and k.is_generic]:
    # A later overload would rehash the module, keying Warp's kernel cache on which dtypes a process launched first.
    _generic_args = [a for a in _kernel.adj.args if getattr(a.type, "dtype", None) is Any]
    for _dtype in (wp.float32, wp.int32, wp.uint32, wp.vec3f, wp_vec7f):
        wp.overload(_kernel, {a.label: wp.array(dtype=_dtype, ndim=a.type.ndim) for a in _generic_args})


# --- public functions ------------------------------------------------------
def masked_copy(mask: wp.array, src: wp.array, out: wp.array) -> wp.array:
    """Masked copy: `out[i] = src[i]` where `mask[i] == 1`, unchanged otherwise.

    Args:
        mask: 1D int32 array of 0/1 flags, shape [N].
        src: Array to copy from, shape [N, ...].
        out: Array to copy into (modified in-place), shape [N, ...].

    Returns:
        out array (modified in-place).

    Example:
        >>> out = wp.zeros(3, dtype=wp.int32)
        >>> masked_copy(wp.array([1, 0, 1], dtype=wp.int32), wp.array([7, 8, 9], dtype=wp.int32), out).numpy().tolist()
        [7, 0, 9]
    """
    batch_size = mask.shape[0]
    device = src.device

    if src.ndim == 1:
        src_2d = src.reshape((src.shape[0], 1))
        dst_2d = out.reshape((out.shape[0], 1))
        wp.launch(_masked_copy_2d_kernel, dim=(batch_size, 1), inputs=[mask, src_2d, dst_2d], device=device)
    elif src.ndim == 2:
        wp.launch(_masked_copy_2d_kernel, dim=(batch_size, src.shape[1]), inputs=[mask, src, out], device=device)
    elif src.ndim == 3:
        wp.launch(
            _masked_copy_3d_kernel, dim=(batch_size, src.shape[1], src.shape[2]), inputs=[mask, src, out], device=device
        )
    elif src.ndim == 4:
        wp.launch(
            _masked_copy_kernel,
            dim=(batch_size, src.shape[1], src.shape[2], src.shape[3]),
            inputs=[mask, src, out],
            device=device,
        )
    else:
        raise ValueError(f"masked_copy() only supports 1D, 2D, 3D, or 4D arrays, got ndim={src.ndim}")

    return out


def gather(source: wp.array, indices: wp.array, out: Optional[wp.array] = None) -> wp.array:
    """Gather first-axis rows by indices, equivalent to np.take(source, indices, axis=0) or source[indices].

    Args:
        source: Source array with shape [N, ...] to gather from.
        indices: 1D int32 array of row indices to gather, shape [M].
        out: Optional pre-allocated destination array with shape [M, ...].

    Returns:
        Gathered array with shape [M, ...] where M = len(indices).

    Example:
        >>> source = wp.array([[1, 2], [3, 4], [5, 6]], dtype=wp.int32)
        >>> gather(source, wp.array([2, 0], dtype=wp.int32)).numpy().tolist()
        [[5, 6], [1, 2]]
    """
    num_gather = indices.shape[0]
    device = source.device

    if out is None:
        out_shape = (num_gather, *source.shape[1:])
        out = wp.empty(out_shape, dtype=source.dtype, device=device, requires_grad=source.requires_grad)

    if source.ndim == 1:
        source_2d = source.reshape((source.shape[0], 1))
        dest_2d = out.reshape((num_gather, 1))
        kernel = _get_gather_2d_kernel(source.dtype)
        wp.launch(kernel, dim=(num_gather, 1), inputs=[source_2d, indices, dest_2d], device=device)
    elif source.ndim == 2:
        kernel = _get_gather_2d_kernel(source.dtype)
        wp.launch(kernel, dim=(num_gather, source.shape[1]), inputs=[source, indices, out], device=device)
    elif source.ndim == 3:
        wp.launch(
            _gather_3d_kernel,
            dim=(num_gather, source.shape[1], source.shape[2]),
            inputs=[source, indices, out],
            device=device,
        )
    elif source.ndim == 4:
        wp.launch(
            _gather_4d_kernel,
            dim=(num_gather, source.shape[1], source.shape[2], source.shape[3]),
            inputs=[source, indices, out],
            device=device,
        )
    else:
        raise ValueError(f"gather() only supports 1D, 2D, 3D, or 4D arrays, got ndim={source.ndim}")

    return out


def repeat(array: wp.array, repeats: int, out: Optional[wp.array] = None) -> wp.array:
    """Repeat each first-axis element `repeats` times contiguously, as np.repeat(array, repeats, axis=0).

    Args:
        array: Source array with shape [N, ...].
        repeats: Number of times to repeat each element.
        out: Optional pre-allocated destination array with shape [N*repeats, ...].

    Example:
        >>> repeat(wp.array([10, 20], dtype=wp.int32), 3).numpy().tolist()
        [10, 10, 10, 20, 20, 20]
    """
    if repeats < 1:
        raise ValueError("repeat requires repeats >= 1")

    device = array.device
    out_shape = (array.shape[0] * repeats, *array.shape[1:])
    if out is None:
        out = wp.empty(out_shape, dtype=array.dtype, device=device, requires_grad=array.requires_grad)

    if array.ndim == 1:
        wp.launch(
            _repeat_first_dim_1d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 2:
        wp.launch(
            _repeat_first_dim_2d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 3:
        wp.launch(
            _repeat_first_dim_3d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 4:
        wp.launch(
            _repeat_first_dim_4d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    else:
        raise ValueError(f"repeat() only supports 1D, 2D, 3D, or 4D arrays, got ndim={array.ndim}")

    return out


def tile(array: wp.array, repeats: int) -> wp.array:
    """Repeat the whole first dimension `repeats` times, as np.tile(array, (repeats, 1, ...)).

    Example:
        >>> tile(wp.array([10, 20], dtype=wp.int32), 3).numpy().tolist()
        [10, 20, 10, 20, 10, 20]
    """
    if repeats < 1:
        raise ValueError("tile requires repeats >= 1")

    device = array.device
    out_shape = (array.shape[0] * repeats, *array.shape[1:])
    out = wp.empty(out_shape, dtype=array.dtype, device=device, requires_grad=array.requires_grad)

    if array.ndim == 1:
        wp.launch(
            _tile_1d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 2:
        wp.launch(
            _tile_2d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 3:
        wp.launch(
            _tile_3d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    elif array.ndim == 4:
        wp.launch(
            _tile_4d_kernel,
            dim=out_shape[0],
            inputs=[array, repeats, out],
            device=device,
        )
    else:
        raise ValueError(f"tile() only supports 1D, 2D, 3D, or 4D arrays, got ndim={array.ndim}")

    return out


def stack(arrays: Sequence[wp.array], axis: int = 0, out: Optional[wp.array] = None) -> wp.array:
    """Stack equal-shape/dtype arrays on a new axis, like np.stack; support 1D-3D inputs.

    Args:
        arrays: Sequence of arrays with identical shape and dtype.
        axis: Position of the new dimension in the output (default 0).
        out: Optional pre-allocated destination array.

    Example:
        >>> a, b = wp.array([1, 2], dtype=wp.int32), wp.array([3, 4], dtype=wp.int32)
        >>> stack([a, b]).numpy().tolist()
        [[1, 2], [3, 4]]
        >>> stack([a, b], axis=1).numpy().tolist()
        [[1, 3], [2, 4]]
    """
    num_arrays = len(arrays)
    first = arrays[0]
    ndim = first.ndim
    shape = first.shape
    device = first.device
    dtype = first.dtype

    out_shape = list(shape)
    out_shape.insert(axis, num_arrays)
    out_shape = tuple(out_shape)

    if out is None:
        out = wp.empty(out_shape, dtype=dtype, device=device)

    if ndim == 1:
        for idx, arr in enumerate(arrays):
            wp.launch(_stack_1d_kernel, dim=shape[0], inputs=[arr, out, idx, axis], device=device)
    elif ndim == 2:
        for idx, arr in enumerate(arrays):
            wp.launch(_stack_2d_kernel, dim=(shape[0], shape[1]), inputs=[arr, out, idx, axis], device=device)
    elif ndim == 3:
        for idx, arr in enumerate(arrays):
            wp.launch(
                _stack_3d_kernel,
                dim=(shape[0], shape[1], shape[2]),
                inputs=[arr, out, idx, axis],
                device=device,
            )
    else:
        raise ValueError(f"stack() supports 1D, 2D, or 3D input arrays, got ndim={ndim}")

    return out


def vec7_array(target: Union[wp.array, np.ndarray], device: Optional[str] = None) -> wp.array:
    """Return a `(batch, frames)` `wp_vec7` array, uploading NumPy `(frames, 7)` or `(batch, frames, 7)` input.

    Example:
        >>> vec7_array(np.zeros((2, 7), dtype=np.float32)).shape
        (1, 2)
    """
    if isinstance(target, wp.array):
        return target
    values = np.ascontiguousarray(target, dtype=np.float32)
    return wp.array(values[None] if values.ndim == 2 else values, dtype=wp_vec7, device=device)


def reset_grads(*arrays: wp.array) -> None:
    """Give each array that requires grad a new zero gradient, leaving gradients already handed out untouched.

    Example:
        >>> a = wp.zeros(2, dtype=wp.float32, device="cpu", requires_grad=True)
        >>> old = a.grad
        >>> old.fill_(1.0)
        >>> reset_grads(a)
        >>> a.grad.numpy().tolist(), old.numpy().tolist()
        ([0.0, 0.0], [1.0, 1.0])
    """
    for array in arrays:
        if array.requires_grad:
            array.grad = wp.zeros_like(array.grad)


def struct_key(s: Any) -> tuple:
    """A Warp struct's contents as a key, as a launch packs them: arrays by pointer and layout, structs by theirs.

    Example:
        >>> @wp.struct
        ... class Args:
        ...     a: wp.array(dtype=wp.float32)
        ...     n: int
        >>> s = Args()
        >>> s.a, s.n = wp.zeros(2, device="cpu"), 3
        >>> key = struct_key(s)
        >>> key == ((s.a.ptr, (2,), (4,), wp.float32), (3,))
        True
        >>> old, s.a = s.a, wp.zeros(2, device="cpu")  # (another array, the old one kept: its own pointer)
        >>> struct_key(s) == key
        False
    """
    key = []
    for name in s._cls.vars:
        v = getattr(s, name)
        if any(c.__name__ == "StructInstance" for c in type(v).__mro__):  # (a nested struct, in any Warp)
            key.append(struct_key(v))
        elif wp.types.is_array(v):
            key.append((v.ptr, v.shape, v.strides, v.dtype))  # (a view: another stride, the same pointer)
        else:  # (None, or a scalar, vector or matrix: its values)
            key.append(None if v is None else tuple(np.asarray(v).ravel().tolist()))
    return tuple(key)


__all__ = [
    "Native",
    "across_copies",
    "block_shuffle",
    "gather",
    "group_bits",
    "group_copy",
    "group_count",
    "group_least",
    "group_max",
    "group_shuffle",
    "group_sum",
    "group_sync",
    "masked_copy",
    "repeat",
    "reset_grads",
    "row_sum32",
    "row_sync",
    "stack",
    "struct_key",
    "tile",
    "vec7_array",
    "vector_constant",
    "warp_max",
    "warp_row_sum32",
    "warp_shuffle",
    "warp_sum",
    "wp_device_type",
    "wp_mat66",
    "wp_mat66f",
    "wp_vec6",
    "wp_vec6f",
    "wp_vec7",
    "wp_vec7f",
]
