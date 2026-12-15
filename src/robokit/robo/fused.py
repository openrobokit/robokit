# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportCallIssue=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportRedeclaration=false
"""The robot variable's fused binding: its thread types and the kinematics fused terms read (one overload a type)."""

import inspect
from typing import Any, Callable, ClassVar, Dict, Tuple, cast

import numpy as np
import warp as wp

from robokit.lie.se3 import base_entry as se3_base_entry
from robokit.lie.se3_kernels import se3_adjoint_func, se3_inverse_func, se3_multiply_func
from robokit.opt.fused.cost import _INLINE, HERE, RES, FusedCost, bound, entry, fused_func, lanes
from robokit.robo.robot_kernels import base_step, joint_step
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.warp_utils import (
    Native,
    block_shuffle,
    group_shuffle,
    group_sync,
    vector_constant,
    warp_shuffle,
    wp_mat37,
    wp_mat66,
    wp_vec6,
    wp_vec7,
)
from robokit.xform.warp.rotation_conversions import quaternion_apply_func, quaternion_to_matrix_func


__all__ = [
    "CPUFusedRobot",
    "CUDAFusedRobot",
    "RobotThreadState",
    "base_entry",
    "fused_robot",
    "joint_pose",
    "link_delta",
    "link_points",
    "link_points_done",
    "link_pose",
]


@wp.struct
class RobotThreadState:
    """One thread's robot: what the terms' device functions read, a thread per joint."""

    problem: int  # the problem; a term's arrays with fewer rows: row problem // (num_problems // rows)
    num_problems: int  # problems in the batch
    thread: int  # this thread of the problem: it owns actuated joint `thread` (past the joints: none)
    first_thread: int  # the problem's first thread in the warp: its thread t reads from first_thread + t
    joint: int  # the actuated joint this thread owns, on threads owning one
    block: int  # a chain's block: a trajectory's frame (problem: the batch element times the frames plus it)
    own: int  # 0 on a window's halo frame: its rows are its own window's (the terms may skip them)
    repeats: int  # each batch element's copies in a row (`Var.repeats`)
    q: float  # its joint value
    mask: float  # its active-dof mask
    T_world_joint: wp_vec7  # its joint frame in the world; a link's pose: this times its offset
    T_world_base: wp_vec7  # the base in the world
    base_mask: wp_vec6  # the base's active-dof mask
    twist: wp_vec6  # its joint's world twist (linear at the origin, angular), masked
    Ad_base: wp_mat66  # Ad(T_world_base), the base's columns as world twists (floating base)
    wide: int  # 1: past 32 threads, they read each other through shared memory
    link_joint: wp.array1d(dtype=wp.int32)  # each link's nearest moving joint's thread, -1 the base
    link_offset: wp.array1d(dtype=wp_vec7)  # each link's pose on that joint's frame
    link_moves: wp.array2d(dtype=wp.int32)  # the threads moving each link, as bits in words of 32 threads


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def _lane(x: RobotThreadState, v: Any, j: int):
    """Joint (thread) `j`'s `v`: within a warp by shuffle, past 32 threads through shared memory."""
    out = v
    if x.wide != 0:
        out = block_shuffle(v, x.first_thread + j)
    else:
        out = warp_shuffle(v, x.first_thread + j)
    return out


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def _link_moves(x: RobotThreadState, link: int) -> int:
    """1 if this thread's joint moves link `link`, else 0."""
    moves = (x.link_moves[link, 0] >> (x.thread & 31)) & 1  # (up to 32 threads: word 0, `wide` a constant)
    if x.wide != 0:
        word = x.thread >> 5
        moves = 0
        if word < x.link_moves.shape[1]:
            moves = (x.link_moves[link, word] >> (x.thread & 31)) & 1
    return moves


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def joint_pose(x: RobotThreadState, j: int):
    """Joint (thread) `j`'s world pose, the base's for -1."""
    T = _lane(x, x.T_world_joint, wp.max(j, 0))
    if j < 0:
        T = x.T_world_base
    return T


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def base_entry(x: RobotThreadState, c: int):
    """The derivative along the base's tangent entry `c` (its row's): the base's six alone (no joint's), masked."""
    d = wp_vec6()
    d[c] = x.base_mask[c]
    return d


cast(Any, base_entry).add_overload(se3_base_entry)  # an `SE3Var`'s pose: a base, its entry c on thread c


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def link_pose(x: RobotThreadState, link: int):
    """Link `link`'s world pose, its derivatives' rows (origin velocity, angular): this thread's joint, the base's."""
    T = se3_multiply_func(joint_pose(x, x.link_joint[link]), x.link_offset[link])
    pos = wp.vec3(T[0], T[1], T[2])
    tw = x.twist * float(_link_moves(x, link))
    Jp, Jr = wp_mat37(), wp_mat37()
    w = wp.vec3(tw[3], tw[4], tw[5])
    v = wp.vec3(tw[0], tw[1], tw[2]) + wp.cross(w, pos)
    for r in range(3):
        Jp[r, 0] = v[r]
        Jr[r, 0] = w[r]
    for c in range(6):
        wb = wp.vec3(x.Ad_base[3, c], x.Ad_base[4, c], x.Ad_base[5, c]) * x.base_mask[c]
        vb = wp.vec3(x.Ad_base[0, c], x.Ad_base[1, c], x.Ad_base[2, c]) * x.base_mask[c] + wp.cross(wb, pos)
        for r in range(3):
            Jp[r, 1 + c] = vb[r]
            Jr[r, 1 + c] = wb[r]
    return T, Jp, Jr


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def link_delta(x: RobotThreadState, a: int, b: int):
    """Link `b`'s world position less link `a`'s (-1: the world's origin) and its derivative, as `link_pose`'s Jp."""
    Tb = se3_multiply_func(joint_pose(x, x.link_joint[b]), x.link_offset[b])
    Ta = se3_multiply_func(joint_pose(x, x.link_joint[wp.max(a, 0)]), x.link_offset[wp.max(a, 0)])
    pb, pa = wp.vec3(Tb[0], Tb[1], Tb[2]), wp.vec3(Ta[0], Ta[1], Ta[2])
    mb, ma = _link_moves(x, b), _link_moves(x, wp.max(a, 0))
    world = float(0.0)  # (the world's origin: no pose, no derivative)
    if a < 0:
        pa, ma, world = wp.vec3(), 0, 1.0
    v, w = wp.vec3(x.twist[0], x.twist[1], x.twist[2]), wp.vec3(x.twist[3], x.twist[4], x.twist[5])
    jc = (v + wp.cross(w, pb)) * float(mb) - (v + wp.cross(w, pa)) * float(ma)
    dp = pb - pa
    d = wp_mat37()
    for c in range(6):  # (the base moves both: its linear part cancels, but for the world's origin)
        jv = wp.vec3(x.Ad_base[0, c], x.Ad_base[1, c], x.Ad_base[2, c]) * world
        jv = (jv + wp.cross(wp.vec3(x.Ad_base[3, c], x.Ad_base[4, c], x.Ad_base[5, c]), dp)) * x.base_mask[c]
        for r in range(3):
            d[r, 0] = jc[r]
            d[r, 1 + c] = jv[r]
    return dp, d


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def link_points(x: RobotThreadState, d: wp.mat33, link: int, a: float, p: wp.vec3):
    """`d` plus `a` times world point `p`'s derivative, `p` on link `link`; `link_points_done` finishes the sum."""
    am = a * float(_link_moves(x, link))
    # (sums, `layout.Points`: Σ a p moved by this thread's joint, Σ a p, then Σ a moved and Σ a)
    for r in range(3):
        d[r, 0] += am * p[r]
        d[r, 1] += a * p[r]
    d[0, 2] += am
    d[1, 2] += a
    return d


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def link_points_done(x: RobotThreadState, d: wp.mat33):
    """`link_points`' sum as a derivative: this thread's column, then the base's six."""
    out = wp_mat37()
    jc = wp.vec3(x.twist[0], x.twist[1], x.twist[2]) * d[0, 2]
    jc = jc + wp.cross(wp.vec3(x.twist[3], x.twist[4], x.twist[5]), wp.vec3(d[0, 0], d[1, 0], d[2, 0]))
    ap = wp.vec3(d[0, 1], d[1, 1], d[2, 1])
    for r in range(3):
        out[r, 0] = jc[r]
    for c in range(6):
        jv = wp.vec3(x.Ad_base[0, c], x.Ad_base[1, c], x.Ad_base[2, c]) * d[1, 2]
        jv = (jv + wp.cross(wp.vec3(x.Ad_base[3, c], x.Ad_base[4, c], x.Ad_base[5, c]), ap)) * x.base_mask[c]
        for r in range(3):
            out[r, 1 + c] = jv[r]
    return out


@wp.func(**_INLINE)  # (inlined: no copy of the state a call)
def _link_points_along(x: RobotThreadState, d: wp.mat33, g: wp.vec3):
    """`link_points_done`'s derivative along `g` (`g` times it): this thread's entry, then the base's six."""
    out = wp_vec7()
    pm, ap = wp.vec3(d[0, 0], d[1, 0], d[2, 0]), wp.vec3(d[0, 1], d[1, 1], d[2, 1])
    out[0] = d[0, 2] * wp.dot(g, wp.vec3(x.twist[0], x.twist[1], x.twist[2]))
    out[0] += wp.dot(wp.cross(pm, g), wp.vec3(x.twist[3], x.twist[4], x.twist[5]))
    u = wp.cross(ap, g)
    for c in range(6):
        jv = d[1, 2] * wp.dot(g, wp.vec3(x.Ad_base[0, c], x.Ad_base[1, c], x.Ad_base[2, c]))
        out[1 + c] = (jv + wp.dot(u, wp.vec3(x.Ad_base[3, c], x.Ad_base[4, c], x.Ad_base[5, c]))) * x.base_mask[c]
    return out


cast(Any, link_points_done).add_overload(_link_points_along)  # (not a same-name def: Warp < 1.19 drops its overloads)


class CUDAFusedRobot:
    """The robot's fused-term builders on a CUDA team: a joint a lane, its state a `RobotThreadState`."""

    _cache: ClassVar[Dict[Any, Any]] = {}  # its device functions (`joint_values`': with math, `Args`), built once

    @classmethod
    def joint_values(cls, layout: Any, f: Callable) -> Tuple[Any, Any]:
        """`(prepare, read)`: per-joint math `f`'s values, each once on its own thread, shared (the CPU's: on demand).

        Args:
            layout: The `FusedLayout` it is built for.
            f: ``f(p, x, j) -> value``: actuated joint j's (frame ``joint_pose(x, j)``), `p` and its return annotated.

        Returns:
            prepare: ``own = prepare(p, x)``, once before the term's loop.
            read: ``read(p, x, own, j)``: joint j's value, anywhere.
        """
        key = ("joint_values", f)
        if key not in cls._cache:
            sig = inspect.signature(f)
            Args, V, math = next(iter(sig.parameters.values())).annotation, sig.return_annotation, wp.func(f, **_INLINE)
            name = f"_joint_values_{f.__module__.replace('.', '_')}_{f.__name__}"

            def prepare(p: Args, x: RobotThreadState) -> V:
                return math(p, x, x.joint)

            def read(p: Args, x: RobotThreadState, own: V, j: int) -> V:
                return _lane(x, own, j)

            for g, tag in ((prepare, "prepare"), (read, "read")):
                g.__name__ = g.__qualname__ = f"{name}_{tag}"
            cls._cache[key] = (wp.func(prepare, **_INLINE), wp.func(read, **_INLINE), math, Args)
        return cls._cache[key][:2]

    @classmethod
    def frames(cls, layout: Any, base: bool = False) -> Tuple[Any, Any, Any]:
        """A trajectory's frames, every one read on any lane: `(prepare, value, base_pose)` (CUDA chains).

        Returns:
            prepare: ``prepare(x)``, once before the term's loop (every lane).
            value: ``value(x, f, j) -> float``: frame f's joint j.
            base_pose: ``base_pose(x, f) -> T``: frame f's base pose (`base`).
        """
        T, W, FLOATING = layout.threads, layout.width, layout.shared_dim > 0
        key = ("frames", T, W, FLOATING, bool(base))
        if key in cls._cache:
            return cls._cache[key]
        if ("frame_floats", W, FLOATING) not in cls._cache:  # (one block's array a robot: every term's reads alike)
            snippet = f"""
#if defined(__CUDA_ARCH__)
    __shared__ float q[WP_TILE_BLOCK_DIM];  // each lane's joint value
    __shared__ float base[{f"8 * (WP_TILE_BLOCK_DIM / {W})" if FLOATING else "1"}];  // each frame's base pose
    float* values = op & 2 ? base : q;
    if (op & 1) {{
        values[i] = v;
        return v;
    }}
    return values[i];
#else
    return v;
#endif
"""

            # the block's frames: a lane's joint value (op 0 read, 1 set), a frame's base pose (2, 3)
            @Native.func_native(snippet, f"_robot_frame_floats_{W}_{int(FLOATING)}")
            def frame_floats(op: int, i: int, v: float) -> float: ...

            cls._cache["frame_floats", W, FLOATING] = frame_floats
        floats = cls._cache["frame_floats", W, FLOATING]

        def prepare(x: RobotThreadState):
            group_sync(T)  # (the last readers done)
            floats(1, x.first_thread + x.thread, x.q)
            if wp.static(base):
                for c in range(7):  # its seven components over its lanes (a frame of fewer lanes: several each)
                    if x.thread == c % W:
                        floats(3, 8 * (x.first_thread // W) + c, x.T_world_base[c])
            group_sync(T)

        def value(x: RobotThreadState, f: int, j: int) -> float:
            return floats(0, x.first_thread + (f - x.block) * W + j, 0.0)

        def base_pose(x: RobotThreadState, f: int) -> wp_vec7:
            out = wp_vec7()
            for c in range(7):
                out[c] = floats(2, 8 * (x.first_thread // W + f - x.block) + c, 0.0)
            return out

        name = f"_robot_frames_{T}_{W}_{int(FLOATING)}_{int(base)}"
        for f, tag in ((prepare, "prepare"), (value, "value"), (base_pose, "base")):
            f.__name__ = f.__qualname__ = f"{name}_{tag}"
        cls._cache[key] = (wp.func(prepare, **_INLINE), wp.func(value, **_INLINE), wp.func(base_pose, **_INLINE))
        return cls._cache[key]

    @staticmethod
    def link_rows(
        layout: Any, spec: RobotSpec, links: Tuple[int, ...], kind: str, Args: Any, residual: Any, slope: Any
    ) -> Any:
        """``rows(p, x, s) -> s``: each link's rows ``residual(p, problem, num_problems, g, T)`` and their derivatives.

        Args:
            layout: The `FusedLayout` it is built for.
            spec: The robot's.
            links: The links, item g link ``links[g]``.
            kind: "position" (3 rows, derivative -W dp, p the link's origin), "rotation" (3, W dω), "frame" (6, S ξ).
            Args: The term's `@wp.struct`, `residual` and `slope`'s first argument.
            residual: ``residual(p, problem, num_problems, g, T)``: item g's rows (weighted, vec3 or vec6), T its pose.
            slope: ``slope(p, g) -> wp.vec3``, rows' weights W; "frame": ``slope(p, problem, num_problems, g, T)``, S.
            (S, a `wp_mat66`: "frame"'s rows' derivative along the link's body twist ξ.)

        Returns:
            The function (None past the problem's threads); CUDA: link g's pose and rows on its owner's thread, shared.
        """
        NG, LINK, POSITION, FRAME = len(links), vector_constant(links), kind == "position", kind == "frame"
        SIGN = -1.0 if POSITION else 1.0
        Thread, Sums, key = layout.thread_type, layout.Sums, (kind, links, residual.key, slope.key)
        moving = spec.link_ancestor_actuated_joints_mask[list(links)]  # the entries moving each link
        masks = tuple(sum(1 << int(j) for j in np.flatnonzero(m)) for m in moving)
        NQ, W, FLOATING_BASE, accumulate = layout.num_entries, layout.width, layout.shared_dim > 0, layout.accumulate
        if NG == 0:
            return None
        if NG > W:  # (more links than lanes: every lane each link's rows)
            return CPUFusedRobot.link_rows(layout, spec, links, kind, Args, residual, slope)
        LM, MIMIC, R, SHARE = accumulate == "gauss_newton", bool(layout.fold_into), 6 if FRAME else 3, NG > 1
        # each link on its joint's thread when those differ (its pose there, no shuffle), else link g on thread g
        joint = spec.link_parent_actuated_joint_indices[list(links)]
        local = bool(SHARE and np.all(joint >= 0) and len(set(joint.tolist())) == NG)  # (one link: on every thread)
        owners = tuple(joint.tolist()) if local else tuple(range(NG))
        fold, columns = FusedCost._get_fold_func(layout), tuple(FusedCost._get_columns(layout, m) for m in masks)
        shuffle, NW = group_shuffle(W), -(-W // 32)
        OWNER = vector_constant(owners)  # link g's owner, the threads moving it (words of 32), mimic, JᵀJ columns
        words = [(m >> i) & 0xFFFFFFFF for m in masks for i in range(0, W, 32)]
        words = [v - (1 << 32) if v >= 1 << 31 else v for v in words]  # (as int32)
        MASK = vector_constant(words[::NW])  # (a warp's: its one word)
        WORDS = wp.types.matrix(shape=(NG, NW), dtype=wp.int32)(*vector_constant(words))
        MIMICKED = vector_constant([MIMIC and m >> NQ != 0 for m in masks])
        cols = [
            [j for j in range(NQ) if (c >> j) & 1] for c in columns
        ]  # its JᵀJ columns: COLUMN[g * NC + t], t < COUNT[g]
        NC, COUNT = max(map(len, cols)), vector_constant(map(len, cols))
        COLUMN = vector_constant([j for c in cols for j in (*c, *[0] * (NC - len(c)))])
        aq, at, BOUNDED = layout.add_quadratic(), bound(layout.bounds), bool(layout.bounds)  # (rows summed by hand)

        @fused_func(layout, "link_rows", *key, owners, masks, local, W)
        def rows(p: Args, k: Thread, s: Sums) -> Sums:
            go = int(0)  # the link this thread owns (own 1), branch-free so terms interleave
            own = float(0.0)
            for g in range(wp.static(NG)):
                go = wp.where(k.thread == OWNER[g], g, go)
                own = wp.where(k.thread == OWNER[g], 1.0, own)
            Tj = k.T_world_joint
            if wp.static(not local):
                Tj = joint_pose(k, k.link_joint[LINK[go]])
            To = se3_multiply_func(Tj, k.link_offset[LINK[go]])
            pl = wp.vec3(To[0], To[1], To[2])
            resu = residual(p, k.problem, k.num_problems, go, To)  # (one link: every thread's, unshared)
            res = resu * own
            rr = wp.dot(res, res)
            if wp.static(BOUNDED):  # a score's: each row past its logical row's bound (link go's R rows) adds 1
                rr = float(0.0)
                for kk in range(R):
                    v = at(resu[kk], go * R + kk) * own
                    rr += v * v
            s = aq(s, k, RES, RES, rr)
            if wp.static(accumulate != "cost"):
                Xu = wp_mat66()  # "frame": its rows' derivatives along the world twist (v at the origin, ω)
                if wp.static(FRAME):
                    Xu = slope(p, k.problem, k.num_problems, go, To) * se3_adjoint_func(se3_inverse_func(To))
                X = Xu * own
                if wp.static(FLOATING_BASE):  # the base columns, on the link's thread
                    wo = wp.vec3()
                    if wp.static(not FRAME):
                        wo = slope(p, go)
                    for kk in range(R):
                        k1 = (kk + 1) % 3
                        k2 = (kk + 2) % 3
                        jb = wp_vec6()
                        for c in range(6):
                            if wp.static(FRAME):
                                a = float(0.0)
                                for m in range(6):
                                    a += X[kk, m] * k.Ad_base[m, c]
                                jb[c] = a * k.base_mask[c]
                            else:
                                a = k.Ad_base[3 + kk, c]
                                if wp.static(POSITION):
                                    a = k.Ad_base[kk, c] + k.Ad_base[3 + k1, c] * pl[k2] - k.Ad_base[3 + k2, c] * pl[k1]
                                jb[c] = SIGN * own * wo[kk] * a * k.base_mask[c]
                        for c in range(6):
                            s = aq(s, k, NQ + c, RES, jb[c] * res[kk])
                        if wp.static(LM):
                            for c in range(6):
                                for r in range(c, 6):
                                    s = aq(s, k, NQ + r, NQ + c, jb[r] * jb[c])
                sX = wp_vec6()  # the rows' base coupling before the base adjoint, applied once below
                for g in range(wp.static(NG)):
                    if wp.static(W > 32):  # past a warp: its bit in its word of 32 threads
                        bit = (WORDS[g][k.thread >> 5] >> (k.thread & 31)) & 1
                    else:
                        bit = (MASK[g] >> k.thread) & 1
                    tw = k.twist * float(bit)
                    resg, plg, wg = resu, pl, wp.vec3()
                    if wp.static(SHARE):
                        resg = shuffle(resu, k.first_thread + OWNER[g])
                        if wp.static(POSITION):
                            plg = shuffle(pl, k.first_thread + OWNER[g])
                    if wp.static(not FRAME):
                        wg = slope(p, g)
                    for kk in range(R):
                        k1 = (kk + 1) % 3
                        k2 = (kk + 2) % 3
                        x = wp_vec6()
                        jc = float(0.0)
                        w = float(0.0)
                        if wp.static(FRAME):
                            x = wp_vec6(Xu[kk, 0], Xu[kk, 1], Xu[kk, 2], Xu[kk, 3], Xu[kk, 4], Xu[kk, 5])
                            if wp.static(SHARE):
                                x = shuffle(x, k.first_thread + OWNER[g])
                            jc = wp.dot(x, tw)
                        else:
                            w = SIGN * wg[kk]
                            jc = w * tw[3 + kk]
                            if wp.static(POSITION):
                                jc = w * (tw[kk] + tw[3 + k1] * plg[k2] - tw[3 + k2] * plg[k1])
                        if MIMICKED[g] != 0:  # moved by a mimic joint: its actuated joint's column
                            jc = fold(jc, k.thread, k.first_thread)
                        if wp.static(LM):
                            for t in range(NC):
                                if t < COUNT[g]:
                                    j = COLUMN[g * NC + t]
                                    s = aq(s, k, HERE, j, jc * shuffle(jc, k.first_thread + j))
                            if wp.static(FLOATING_BASE):
                                if wp.static(FRAME):
                                    sX += jc * x
                                else:
                                    u = jc * w
                                    if wp.static(POSITION):
                                        sX[kk] += u
                                        sX[3 + k1] += u * plg[k2]
                                        sX[3 + k2] -= u * plg[k1]
                                    else:
                                        sX[3 + kk] += u
                        s = aq(s, k, HERE, RES, jc * resg[kk])
                if wp.static(FLOATING_BASE and LM):
                    for c in range(6):
                        xc = float(0.0)
                        for r in range(6):
                            xc += k.Ad_base[r, c] * sX[r]
                        s = aq(s, k, HERE, NQ + c, xc * k.base_mask[c])
            return s

        return rows

    @staticmethod
    def link_columns(spec: RobotSpec, links: Tuple[Tuple[int, ...], ...]) -> Tuple[int, ...]:
        """Each group of links' moving entries as `add`'s `cols` (-1 links ignored), a group's rows' JᵀJ columns."""
        moving = spec.link_ancestor_actuated_joints_mask
        masks = [np.any([moving[l] for l in group if l >= 0], axis=0) for group in links]
        return tuple(lanes(sum(1 << int(j) for j in np.flatnonzero(m))) for m in masks)


class CPUFusedRobot:
    """The robot's fused-term builders on the CPU: a problem a thread, its state `problem`'s type."""

    _cache: ClassVar[Dict[Any, Any]] = {}  # its problem types, their functions, `joint_values`' overloads

    @classmethod
    def problem(cls, A: Any, NQ: int, NT: int, FLOATING_BASE: bool, CAP: bool) -> Tuple[Any, ...]:
        """`(Thread, load, precompute, integrate, store, link_pose)`: a problem a thread, `A` its `RobotThreadArgs`.

        Returns:
            Thread: the terms' `x`: its joints' values, its tangent mask and its frames (``link_pose``).
            load: ``load(args, problem, num_problems, mask, has_mask) -> x``, before `precompute`.
            precompute: ``precompute(args, x) -> x``: its frames, FK.
            integrate: ``integrate(args, x, step, clamp, clamp_lims) -> x``: moved by a tangent step, its frames not.
            store: ``store(args, x)``: its values written back.
            link_pose: ``link_pose(x, link) -> (T, J_position, J_rotation)``: a link's pose, its world twist's rows.
        """
        key = ("cpu", NQ, NT, FLOATING_BASE, CAP)
        if key in cls._cache:
            return cls._cache[key]
        SHARED = 6 if FLOATING_BASE else 0
        D = NQ + SHARED
        VQ, VD = wp.types.vector(NQ, wp.float32), wp.types.vector(D, wp.float32)
        M3D = wp.types.matrix((3, D), wp.float32)
        name = f"RobotProblemState_{NQ}_{NT}_{int(FLOATING_BASE)}"
        fields = {
            "problem": int,  # the problem (a term's arrays with fewer rows: row problem // (num_problems // rows))
            "num_problems": int,
            "block": int,  # (0: one pose)
            "own": int,  # (1)
            "thread": int,  # (0: the team ops' lane, `warp_utils.group_range`)
            "first_thread": int,  # (0)
            "repeats": int,  # each batch element's copies in a row (`Var.repeats`)
            "row": int,  # its frames' row
            "q": VQ,  # its joints' values
            "mask": VD,  # its tangent's active-dof mask: the base's six (floating), then the joints
            "T_world_base": wp_vec7,
            "Ad_base": wp_mat66,  # Ad(T_world_base), the base's columns as world twists (floating base)
            "frames": wp.array2d(dtype=wp_vec7),  # each joint's world frame, at row `row`
            "axes": wp.array1d(dtype=wp.vec3),  # each joint's axis on its frame
            "types": wp.array1d(dtype=wp.int32),  # `JointType`
            "mimic": wp.array1d(dtype=wp.vec2),  # its value on its actuated joint's: multiplier, offset
            "link_joint": wp.array1d(dtype=wp.int32),  # each link's nearest moving joint, -1 the base
            "link_offset": wp.array1d(dtype=wp_vec7),  # its pose on that joint's frame
            "link_moves": wp.array2d(dtype=wp.int32),  # the joints moving each link, as bits in words of 32
            "joint_actuated": wp.array1d(dtype=wp.int32),  # each joint's actuated joint (a mimic's its leader's)
        }
        K = wp.struct(type(name, (), {"__annotations__": fields, "__module__": __name__, "__qualname__": name}))

        def load(args: A, problem: int, num_problems: int, mask: wp.array1d(dtype=wp.float32), has_mask: int) -> K:
            k = K()
            k.problem = problem
            k.num_problems = num_problems
            k.block = 0
            k.own = 1
            k.thread = 0
            k.first_thread = 0
            k.repeats = args.repeats
            k.row = 2 * problem
            q = VQ()
            for i in range(NQ):
                q[i] = args.q[problem, i]
            k.q = q
            m = VD()
            for i in range(D):
                m[i] = wp.where(has_mask != 0, mask[wp.min(i, mask.shape[0] - 1)], 1.0)
            k.mask = m
            k.T_world_base = args.T_world_base[problem]
            k.frames = args.frames
            k.axes = args.actuated_joint_axes
            k.types = args.actuated_joint_types
            k.mimic = args.thread_mimic
            k.link_joint = args.link_joint
            k.link_offset = args.link_offset
            k.link_moves = args.link_moves
            k.joint_actuated = args.thread_actuated_joints
            return k

        def precompute(args: A, k: K) -> K:
            # each joint's frame after its parent's (a mimic's value from its actuated joint's)
            q = k.q
            for t in range(NT):
                v = q[wp.min(t, NQ - 1)]
                if wp.static(NT > NQ):
                    mimic = args.thread_mimic[t]
                    v = wp.where(t < NQ, v, mimic[0] * q[args.thread_actuated_joints[t]] + mimic[1])
                axis = args.actuated_joint_axes[t]
                prismatic = args.actuated_joint_types[t] == 1
                X = wp_vec7(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
                if prismatic:
                    X = wp_vec7(axis[0] * v, axis[1] * v, axis[2] * v, 1.0, 0.0, 0.0, 0.0)
                else:
                    sh = wp.sin(0.5 * v)
                    X = wp_vec7(0.0, 0.0, 0.0, wp.cos(0.5 * v), axis[0] * sh, axis[1] * sh, axis[2] * sh)
                p = args.parent_actuated_joint_indices[t]
                T = k.T_world_base
                if p >= 0:
                    T = k.frames[k.row, p]
                T = se3_multiply_func(T, se3_multiply_func(args.parent_actuated_joint_transforms[t], X))
                k.frames[k.row, t] = T
            if wp.static(FLOATING_BASE):
                k.Ad_base = se3_adjoint_func(k.T_world_base)
            return k

        def integrate(args: A, k: K, step: VD, clamp: int, clamp_lims: wp.array2d(dtype=wp.float32)) -> K:
            # the joints moved by their masked steps (capped, clamped), the base by its twist; on the other row
            n = k
            max_step = float(0.0)
            if wp.static(CAP):
                max_step = args.max_joint_step
            q = k.q
            for i in range(NQ):
                qn = joint_step(q[i], k.mask[SHARED + i] * step[SHARED + i], max_step)
                if clamp != 0:
                    qn = wp.clamp(qn, clamp_lims[i, 0], clamp_lims[i, 1])
                q[i] = qn
            n.q = q
            if wp.static(FLOATING_BASE):
                m = k.mask
                dbase = wp_vec6(step[0], step[1], step[2], step[3], step[4], step[5])
                base_mask = wp_vec6(m[0], m[1], m[2], m[3], m[4], m[5])
                n.T_world_base = base_step(k.T_world_base, dbase, base_mask, wp.float32(args.base_step_scale))
            n.row = wp.where(k.row % 2 == 0, k.row + 1, k.row - 1)
            return n

        def store(args: A, k: K):
            q = k.q
            for i in range(NQ):
                args.q[k.problem, i] = q[i]
            args.T_world_base[k.problem] = k.T_world_base

        def pose_rows(x: K, link: int):
            # its pose, and its world twist's rows (point velocity at its origin, angular) on the tangent's entries
            j = x.link_joint[link]
            T = x.T_world_base
            if j >= 0:
                T = x.frames[x.row, j]
            T = se3_multiply_func(T, x.link_offset[link])
            pos = wp.vec3(T[0], T[1], T[2])
            Jp, Jr = M3D(), M3D()
            if wp.static(FLOATING_BASE):
                for c in range(6):
                    w = wp.vec3(x.Ad_base[3, c], x.Ad_base[4, c], x.Ad_base[5, c]) * x.mask[c]
                    v = wp.vec3(x.Ad_base[0, c], x.Ad_base[1, c], x.Ad_base[2, c]) * x.mask[c] + wp.cross(w, pos)
                    for r in range(3):
                        Jp[r, c] = v[r]
                        Jr[r, c] = w[r]
            for t in range(NT):  # (each moving joint's twist from its frame: worked out only here, for the Jacobian)
                if (x.link_moves[link, t >> 5] >> (t & 31)) & 1 != 0:
                    F = x.frames[x.row, t]
                    c = SHARED + t  # (an actuated joint's own column: a constant, its rows in registers)
                    if wp.static(NT > NQ):  # (a mimic's: its leader's column, its value scaled)
                        c = SHARED + x.joint_actuated[t]
                    scale = x.mask[c]
                    if wp.static(NT > NQ):
                        scale = scale * x.mimic[t][0]
                    w = quaternion_apply_func(wp.vec4(F[3], F[4], F[5], F[6]), x.axes[t]) * scale
                    v = w  # (prismatic: a velocity alone)
                    if x.types[t] == 1:
                        w = wp.vec3(0.0)
                    else:
                        v = wp.cross(w, pos - wp.vec3(F[0], F[1], F[2]))
                    for r in range(3):
                        Jp[r, c] = Jp[r, c] + v[r]
                        Jr[r, c] = Jr[r, c] + w[r]
            return T, Jp, Jr

        funcs = []
        for f in (load, precompute, integrate, store, pose_rows):
            f.__name__ = f.__qualname__ = f"_robot_cpu_{f.__name__}_{NQ}_{NT}_{int(FLOATING_BASE)}_{int(CAP)}"
            funcs.append(wp.func(f, **_INLINE))  # (inlined: no copy of the state a call)
        pose = funcs[4]

        def delta(x: K, a: int, b: int):
            T, Jp, _Jr = pose(x, b)
            dp = wp.vec3(T[0], T[1], T[2])
            if a >= 0:
                Ta, Ja, _Jra = pose(x, a)
                dp = dp - wp.vec3(Ta[0], Ta[1], Ta[2])
                Jp = Jp - Ja
            return dp, Jp

        def points(x: K, d: M3D, link: int, a: float, p: wp.vec3):
            T, Jp, Jr = pose(x, link)
            return d + (Jp - wp.skew(p - wp.vec3(T[0], T[1], T[2])) * Jr) * a

        def points_done(x: K, d: M3D):
            return d

        def points_along(x: K, d: M3D, g: wp.vec3):
            return wp.transpose(d) * g

        def value(x: K, i: int):
            d = VD()
            d[SHARED + i] = x.mask[SHARED + i]
            return x.q[i], d

        def pose_any(x: K, link: int):
            return pose(x, link)

        def base(x: K, c: int):
            d = VD()
            d[c] = x.mask[c]
            return d

        def frame(x: K, j: int):
            T = x.T_world_base
            if j >= 0:
                T = x.frames[x.row, j]
            return T

        # the terms' kinematics, `entry` and `joint_values` take it too
        overloads = (
            (link_delta, delta),
            (link_points, points),
            (link_points_done, points_done),
            (link_points_done, points_along),
            (link_pose, pose_any),
            (joint_pose, frame),
            (entry, value),
            (base_entry, base),
        )
        for generic, f in overloads:
            generic = cast(Any, generic)
            f.__name__ = f.__qualname__ = generic.key
            generic.add_overload(wp.func(f, **_INLINE))
        _ROBOTS[K.key] = cls  # (`fused_robot`: a problem a thread, every link's rows on it)
        cls._cache[key] = (K, *funcs)
        return cls._cache[key]

    @classmethod
    def joint_values(cls, layout: Any, f: Callable) -> Tuple[Any, Any]:
        """`CUDAFusedRobot.joint_values(f)`'s functions, overloaded for the layout's problem type: `f` on demand."""
        prepare, read = CUDAFusedRobot.joint_values(layout, f)
        K = layout.thread_type
        if ("joint_values", f, K.key) not in cls._cache:
            math, Args = CUDAFusedRobot._cache["joint_values", f][2:]

            def prepare_cpu(p: Args, x: K) -> int:
                return 0

            def read_cpu(p: Args, x: K, own: int, j: int):
                return math(p, x, j)

            for g, generic in ((prepare_cpu, prepare), (read_cpu, read)):
                g.__name__ = g.__qualname__ = generic.key
                generic.add_overload(wp.func(g, **_INLINE))
            cls._cache["joint_values", f, K.key] = True
        return prepare, read

    @staticmethod
    def link_rows(
        layout: Any, spec: RobotSpec, links: Tuple[int, ...], kind: str, Args: Any, residual: Any, slope: Any
    ) -> Any:
        """`CUDAFusedRobot.link_rows` on one lane holding the problem: every link's rows, on its link's entries."""
        NG, LINK, POSITION, FRAME = len(links), vector_constant(links), kind == "position", kind == "frame"
        SIGN = -1.0 if POSITION else 1.0
        Thread, Sums, key = layout.thread_type, layout.Sums, (kind, links, residual.key, slope.key)
        moving = spec.link_ancestor_actuated_joints_mask[list(links)]  # the entries moving each link
        masks = tuple(sum(1 << int(j) for j in np.flatnonzero(m)) for m in moving)
        add, D, VD = layout.add(), layout.columns, wp.types.vector(layout.columns, wp.float32)

        @fused_func(layout, "link_rows_item", *key, masks, item=True)
        def item(p: Args, k: Thread, s: Sums, g: int) -> Sums:
            T, Jp, Jr = link_pose(k, LINK[g])
            res = residual(p, k.problem, k.num_problems, g, T)
            if wp.static(FRAME):
                S = slope(p, k.problem, k.num_problems, g, T)
                Rt = wp.transpose(quaternion_to_matrix_func(wp.vec4(T[3], T[4], T[5], T[6])))
                A, B = Rt * Jp, Rt * Jr  # the link's body Jacobian: [A; B]
                for r in range(6):
                    d = VD()
                    for c in range(wp.static(D)):
                        acc = float(0.0)
                        for m in range(3):
                            acc += S[r, m] * A[m, c] + S[r, m + 3] * B[m, c]
                        d[c] = acc
                    s = add(s, k, res[r], d, -1, 6 * g + r)  # (logical row: link g's r-th)
            else:
                J = Jr
                if wp.static(POSITION):
                    J = Jp
                w = slope(p, g)
                for r in range(3):
                    for c in range(wp.static(D)):
                        J[r, c] = SIGN * w[r] * J[r, c]
                s = add(s, k, res, J, -1, 3 * g)
            return s

        @fused_func(layout, "link_rows", *key, masks)
        def rows(p: Args, k: Thread, s: Sums) -> Sums:
            for g in range(wp.static(NG)):
                s = item(p, k, s, g)
            return s

        return rows


_ROBOTS: Dict[Any, Any] = {RobotThreadState.key: CUDAFusedRobot}  # by thread type (`CPUFusedRobot.problem` adds its)


def fused_robot(layout: Any) -> Any:
    """The robot's fused-term builders for `layout`'s thread type: `CUDAFusedRobot` or `CPUFusedRobot`."""
    return _ROBOTS[layout.thread_type.key]
