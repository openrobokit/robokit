# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false, reportMissingImports=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportAttributeAccessIssue=false, reportReturnType=false, reportFunctionMemberAccess=false
# ruff: noqa: PLR1714
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""MuJoCo 3.3 to 3.11's box-box collider for MuJoCo Warp, whose box pairs collide as MuJoCo 3.12's rewrite does."""

# Ported from MuJoCo 3.3.0's `mjc_BoxBox` (engine_collision_box.c) and its pruning in engine_collision_driver.c.

import functools
import threading
import types
import typing
from contextlib import contextmanager
from typing import Iterator, Tuple

import warp as wp
from mujoco_warp._src import collision_primitive, collision_primitive_core


_, vec8f, mat83f, _ = typing.get_args(typing.get_type_hints(collision_primitive_core.box_box.func)["return"])
_LOCK = threading.RLock()  # the primitive table is MuJoCo Warp's, shared by every simulator in the process


class mat43f(wp.types.matrix(shape=(4, 3), dtype=wp.float32)):
    pass


@wp.func
def _turn(face: int) -> wp.mat33:
    """The rotation that takes face `face` of a box (axis `face % 3`, negative side from 3) to its +z face."""
    if face == 0:
        return wp.mat33(0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
    if face == 1:
        return wp.mat33(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
    if face == 3:
        return wp.mat33(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0)
    if face == 4:
        return wp.mat33(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0)
    if face == 5:
        return wp.mat33(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    return wp.identity(3, dtype=float)


@wp.func
def _column(m: wp.mat33, i: int) -> wp.vec3:
    """Column `i` of `m`."""
    return wp.vec3(m[0, i], m[1, i], m[2, i])


@wp.func
def _crossing(origin: wp.vec3, direction: wp.vec3, q: int, side: float, half: wp.vec3) -> Tuple[bool, float, float]:
    """Whether segment `origin + t direction` crosses `x_q = side` within the rectangle `half`, at t and there."""
    b = direction[q]
    if wp.abs(b) <= 1e-15:
        return False, 0.0, 0.0
    t = (side - origin[q]) * (1.0 / b)
    if t < 0.0 or t > 1.0:
        return False, t, 0.0
    other = origin[1 - q] + direction[1 - q] * t
    return wp.abs(other) <= half[1 - q], t, other


@wp.func
def _contacts(
    pos1: wp.vec3, mat1: wp.mat33, size1: wp.vec3, pos2: wp.vec3, mat2: wp.mat33, size2: wp.vec3, margin: float
) -> Tuple[int, vec8f, mat83f, wp.vec3]:
    """`mjc_BoxBox`: the contacts a separating axis finds, a face's (clipped) or an edge pair's, at most 8."""
    dist = vec8f(1e10)
    pos = mat83f()
    normal = wp.vec3(0.0)
    margin2 = margin * margin
    pos21 = wp.transpose(mat1) @ (pos2 - pos1)
    pos12 = wp.transpose(mat2) @ (pos1 - pos2)
    rot = wp.transpose(mat1) @ mat2
    rotabs = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            rotabs[i, j] = wp.abs(rot[i, j])
    rott = wp.transpose(rot)
    plen2 = rotabs @ size2
    plen1 = wp.transpose(rotabs) @ size1
    penetration = margin
    for i in range(3):
        penetration += size1[i] * 3.0 + size2[i] * 3.0
    code = int(-1)  # 0-5: a face of box 1, 6-11: of box 2, 12-20: an edge pair
    for i in range(3):
        c1 = -wp.abs(pos21[i]) + size1[i] + plen2[i]
        c2 = -wp.abs(pos12[i]) + size2[i] + plen1[i]
        if c1 < -margin or c2 < -margin:
            return 0, dist, pos, normal
        if c1 < penetration:
            penetration = c1
            code = i + wp.where(pos21[i] < 0.0, 3, 0)
        if c2 < penetration:
            penetration = c2
            code = i + wp.where(pos12[i] < 0.0, 3, 0) + 6
    cle1 = int(0)
    cle2 = int(0)
    clnorm = wp.vec3(0.0)
    inside = bool(False)
    for i in range(3):
        for j in range(3):
            axis = wp.vec3(-rott[j, 1], rott[j, 0], 0.0)
            if i == 0:
                axis = wp.vec3(0.0, -rott[j, 2], rott[j, 1])
            elif i == 1:
                axis = wp.vec3(rott[j, 2], 0.0, -rott[j, 0])
            c1 = wp.length(axis)
            if c1 < 1e-15:
                continue
            axis = axis / c1
            c2 = wp.dot(pos21, axis)
            c3 = float(0.0)
            for k in range(3):
                if k != i:
                    c3 += size1[k] * wp.abs(axis[k])
                if k != j:
                    c3 += size2[k] * rotabs[i, 3 - k - j] / c1
            c3 -= wp.abs(c2)
            if c3 < -margin:
                return 0, dist, pos, normal
            if c3 < penetration * (1.0 - 1e-12):
                penetration = c3
                cle1 = 0
                cle2 = 0
                for k in range(3):
                    if k != i and ((axis[k] > 0.0) != (c2 < 0.0)):
                        cle1 += 1 << k
                    if k != j and (((rot[i, 3 - k - j] > 0.0) != (c2 < 0.0)) != ((k - j + 3) % 3 == 1)):
                        cle2 += 1 << k
                code = 12 + i * 3 + j
                clnorm = axis
                inside = c2 < 0.0
    if code == -1:
        return 0, dist, pos, normal
    n = int(0)
    if code < 12:  # a face of one box against the other box's face, edge or corner
        q2 = code // 6
        turn = _turn(code % 6)
        r = turn @ rot
        p = turn @ pos21
        half = turn @ size1
        s = size2
        if q2 == 1:
            r = turn @ rott
            p = turn @ pos12
            half = turn @ size2
            s = size1
        ss = wp.vec3(wp.abs(half[0]), wp.abs(half[1]), wp.abs(half[2]))
        p = wp.vec3(p[0], p[1], p[2] - ss[2])
        clcorner = int(0)
        for i in range(3):
            if r[2, i] < 0.0:
                clcorner += 1 << i
        lp = p
        for i in range(3):
            lp = lp + _column(r, i) * (s[i] * wp.where((clcorner & (1 << i)) != 0, 1.0, -1.0))
        edges = mat43f()
        m = int(1)
        for i in range(3):
            if wp.abs(r[2, i]) < 0.5:
                edges[m] = _column(r, i) * (s[i] * wp.where((clcorner & (1 << i)) != 0, -2.0, 2.0))
                m += 1
        p0 = lp
        p1 = edges[1]
        p2 = edges[2]
        p3 = p0 + p1
        p4 = p0 + p2
        p5 = p3 + p2
        found = mat83f()
        nlines = wp.where(m > 2, 4, wp.where(m > 1, 1, 0))
        for i in range(nlines):
            origin = wp.where(i == 2, p3, wp.where(i == 3, p4, p0))
            direction = wp.where(i == 1 or i == 2, p2, p1)
            for q in range(2):
                for side in range(2):
                    hit, t, other = _crossing(origin, direction, q, ss[q] * float(2 * side - 1), ss)
                    point = origin + direction * t
                    if hit and point[2] <= margin:
                        if n < 8:
                            found[n] = wp.vec3(point[0], point[1], point[2] * 0.5)
                        n += 1
        a = p1[0]
        b = p2[0]
        c = p1[1]
        d = p2[1]
        det = a * d - b * c
        if m > 2:
            for i in range(4):
                llx = wp.where(i // 2 == 1, ss[0], -ss[0])
                lly = wp.where(i % 2 == 1, ss[1], -ss[1])
                x = llx - p0[0]
                y = lly - p0[1]
                u = (x * d - y * b) * (1.0 / det)
                v = (y * a - x * c) * (1.0 / det)
                z = p0[2] + u * p1[2] + v * p2[2]
                if u > 0.0 and v > 0.0 and u < 1.0 and v < 1.0 and z <= margin:
                    if n < 8:
                        found[n] = wp.vec3(llx, lly, z * 0.5)
                    n += 1
        for i in range(1 << (m - 1)):
            corner = wp.where(i == 1, p3, wp.where(i == 2, p4, wp.where(i == 3, p5, p0)))
            within = corner[0] > -ss[0] and corner[0] < ss[0] and corner[1] > -ss[1] and corner[1] < ss[1]
            if (i == 0 or within) and corner[2] <= margin:
                if n < 8:
                    found[n] = wp.vec3(corner[0], corner[1], corner[2] * 0.5)
                n += 1
        frame = mat1 @ wp.transpose(turn)
        origin = pos1
        normal = _column(frame, 2)
        if q2 == 1:
            frame = mat2 @ wp.transpose(turn)
            origin = pos2
            normal = -_column(frame, 2)
        n = wp.min(n, 8)
        for i in range(n):
            dist[i] = found[i][2]  # half the depth, as MuJoCo reported it
            pos[i] = frame @ (found[i] + wp.vec3(0.0, 0.0, ss[2])) + origin
        return n, dist, pos, normal
    code -= 12  # an edge of each box: box 1's face nearest that edge pair, against box 2's edge
    q1 = code // 3
    q2 = code % 3
    ax1 = wp.where(q2 == 1, 0, 1)
    ax2 = wp.where(q2 == 2, 0, 2)
    pax1 = wp.where(q1 == 1, 0, 1)
    pax2 = wp.where(q1 == 2, 0, 2)
    if rotabs[q1, ax1] < rotabs[q1, ax2]:
        ax1 = ax2
        ax2 = 3 - q2 - ax1
    if wp.abs(rott[q2, pax1]) < wp.abs(rott[q2, pax2]):
        pax1 = pax2
        pax2 = 3 - q1 - pax1
    turn = _turn(wp.where((cle1 & (1 << pax2)) != 0, pax2, pax2 + 3))
    p = turn @ pos21
    rnorm = turn @ clnorm
    r = turn @ rot
    half = wp.transpose(turn) @ size1
    s = wp.vec3(wp.abs(half[0]), wp.abs(half[1]), wp.abs(half[2]))
    p = wp.vec3(p[0], p[1], p[2] - s[2])
    sign1 = wp.where((cle2 & (1 << ax1)) != 0, 1.0, -1.0)
    sign2 = wp.where((cle2 & (1 << ax2)) != 0, 1.0, -1.0)
    along = _column(r, q2) * size2[q2]
    base0 = p + _column(r, ax1) * (size2[ax1] * sign1) + _column(r, ax2) * (size2[ax2] * sign2)
    base1 = p - _column(r, ax1) * (size2[ax1] * sign1) + _column(r, ax2) * (size2[ax2] * sign2)
    pu = mat43f()  # the edge's ends and its neighbor's, then along box 1's normal onto its face
    pu[0] = base0 + along
    pu[1] = base0 - along
    pu[2] = base1 + along
    pu[3] = base1 - along
    if wp.abs(rnorm[2]) < 1e-15:
        return 0, dist, pos, normal
    innorm = wp.where(inside, -1.0, 1.0) / rnorm[2]
    proj = mat43f()
    for i in range(4):
        proj[i] = pu[i] + rnorm * (-pu[i][2] * (1.0 / rnorm[2]))
    t0 = proj[0]
    t1 = proj[1] - proj[0]
    t2 = proj[2] - proj[0]
    found = mat83f()
    depth = vec8f(0.0)
    for i in range(4):
        origin = wp.where(i == 2, t0 + t1, wp.where(i == 3, t0 + t2, t0))
        direction = wp.where(i == 1 or i == 2, t2, t1)
        under = wp.where(i == 2, pu[1], wp.where(i == 3, pu[2], pu[0]))
        step = wp.where(i == 1 or i == 2, pu[2] - pu[0], pu[1] - pu[0])
        for q in range(2):
            for side in range(2):
                bound = s[q] * float(2 * side - 1)
                hit, t, other = _crossing(origin, direction, q, bound, s)
                if hit and (under[2] + step[2] * t) * innorm <= margin:
                    point = under * 0.5 + step * (0.5 * t)
                    point[q] = point[q] + 0.5 * bound
                    point[1 - q] = point[1 - q] + 0.5 * other
                    if n < 8:
                        found[n] = point
                        depth[n] = point[2] * innorm * 2.0
                    n += 1
    nl = n
    a = t1[0]
    b = t2[0]
    c = t1[1]
    d = t2[1]
    c1 = a * d - b * c  # MuJoCo reused it for a squared distance below, which its later corners then divided by
    for i in range(4):
        llx = wp.where(i // 2 == 1, s[0], -s[0])
        lly = wp.where(i % 2 == 1, s[1], -s[1])
        x = llx - t0[0]
        y = lly - t0[1]
        u = (x * d - y * b) * (1.0 / c1)
        v = (y * a - x * c) * (1.0 / c1)
        uout = u < 0.0 or u > 1.0
        vout = v < 0.0 or v > 1.0
        if (nl == 0 and uout and vout) or (nl != 0 and (uout or vout)):
            continue
        u = wp.clamp(u, 0.0, 1.0)
        v = wp.clamp(v, 0.0, 1.0)
        under = pu[0] * (1.0 - u - v) + pu[1] * u + pu[2] * v
        corner = wp.vec3(llx, lly, 0.0)
        c1 = wp.dot(corner - under, corner - under)
        if under[2] > 0.0 and c1 > margin2:
            continue
        if n < 8:
            found[n] = (corner + under) * 0.5
            depth[n] = wp.sqrt(c1) * wp.where(under[2] < 0.0, -1.0, 1.0)
        n += 1
    nf = n
    for i in range(4):
        x = proj[i][0]
        y = proj[i][1]
        off_x = x < -s[0] or x > s[0]
        off_y = y < -s[1] or y > s[1]
        if (nl == 0 and nf != 0 and off_x and off_y) or (nl != 0 and (off_x or off_y)):
            continue
        gap = float(0.0)
        point = wp.vec3(x * 0.5, y * 0.5, 0.0)
        for j in range(2):
            if proj[i][j] < -s[j]:
                gap += (proj[i][j] + s[j]) * (proj[i][j] + s[j])
                point[j] = -s[j] * 0.5
            elif proj[i][j] > s[j]:
                gap += (proj[i][j] - s[j]) * (proj[i][j] - s[j])
                point[j] = s[j] * 0.5
        gap += pu[i][2] * innorm * pu[i][2] * innorm
        if pu[i][2] > 0.0 and gap > margin2:
            continue
        if n < 8:
            found[n] = point + pu[i] * 0.5
            depth[n] = wp.sqrt(gap) * wp.where(pu[i][2] < 0.0, -1.0, 1.0)
        n += 1
    frame = mat1 @ wp.transpose(turn)
    normal = (frame @ rnorm) * wp.where(inside, -1.0, 1.0)
    n = wp.min(n, 8)
    for i in range(n):
        dist[i] = depth[i]
        pos[i] = frame @ (found[i] + wp.vec3(0.0, 0.0, s[2])) + pos1
    return n, dist, pos, normal


@wp.func
def _outside(point: wp.vec3, pos: wp.vec3, mat: wp.mat33, size: wp.vec3) -> int:
    """1 if `point` is outside the box grown by 1%, -1 if inside it shrunk by 1%, else 0 (`mju_outsideBox`)."""
    v = wp.transpose(mat) @ (point - pos)
    big = size * 1.01
    if wp.abs(v[0]) > big[0] or wp.abs(v[1]) > big[1] or wp.abs(v[2]) > big[2]:
        return 1
    small = size / 1.01
    if wp.abs(v[0]) < small[0] and wp.abs(v[1]) < small[1] and wp.abs(v[2]) < small[2]:
        return -1
    return 0


@wp.func
def box_box_legacy(
    pos1: wp.vec3, mat1: wp.mat33, size1: wp.vec3, pos2: wp.vec3, mat2: wp.mat33, size2: wp.vec3, margin: float
) -> Tuple[int, vec8f, mat83f, wp.vec3]:
    """Two boxes' contacts as MuJoCo 3.3 to 3.11 kept them: their count, distances, points and shared normal."""
    n, dist, pos, normal = _contacts(pos1, mat1, size1, pos2, mat2, size2, margin)
    good = int(0)  # bit i: contact i kept, neither outside one box and not in the other nor repeated after
    for i in range(n):
        out1 = _outside(pos[i], pos1, mat1, size1 + wp.vec3(margin))
        out2 = _outside(pos[i], pos2, mat2, size2 + wp.vec3(margin))
        if not ((out1 == 1 and out2 != -1) or (out2 == 1 and out1 != -1)):
            good = good | (1 << i)
    for i in range(n - 1):
        for j in range(i + 1, n):
            if (good & (1 << i)) != 0 and (good & (1 << j)) != 0:
                if pos[i][0] == pos[j][0] and pos[i][1] == pos[j][1] and pos[i][2] == pos[j][2]:
                    good = good & ~(1 << i)
    kept = int(0)
    out_dist = vec8f(1e10)
    out_pos = mat83f()
    for i in range(n):
        if (good & (1 << i)) != 0:
            out_dist[kept] = dist[i]
            out_pos[kept] = pos[i]
            kept += 1
    return kept, out_dist, out_pos, normal


@functools.lru_cache(maxsize=None)
def _wrapper() -> "wp.Function":
    """MuJoCo Warp's box-pair collision function, with `box_box_legacy` for its contact core."""
    func = collision_primitive.box_box_wrapper.func
    names = {**func.__globals__, "box_box": box_box_legacy, "__name__": __name__}
    clone = types.FunctionType(func.__code__, names, func.__name__, func.__defaults__, func.__closure__)
    clone.__annotations__, clone.__doc__ = dict(func.__annotations__), func.__doc__
    return wp.func(clone)


@contextmanager
def legacy_box_box() -> Iterator[None]:
    """Within it, MuJoCo Warp kernels built or captured collide box pairs, which `DisableBit.NATIVECCD` routes here."""
    key = next(k for k in collision_primitive._PRIMITIVE_COLLISIONS if k[0].name == k[1].name == "BOX")
    with _LOCK:
        table = collision_primitive._PRIMITIVE_COLLISIONS
        original, table[key] = table[key], _wrapper()
        try:
            yield
        finally:
            table[key] = original
