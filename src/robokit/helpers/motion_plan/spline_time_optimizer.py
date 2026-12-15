# pyright: reportArgumentType=false, reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false
"""Time-optimal timing of a fixed B-spline path under velocity, acceleration, jerk and torque limits."""

# After cuRobo's TimeOpt (cuRoboV2-Fast, arXiv 2611.06913), Apache-2.0: log barriers on x = (ds/dt)^2, solved by LM.

from enum import Enum
from typing import Any, Optional, Tuple, cast

import numpy as np
import warp as wp

from robokit.opt import VarValues, VectorVar
from robokit.opt.fused import FusedCost, FusedLayout, entry
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.lstsq import lstsq_numpy
from robokit.robo.robot_kernels import MAX_DYNAMICS_JOINTS, rnea_func
from robokit.robo.robot_spec import RobotSpec
from robokit.utils.warp_utils import wp_device_type, wp_vec7


COEFFICIENTS = 32  # of the squared path speed
SPANS = COEFFICIENTS - 3
_sym33 = wp.types.vector(length=6, dtype=wp.float32)  # a symmetric 3x3: (00, 01, 02, 11, 12, 22)


@wp.func
def _bases(t: float) -> Tuple[wp.vec4, wp.vec4, wp.vec4]:
    """A cubic B-spline span's four weights at `t`, and their first and second derivatives over `t`."""
    s = 1.0 - t
    b0 = wp.vec4(
        s * s * s, 3.0 * t * t * t - 6.0 * t * t + 4.0, -3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0, t * t * t
    )
    b1 = wp.vec4(-s * s, 3.0 * t * t - 4.0 * t, -3.0 * t * t + 2.0 * t + 1.0, t * t) * 0.5
    return b0 / 6.0, b1, wp.vec4(1.0 - t, 3.0 * t - 2.0, -3.0 * t + 1.0, t)


@wp.func
def _span(w: float, spans: int) -> int:
    return wp.clamp(int(wp.floor(w)), 0, spans - 1)


@wp.func
def _node_torque(torque: wp.array4d(dtype=wp.float32), path: int, node: int, dof: int) -> wp.vec3:
    """(g, A, B) of a joint at a node, from `_torque_kernel`'s inverse dynamics."""
    g = torque[path, node, dof, 0]
    return wp.vec3(g, torque[path, node, dof, 1] - g, torque[path, node, dof, 2] - g)


@wp.func
def _speed(r: wp.array2d(dtype=wp.float32), path: int, s: float) -> wp.vec3:
    """x, x', x'' at `s` of the coefficients `r`."""
    spans = r.shape[1] - 3
    w = s * float(spans)
    span = _span(w, spans)
    t = w - float(span)
    b0, b1, b2 = _bases(t)
    c = wp.vec4(r[path, span], r[path, span + 1], r[path, span + 2], r[path, span + 3])
    k = float(spans)
    return wp.vec3(wp.dot(c, b0), wp.dot(c, b1) * k, wp.dot(c, b2) * k * k)


class _TimingKey(Enum):
    SPEED = 0  # `_SplineTimingCost`'s variable: the squared path speed's coefficients over each path's reference


@wp.struct
class _TimingArgs:
    derivatives: wp.array3d(dtype=wp.vec3)  # (paths, nodes, joints): q', q'', q''' over s
    torque: wp.array4d(dtype=wp.float32)  # `_torque_kernel`'s; empty without dynamics
    inverse_limits: wp.array2d(dtype=wp.float32)  # (joints, 4): 1 / velocity, acceleration, jerk, effort limits
    reference: wp.array1d(dtype=wp.float32)  # each path's speed scale: x = reference * y
    mu: wp.array1d(dtype=wp.float32)  # each path's barrier weight, shrunk by `mu_scale` once each step LM takes
    mu_scale: float
    num_nodes: int


@wp.func
def _shrink(a: _TimingArgs, path: int):
    """The barrier shrunk once LM takes a path's step (its epilogue): the next linearization's weight."""
    a.mu[path] = a.mu[path] * a.mu_scale


@wp.func
def _node_terms(
    a: _TimingArgs, path: int, node: int, ys: wp.vec3, mu: float, dof_first: int, dof_step: int, need: int
) -> Tuple[float, wp.vec3, _sym33]:  # fmt: skip
    """A node's duration (joint group 0's) and its joints' barriers; `need`: their gradient, Gauss-Newton Hessian."""
    ref = a.reference[path]
    xs = ys * ref
    x = xs[0]
    grad, hess = wp.vec3(0.0), _sym33()
    if x <= 0.0:
        return 1.0e30, grad, hess
    weight = 1.0 / float(a.num_nodes - 1)
    if node == 0 or node == a.num_nodes - 1:
        weight *= 0.5
    weight *= wp.sqrt(ref) * wp.where(dof_first == 0, 1.0, 0.0)  # (sqrt(ref): the duration over the reference's)
    root = wp.sqrt(x)
    cost = weight / root
    if need != 0:
        grad[0] = -0.5 * weight / (x * root)
        hess[0] = 0.75 * weight / (x * x * root)
    for dof in range(dof_first, a.derivatives.shape[2], dof_step):
        p = a.derivatives[path, node, dof]
        lim = a.inverse_limits[dof]
        v0 = p[0] * p[0] * lim[0] * lim[0]  # squared velocity: v0 x
        c0, c1 = p[1] * lim[1], 0.5 * p[0] * lim[1]  # acceleration: c0 x + c1 x'
        acc = c0 * x + c1 * xs[1]
        yy = (p[2] * x + 1.5 * p[1] * xs[1] + 0.5 * p[0] * xs[2]) * lim[2]  # jerk: root yy
        j0, j1, j2 = yy * 0.5 / root + root * p[2] * lim[2], root * 1.5 * p[1] * lim[2], root * 0.5 * p[0] * lim[2]
        jerk = root * yy
        e0, e1, tau = float(0.0), float(0.0), float(0.0)
        if a.torque.shape[0] > 0:  # torque: e0 x + e1 x' + gravity's
            tq = _node_torque(a.torque, path, node, dof)
            e0, e1 = tq[2] * lim[3], 0.5 * tq[1] * lim[3]
            tau = e0 * x + e1 * xs[1] + tq[0] * lim[3]
        sv, sa, sj, st = 1.0 - v0 * x, 1.0 - acc * acc, 1.0 - jerk * jerk, 1.0 - tau * tau  # the slacks, each <= 1
        if wp.min(wp.min(sv, sa), wp.min(sj, st)) <= 0.0:
            return 1.0e30, grad, hess
        cost -= mu * wp.log(sv * sa * sj * st)
        if need != 0:  # -mu log(1 - v): mu v' / (1 - v), mu v' v'^T / (1 - v)^2; -mu log(1 - a^2) likewise
            qv, qa, qj, qt = mu / sv, 2.0 * mu * acc / sa, 2.0 * mu * jerk / sj, 2.0 * mu * tau / st
            grad += wp.vec3(qv * v0 + qa * c0 + qj * j0 + qt * e0, qa * c1 + qj * j1 + qt * e1, qj * j2)
            hv = mu * v0 * v0 / (sv * sv)
            ha = 2.0 * mu * (1.0 + acc * acc) / (sa * sa)
            hj = 2.0 * mu * (1.0 + jerk * jerk) / (sj * sj)
            ht = 2.0 * mu * (1.0 + tau * tau) / (st * st)
            hess += _sym33(
                hv + ha * c0 * c0 + hj * j0 * j0 + ht * e0 * e0,
                ha * c0 * c1 + hj * j0 * j1 + ht * e0 * e1,
                hj * j0 * j2,
                ha * c1 * c1 + hj * j1 * j1 + ht * e1 * e1,
                hj * j1 * j2,
                hj * j2 * j2,
            )
    return cost, grad * ref, hess * (ref * ref)


@wp.func
def _sym_times(h: _sym33, d: wp.vec3) -> wp.vec3:
    return wp.vec3(
        h[0] * d[0] + h[1] * d[1] + h[2] * d[2],
        h[1] * d[0] + h[3] * d[1] + h[4] * d[2],
        h[2] * d[0] + h[4] * d[1] + h[5] * d[2],
    )


@wp.kernel
def _timing_kernel(
    a: _TimingArgs,
    y: wp.array2d(dtype=wp.float32),
    need: int,
    costs: wp.array1d(dtype=wp.float32),
    jtj: wp.array3d(dtype=wp.float32),
    jtr: wp.array3d(dtype=wp.float32),
):
    """A node's cost, and with `need` its Jᵀr and JᵀJ, added (`LMOptimizer`, off CUDA)."""
    path, node = wp.tid()  # pyright: ignore[reportAssignmentType]
    kd = float(SPANS)
    w = float(node) / float(a.num_nodes - 1) * kd
    span = _span(w, SPANS)
    t = w - float(span)
    b0, b1, b2 = _bases(t)
    c = wp.vec4(y[path, span], y[path, span + 1], y[path, span + 2], y[path, span + 3])
    ys = wp.vec3(wp.dot(c, b0), wp.dot(c, b1) * kd, wp.dot(c, b2) * kd * kd)
    cost, g, h = _node_terms(a, path, node, ys, a.mu[path], 0, 1, need)
    if node < a.num_nodes - 1 and _speed(y, path, (float(node) + 0.5) / float(a.num_nodes - 1))[0] <= 0.0:
        cost += 1.0e30  # x > 0 between the nodes too
    wp.atomic_add(costs, path, cost)
    if need != 0:
        for m in range(4):
            dm = wp.vec3(b0[m], b1[m] * kd, b2[m] * kd * kd)  # d(y, y', y'') / d coefficient span + m
            wp.atomic_add(jtr, path, span + m, 0, wp.dot(g, dm))
            for n in range(4):
                dn = wp.vec3(b0[n], b1[n] * kd, b2[n] * kd * kd)
                wp.atomic_add(jtj, path, span + m, span + n, wp.dot(_sym_times(h, dm), dn))


class _SplineTimingCost(FusedCost):
    """Each path's duration plus log barriers on its nodes' limits (1e30 past one), over `_TimingKey.SPEED`."""

    var_key = _TimingKey.SPEED
    residual_weight = None

    def __init__(self, args: Any, dofs: int):
        self.args, self.dofs = args, dofs
        self._none = wp.zeros((1, 1, 1), dtype=wp.float32, device=args.reference.device)

    @property
    def residual_dim(self) -> int:
        return int(self.args.num_nodes)

    def compute_weighted_residual(self, var_values: VarValues, *args: Any, **kwargs: Any) -> wp.array:
        raise NotImplementedError("_SplineTimingCost adds its normal equations itself")

    def accumulate_normal_equations(
        self, var_values: VarValues, *, costs: wp.array, JtJ: Optional[wp.array] = None, Jtr: Optional[wp.array] = None
    ):
        """Its cost, and with `JtJ` its Jᵀr and Gauss-Newton JᵀJ."""
        y = cast(VectorVar, var_values.get(self.var_key)).x
        need = JtJ is not None
        out = [costs, JtJ if need else self._none, Jtr if need else self._none]
        wp.launch(_timing_kernel, (y.shape[0], self.args.num_nodes), [self.args, y, int(need)], out, device=y.device)

    def get_item_count(self, state: Any, width: int) -> int:
        """Its joints, in groups over copies."""
        return min(4, self.dofs) if width == 32 else 0

    def get_entry_band(self, layout: FusedLayout) -> Optional[int]:
        """A coefficient's spans reach three coefficients on each side."""
        return 3

    def fused_args(self, state: Any, layout: FusedLayout) -> Any:
        """Its paths' derivatives, limits, references and barrier weights."""
        return self.args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its joints' shares (its function is built for them)."""
        return (min(4, self.dofs),)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """Coefficient k's span: its nodes' cost, and (LM) their Jᵀr and JᵀJ on coefficients k to k + 3, an element."""
        GN = layout.accumulate == "gauss_newton"
        own, aq, OWNED = layout.own(static[0]), layout.add_quadratic(), layout.owned  # (its joints in shares)
        K = COEFFICIENTS

        def timing(a: _TimingArgs, x: VectorVar.Fused, sums: layout.Sums) -> layout.Sums:
            path = x.problem
            mu = a.mu[path]  # (shrunk once a step is taken: LM's epilogue, `_shrink`)
            for o in range(wp.static(OWNED)):
                en, _q = own(x, o)
                k = en.index
                c, c1 = wp.vec4(), wp.vec4()  # coefficients k to k + 3, and k + 1 to k + 4
                for oo in range(5):
                    v, _dv = entry(x, wp.min(k + oo, K - 1))
                    if oo < 4:
                        c[oo] = v
                    if oo > 0:
                        c1[oo - 1] = v
                cost = float(0.0)
                kd, n = float(SPANS), a.num_nodes
                gs, hs = wp.vec4(), wp.mat44()  # span k's sums on coefficients k to k + 3 (upper triangle)
                if k < SPANS and en.on != 0:
                    first = int(wp.floor(float(k) * float(n - 1) / kd))
                    for node in range(first, wp.min(first + (n - 1) // SPANS + 2, n)):
                        w = float(node) / float(n - 1) * kd
                        if _span(w, SPANS) == k:
                            t = w - float(k)
                            b0, b1, b2 = _bases(t)
                            ys = wp.vec3(wp.dot(c, b0), wp.dot(c, b1) * kd, wp.dot(c, b2) * kd * kd)
                            # its joints: this evaluation's part of them (joints part, part + parts, ...)
                            nc, g, h = _node_terms(a, path, node, ys, mu, en.part, en.parts, wp.static(int(GN)))
                            cost += nc
                            if node < n - 1 and en.part == 0:  # x > 0 between the nodes too (k's span or the next)
                                wm = (float(node) + 0.5) / float(n - 1) * kd
                                next_span = _span(wm, SPANS) > k
                                tm = wm - float(wp.where(next_span, k + 1, k))
                                bm, _bm1, _bm2 = _bases(tm)
                                if wp.dot(wp.where(next_span, c1, c), bm) <= 0.0:
                                    cost += 1.0e30
                            if wp.static(GN):
                                for m in range(4):
                                    dm = wp.vec3(
                                        b0[m], b1[m] * kd, b2[m] * kd * kd
                                    )  # d(y, y', y'') / d coefficient k + m
                                    hd = _sym_times(h, dm)
                                    gs[m] = gs[m] + wp.dot(g, dm)
                                    for nn in range(m, 4):
                                        hs[m, nn] = hs[m, nn] + wp.dot(
                                            hd, wp.vec3(b0[nn], b1[nn] * kd, b2[nn] * kd * kd)
                                        )
                if wp.static(GN):  # (every entry: its row gathered from the elements reaching it)
                    sums = aq(sums, x, en, gs, hs)
                sums = aq(sums, x, en, 2.0 * cost)  # (its share's)
            return sums

        return timing


@wp.kernel
def _controls_kernel(
    frames: wp.array3d(dtype=wp.float32),  # (paths, frames, dofs)
    fit: wp.array2d(dtype=wp.float32),  # (controls, frames): the spline's control polygon from its samples
    controls: wp.array3d(dtype=wp.float32),
):
    path, control, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    total = float(0.0)
    for f in range(fit.shape[1]):
        total += fit[control, f] * frames[path, f, dof]
    controls[path, control, dof] = total


@wp.func
def _path_derivatives(controls: wp.array3d(dtype=wp.float32), path: int, dof: int, s: float) -> wp.vec4:
    """q, dq/ds, d2q/ds2, d3q/ds3 of joint `dof` at `s`, over the moving spans [1, spans - 1]."""
    spans = controls.shape[1] - 3
    length = float(spans - 2)
    u = 1.0 + s * length
    span = wp.clamp(int(wp.floor(u)), 1, spans - 2)  # the moving spans; s = 1 is the last one's end
    t = u - float(span)
    b0, b1, b2 = _bases(t)
    out = wp.vec4(0.0)
    b3 = wp.vec4(-1.0, 3.0, -3.0, 1.0)
    for m in range(4):
        c = controls[path, span + m, dof]
        out += c * wp.vec4(b0[m], b1[m] * length, b2[m] * length * length, b3[m] * length * length * length)
    return out


@wp.kernel
def _nodes_kernel(
    controls: wp.array3d(dtype=wp.float32),
    num_nodes: int,
    derivatives: wp.array3d(dtype=wp.vec3),  # (paths, nodes, dofs): q', q'', q''' over s
):
    path, node, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    d = _path_derivatives(controls, path, dof, float(node) / float(num_nodes - 1))
    derivatives[path, node, dof] = wp.vec3(d[1], d[2], d[3])


@wp.kernel
def _torque_kernel(
    controls: wp.array3d(dtype=wp.float32),
    num_nodes: int,
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # the robot's spec tensors, as `rnea_func` takes them
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    link_inertias: wp.array1d(dtype=wp.mat33),
    torque: wp.array4d(dtype=wp.float32),  # (paths, nodes, dofs, 3): g, A + g, B + g (`_node_torque` reads them)
):
    """Path torque as `A x' / 2 + B x + g` in the squared path speed x, by three inverse dynamics, a thread each."""
    path, node, part = wp.tid()  # pyright: ignore[reportAssignmentType]
    s = float(node) / float(num_nodes - 1)
    q, d1 = wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float), wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float)
    d2, zero = wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float), wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float)
    for dof in range(controls.shape[2]):
        d = _path_derivatives(controls, path, dof, s)
        q[dof] = d[0]
        d1[dof] = d[1]
        d2[dof] = d[2]
    velocity, acceleration = zero, zero
    if part == 1:
        acceleration = d1
    elif part == 2:
        velocity = d1
        acceleration = d2
    tau = rnea_func(
        q,
        velocity,
        acceleration,
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_types,
        joint_axes,
        parent_joint_transforms,
        parent_joint_indices,
        topological_order_joint_indices,
        link_parent_joint_indices,
        link_masses,
        link_local_com,
        link_inertias,
    )
    for dof in range(controls.shape[2]):
        torque[path, node, dof, part] = tau[dof]


@wp.kernel
def _init_kernel(
    derivatives: wp.array3d(dtype=wp.vec3),
    torque: wp.array4d(dtype=wp.float32),
    limits: wp.array2d(dtype=wp.float32),
    largest: wp.array1d(dtype=wp.float32),  # each path's largest constant speed every node allows, from 1e6
):
    path, node = wp.tid()  # pyright: ignore[reportAssignmentType]
    x = float(1.0e6)
    for dof in range(derivatives.shape[2]):
        p = derivatives[path, node, dof]
        lim = limits[dof]
        if wp.abs(p[0]) > 1.0e-9:
            x = wp.min(x, lim[0] * lim[0] / (p[0] * p[0]))
        if wp.abs(p[1]) > 1.0e-9:
            x = wp.min(x, lim[1] / wp.abs(p[1]))
        if wp.abs(p[2]) > 1.0e-9:
            x = wp.min(x, wp.pow(lim[2] / wp.abs(p[2]), 2.0 / 3.0))
        if torque.shape[0] > 0:  # held by gravity alone beyond the limit: no speed is feasible
            tq = _node_torque(torque, path, node, dof)
            x = wp.min(x, wp.max(lim[3] - wp.abs(tq[0]), 0.0) / wp.max(wp.abs(tq[2]), 1.0e-9))
    wp.atomic_min(largest, path, x)


@wp.kernel
def _start_kernel(
    largest: wp.array1d(dtype=wp.float32),
    mu0: float,
    mu_scale: float,
    reference: wp.array1d(dtype=wp.float32),
    mu: wp.array1d(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
):
    """Start at half the largest constant speed (y = 1/2 of it as `reference`), the barrier weight `mu0` shrunk."""
    path, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    y[path, k] = 0.5
    if k == 0:
        reference[path] = wp.max(largest[path], 1.0e-9)  # an infeasible path gets an absurd duration
        mu[path] = mu0 * mu_scale  # (shrunk before the first linearization, as after each step LM takes)


@wp.kernel
def _scale_kernel(
    y: wp.array2d(dtype=wp.float32), reference: wp.array1d(dtype=wp.float32), r: wp.array2d(dtype=wp.float32)
):
    path, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    r[path, k] = y[path, k] * reference[path]


@wp.func
def _gauss_time(r: wp.array2d(dtype=wp.float32), path: int, s0: float, s1: float) -> float:
    """Integral of 1 / sqrt(x) over [s0, s1], three-point Gauss-Legendre."""
    half = 0.5 * (s1 - s0)
    mid = 0.5 * (s1 + s0)
    offset = half * 0.7745966692414834
    total = 0.0
    for i in range(3):
        s = mid
        w = 8.0 / 9.0
        if i == 1:
            s = mid - offset
            w = 5.0 / 9.0
        elif i == 2:
            s = mid + offset
            w = 5.0 / 9.0
        total += w / wp.sqrt(wp.max(_speed(r, path, s)[0], 1.0e-12))
    return total * half


@wp.kernel
def _interval_kernel(r: wp.array2d(dtype=wp.float32), num_nodes: int, intervals: wp.array2d(dtype=wp.float32)):
    """Each node's time since the previous node (0 at the first)."""
    path, node = wp.tid()  # pyright: ignore[reportAssignmentType]
    h = 1.0 / float(num_nodes - 1)
    intervals[path, node] = wp.where(node > 0, _gauss_time(r, path, float(node - 1) * h, float(node) * h), 0.0)


@wp.kernel
def _times_kernel(
    intervals: wp.array2d(dtype=wp.float32), times: wp.array2d(dtype=wp.float32), duration: wp.array1d(dtype=wp.float32)
):
    """Each node's time, and the path's duration."""
    path, node = wp.tid()  # pyright: ignore[reportAssignmentType]
    t = float(0.0)
    for i in range(node + 1):
        t += intervals[path, i]
    times[path, node] = t
    if node == times.shape[1] - 1:
        duration[path] = t


@wp.kernel
def _sample_kernel(
    controls: wp.array3d(dtype=wp.float32),
    r: wp.array2d(dtype=wp.float32),
    times: wp.array2d(dtype=wp.float32),
    duration: wp.array1d(dtype=wp.float32),
    sample_dt: float,
    out: wp.array3d(dtype=wp.float32),  # (paths, samples, dofs)
    span: wp.array1d(dtype=wp.float32),  # each path's time over all its samples, the last ones held still
):
    """Positions every `sample_dt` or more (fixed count): bisect the node times, then Newton steps on t(s)."""
    path, sample = wp.tid()  # pyright: ignore[reportAssignmentType]
    num_nodes = times.shape[1]
    used = wp.clamp(int(wp.ceil(duration[path] / sample_dt)) + 1, 2, out.shape[1])  # the moving samples
    step = duration[path] / float(used - 1)
    if sample == 0:
        span[path] = step * float(out.shape[1] - 1)
    target = wp.min(step * float(sample), duration[path])
    lo, hi = int(0), num_nodes - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if times[path, mid] <= target:
            lo = mid
        else:
            hi = mid
    h = 1.0 / float(num_nodes - 1)
    s0 = float(lo) * h
    gap = times[path, hi] - times[path, lo]
    s = s0 + h * wp.clamp((target - times[path, lo]) / wp.max(gap, 1.0e-12), 0.0, 1.0)
    for _ in range(5):
        err = times[path, lo] + _gauss_time(r, path, s0, s) - target
        s = wp.clamp(s - err * wp.sqrt(wp.max(_speed(r, path, s)[0], 1.0e-12)), s0, s0 + h)
    if sample >= used - 1:
        s = 1.0
    for dof in range(out.shape[2]):
        out[path, sample, dof] = _path_derivatives(controls, path, dof, s)[0]


@wp.kernel
def _limit_excess_kernel(
    q: wp.array3d(dtype=wp.float32),  # (paths, samples, dofs), evenly spaced over `span`
    span: wp.array1d(dtype=wp.float32),
    limits: wp.array2d(dtype=wp.float32),  # (dofs, 3): velocity, acceleration, jerk, unscaled
    tolerance: float,
    excess: wp.array1d(dtype=wp.float32),  # each path's largest ratio to a limit, less 1 - tolerance, where positive
):
    """The samples' five-point velocity, acceleration and jerk (ends held) against the limits, max-accumulated."""
    path, sample, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    last = q.shape[1] - 1
    dt = span[path] / float(last)
    p0 = q[path, wp.max(sample - 2, 0), dof]
    p1 = q[path, wp.max(sample - 1, 0), dof]
    p2 = q[path, sample, dof]
    p3 = q[path, wp.min(sample + 1, last), dof]
    p4 = q[path, wp.min(sample + 2, last), dof]
    velocity = (p0 - 8.0 * p1 + 8.0 * p3 - p4) / (12.0 * dt)
    acceleration = (-p0 + 16.0 * p1 - 30.0 * p2 + 16.0 * p3 - p4) / (12.0 * dt * dt)
    jerk = (-0.5 * p0 + p1 - p3 + 0.5 * p4) / (dt * dt * dt)
    lim = limits[dof]
    ratio = wp.max(wp.max(wp.abs(velocity) / lim[0], wp.abs(acceleration) / lim[1]), wp.abs(jerk) / lim[2])
    if ratio > 1.0 - tolerance:
        wp.atomic_max(excess, path, ratio - (1.0 - tolerance))


def spline_fit_matrix(num_frames: int, steps: int) -> np.ndarray:
    """`(controls, frames)` map from a rest-to-rest spline trajectory's samples to its control polygon.

    >>> fit = spline_fit_matrix(41, 2)
    >>> fit.shape, round(float(fit[:4, 0].sum()), 6), round(float(fit[-4:, -1].sum()), 6)
    ((23, 41), 4.0, 4.0)
    """
    spans = (num_frames - 1) // steps
    basis = np.zeros((num_frames, spans + 3))
    for frame in range(num_frames):
        span = min(frame // steps, spans - 1)
        t = frame / steps - span
        basis[frame, span : span + 4] = [(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3]
    basis /= 6.0
    fixed = np.zeros((num_frames, num_frames))
    fixed[:, 0] = basis[:, :4].sum(1)  # the 4 first controls are the first frame, the 4 last the last frame
    fixed[:, -1] = basis[:, -4:].sum(1)
    fit = np.zeros((spans + 3, num_frames))
    fit[:4, 0] = 1.0
    fit[-4:, -1] = 1.0
    fit[4:-4] = lstsq_numpy(basis[:, 4:-4], np.eye(num_frames) - fixed)
    return fit


class SplineTimeOptimizer:
    """Time a batch of rest-to-rest spline paths as fast as their joint limits allow; see the module docstring.

    Example:
        >>> frames = np.zeros((1, 41, 2), np.float32)
        >>> frames[0, :, 0] = np.linspace(0.0, 1.0, 41)
        >>> opt = SplineTimeOptimizer(41, 2, np.array([2.0, 2.0]), 15.0, 500.0, device="cpu")
        >>> q, span = opt.solve(wp.array(frames, dtype=wp.float32, device="cpu"))
        >>> assert q.shape == (1, 512, 2) and 1.2 < float(opt.duration.numpy()[0]) < 1.5
    """

    def __init__(
        self,
        num_frames: int,
        steps: int,
        velocity_limits: np.ndarray,
        acceleration_limit: float,
        jerk_limit: float,
        limit_scale: float = 0.95,
        num_nodes: int = 128,
        iters: int = 20,
        mu_scale: float = 0.8,  # the barrier weight's shrink per step LM takes; faster stalls short of the optimum
        num_samples: int = 512,
        sample_dt: float = 0.01,
        robot_spec: Optional[RobotSpec] = None,
        device: wp_device_type = None,
    ):
        """`robot_spec` (the joints') adds its effort limits on the joint torques, from its link inertias."""
        self.device = wp.get_device(device)
        self.dofs = len(velocity_limits)
        self.num_nodes, self.iters, self.mu_scale = num_nodes, iters, mu_scale
        self.num_samples, self.sample_dt = num_samples, sample_dt
        self._fit = wp.array(spline_fit_matrix(num_frames, steps).astype(np.float32), device=self.device)
        effort = np.full(self.dofs, np.inf) if robot_spec is None else robot_spec.actuated_joint_effort_limits
        limits = np.stack(
            [
                np.asarray(velocity_limits, np.float32),
                np.full(self.dofs, acceleration_limit),
                np.full(self.dofs, jerk_limit),
                np.minimum(effort, 1.0e9),
            ],
            axis=1,
        )
        self._limits = wp.array((limits * limit_scale).astype(np.float32), dtype=wp.float32, device=self.device)
        self._inverse_limits = wp.array((1.0 / (limits * limit_scale)).astype(np.float32), device=self.device)
        self._sample_limits = wp.array(limits[:, :3].astype(np.float32), dtype=wp.float32, device=self.device)
        self._dynamics = None
        if robot_spec is not None:
            if robot_spec.num_joints > MAX_DYNAMICS_JOINTS or robot_spec.num_actuated_joints != self.dofs:
                raise ValueError(f"torque limits need {self.dofs} actuated of at most {MAX_DYNAMICS_JOINTS} joints")
            t = robot_spec.get_tensors(str(self.device))
            self._dynamics = [
                t.actuated_joint_indices,
                t.mimic_actuated_joint_indices,
                t.mimic_multipliers,
                t.mimic_offsets,
                t.joint_types,
                t.joint_axes,
                t.parent_joint_transforms,
                t.parent_joint_indices,
                t.topological_order_joint_indices,
                t.link_parent_joint_indices,
                t.link_masses,
                t.link_local_com_positions,
                t.link_inertias,
            ]
        self._paths = 0

    def allocate(self, paths: int):
        """Buffers and the LM solve for this many paths, built and run once: a CUDA graph capture can't do either."""
        n, k, d, dev = self.num_nodes, COEFFICIENTS, self.dofs, self.device
        self._paths = paths
        self._controls = wp.zeros((paths, self._fit.shape[0], d), dtype=wp.float32, device=dev)
        self._derivatives = wp.zeros((paths, n, d), dtype=wp.vec3, device=dev)
        self._coefficients = wp.zeros((paths, k), dtype=wp.float32, device=dev)
        self._times = wp.zeros((paths, n), dtype=wp.float32, device=dev)
        self._intervals = wp.zeros((paths, n), dtype=wp.float32, device=dev)
        self._largest = wp.zeros(paths, dtype=wp.float32, device=dev)
        self.duration = wp.zeros(paths, dtype=wp.float32, device=dev)
        self.span = wp.zeros(paths, dtype=wp.float32, device=dev)
        self.q = wp.zeros((paths, self.num_samples, d), dtype=wp.float32, device=dev)
        self._torque = wp.zeros((paths if self._dynamics else 0, n, d, 3), dtype=wp.float32, device=dev)
        args = _TimingArgs()
        args.derivatives, args.torque, args.inverse_limits = self._derivatives, self._torque, self._inverse_limits
        args.reference, args.mu = wp.zeros(paths, dtype=wp.float32, device=dev), wp.zeros(paths, device=dev)
        args.mu_scale, args.num_nodes = self.mu_scale, n
        self._args = args
        self._values = VarValues.from_var(
            VectorVar(wp.zeros((paths, k), dtype=wp.float32, device=dev)), _TimingKey.SPEED
        )
        config = LMOptimizerConfig(max_iter=self.iters, early_stopping_interval=0, fused="auto")
        self._lm = LMOptimizer([_SplineTimingCost(args, d)], config, device=dev)  # (the CPU's: unfused)
        self._lm.epilogue = (_shrink, args)  # (the barrier's weight: this solve's state, not its term's)
        self._lm.solve(self._values)

    def solve(self, frames: wp.array) -> Tuple[wp.array, wp.array]:
        """Time `(paths, frames, dofs)` spline samples, in kernels alone (a CUDA graph's, once allocated).

        Returns:
            `(paths, num_samples, dofs)` positions every `sample_dt` or more and their span (`duration`: each path's).
        """
        paths = int(frames.shape[0])
        if paths != self._paths:
            self.allocate(paths)
        n, k, d, dev = self.num_nodes, COEFFICIENTS, self.dofs, self.device
        wp.launch(_controls_kernel, (paths, self._fit.shape[0], d), [frames, self._fit], [self._controls], device=dev)
        wp.launch(_nodes_kernel, (paths, n, d), [self._controls, n], [self._derivatives], device=dev)
        if self._dynamics is not None:
            wp.launch(_torque_kernel, (paths, n, 3), [self._controls, n, *self._dynamics], [self._torque], device=dev)
        self._largest.fill_(1.0e6)
        wp.launch(
            _init_kernel, (paths, n), [self._derivatives, self._torque, self._limits], [self._largest], device=dev
        )
        # the barrier weight a constraint, whatever the joints: 0.12 over the nodes (Franka paths'); shrunk first
        mu0 = 0.12 / n / self.mu_scale
        y = cast(VectorVar, self._values.get(_TimingKey.SPEED)).x
        outputs = [self._args.reference, self._args.mu, y]
        wp.launch(_start_kernel, (paths, k), [self._largest, float(mu0), self.mu_scale], outputs, device=dev)
        self._lm.solve(self._values)
        wp.launch(_scale_kernel, (paths, k), [y, self._args.reference], [self._coefficients], device=dev)
        wp.launch(_interval_kernel, (paths, n), [self._coefficients, n], [self._intervals], device=dev)
        wp.launch(_times_kernel, (paths, n), [self._intervals], [self._times, self.duration], device=dev)
        wp.launch(
            _sample_kernel,
            (paths, self.num_samples),
            [self._controls, self._coefficients, self._times, self.duration, self.sample_dt],
            [self.q, self.span],
            device=dev,
        )
        return self.q, self.span

    def accumulate_limit_excess(self, excess: wp.array, tolerance: float = 1.0e-3):
        """Max-accumulate each path's five-point derivative excess over `1 - tolerance` of its limits, as judged."""
        wp.launch(
            _limit_excess_kernel,
            dim=self.q.shape,
            inputs=[self.q, self.span, self._sample_limits, tolerance],
            outputs=[excess],
            device=self.device,
        )


__all__ = ["SplineTimeOptimizer", "spline_fit_matrix"]
