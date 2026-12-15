# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIncompatibleVariableOverride=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportCallIssue=false
# pyright: reportAssignmentType=false
# pyright: reportReturnType=false
"""Make fingertip spheres hold an object against disturbance wrenches, using BODex's bilevel grasp energy."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import warp as wp

from robokit.costs.dense.scene_distance_cost import (
    _scene_offsets_for,
    _transform_contact_points_kernel,
)
from robokit.costs.robot_cost import RobotCost
from robokit.geom import WarpScene
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.var_values import VarValues
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.utils.warp_utils import wp_device_type, wp_vec7


if TYPE_CHECKING:
    from robokit.robo import Robot, RobotState


MAX_CONTACTS = 5
MAX_VARS = 3 * MAX_CONTACTS  # (pressure, tangent 1, tangent 2) per contact
NUM_EDGES = 8  # friction-pyramid edges
MAX_GROUPS = 4
MAX_ROWS = NUM_EDGES * MAX_CONTACTS + MAX_CONTACTS + MAX_GROUPS  # friction, pressure bounds, group minimums
_INF = 1.0e9
_vecv = wp.types.vector(length=MAX_VARS, dtype=wp.float32)
_vecr = wp.types.vector(length=MAX_ROWS, dtype=wp.float32)
_matv = wp.types.matrix(shape=(MAX_VARS, MAX_VARS), dtype=wp.float32)


@wp.func
def _tangents(n: wp.vec3) -> Tuple[wp.vec3, wp.vec3]:
    """Tangent axes of the contact frame, from world y (or z when n is nearly along y)."""
    ref = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.99:
        ref = wp.vec3(0.0, 0.0, 1.0)
    t1 = wp.normalize(ref - wp.dot(ref, n) * n)
    return t1, wp.cross(n, t1)


@wp.func
def _force_axis(n: wp.vec3, k: int) -> wp.vec3:
    """Contact force axis `k`: 0 pushes into the object (against the outward normal), 1-2 are tangents."""
    t1, t2 = _tangents(n)
    if k == 0:
        return -n
    if k == 1:
        return t1
    return t2


@wp.kernel
def _query_frame_kernel(
    centers: wp.array2d(dtype=wp.vec3),
    signed_dists: wp.array2d(dtype=wp.float32),
    query_normals: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    out_normals: wp.array2d(dtype=wp.vec3),
    out_points: wp.array2d(dtype=wp.vec3),
):
    """Unit outward normal at each sphere center and the surface point it projects to; degenerate faces fall back."""
    b, c = wp.tid()
    n = query_normals[b, c]
    if not (wp.isfinite(wp.dot(n, n)) and wp.length(n) > 1.0e-10):
        n = centers[b, c] - closest_points[b, c]
        if signed_dists[b, c] < 0.0:
            n = -n
    if not (wp.isfinite(wp.dot(n, n)) and wp.length(n) > 1.0e-10):
        n = wp.vec3(0.0, 0.0, 1.0)
    n = wp.normalize(n)
    out_normals[b, c] = n
    out_points[b, c] = centers[b, c] - n * signed_dists[b, c]


@wp.kernel
def _nearest_candidate_kernel(
    candidates: wp.array2d(dtype=wp.vec3),
    signed_dists: wp.array2d(dtype=wp.float32),
    num_candidates: int,
    local: wp.array2d(dtype=wp.vec3),
):
    """Each contact's candidate center nearest the object."""
    b, c = wp.tid()
    best = c * num_candidates
    for k in range(c * num_candidates + 1, (c + 1) * num_candidates):
        if signed_dists[b, k] < signed_dists[b, best]:
            best = k
    local[b, c] = candidates[b, best]


@wp.kernel
def _solve_wrench_qp_kernel(
    points: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
    object_centers: wp.array1d(dtype=wp.vec3),
    object_scales: wp.array1d(dtype=wp.float32),
    instances_per_scene: int,
    wrenches: wp.array1d(dtype=wp.spatial_vector),
    wrench_scale: float,
    pressure_reg: float,
    C: wp.array2d(dtype=wp.float32),
    lower: wp.array1d(dtype=wp.float32),
    upper: wp.array1d(dtype=wp.float32),
    CtC: wp.array2d(dtype=wp.float32),
    rho: float,
    num_iters: int,
    x_state: wp.array3d(dtype=wp.float32),
    z_state: wp.array3d(dtype=wp.float32),
    y_state: wp.array3d(dtype=wp.float32),
):
    """OSQP-style ADMM, warm-started, for one (instance, wrench): min |G f - k w|^2 + reg |p|^2 s.t. l <= C f <= u."""
    b, j = wp.tid()
    m = points.shape[1]
    nv = 3 * m
    nr = C.shape[0]
    scene = b // instances_per_scene
    center = object_centers[scene]
    inv_scale = 1.0 / object_scales[scene]
    target = wrenches[j] * wrench_scale

    # P = 2 (G^T G + reg on pressures), q = -2 G^T (k w); unused variables are pinned at zero by an identity
    P = _matv()
    q = _vecv()
    for a in range(nv):
        ga = _force_axis(normals[b, a // 3], a % 3)
        ta = wp.cross((points[b, a // 3] - center) * inv_scale, ga)
        q[a] = -2.0 * (wp.dot(ga, wp.spatial_top(target)) + wp.dot(ta, wp.spatial_bottom(target)))
        for c in range(a, nv):
            gc = _force_axis(normals[b, c // 3], c % 3)
            tc = wp.cross((points[b, c // 3] - center) * inv_scale, gc)
            P[a, c] = 2.0 * (wp.dot(ga, gc) + wp.dot(ta, tc))
            P[c, a] = P[a, c]
        if a % 3 == 0:
            P[a, a] = P[a, a] + 2.0 * pressure_reg
    for a in range(nv, MAX_VARS):
        P[a, a] = 1.0

    # Cholesky of M = P + sigma I + rho C^T C, fixed through the iterations
    L = _matv()
    for a in range(MAX_VARS):
        for c in range(a + 1):
            s = P[a, c] + rho * CtC[a, c]
            if a == c:
                s = s + 1.0e-6
            for k in range(c):
                s = s - L[a, k] * L[c, k]
            if a == c:
                L[a, a] = wp.sqrt(wp.max(s, 1.0e-12))
            else:
                L[a, c] = s / L[c, c]

    x = _vecv()
    for a in range(MAX_VARS):
        x[a] = x_state[b, j, a]
    z = _vecr()
    y = _vecr()
    for r in range(nr):
        z[r] = z_state[b, j, r]
        y[r] = y_state[b, j, r]

    alpha = float(1.6)
    for _it in range(num_iters):
        rhs = _vecv()
        for a in range(MAX_VARS):
            rhs[a] = 1.0e-6 * x[a] - q[a]
        for r in range(nr):
            v = rho * z[r] - y[r]
            for a in range(MAX_VARS):
                rhs[a] = rhs[a] + C[r, a] * v
        # forward then backward substitution
        w = _vecv()
        for a in range(MAX_VARS):
            s = rhs[a]
            for k in range(a):
                s = s - L[a, k] * w[k]
            w[a] = s / L[a, a]
        xt = _vecv()
        for ai in range(MAX_VARS):
            a = MAX_VARS - 1 - ai
            s = w[a]
            for k in range(a + 1, MAX_VARS):
                s = s - L[k, a] * xt[k]
            xt[a] = s / L[a, a]
        for r in range(nr):
            zt = float(0.0)
            for a in range(MAX_VARS):
                zt = zt + C[r, a] * xt[a]
            zr = alpha * zt + (1.0 - alpha) * z[r]
            zn = wp.clamp(zr + y[r] / rho, lower[r], upper[r])
            y[r] = y[r] + rho * (zr - zn)
            z[r] = zn
        for a in range(MAX_VARS):
            x[a] = alpha * xt[a] + (1.0 - alpha) * x[a]

    finite = True
    for a in range(MAX_VARS):
        if not wp.isfinite(x[a]):
            finite = False
    for a in range(MAX_VARS):  # a diverged solve restarts cold next time rather than poisoning the residual
        x_state[b, j, a] = wp.where(finite, x[a], 0.0)
    for r in range(nr):
        z_state[b, j, r] = wp.where(finite, z[r], 0.0)
        y_state[b, j, r] = wp.where(finite, y[r], 0.0)


@wp.kernel
def _residual_kernel(
    signed_dists: wp.array2d(dtype=wp.float32),
    points: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    gap: float,
    object_centers: wp.array1d(dtype=wp.vec3),
    object_scales: wp.array1d(dtype=wp.float32),
    instances_per_scene: int,
    wrenches: wp.array1d(dtype=wp.spatial_vector),
    wrench_scale: float,
    forces: wp.array3d(dtype=wp.float32),
    distance_weight: float,
    wrench_weight: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    b = wp.tid()
    m = points.shape[1]
    scene = b // instances_per_scene
    center = object_centers[scene]
    inv_scale = 1.0 / object_scales[scene]
    for c in range(m):
        out_residual[b, row_offset + c] = distance_weight * (signed_dists[b, c] - radii[c] - gap)
    for j in range(wrenches.shape[0]):
        force = wp.vec3(0.0)
        torque = wp.vec3(0.0)
        for c in range(m):
            f = wp.vec3(0.0)
            for k in range(3):
                f = f + forces[b, j, 3 * c + k] * _force_axis(normals[b, c], k)
            force = force + f
            torque = torque + wp.cross((points[b, c] - center) * inv_scale, f)
        target = wrenches[j] * wrench_scale
        row = row_offset + m + 6 * j
        for k in range(3):
            out_residual[b, row + k] = wrench_weight * (force[k] - wp.spatial_top(target)[k])
            out_residual[b, row + 3 + k] = wrench_weight * (torque[k] - wp.spatial_bottom(target)[k])


@wp.kernel
def _jacobian_kernel(
    centers: wp.array2d(dtype=wp.vec3),
    link_indices: wp.array2d(dtype=wp.int32),
    signed_dists: wp.array2d(dtype=wp.float32),
    points: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
    normal_jacobians: wp.array2d(dtype=wp.mat33),
    object_centers: wp.array1d(dtype=wp.vec3),
    object_scales: wp.array1d(dtype=wp.float32),
    instances_per_scene: int,
    forces: wp.array3d(dtype=wp.float32),
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    distance_weight: float,
    wrench_weight: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    """Block `blk < m`: contact `blk`'s distance row; else wrench `blk - m`'s six rows, its forces held fixed."""
    b, blk, col = wp.tid()
    m = points.shape[1]
    if blk < m:
        dc = point_jacobian_column_func(
            S_world,
            T_world_base,
            link_ancestor_joints_mask,
            column_joint_starts,
            column_joint_indices,
            column_joint_weights,
            b,
            link_indices[b, blk],
            col,
            has_floating_base,
            centers[b, blk],
            -1,
            wp.vec3(0.0),
        )
        out_jacobian[b, row_offset + blk, col] = distance_weight * wp.dot(normals[b, blk], dc)
        return
    j = blk - m
    scene = b // instances_per_scene
    center = object_centers[scene]
    inv_scale = 1.0 / object_scales[scene]
    dforce = wp.vec3(0.0)
    dtorque = wp.vec3(0.0)
    for c in range(m):
        dc = point_jacobian_column_func(
            S_world,
            T_world_base,
            link_ancestor_joints_mask,
            column_joint_starts,
            column_joint_indices,
            column_joint_weights,
            b,
            link_indices[b, c],
            col,
            has_floating_base,
            centers[b, c],
            -1,
            wp.vec3(0.0),
        )
        n = normals[b, c]
        dn = normal_jacobians[b, c] * dc
        if not wp.isfinite(wp.dot(dn, dn)):
            dn = wp.vec3(0.0)
        dn = dn - wp.dot(dn, n) * n  # a unit normal only turns
        dp = dc - signed_dists[b, c] * dn - wp.dot(n, dc) * n  # the projected surface point slides along it
        t1, t2 = _tangents(n)
        f0 = forces[b, j, 3 * c]
        f1 = forces[b, j, 3 * c + 1]
        f2 = forces[b, j, 3 * c + 2]
        f = -f0 * n + f1 * t1 + f2 * t2
        df = -f0 * dn - (f1 * wp.dot(t1, dn) + f2 * wp.dot(t2, dn)) * n  # tangents turn with the normal
        dforce = dforce + df
        dtorque = dtorque + wp.cross(dp * inv_scale, f) + wp.cross((points[b, c] - center) * inv_scale, df)
    row = row_offset + m + 6 * j
    for k in range(3):
        out_jacobian[b, row + k, col] = wrench_weight * dforce[k]
        out_jacobian[b, row + 3 + k, col] = wrench_weight * dtorque[k]


@wp.kernel
def _track_residual_kernel(
    centers: wp.array2d(dtype=wp.vec3),
    targets: wp.array2d(dtype=wp.vec3),
    weight: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    b, c = wp.tid()
    d = centers[b, c] - targets[b, c]
    for k in range(3):
        out_residual[b, row_offset + 3 * c + k] = weight * d[k]


@wp.kernel
def _track_jacobian_kernel(
    centers: wp.array2d(dtype=wp.vec3),
    link_indices: wp.array2d(dtype=wp.int32),
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    weight: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    b, c, col = wp.tid()
    dc = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        b,
        link_indices[b, c],
        col,
        has_floating_base,
        centers[b, c],
        -1,
        wp.vec3(0.0),
    )
    for k in range(3):
        out_jacobian[b, row_offset + 3 * c + k, col] = weight * dc[k]


@dataclass
class GraspWrenchCost(RobotCost, ResidualCost):
    """Contact spheres `gap` off a target object, with forces that resist six disturbance wrenches.

    Attributes:
        energy: "qp" resists the wrenches, "touch" keeps only distances, "track" moves spheres to `capture_targets`.

    Example:
        >>> task = GraspWrenchCost(num_contact_points=4, pressure_groups=[([0, 1, 2, 3], 1.0), ([3], 0.5)])
        >>> task.residual_dim  # 4 distances + 6 wrenches x 6
        40
    """

    robot: Optional["Robot"] = None
    warp_meshes: Optional[Union[WarpScene, Context]] = None
    num_contact_points: int = 0
    local_contact_points: Optional[np.ndarray] = None
    """(m, 3) sphere centers in their links' frames."""
    contact_link_indices: Optional[np.ndarray] = None
    contact_radii: Optional[np.ndarray] = None
    contact_candidates: Optional[np.ndarray] = None
    """(m, K, 3) candidate sphere centers per contact in its link's frame; each evaluation keeps the nearest one."""
    object_centers: Optional[np.ndarray] = None
    """(num_scenes, 3) points torques are taken about (e.g. the center of mass)."""
    object_scales: Optional[np.ndarray] = None
    """(num_scenes,) lengths torques are divided by (e.g. half the bounding-box diagonal)."""
    gap: float = 0.0
    energy: Literal["qp", "touch", "track"] = "qp"
    friction: float = 0.1
    wrench_scale: float = 0.2
    pressure_bounds: Tuple[float, float] = (0.01, 1.0)
    pressure_groups: Sequence[Tuple[Sequence[int], float]] = ()
    """(contacts, minimum summed pressure) pairs, e.g. all contacts >= 1, the thumb >= 0.5."""
    pressure_reg: float = 0.01
    admm_iters: int = 20
    admm_rho: float = 1.0
    distance_weight: float = 100.0
    wrench_weight: float = 10.0

    _device = None  # (its buffers' device, set on first use: `_buffers`)

    @property
    def num_wrenches(self) -> int:
        return 6 if self.energy == "qp" else 0

    @property
    def residual_dim(self) -> int:
        if self.energy == "track":
            return 3 * self.num_contact_points
        return self.num_contact_points + 6 * self.num_wrenches

    def capture_targets(self, var_values: VarValues):
        """Fix each sphere's target at `var_values`: its touched surface point plus `radius + gap` along the normal."""
        var = var_values.get(self.var_key)
        buf = self._evaluate(var)
        points, normals = buf.points.numpy(), buf.normals.numpy()
        reach = np.asarray(self.contact_radii, np.float32)[None, :, None] + self.gap
        wp.copy(buf.targets, wp.array(points + normals * reach, dtype=wp.vec3, device=self._device))  # graph-bound

    def set_robot(self, robot: "Robot"):
        self.robot = robot

    def set_objects(self, centers: np.ndarray, scales: np.ndarray):
        """Per-scene torque centers and lengths, copied in place for a new batch of scenes."""
        self.object_centers, self.object_scales = centers, scales
        if self._device is not None:
            wp.copy(self._centers, wp.array(np.asarray(centers, np.float32), dtype=wp.vec3, device=self._device))
            wp.copy(self._scales, wp.array(np.asarray(scales, np.float32), dtype=wp.float32, device=self._device))

    def reset_forces(self):
        """Cold-start the inner QPs (a new problem, not a nearby one)."""
        if self._device is not None:
            for buf in self._by_batch.values():
                buf.x.zero_()
                buf.z.zero_()
                buf.y.zero_()

    def _buffers(self, batch: int, device: wp_device_type) -> SimpleNamespace:
        """Per-width buffers (a population solver evaluates several widths); shared constants on first use."""
        m, nw = self.num_contact_points, self.num_wrenches
        if self._device is None:
            assert m <= MAX_CONTACTS
            assert len(self.pressure_groups) <= MAX_GROUPS
            self._device = device
            self._radii = wp.array(np.asarray(self.contact_radii, np.float32), dtype=wp.float32, device=device)
            self._centers = wp.array(np.asarray(self.object_centers, np.float32), dtype=wp.vec3, device=device)
            self._scales = wp.array(np.asarray(self.object_scales, np.float32), dtype=wp.float32, device=device)
            axes = np.eye(3, dtype=np.float32)
            wrenches = [np.r_[s * a, np.zeros(3)] for a in axes for s in (1.0, -1.0)][:nw]
            self._wrenches = wp.array(np.reshape(wrenches, (nw, 6)), dtype=wp.spatial_vector, device=device)
            if self.energy == "qp":
                C, lo, hi = self._constraints()
                self._C = wp.array(C, dtype=wp.float32, device=device)
                self._lo = wp.array(lo, dtype=wp.float32, device=device)
                self._hi = wp.array(hi, dtype=wp.float32, device=device)
                self._CtC = wp.array(C.T @ C, dtype=wp.float32, device=device)
            self._by_batch = {}
        if batch not in self._by_batch:
            tile = lambda a, dtype: wp.array(
                np.broadcast_to(a, (batch, *np.shape(a))).copy(), dtype=dtype, device=device
            )
            buf = SimpleNamespace(
                local=tile(np.asarray(self.local_contact_points, np.float32), wp.vec3),
                links=tile(np.asarray(self.contact_link_indices, np.int32), wp.int32),
                **{k: wp.zeros((batch, m), dtype=t, device=device) for k, t in self._POINT_BUFFERS},
            )
            if self.contact_candidates is not None:
                cands = np.asarray(self.contact_candidates, np.float32)
                k = cands.shape[0] * cands.shape[1]
                buf.cand_local = tile(cands.reshape(k, 3), wp.vec3)
                buf.cand_links = tile(
                    np.repeat(np.asarray(self.contact_link_indices, np.int32), cands.shape[1]), wp.int32
                )
                for name, dtype in (("world", wp.vec3), ("sd", wp.float32), ("qn", wp.vec3), ("cp", wp.vec3)):
                    setattr(buf, f"cand_{name}", wp.zeros((batch, k), dtype=dtype, device=device))
                num_scenes = self.warp_meshes.num_scenes
                offsets = np.arange(num_scenes + 1, dtype=np.int32) * (batch // num_scenes) * k
                buf.cand_offsets = wp.array(offsets, dtype=wp.int32, device=device)
            buf.x = wp.zeros((batch, nw, MAX_VARS), dtype=wp.float32, device=device)  # the inner QPs' state
            buf.z = wp.zeros((batch, nw, MAX_ROWS), dtype=wp.float32, device=device)
            buf.y = wp.zeros((batch, nw, MAX_ROWS), dtype=wp.float32, device=device)
            self._by_batch[batch] = buf
        return self._by_batch[batch]

    _POINT_BUFFERS = (
        ("targets", wp.vec3),
        ("world", wp.vec3),
        ("sd", wp.float32),
        ("qn", wp.vec3),
        ("cp", wp.vec3),
        ("normals", wp.vec3),
        ("points", wp.vec3),
        ("normal_jac", wp.mat33),
    )

    def _constraints(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows of `l <= C f <= u`: friction-pyramid edges, pressure bounds, then group minimums."""
        m = self.num_contact_points
        rows = NUM_EDGES * m + m + len(self.pressure_groups)
        C = np.zeros((rows, MAX_VARS), np.float32)
        lo = np.full(rows, -_INF, np.float32)
        hi = np.full(rows, _INF, np.float32)
        angles = np.arange(NUM_EDGES) * 2 * np.pi / NUM_EDGES
        for c in range(m):
            for e, angle in enumerate(angles):
                r = c * NUM_EDGES + e
                C[r, 3 * c : 3 * c + 3] = (-self.friction, np.sin(angle), np.cos(angle))
                hi[r] = 0.0
            r = NUM_EDGES * m + c
            C[r, 3 * c] = 1.0
            lo[r], hi[r] = self.pressure_bounds
        for g, (contacts, minimum) in enumerate(self.pressure_groups):
            r = NUM_EDGES * m + m + g
            C[r, [3 * c for c in contacts]] = 1.0
            lo[r] = minimum
        return C, lo, hi

    def _evaluate(self, var: "RobotState") -> SimpleNamespace:
        """Contact spheres, their surface frames and (energy "qp") the inner QPs' forces at `var`."""
        buf = self._buffers(var.batch_size, var.q.device)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        b, m = var.batch_size, self.num_contact_points
        T_world_link = var.T_world_link.reshape((b, self.robot.spec.num_links))
        if self.contact_candidates is not None:  # every candidate, then the nearest as the contact
            k = buf.cand_local.shape[1]
            wp.launch(
                _transform_contact_points_kernel,
                dim=(b, k),
                inputs=[T_world_link, buf.cand_local, buf.cand_links],
                outputs=[buf.cand_world],
                device=self._device,
            )
            self.warp_meshes.query_sdf(
                buf.cand_world,
                buf.cand_offsets,
                out_signed_dists=buf.cand_sd,
                out_normals=buf.cand_qn,
                out_closest_points=buf.cand_cp,
            )
            wp.launch(
                _nearest_candidate_kernel,
                dim=(b, m),
                inputs=[buf.cand_local, buf.cand_sd, k // m],
                outputs=[buf.local],
                device=self._device,
            )
        wp.launch(
            _transform_contact_points_kernel,
            dim=(b, m),
            inputs=[T_world_link, buf.local, buf.links],
            outputs=[buf.world],
            device=self._device,
        )
        self.warp_meshes.query_sdf(
            buf.world,
            _scene_offsets_for(self, b),
            out_signed_dists=buf.sd,
            out_normals=buf.qn,
            out_closest_points=buf.cp,
            out_normal_jacobians=buf.normal_jac,
        )
        wp.launch(
            _query_frame_kernel,
            dim=(b, m),
            inputs=[buf.world, buf.sd, buf.qn, buf.cp],
            outputs=[buf.normals, buf.points],
            device=self._device,
        )
        if self.energy == "qp":
            wp.launch(
                _solve_wrench_qp_kernel,
                dim=(b, self.num_wrenches),
                inputs=[
                    buf.points,
                    buf.normals,
                    self._centers,
                    self._scales,
                    b // self._centers.shape[0],
                    self._wrenches,
                    self.wrench_scale,
                    self.pressure_reg,
                    self._C,
                    self._lo,
                    self._hi,
                    self._CtC,
                    self.admm_rho,
                    self.admm_iters,
                ],
                outputs=[buf.x, buf.z, buf.y],
                device=self._device,
            )
        return buf

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        var = var_values.get(self.var_key)
        buf = self._evaluate(var)
        if out_residual is None:
            out_residual = wp.zeros((var.batch_size, self.residual_dim), dtype=wp.float32, device=self._device)
            row_offset = 0
        if self.energy == "track":
            wp.launch(
                _track_residual_kernel,
                dim=(var.batch_size, self.num_contact_points),
                inputs=[buf.world, buf.targets, self.distance_weight, row_offset],
                outputs=[out_residual],
                device=self._device,
            )
            return out_residual
        wp.launch(
            _residual_kernel,
            dim=var.batch_size,
            inputs=[
                buf.sd,
                buf.points,
                buf.normals,
                self._radii,
                self.gap,
                self._centers,
                self._scales,
                var.batch_size // self._centers.shape[0],
                self._wrenches,
                self.wrench_scale,
                buf.x,
                self.distance_weight,
                self.wrench_weight,
                row_offset,
            ],
            outputs=[out_residual],
            device=self._device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        """Jacobian at the residual's last evaluation (call `compute_weighted_residual` at this `var_values` first)."""
        var = var_values.get(self.var_key)
        assert var_values.tangent_offset(self.var_key) == 0
        buf = self._buffers(var.batch_size, var.q.device)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (var.batch_size, self.residual_dim, var.tangent_dim), dtype=wp.float32, device=self._device
            )
            row_offset = 0
        spec = var.spec_tensors
        if self.energy == "track":
            wp.launch(
                _track_jacobian_kernel,
                dim=(var.batch_size, self.num_contact_points, var.tangent_dim),
                inputs=[
                    buf.world,
                    buf.links,
                    var.S_world,
                    var.T_world_base.flatten(),
                    spec.link_ancestor_joints_mask,
                    spec.column_joint_starts,
                    spec.column_joint_indices,
                    spec.column_joint_weights,
                    var.has_floating_base,
                    self.distance_weight,
                    row_offset,
                ],
                outputs=[out_jacobian],
                device=self._device,
            )
            return out_jacobian
        wp.launch(
            _jacobian_kernel,
            dim=(var.batch_size, self.num_contact_points + self.num_wrenches, var.tangent_dim),
            inputs=[
                buf.world,
                buf.links,
                buf.sd,
                buf.points,
                buf.normals,
                buf.normal_jac,
                self._centers,
                self._scales,
                var.batch_size // self._centers.shape[0],
                buf.x,
                var.S_world,
                var.T_world_base.flatten(),
                spec.link_ancestor_joints_mask,
                spec.column_joint_starts,
                spec.column_joint_indices,
                spec.column_joint_weights,
                var.has_floating_base,
                self.distance_weight,
                self.wrench_weight,
                row_offset,
            ],
            outputs=[out_jacobian],
            device=self._device,
        )
        return out_jacobian


__all__ = ["GraspWrenchCost"]
