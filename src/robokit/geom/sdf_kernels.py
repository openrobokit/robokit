# pyright: reportAssignmentType=false
# pyright: reportOperatorIssue=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
import zlib
from functools import lru_cache
from typing import Any, Tuple

import warp as wp

from robokit.utils.warp_utils import wp_vec7
from robokit.xform.warp.transforms import inverse_tf_mat_func, tf_mat_to_rot_mat_func


# --- sphere, capsule and segment distances ----------------------------------
_SEG_EPS = wp.constant(1.0e-6)


@wp.struct
class SegmentClosest:
    """Witness points of the closest approach between two segments."""

    c1: wp.vec3
    c2: wp.vec3


@wp.func
def closest_point_on_segment_func(a: wp.vec3, b: wp.vec3, p: wp.vec3) -> wp.vec3:
    """Closest point on segment `[a, b]` to point `p`."""
    ab = b - a
    t = wp.clamp(wp.dot(p - a, ab) / (wp.dot(ab, ab) + _SEG_EPS), 0.0, 1.0)
    return a + ab * t


@wp.func
def closest_segment_to_segment_func(a1: wp.vec3, b1: wp.vec3, a2: wp.vec3, b2: wp.vec3) -> SegmentClosest:
    """Closest points between segments `[a1, b1]` and `[a2, b2]` (Gram solve, then clamp to `[0, 1]` and refine)."""
    d1 = b1 - a1
    d2 = b2 - a2
    r = a1 - a2

    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    denom = a * e - b * b

    s = wp.float32(0.0)
    t = wp.float32(0.0)
    if denom < _SEG_EPS:  # parallel / degenerate segments
        s = -c / (a + _SEG_EPS)
        t = f / (e + _SEG_EPS)
    else:
        s = (b * f - c * e) / denom
        t = (a * f - b * c) / denom

    s_clamped = wp.clamp(s, 0.0, 1.0)
    t_clamped = wp.clamp(t, 0.0, 1.0)

    t_recomp = wp.dot(d2, (a1 + d1 * s_clamped) - a2) / (e + _SEG_EPS)
    t_final = t_clamped
    if wp.abs(s - s_clamped) > _SEG_EPS:
        t_final = wp.clamp(t_recomp, 0.0, 1.0)

    s_recomp = wp.dot(d1, (a2 + d2 * t_final) - a1) / (a + _SEG_EPS)
    s_final = s_clamped
    if wp.abs(t - t_final) > _SEG_EPS:
        s_final = wp.clamp(s_recomp, 0.0, 1.0)

    out = SegmentClosest()
    out.c1 = a1 + d1 * s_final
    out.c2 = a2 + d2 * t_final
    return out


@wp.func
def sphere_distance_func(c1: wp.vec3, r1: float, c2: wp.vec3, r2: float) -> Tuple[float, wp.vec3]:
    """Surface distance between two spheres (negative when they overlap) and the unit normal from sphere 1 to 2."""
    diff = c2 - c1
    dist = wp.length(diff)
    return dist - r1 - r2, diff / wp.max(wp.float32(1.0e-8), dist)


@wp.func
def capsule_bounding_sphere_func(a: wp.vec3, b: wp.vec3, r: float) -> Tuple[wp.vec3, float]:
    """Center and radius of the sphere around a capsule (axis `[a, b]`, radius `r`)."""
    return wp.float32(0.5) * (a + b), wp.float32(0.5) * wp.length(a - b) + r


@wp.func
def capsule_distance_func(
    a1: wp.vec3, b1: wp.vec3, r1: float, a2: wp.vec3, b2: wp.vec3, r2: float
) -> Tuple[float, wp.vec3, wp.vec3, wp.vec3]:
    """Surface distance of capsules (axis `[a, b]`, radius `r`), their closest axis points and the normal 1 to 2."""
    closest = closest_segment_to_segment_func(a1, b1, a2, b2)
    dist, normal = sphere_distance_func(closest.c1, r1, closest.c2, r2)
    return dist, closest.c1, closest.c2, normal


@wp.func
def box_sdf_func(q: wp.vec3, half: wp.vec3) -> wp.vec4:
    """A box's signed distance at its local point `q`, then its normal there (inside: its nearest face's)."""
    v = wp.vec3(wp.abs(q[0]) - half[0], wp.abs(q[1]) - half[1], wp.abs(q[2]) - half[2])
    top = wp.max(wp.max(v[0], v[1]), v[2])
    if top < 0.0:  # (a vec4 and a branch an axis: a tuple or a runtime index would put it in local memory)
        if v[0] >= v[1] and v[0] >= v[2]:
            return wp.vec4(top, wp.where(q[0] < 0.0, -1.0, 1.0), 0.0, 0.0)
        if v[1] >= v[2]:
            return wp.vec4(top, 0.0, wp.where(q[1] < 0.0, -1.0, 1.0), 0.0)
        return wp.vec4(top, 0.0, 0.0, wp.where(q[2] < 0.0, -1.0, 1.0))
    diff = q - wp.min(wp.max(q, -half), half)
    dist = wp.length(diff)
    if dist > 1.0e-10:
        return wp.vec4(dist, diff[0] / dist, diff[1] / dist, diff[2] / dist)
    return wp.vec4(dist, 0.0, 0.0, 1.0)


@wp.func
def closest_point_normal_func(
    point: wp.vec3, closest: wp.vec3, signed_dist: float, fallback: wp.vec3, eps: float
) -> wp.vec3:
    """Outward unit normal at `point` from its closest surface point (flipped inside); `fallback` when they coincide."""
    diff = point - closest
    length = wp.length(diff)
    if length > eps:
        normal = diff / length
        return wp.where(signed_dist < 0.0, -normal, normal)
    return fallback


@wp.func
def aabb_distance_func(p: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> float:
    """Distance from `p` to the axis-aligned box `[lo, hi]`, zero inside."""
    return wp.length(p - wp.min(wp.max(p, lo), hi))


@wp.func
def sphere_to_scene_signed_dist_from_query(
    raw_signed_dists: wp.array2d(dtype=wp.float32),
    sphere_centers_world: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    radii_global: wp.array1d(dtype=wp.float32),
    on_tape: wp.bool,
    instance: int,
    global_idx: int,
) -> float:
    """A sphere's signed distance to the scene, rebuilt on tape from the closest point so gradients reach the center."""
    signed_dist = raw_signed_dists[instance, global_idx]
    if on_tape:
        dist = wp.length(sphere_centers_world[instance, global_idx] - closest_points[instance, global_idx])
        signed_dist = wp.where(signed_dist < wp.float32(0.0), -dist, dist)
    return signed_dist - radii_global[global_idx]


# --- the flat geom table and its per-type closest points ---------------------------
# MuJoCo's `mjtGeom` ids; VOLUME, its sdf type, is a sampled SDF grid
PLANE, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH, VOLUME = 0, 2, 3, 4, 5, 6, 7, 8
MAX_DIST = 1e6  # BVH search radius; also the "no hit" value every SDF query starts from


@wp.struct
class SdfHit:
    """Best hit for one point: dist, normal, closest (world) + local closest and row; `index < 0` = none."""

    dist: wp.float32
    normal: wp.vec3
    normal_jacobian: wp.mat33
    closest: wp.vec3
    closest_local: wp.vec3
    index: wp.int32
    observed: wp.bool


@wp.struct
class VolumeObservations:
    """References to fusion weights and the live unknown-space policy; empty for mesh grids."""

    values: wp.array3d(dtype=wp.vec2)
    unknown_is_occupied: wp.array(dtype=wp.bool)


@wp.struct
class SceneData:
    """`WarpScene`'s flat geom table, a row a geom (MuJoCo's types and sizes), and its groups' rows in each scene."""

    offsets: wp.array2d(dtype=wp.int32)  # (groups, scenes + 1): group g's rows in scene s, [offsets[g, s], [g, s + 1])
    scene_box: wp.array3d(dtype=wp.vec3)  # (groups, scenes, 2): the world box around a group's primitives in a scene
    type: wp.array(dtype=wp.int32)
    size: wp.array(dtype=wp.vec4)  # MuJoCo's size; a mesh's or volume's (SDF padding, refine band)
    inv_pose: wp.array(dtype=wp.mat44)  # world (a static row) or its frame (a row on a frame) to the geom
    scale: wp.array(dtype=wp.float32)
    bounds: wp.array2d(dtype=wp.vec3)  # (rows, 2): a static primitive's world box
    mesh: wp.array(dtype=wp.uint64)  # a mesh's BVH
    volume: wp.array(dtype=wp.uint64)  # a volume, or a mesh's baked SDF
    lo: wp.array(dtype=wp.vec3)  # a mesh's or volume's box in its frame
    hi: wp.array(dtype=wp.vec3)
    observations: wp.array(dtype=VolumeObservations)
    group: wp.array(dtype=wp.int32)  # MuJoCo's geom group, which rays may skip
    # geom to geom: a row's frame (-1: the world) and bounding radius, a mesh's hull as MuJoCo lays it out
    frame: wp.array(dtype=wp.int32)
    rbound: wp.array(dtype=wp.float32)
    center: wp.array(dtype=wp.vec3)  # a hull's center in the geom frame, where GJK starts
    vertadr: wp.array(dtype=wp.int32)
    vertnum: wp.array(dtype=wp.int32)
    graphadr: wp.array(dtype=wp.int32)
    polyadr: wp.array(dtype=wp.int32)
    polynum: wp.array(dtype=wp.int32)
    vert: wp.array(dtype=wp.vec3)
    graph: wp.array(dtype=wp.int32)
    polynormal: wp.array(dtype=wp.vec3)
    polyvertadr: wp.array(dtype=wp.int32)
    polyvertnum: wp.array(dtype=wp.int32)
    polyvert: wp.array(dtype=wp.int32)
    polymapadr: wp.array(dtype=wp.int32)
    polymapnum: wp.array(dtype=wp.int32)
    polymap: wp.array(dtype=wp.int32)


@wp.func
def normalized_vector_jacobian(vector: wp.vec3, jacobian: wp.mat33, epsilon: float) -> wp.mat33:
    length = wp.length(vector)
    if length <= epsilon:
        return wp.mat33(0.0)
    normal = vector / length
    return (wp.identity(n=3, dtype=wp.float32) - wp.outer(normal, normal)) * jacobian / length


@wp.func
def volume_normal_jacobian(
    volume_id: wp.uint64, point: wp.vec3, lower: wp.vec3, upper: wp.vec3, gradient: wp.vec3
) -> wp.mat33:
    """Differentiate the sampled gradient within its voxel cell, or the AABB normal outside."""
    if wp.min(point - lower) < 0.0 or wp.max(point - upper) > 0.0:
        closest = wp.vec3(
            wp.clamp(point[0], lower[0], upper[0]),
            wp.clamp(point[1], lower[1], upper[1]),
            wp.clamp(point[2], lower[2], upper[2]),
        )
        active = wp.vec3(
            float(point[0] < lower[0] or point[0] > upper[0]),
            float(point[1] < lower[1] or point[1] > upper[1]),
            float(point[2] < lower[2] or point[2] > upper[2]),
        )
        return normalized_vector_jacobian(point - closest, wp.diag(active), 1.0e-8)
    index = wp.volume_world_to_index(volume_id, point)
    base = wp.vec3(wp.floor(index[0]), wp.floor(index[1]), wp.floor(index[2]))
    fraction = index - base
    mixed = wp.vec3(0.0, 0.0, 0.0)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                value = wp.volume_lookup_f(volume_id, int(base[0]) + i, int(base[1]) + j, int(base[2]) + k)
                dx, dy, dz = float(2 * i - 1), float(2 * j - 1), float(2 * k - 1)
                wx = wp.where(i == 0, 1.0 - fraction[0], fraction[0])
                wy = wp.where(j == 0, 1.0 - fraction[1], fraction[1])
                wz = wp.where(k == 0, 1.0 - fraction[2], fraction[2])
                mixed += value * wp.vec3(dx * dy * wz, dx * wy * dz, wx * dy * dz)
    hessian = wp.mat33(0.0, mixed[0], mixed[1], mixed[0], 0.0, mixed[2], mixed[1], mixed[2], 0.0)
    x = wp.volume_world_to_index_dir(volume_id, wp.vec3(1.0, 0.0, 0.0))
    y = wp.volume_world_to_index_dir(volume_id, wp.vec3(0.0, 1.0, 0.0))
    z = wp.volume_world_to_index_dir(volume_id, wp.vec3(0.0, 0.0, 1.0))
    # Rows from scalars: warp >= 1.12 rejects matrices built from vectors.
    index_jacobian = wp.mat33(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2])
    return normalized_vector_jacobian(gradient, hessian * index_jacobian, 1.0e-8)


@wp.func
def _sample_volume_sdf_func(
    point: wp.vec3,
    volume_id: wp.uint64,
    aabb_lo: wp.vec3,
    aabb_hi: wp.vec3,
    padding: float,
    observations: VolumeObservations,
) -> Tuple[wp.vec4, bool]:
    """Sample distance/gradient and observation status; unknown never bypasses obstacle checks."""
    grad_f = wp.vec3(0.0, 0.0, 0.0)
    observed = True
    has_observations = observations.values.shape[0] > 0
    inside_aabb = (
        point[0] >= aabb_lo[0]
        and point[0] <= aabb_hi[0]
        and point[1] >= aabb_lo[1]
        and point[1] <= aabb_hi[1]
        and point[2] >= aabb_lo[2]
        and point[2] <= aabb_hi[2]
    )
    if inside_aabb:
        uvw = wp.volume_world_to_index(volume_id, point)
        unscaled = wp.volume_sample_grad_f(volume_id, uvw, wp.Volume.LINEAR, grad_f)
        if has_observations:
            observed = observations.values[int(wp.rint(uvw[0])), int(wp.rint(uvw[1])), int(wp.rint(uvw[2]))][1] > 0.0
    else:
        closest_local = wp.vec3(
            wp.clamp(point[0], aabb_lo[0], aabb_hi[0]),
            wp.clamp(point[1], aabb_lo[1], aabb_hi[1]),
            wp.clamp(point[2], aabb_lo[2], aabb_hi[2]),
        )
        outside = point - closest_local
        aabb_dist = wp.length(outside)
        unscaled = aabb_dist + padding
        grad_f = outside / aabb_dist
        if has_observations:
            observed = False
            voxel = wp.length(wp.volume_index_to_world_dir(volume_id, wp.vec3(1.0, 0.0, 0.0)))
            # Keep checking known obstacles even when the query lies outside observation coverage.
            uvw = wp.volume_world_to_index(volume_id, closest_local)
            boundary_grad = wp.vec3(0.0, 0.0, 0.0)
            boundary = wp.volume_sample_grad_f(volume_id, uvw, wp.Volume.LINEAR, boundary_grad)
            center_bound = wp.max(boundary - 0.366025404 * voxel, 0.0)
            center_dist = wp.sqrt(aabb_dist * aabb_dist + center_bound * center_bound)
            unscaled = center_dist - 0.866025404 * voxel
            for axis in range(3):
                if outside[axis] != 0.0:
                    boundary_grad[axis] = 0.0
            grad_f = (outside + center_bound * boundary_grad) / center_dist
    block_unknown = False
    if has_observations:
        block_unknown = observations.unknown_is_occupied[0]
    if block_unknown:
        # Distance to unknown space outside the map also protects a sphere whose center is inside.
        clearance = float(1e20)
        inward = wp.vec3(0.0)
        for axis in range(3):
            if point[axis] - aabb_lo[axis] < clearance:
                clearance = point[axis] - aabb_lo[axis]
                inward = wp.vec3(0.0)
                inward[axis] = 1.0
            if aabb_hi[axis] - point[axis] < clearance:
                clearance = aabb_hi[axis] - point[axis]
                inward = wp.vec3(0.0)
                inward[axis] = -1.0
        if clearance < unscaled:
            unscaled, grad_f = clearance, inward
    return wp.vec4(unscaled, grad_f[0], grad_f[1], grad_f[2]), observed


@lru_cache(maxsize=None)
def closest_rows_func(kind: int, sdf: bool, pose: bool, scale: bool) -> Any:
    """`closest(data, point, start, begin, end, normal, normal_jacobian) -> SdfHit` over rows `[begin, end)` of `kind`.

    Args:
        kind: The rows' type.
        sdf: Meshes with a baked SDF (AABB distance outside, a sample inside, BVH near).
        pose: The rows are posed (else at the identity).
        scale: The rows are scaled.
    """

    def closest(
        d: SceneData, q_pt: wp.vec3, start: float, begin: int, end: int, want_normal: bool, want_nj: bool
    ) -> SdfHit:
        hit = SdfHit()
        hit.dist = start
        hit.index = wp.int32(-1)
        hit.observed = True
        for i in range(begin, end):
            if wp.static(kind < MESH):  # a primitive whose world box is no nearer than the best: skipped, unless inside
                gap = aabb_distance_func(q_pt, d.bounds[i, 0], d.bounds[i, 1])
                if gap > 0.0 and gap >= hit.dist:
                    continue
            q = q_pt
            if wp.static(pose):
                q = wp.transform_point(d.inv_pose[i], q)
            s = float(1.0)
            if wp.static(scale):
                s = d.scale[i]
                q = q / s
            prm = d.size[i]
            unscaled = float(0.0)
            normal = wp.vec3(0.0, 0.0, 1.0)
            clst = q
            nj = wp.mat33(0.0)
            found = bool(True)
            if wp.static(kind == BOX):
                hit_box = box_sdf_func(q, wp.vec3(prm[0], prm[1], prm[2]))
                unscaled, normal = hit_box[0], wp.vec3(hit_box[1], hit_box[2], hit_box[3])
                if unscaled > 1.0e-10:  # outside: d(normal)/dq over the axes it is out along
                    active = wp.vec3(
                        float(wp.abs(q[0]) > prm[0]), float(wp.abs(q[1]) > prm[1]), float(wp.abs(q[2]) > prm[2])
                    )
                    nj = normalized_vector_jacobian(unscaled * normal, wp.diag(active), 1.0e-10)
                clst = q - unscaled * normal
            elif wp.static(kind == SPHERE):
                unscaled = wp.length(q) - prm[0]
                normal = wp.vec3(1.0, 0.0, 0.0)
                if wp.length(q) > 1.0e-10:
                    normal = wp.normalize(q)
                    nj = normalized_vector_jacobian(q, wp.identity(n=3, dtype=wp.float32), 1.0e-10)
                clst = normal * prm[0]
            elif wp.static(kind == PLANE):  # a halfspace: the local z = 0 plane, its SDF local z
                unscaled = q[2]
                clst = wp.vec3(q[0], q[1], 0.0)
            elif wp.static(kind == CAPSULE):  # radius, half length on z
                axis = wp.vec3(0.0, 0.0, wp.clamp(q[2], -prm[1], prm[1]))
                diff = q - axis
                unscaled = wp.length(diff) - prm[0]
                normal = wp.vec3(1.0, 0.0, 0.0)
                if wp.length(diff) > 1.0e-10:
                    normal = wp.normalize(diff)
                    active = wp.vec3(1.0, 1.0, float(wp.abs(q[2]) > prm[1]))
                    nj = normalized_vector_jacobian(diff, wp.diag(active), 1.0e-10)
                clst = axis + normal * prm[0]
            elif wp.static(kind == CYLINDER):  # radius, half length on z
                rho = wp.length(wp.vec2(q[0], q[1]))
                radial = wp.vec3(1.0, 0.0, 0.0)
                if rho > 1.0e-10:
                    radial = wp.vec3(q[0] / rho, q[1] / rho, 0.0)
                dr = rho - prm[0]
                dz = wp.abs(q[2]) - prm[1]
                cap = wp.vec3(0.0, 0.0, wp.where(q[2] < 0.0, -1.0, 1.0))
                if dr <= 0.0 and dz <= 0.0:  # inside: the nearer of side and cap
                    unscaled = wp.max(dr, dz)
                    normal = wp.where(dr > dz, radial, cap)
                    clst = q - unscaled * normal
                else:
                    clst = wp.vec3(0.0, 0.0, wp.clamp(q[2], -prm[1], prm[1])) + radial * wp.min(rho, prm[0])
                    diff = q - clst
                    unscaled = wp.length(diff)
                    if unscaled > 1.0e-10:
                        normal = diff / unscaled
            elif wp.static(kind == ELLIPSOID):  # radii; the distance bound of a scaled sphere, exact on the surface
                r = wp.vec3(prm[0], prm[1], prm[2])
                k0 = wp.length(wp.cw_div(q, r))
                grad = wp.cw_div(q, wp.cw_mul(r, r))
                k1 = wp.length(grad)
                normal = wp.vec3(1.0, 0.0, 0.0)
                if k1 > 1.0e-10:
                    normal = grad / k1
                    unscaled = k0 * (k0 - 1.0) / k1
                else:
                    unscaled = -wp.min(wp.min(r[0], r[1]), r[2])
                clst = q - unscaled * normal
            elif wp.static(kind == MESH and not sdf):
                lo = d.lo[i]
                hi = d.hi[i]
                radius = float(MAX_DIST)
                box = aabb_distance_func(q, lo, hi)
                if box > 0.0:  # inside the box the distance is unbounded below: never cull
                    if box * s >= hit.dist:
                        continue
                    radius = wp.min(hit.dist / s, MAX_DIST)
                query = wp.mesh_query_point(d.mesh[i], q, radius)
                found = query.result
                if found:
                    clst = wp.mesh_eval_position(d.mesh[i], query.face, query.u, query.v)
                    unscaled = wp.length(clst - q) * query.sign
                    normal = wp.mesh_eval_face_normal(d.mesh[i], query.face)
            else:  # a volume, or a mesh's baked SDF: the sample, then (a mesh near its surface) the BVH
                sample, observed = _sample_volume_sdf_func(q, d.volume[i], d.lo[i], d.hi[i], prm[0], d.observations[i])
                hit.observed = hit.observed and observed
                unscaled = sample[0]
                grad = wp.vec3(sample[1], sample[2], sample[3])
                if wp.length(grad) > 1.0e-8:
                    normal = wp.normalize(grad)
                clst = q - unscaled * normal
                used_mesh = False
                if wp.static(sdf):
                    if unscaled * s <= prm[1]:
                        query = wp.mesh_query_point(d.mesh[i], q, MAX_DIST)
                        if query.result:
                            clst = wp.mesh_eval_position(d.mesh[i], query.face, query.u, query.v)
                            unscaled = wp.length(clst - q) * query.sign
                            normal = wp.mesh_eval_face_normal(d.mesh[i], query.face)
                            used_mesh = True
                if want_nj and not used_mesh:
                    nj = volume_normal_jacobian(d.volume[i], q, d.lo[i], d.hi[i], grad)
                    if wp.static(not sdf):
                        if d.observations[i].values.shape[0] > 0:  # the active obstacle or unknown-boundary branch
                            eps = wp.length(wp.volume_index_to_world_dir(d.volume[i], wp.vec3(1.0, 0.0, 0.0))) * 0.001
                            for axis in range(3):
                                delta = wp.vec3(0.0)
                                delta[axis] = eps
                                plus, _ = _sample_volume_sdf_func(
                                    q + delta, d.volume[i], d.lo[i], d.hi[i], prm[0], d.observations[i]
                                )
                                minus, _ = _sample_volume_sdf_func(
                                    q - delta, d.volume[i], d.lo[i], d.hi[i], prm[0], d.observations[i]
                                )
                                column = wp.normalize(wp.vec3(plus[1], plus[2], plus[3]))
                                column = (column - wp.normalize(wp.vec3(minus[1], minus[2], minus[3]))) / (2.0 * eps)
                                for row in range(3):
                                    nj[row, axis] = column[row]
            if found and unscaled * s < hit.dist:
                hit.dist = unscaled * s
                hit.index = i
                if want_normal:
                    hit.closest_local = clst
                    hit.closest = clst * s
                    hit.normal = normal
                    if wp.static(pose):
                        fwd = inverse_tf_mat_func(d.inv_pose[i])
                        hit.closest = wp.transform_point(fwd, hit.closest)
                        hit.normal = tf_mat_to_rot_mat_func(fwd) * normal
                        if want_nj:
                            nj = tf_mat_to_rot_mat_func(fwd) * nj * tf_mat_to_rot_mat_func(d.inv_pose[i])
                    if want_nj:
                        hit.normal_jacobian = nj / s
        return hit

    closest.__name__ = closest.__qualname__ = f"_closest_rows_{kind}{int(sdf)}{int(pose)}{int(scale)}"
    return wp.func(closest)


@wp.func
def far_func(d: SceneData, p: wp.vec3, bound: float, s: int, want_normal: bool, want_nj: bool) -> SdfHit:
    """No row: `bound` away, observed (`scene_closest_func`'s start)."""
    hit = SdfHit()
    hit.dist = bound
    hit.index = wp.int32(-1)
    hit.observed = True
    return hit


@lru_cache(maxsize=None)
def scene_closest_func(groups: Tuple[Tuple[int, int, bool, bool, bool], ...]) -> Any:
    """`closest(data, point, bound, scene, normal, normal_jacobian) -> SdfHit`: the scene's nearest row within `bound`.

    Args:
        groups: Each static group's `(index, type, sdf, pose, scale)`, `WarpScene.key`.
    """
    if not groups:
        return far_func
    # the groups before the last, then the last (no loop: each `wp.static` resolves at definition, not codegen)
    rest, rows = scene_closest_func(groups[:-1]), closest_rows_func(*groups[-1][1:])
    g, primitive = groups[-1][0], groups[-1][1] < MESH

    def closest(d: SceneData, p: wp.vec3, bound: float, s: int, want_normal: bool, want_nj: bool) -> SdfHit:
        hit = wp.static(rest)(d, p, bound, s, want_normal, want_nj)
        near = True
        if wp.static(primitive):  # primitives: a scene whose box is no nearer is skipped, unless inside
            gap = aabb_distance_func(p, d.scene_box[g, s, 0], d.scene_box[g, s, 1])
            near = gap == 0.0 or gap < hit.dist
        if near:
            one = wp.static(rows)(d, p, hit.dist, d.offsets[g, s], d.offsets[g, s + 1], want_normal, want_nj)
            observed = hit.observed and one.observed
            if one.index >= 0:
                hit = one
            hit.observed = observed
        return hit

    closest.__name__ = closest.__qualname__ = f"_scene_closest_{zlib.crc32(repr(groups).encode()):x}"
    return wp.func(closest)


@wp.struct
class RayHit:
    """Nearest hit along one ray: its distance (the bound when none), world normal and row; `index < 0` = none."""

    dist: wp.float32
    normal: wp.vec3
    index: wp.int32


@wp.func
def ray_inv_func(v: wp.vec3) -> wp.vec3:
    """A ray direction's inverse, as `ray_box_func` takes it (a zero component: 1e12)."""
    return wp.vec3(
        1.0 / wp.where(wp.abs(v[0]) < 1.0e-12, 1.0e-12, v[0]),
        1.0 / wp.where(wp.abs(v[1]) < 1.0e-12, 1.0e-12, v[1]),
        1.0 / wp.where(wp.abs(v[2]) < 1.0e-12, 1.0e-12, v[2]),
    )


@wp.func
def ray_box_func(o: wp.vec3, inv: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> wp.vec2:
    """A ray's entry and exit `t` through `[lo, hi]` from `o` (`inv`: 1 / direction); entry past exit: none."""
    t0 = wp.cw_mul(lo - o, inv)
    t1 = wp.cw_mul(hi - o, inv)
    near = wp.min(t0, t1)
    far = wp.max(t0, t1)
    return wp.vec2(wp.max(wp.max(near[0], near[1]), near[2]), wp.min(wp.min(far[0], far[1]), far[2]))


@wp.func
def _ray_roots_func(a: float, b: float, c: float) -> wp.vec2:
    """`a t^2 + 2 b t + c = 0`'s roots, ascending; -1 (behind the ray) when none."""
    disc = b * b - a * c
    if a < 1.0e-12 or disc < 0.0:
        return wp.vec2(-1.0)
    root = wp.sqrt(disc)
    return wp.vec2((-b - root) / a, (-b + root) / a)


@lru_cache(maxsize=None)
def ray_rows_func(kind: int, sdf: bool, pose: bool, scale: bool, frames: bool) -> Any:
    """`cast(data, origin, unit direction, bound, begin, end, T_world_frame, b, groups) -> RayHit`: the first surface.

    Args:
        kind: The rows' type; a plane is met from above (MuJoCo's); a volume is sphere-traced on its SDF.
        sdf: Meshes with a baked SDF (their BVH answers all the same).
        pose: The rows are posed (else at the identity).
        scale: The rows are scaled.
        frames: The rows are on frames, posed by instance `b`'s `T_world_frame` (else static).
    """

    def cast(
        d: SceneData,
        o: wp.vec3,
        v: wp.vec3,
        bound: float,
        begin: int,
        end: int,
        T_world_frame: wp.array2d(dtype=wp_vec7),
        b: int,
        groups: int,
    ) -> RayHit:
        hit = RayHit()
        hit.dist = bound
        hit.index = wp.int32(-1)
        inv = ray_inv_func(v)
        for i in range(begin, end):
            if (groups >> d.group[i]) & 1 == 0:  # a geom group the rays skip
                continue
            if wp.static(not frames):  # a static geom whose world box the ray misses, or meets past the best: skipped
                span = ray_box_func(o, inv, d.bounds[i, 0], d.bounds[i, 1])
                if span[0] > span[1] or span[1] < 0.0 or span[0] >= hit.dist:
                    continue
            q, u = o, v
            X = wp.transform_identity()
            if wp.static(frames):  # the ray in the row's frame
                T = T_world_frame[b, d.frame[i]]
                X = wp.transform(wp.vec3(T[0], T[1], T[2]), wp.quat(T[4], T[5], T[6], T[3]))
                q = wp.transform_point(wp.transform_inverse(X), o)
                u = wp.transform_vector(wp.transform_inverse(X), v)
            if wp.static(pose):
                q = wp.transform_point(d.inv_pose[i], q)
                u = wp.transform_vector(d.inv_pose[i], u)
            s = float(1.0)
            if wp.static(scale):  # the local ray `q + t u` is the world's `o + (t s) v`
                s = d.scale[i]
                q = q / s
            best = hit.dist / s
            prm = d.size[i]
            t = best
            normal = wp.vec3(0.0, 0.0, 1.0)
            if wp.static(kind == BOX):
                half = wp.vec3(prm[0], prm[1], prm[2])
                span = ray_box_func(q, ray_inv_func(u), -half, half)
                if span[0] <= span[1] and span[1] >= 0.0:
                    t = wp.where(span[0] >= 0.0, span[0], span[1])
                    face = box_sdf_func(wp.min(wp.max(q + t * u, -half), half) * 0.999999, half)  # just inside its face
                    normal = wp.vec3(face[1], face[2], face[3])
            elif wp.static(kind in (SPHERE, ELLIPSOID)):  # an ellipsoid: a unit sphere in radius units
                r = wp.vec3(prm[0])
                if wp.static(kind == ELLIPSOID):
                    r = wp.vec3(prm[0], prm[1], prm[2])
                q_r, u_r = wp.cw_div(q, r), wp.cw_div(u, r)
                roots = _ray_roots_func(wp.dot(u_r, u_r), wp.dot(q_r, u_r), wp.dot(q_r, q_r) - 1.0)
                t = wp.where(roots[0] >= 0.0, roots[0], wp.where(roots[1] >= 0.0, roots[1], best))
                normal = wp.normalize(wp.cw_div(q + t * u, wp.cw_mul(r, r)))
            elif wp.static(kind == PLANE):  # from above only, within its half sizes if positive
                if u[2] < -1.0e-12 and -q[2] / u[2] >= 0.0:
                    tz = -q[2] / u[2]
                    x, y = q[0] + tz * u[0], q[1] + tz * u[1]
                    if (prm[0] <= 0.0 or wp.abs(x) <= prm[0]) and (prm[1] <= 0.0 or wp.abs(y) <= prm[1]):
                        t = tz
            elif wp.static(kind in (CYLINDER, CAPSULE)):  # radius, half length on z
                roots = _ray_roots_func(
                    u[0] * u[0] + u[1] * u[1], q[0] * u[0] + q[1] * u[1], q[0] * q[0] + q[1] * q[1] - prm[0] * prm[0]
                )
                for k in range(2):  # the side, within its length
                    if roots[k] >= 0.0 and roots[k] < t and wp.abs(q[2] + roots[k] * u[2]) <= prm[1]:
                        t = roots[k]
                        normal = wp.normalize(wp.vec3(q[0] + t * u[0], q[1] + t * u[1], 0.0))
                for end_cap in range(2):  # a cylinder's discs, a capsule's half spheres
                    z = wp.where(end_cap == 0, -prm[1], prm[1])
                    if wp.static(kind == CYLINDER):
                        if wp.abs(u[2]) > 1.0e-12:
                            tz = (z - q[2]) / u[2]
                            p = q + tz * u
                            if tz >= 0.0 and tz < t and p[0] * p[0] + p[1] * p[1] <= prm[0] * prm[0]:
                                t = tz
                                normal = wp.vec3(0.0, 0.0, wp.sign(z))
                    else:
                        c = q - wp.vec3(0.0, 0.0, z)
                        ends = _ray_roots_func(1.0, wp.dot(c, u), wp.dot(c, c) - prm[0] * prm[0])
                        for k in range(2):
                            if ends[k] >= 0.0 and ends[k] < t and (c[2] + ends[k] * u[2]) * z >= 0.0:
                                t = ends[k]
                                normal = wp.normalize(c + t * u)
            elif wp.static(kind == MESH):
                if d.mesh[i] != wp.uint64(0):  # (a point set on a frame has no surface, only its hull)
                    query = wp.mesh_query_ray(d.mesh[i], q, u, best)
                    if query.result:
                        t = query.t
                        normal = wp.mesh_eval_face_normal(d.mesh[i], query.face)
            else:  # a volume: sphere tracing, each step its SDF there (a bound outside its box)
                march = float(0.0)
                for _step in range(256):
                    sample, _observed = _sample_volume_sdf_func(
                        q + march * u, d.volume[i], d.lo[i], d.hi[i], prm[0], d.observations[i]
                    )
                    if wp.abs(sample[0]) < 1.0e-4:
                        t = march
                        normal = wp.normalize(wp.vec3(sample[1], sample[2], sample[3]))
                        break
                    march += wp.abs(sample[0])
                    if march >= best:
                        break
            if t < best:
                hit.dist = t * s
                hit.index = i
                hit.normal = normal
                if wp.static(pose):
                    hit.normal = tf_mat_to_rot_mat_func(inverse_tf_mat_func(d.inv_pose[i])) * normal
                if wp.static(frames):
                    hit.normal = wp.transform_vector(X, hit.normal)
        return hit

    cast.__name__ = cast.__qualname__ = f"_ray_rows_{kind}{int(sdf)}{int(pose)}{int(scale)}{int(frames)}"
    return wp.func(cast)


@wp.func
def ray_far_func(
    d: SceneData,
    o: wp.vec3,
    v: wp.vec3,
    bound: float,
    s: int,
    T_world_frame: wp.array2d(dtype=wp_vec7),
    b: int,
    groups: int,
) -> RayHit:
    """No row: `bound` away (`scene_ray_func`'s start)."""
    hit = RayHit()
    hit.dist = bound
    hit.index = wp.int32(-1)
    return hit


@lru_cache(maxsize=None)
def scene_ray_func(groups: Tuple[Tuple[Any, ...], ...]) -> Any:
    """`cast(data, origin, unit direction, bound, scene, T_world_frame, b, geom groups) -> RayHit`: the first surface.

    Args:
        groups: Each static group's `(index, type, sdf, pose, scale)`, `WarpScene.key`; on frames, its rows' range too.
    """
    if not groups:
        return ray_far_func
    *last, frame_rows = groups[-1] if len(groups[-1]) == 6 else (*groups[-1], None)
    rest, rows = scene_ray_func(groups[:-1]), ray_rows_func(*last[1:], frame_rows is not None)  # chained
    g, static = last[0], frame_rows is None
    begin, end = frame_rows or (0, 0)

    def cast(
        d: SceneData,
        o: wp.vec3,
        v: wp.vec3,
        bound: float,
        s: int,
        T_world_frame: wp.array2d(dtype=wp_vec7),
        b: int,
        geom_groups: int,
    ) -> RayHit:
        hit = wp.static(rest)(d, o, v, bound, s, T_world_frame, b, geom_groups)
        near = True
        if wp.static(static):  # a scene whose box the ray misses, or meets past the best, is skipped
            span = ray_box_func(o, ray_inv_func(v), d.scene_box[g, s, 0], d.scene_box[g, s, 1])
            near = span[0] <= span[1] and span[1] >= 0.0 and span[0] < hit.dist
        if near:
            first, last_row = wp.int32(wp.static(begin)), wp.int32(wp.static(end))  # a group on frames: its rows
            if wp.static(frame_rows is None):
                first, last_row = wp.int32(d.offsets[g, s]), wp.int32(d.offsets[g, s + 1])
            one = wp.static(rows)(d, o, v, hit.dist, first, last_row, T_world_frame, b, geom_groups)
            if one.index >= 0:
                hit = one
        return hit

    cast.__name__ = cast.__qualname__ = f"_scene_ray_{zlib.crc32(repr(groups).encode()):x}"
    return wp.func(cast)


@wp.func
def local_box_func(d: SceneData, i: int) -> Tuple[wp.vec3, wp.vec3]:
    """Row `i`'s box in its geom frame, (center, half extents): a primitive's from its size, a mesh's `lo`, `hi`."""
    prm = d.size[i]
    t = d.type[i]
    half = wp.vec3(prm[0], prm[1], prm[2])  # a box's half extents, an ellipsoid's radii
    if t == SPHERE:
        half = wp.vec3(prm[0])
    elif t == CAPSULE:
        half = wp.vec3(prm[0], prm[0], prm[0] + prm[1])
    elif t == CYLINDER:
        half = wp.vec3(prm[0], prm[0], prm[1])
    elif t >= MESH:
        return 0.5 * (d.lo[i] + d.hi[i]), 0.5 * (d.hi[i] - d.lo[i])
    return wp.vec3(0.0), half


@wp.kernel(enable_backward=False)
def bounds_kernel(d: SceneData, bounds: wp.array2d(dtype=wp.vec3)):
    """Each static row's world box, so a query skips the ones farther than its cutoff (a point query: primitives)."""
    i = wp.tid()
    t = d.type[i]
    center, half = local_box_func(d, i)
    if t == PLANE or d.frame[i] >= 0:
        half = wp.vec3(1.0e30)
    fwd = inverse_tf_mat_func(d.inv_pose[i])
    half = half * d.scale[i]
    R = tf_mat_to_rot_mat_func(fwd)
    half = wp.vec3(
        wp.dot(wp.vec3(wp.abs(R[0, 0]), wp.abs(R[0, 1]), wp.abs(R[0, 2])), half),
        wp.dot(wp.vec3(wp.abs(R[1, 0]), wp.abs(R[1, 1]), wp.abs(R[1, 2])), half),
        wp.dot(wp.vec3(wp.abs(R[2, 0]), wp.abs(R[2, 1]), wp.abs(R[2, 2])), half),
    )
    center = wp.transform_point(fwd, center * d.scale[i])
    bounds[i, 0] = center - half
    bounds[i, 1] = center + half


@wp.kernel(enable_backward=False)
def scene_box_kernel(d: SceneData, scene_box: wp.array3d(dtype=wp.vec3)):
    """Each group's world box in each scene, so a query far from all of its primitives skips them."""
    g, s = wp.tid()
    lo = wp.vec3(1.0e30)
    hi = wp.vec3(-1.0e30)
    for i in range(d.offsets[g, s], d.offsets[g, s + 1]):
        lo = wp.min(lo, d.bounds[i, 0])
        hi = wp.max(hi, d.bounds[i, 1])
    scene_box[g, s, 0] = lo
    scene_box[g, s, 1] = hi
