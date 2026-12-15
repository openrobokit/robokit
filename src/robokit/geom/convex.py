# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportAssignmentType=false
# pyright: reportReturnType=false
# ruff: noqa: PLR1714
"""`WarpScene`'s geom-to-geom collision as MuJoCo Warp's: its primitive colliders, else GJK, EPA and multi-contact."""

import inspect
import math
from functools import lru_cache
from typing import Any, Dict, List, Tuple, cast

import numpy as np
import trimesh
import warp as wp

from robokit.geom import collision_primitive as primitive
from robokit.geom import gjk
from robokit.geom.sdf_kernels import PLANE, SceneData, local_box_func
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.warp.rotation_conversions import quaternion_to_matrix_func
from robokit.xform.warp.transforms import inverse_tf_mat_func, tf_mat_to_rot_mat_func


wp.set_module_options(
    {"enable_backward": False, "default_grid_stride": False}
)  # GJK/EPA compile far faster without adjoints, which nothing reads

FAR = 1.0e3  # the distance of a pair beyond the margin


@wp.struct
class ConvexScratch:
    """Per-slot EPA and multi-contact scratch (MuJoCo Warp's `epa_*` and `multiccd_*`); `count` hands out slots."""

    count: wp.array(dtype=wp.int32)
    epa_vert: wp.array2d(dtype=wp.vec3)
    epa_vert_index: wp.array2d(dtype=int)
    epa_face: wp.array2d(dtype=int)
    epa_pr: wp.array2d(dtype=wp.vec3)
    epa_norm2: wp.array2d(dtype=float)
    epa_horizon: wp.array2d(dtype=int)
    polygon: wp.array2d(dtype=wp.vec3)
    clipped: wp.array2d(dtype=wp.vec3)
    pnormal: wp.array2d(dtype=wp.vec3)
    pdist: wp.array2d(dtype=float)
    idx1: wp.array2d(dtype=int)
    idx2: wp.array2d(dtype=int)
    n1: wp.array2d(dtype=wp.vec3)
    n2: wp.array2d(dtype=wp.vec3)
    endvert: wp.array2d(dtype=wp.vec3)
    face1: wp.array2d(dtype=wp.vec3)
    face2: wp.array2d(dtype=wp.vec3)


@wp.func
def _place_func(d: SceneData, g: int, T_world_frame: wp_vec7, origin: wp.vec3) -> gjk.Geom:
    """Row `g` on its frame at `T_world_frame` (a static row's: the identity), placed relative to `origin`."""
    fwd = inverse_tf_mat_func(d.inv_pose[g])
    R = tf_mat_to_rot_mat_func(fwd)
    R_world_frame = quaternion_to_matrix_func(
        wp.vec4(T_world_frame[3], T_world_frame[4], T_world_frame[5], T_world_frame[6])
    )
    t_world_frame = wp.vec3(T_world_frame[0], T_world_frame[1], T_world_frame[2])
    geom = gjk.Geom()
    geom.pos = R_world_frame @ (wp.vec3(fwd[0, 3], fwd[1, 3], fwd[2, 3]) + R @ d.center[g]) + t_world_frame - origin
    geom.rot = R_world_frame @ R
    geom.size = wp.vec3(d.size[g][0], d.size[g][1], d.size[g][2])
    geom.margin = 0.0
    geom.index = -1
    geom.vertadr = d.vertadr[g]
    geom.vertnum = d.vertnum[g]
    geom.vert = d.vert
    geom.graphadr = d.graphadr[g]
    geom.graph = d.graph
    geom.mesh_polynum = d.polynum[g]
    geom.mesh_polyadr = d.polyadr[g]
    geom.mesh_polynormal = d.polynormal
    geom.mesh_polyvertadr = d.polyvertadr
    geom.mesh_polyvertnum = d.polyvertnum
    geom.mesh_polyvert = d.polyvert
    geom.mesh_polymapadr = d.polymapadr
    geom.mesh_polymapnum = d.polymapnum
    geom.mesh_polymap = d.polymap
    return geom


@lru_cache(maxsize=None)
def _narrowphase_func(t1: int, t2: int) -> Any:
    """MuJoCo Warp's narrowphase of placed geoms of types `t1 <= t2` to `margin`: distance, position, normal."""
    pairs = [(PLANE, -1), (gjk.SPHERE, gjk.SPHERE), (gjk.SPHERE, gjk.CAPSULE), (gjk.SPHERE, gjk.CYLINDER)]
    pairs += [(gjk.SPHERE, gjk.BOX), (gjk.CAPSULE, gjk.CAPSULE), (gjk.CAPSULE, gjk.BOX)]
    case = next((n for n, (a, b) in enumerate(pairs) if a == t1 and b in (t2, -1)), len(pairs))  # else convex
    face, edge = (gjk.BOX, gjk.MESH, gjk.CYLINDER), (gjk.CAPSULE,)  # multi-contact between faces and edges
    multi = (t1 in face or t1 in edge) and (t2 in face or t2 in edge) and not (t1 in edge and t2 in edge)

    def narrowphase(
        geom1: gjk.Geom, geom2: gjk.Geom, margin: float, tolerance: float, iterations: int, scratch: ConvexScratch
    ) -> Tuple[float, wp.vec3, wp.vec3]:
        axis1 = wp.vec3(geom1.rot[0, 2], geom1.rot[1, 2], geom1.rot[2, 2])
        axis2 = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])
        dist = float(FAR)
        pos = wp.vec3(0.0)
        normal = wp.vec3(0.0)
        if wp.static(case == 0):  # MuJoCo Warp's plane colliders' deepest contact: the other's support below the plane
            normal = axis1
            witness = gjk.support(geom2, t2, -normal).point
            dist = wp.dot(normal, witness - geom1.pos)
            pos = witness - 0.5 * dist * normal
        elif wp.static(case == 1):  # MuJoCo Warp's primitive colliders
            dist, pos, normal = primitive.sphere_sphere(geom1.pos, geom1.size[0], geom2.pos, geom2.size[0])
        elif wp.static(case == 2):
            dist, pos, normal = primitive.sphere_capsule(
                geom1.pos, geom1.size[0], geom2.pos, axis2, geom2.size[0], geom2.size[1]
            )
        elif wp.static(case == 3):
            dist, pos, normal = primitive.sphere_cylinder(
                geom1.pos, geom1.size[0], geom2.pos, axis2, geom2.size[0], geom2.size[1]
            )
        elif wp.static(case == 4):
            dist, pos, normal = primitive.sphere_box(geom1.pos, geom1.size[0], geom2.pos, geom2.rot, geom2.size)
        elif wp.static(case == 5 or case == 6):
            if wp.static(case == 5):
                dists, poss, normals = primitive.capsule_capsule(
                    geom1.pos,
                    axis1,
                    geom1.size[0],
                    geom1.size[1],
                    geom2.pos,
                    axis2,
                    geom2.size[0],
                    geom2.size[1],
                    margin,
                )
            else:
                dists, poss, normals = primitive.capsule_box(
                    geom1.pos, axis1, geom1.size[0], geom1.size[1], geom2.pos, geom2.rot, geom2.size
                )
            c = wp.where(dists[1] < dists[0], 1, 0)
            dist = dists[c]
            pos = poss[c]
            normal = normals[c]
        else:  # MuJoCo Warp's convex collision: GJK, EPA for a penetration, multi-contact between flat faces and edges
            needs_epa, dist, ncollision, w1, w2, result, geom1, geom2 = gjk.gjk_phase(
                tolerance, margin, iterations, geom1, geom2, t1, t2, geom1.pos, geom2.pos
            )
            slots = scratch.epa_vert.shape[0]
            slot = int(-1)
            idx = int(-1)
            if needs_epa:
                slot = wp.atomic_add(scratch.count, 0, 1)
                if slot >= slots:
                    return float(FAR), pos, normal  # out of scratch: no contact, as MuJoCo Warp past `naccdmax`
                dist, ncollision, w1, w2, idx = gjk.epa_phase(
                    tolerance,
                    iterations,
                    result,
                    geom1,
                    geom2,
                    t1,
                    t2,
                    scratch.epa_vert[slot],
                    scratch.epa_vert_index[slot],
                    scratch.epa_face[slot],
                    scratch.epa_pr[slot],
                    scratch.epa_norm2[slot],
                    scratch.epa_horizon[slot],
                )
            if dist >= margin:
                return float(FAR), pos, normal
            witness1 = gjk.mat43()
            witness2 = gjk.mat43()
            depths = wp.vec4()
            witness1[0] = w1
            witness2[0] = w2
            if wp.static(multi):
                if not needs_epa and dist < 0.0 and result.dim > 0:
                    slot = wp.atomic_add(scratch.count, 0, 1)
                    if slot >= slots:
                        return float(FAR), pos, normal
                    idx = gjk._gjk_simplex_to_epa(
                        result, scratch.epa_vert[slot], scratch.epa_vert_index[slot], scratch.epa_face[slot]
                    )
                if (wp.static(t1 == gjk.MESH) and geom1.mesh_polyadr < 0) or (
                    wp.static(t2 == gjk.MESH) and geom2.mesh_polyadr < 0
                ):
                    idx = -1  # a mesh without polygons (no hull)
                if idx > -1:
                    ncollision, witness1, witness2, depths = gjk.multicontact(
                        scratch.polygon[slot],
                        scratch.clipped[slot],
                        scratch.pnormal[slot],
                        scratch.pdist[slot],
                        scratch.idx1[slot],
                        scratch.idx2[slot],
                        scratch.n1[slot],
                        scratch.n2[slot],
                        scratch.endvert[slot],
                        scratch.face1[slot],
                        scratch.face2[slot],
                        scratch.epa_vert[slot],
                        scratch.epa_vert_index[slot],
                        scratch.epa_face[slot, idx],
                        w1,
                        w2,
                        geom1,
                        geom2,
                        t1,
                        t2,
                    )
                    if ncollision < 1:  # clipping found no contact: the single EPA witness pair
                        ncollision = 1
                        witness1[0] = w1
                        witness2[0] = w2
            normal = wp.where(dist <= 0.0, witness1[0] - witness2[0], witness2[0] - witness1[0])  # its contact frame
            c = int(0)
            if ncollision > 1:
                for m in range(1, ncollision):
                    if depths[m] < depths[c]:
                        c = m
                dist = depths[c]
            pos = 0.5 * (witness1[c] + witness2[c])
        return dist, pos, normal

    narrowphase.__name__ = narrowphase.__qualname__ = f"_narrowphase_{t1}_{t2}"
    return wp.func(narrowphase)


@wp.func
def _pair_func(
    d: SceneData, pairs: wp.array2d(dtype=wp.int32), k: int, T_world_frame: wp.array2d(dtype=wp_vec7), b: int
) -> Tuple[int, int, bool, gjk.Geom, gjk.Geom, wp.vec3]:
    """Pair `k` in instance `b`, lower type first as MuJoCo Warp collides it: rows, flip, geoms about the first's."""
    i = pairs[k, 0]
    j = pairs[k, 1]
    flip = d.type[i] > d.type[j]
    g1 = wp.where(flip, j, i)
    g2 = wp.where(flip, i, j)
    identity = wp_vec7(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    T1 = identity
    T2 = identity
    if d.frame[g1] >= 0:
        T1 = T_world_frame[b, d.frame[g1]]
    if d.frame[g2] >= 0:
        T2 = T_world_frame[b, d.frame[g2]]
    geom1 = _place_func(d, g1, T1, wp.vec3(0.0))
    origin = geom1.pos  # shift the origin to the first geom for precision, as MuJoCo Warp does
    geom1.pos = wp.vec3(0.0)
    geom2 = _place_func(d, g2, T2, origin)
    return g1, g2, flip, geom1, geom2, origin


@wp.kernel
def broadphase_kernel(
    T_world_frame: wp.array2d(dtype=wp_vec7),
    pairs: wp.array2d(dtype=wp.int32),
    d: SceneData,
    margin: float,
    bucket_of: wp.array2d(dtype=wp.int32),  # (types, types): each type pair's narrowphase
    candidates: wp.array2d(dtype=wp.int32),  # (buckets, instances * pairs)
    count: wp.array(dtype=wp.int32),
):
    """MuJoCo Warp's broad phase (plane, bounding sphere, OBB filters): the pairs left, to their narrowphase."""
    k, b = wp.tid()  # a pair's instances on neighboring threads, then candidates: the same geoms in a warp
    g1, g2, _flip, geom1, geom2, _origin = _pair_func(d, pairs, k, T_world_frame, b)
    if d.type[g1] == PLANE:  # the other's bounding sphere above the plane
        if wp.dot(wp.vec3(geom1.rot[0, 2], geom1.rot[1, 2], geom1.rot[2, 2]), geom2.pos) > d.rbound[g2] + margin:
            return
    else:
        if wp.length(geom2.pos) > d.rbound[g1] + d.rbound[g2] + margin:
            return
        c1, h1 = local_box_func(d, g1)
        c2, h2 = local_box_func(d, g2)
        x1 = geom1.rot @ (c1 - d.center[g1])  # the boxes' centers about the first geom
        x2 = geom2.pos + geom2.rot @ (c2 - d.center[g2])
        for a in range(6):  # separated along a face normal of either box
            axis = wp.vec3(geom1.rot[0, a % 3], geom1.rot[1, a % 3], geom1.rot[2, a % 3])
            if a >= 3:
                axis = wp.vec3(geom2.rot[0, a % 3], geom2.rot[1, a % 3], geom2.rot[2, a % 3])
            r1 = wp.dot(h1, wp.abs(wp.transpose(geom1.rot) @ axis))
            r2 = wp.dot(h2, wp.abs(wp.transpose(geom2.rot) @ axis))
            if r1 + r2 + margin < wp.abs(wp.dot(x2 - x1, axis)):
                return
    bucket = bucket_of[d.type[g1], d.type[g2]]
    candidates[bucket, wp.atomic_add(count, bucket, 1)] = b * pairs.shape[0] + k


@lru_cache(maxsize=None)
def narrowphase_kernel(t1: int, t2: int) -> wp.Kernel:
    """MuJoCo Warp's narrowphase of type pair `t1 <= t2`, over the broad phase's candidates of that pair."""

    def narrow(
        T_world_frame: wp.array2d(dtype=wp_vec7),
        pairs: wp.array2d(dtype=wp.int32),
        d: SceneData,
        margin: float,
        tolerance: float,
        iterations: int,
        scratch: ConvexScratch,
        bucket: int,
        candidates: wp.array2d(dtype=wp.int32),
        count: wp.array(dtype=wp.int32),
        warps: int,
        out_dist: wp.array2d(dtype=wp.float32),
        out_x1: wp.array2d(dtype=wp.vec3),
        out_x2: wp.array2d(dtype=wp.vec3),
        out_normal: wp.array2d(dtype=wp.vec3),
    ):
        tid = wp.tid()
        n = count[bucket]
        lanes = wp.min(32, (n + warps - 1) // warps)  # few candidates: fewer a warp, over the device's `warps`
        i = (tid // 32) * lanes + tid % 32
        if tid % 32 >= lanes or i >= n:
            return
        c = candidates[bucket, i]
        b = c // pairs.shape[0]
        k = c % pairs.shape[0]
        _g1, _g2, flip, geom1, geom2, origin = _pair_func(d, pairs, k, T_world_frame, b)
        dist, pos, normal = wp.static(_narrowphase_func(t1, t2))(geom1, geom2, margin, tolerance, iterations, scratch)
        if dist >= margin:
            return
        if wp.length(normal) < 1.0e-9:  # touching: fall back to the line between the geoms
            normal = geom2.pos
            if wp.length(normal) < 1.0e-9:
                normal = wp.vec3(0.0, 0.0, 1.0)
        normal = wp.normalize(normal)
        x1 = pos - 0.5 * dist * normal + origin
        x2 = pos + 0.5 * dist * normal + origin
        out_dist[b, k] = dist
        out_x1[b, k] = wp.where(flip, x2, x1)
        out_x2[b, k] = wp.where(flip, x1, x2)
        out_normal[b, k] = wp.where(flip, -normal, normal)

    narrow.__name__ = narrow.__qualname__ = f"narrowphase_{t1}_{t2}"
    given = (("grid_stride", False), ("launch_bounds", (64, 8)))  # as MuJoCo Warp's, where Warp takes them
    options = {k: v for k, v in given if k in inspect.signature(wp.kernel).parameters}
    kernel = cast(wp.Kernel, wp.kernel(narrow, enable_backward=False, module="unique", **options))
    kernel.module.options["enable_backward"] = False  # its funcs' too (Warp 1.8 builds their adjoints)
    return kernel


def _mesh_polygons(vertices: np.ndarray, faces: np.ndarray) -> List[List[int]]:
    """MuJoCo's polygons of a convex hull (3.17 `mjCMesh::MakePolygons`): faces by normal, traced counterclockwise.

    Example:
        >>> box = trimesh.creation.box()
        >>> sorted(len(p) for p in _mesh_polygons(box.vertices, box.faces))
        [4, 4, 4, 4, 4, 4]
    """
    tol, groups = 0.01, {}  # azimuth and polar angles rounded to 0.01 rad (MuJoCo's in the asset frame: near alike)
    rnd = lambda x: math.copysign(math.floor(abs(x) + 0.5), x)  # C's round, half away from zero
    for f in faces:
        a, b, c = vertices[f]
        n = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(n))
        if norm < 1.0e-15:
            continue
        n = n / norm + 0.0
        if abs(n[2]) > 1.0 - 1.0e-7:
            key = (0.0, rnd(math.pi / tol) if n[2] < 0 else 0.0)
        else:
            key = (rnd(math.atan2(n[1], n[0]) / tol), rnd(math.acos(n[2]) / tol))
        groups.setdefault(key, []).append([int(v) for v in f])
    polygons = []
    for group in groups.values():
        island = list(range(len(group)))  # union-find over faces sharing an edge
        root = lambda f: f if island[f] == f else root(island[f])
        owner = {}
        for f, face in enumerate(group):
            for edge in zip(face, face[1:] + face[:1]):
                if edge[::-1] in owner:
                    island[root(f)] = root(owner[edge[::-1]])
                owner[edge] = f
        for r in sorted({root(f) for f in range(len(group))}):
            edges = {e for f, face in enumerate(group) if root(f) == r for e in zip(face, face[1:] + face[:1])}
            after = {a: b for a, b in edges if (b, a) not in edges}  # the boundary, counterclockwise
            path = [next(iter(after))]
            while after[path[-1]] != path[0] and len(path) <= len(after):
                path.append(after[path[-1]])
            if len(path) >= 3:
                polygons.append(path)
    return polygons


def mesh_hull(vertices: np.ndarray) -> Dict[str, np.ndarray]:
    """A mesh's convex hull as MuJoCo lays it out: centered vertices, the hull's graph, its polygons and their map."""
    points, faces = np.zeros((0, 3)), None
    try:
        hull = trimesh.convex.convex_hull(np.asarray(vertices, np.float64))
        points, faces = hull.vertices, hull.faces
    except Exception:  # a flat or degenerate mesh: Qhull fails, so support tries every vertex
        points = np.asarray(vertices, np.float64)
    graph, polynormal, polyvertnum, polyvert, polygons = [], [], [], [], []
    on: List[List[int]] = [[] for _ in range(len(points))]
    if faces is not None:
        nv, neighbors = len(points), hull.vertex_neighbors
        edgeadr = np.cumsum([0] + [len(nb) + 1 for nb in neighbors])[:-1]
        graph = [nv, len(faces), *edgeadr, *range(nv), *[e for nb in neighbors for e in (*nb, -1)]]
        graph += faces.ravel().tolist()  # numvert, numface, edge address and global id per vertex, edges, faces
        polygons = _mesh_polygons(points, faces)
        for p, path in enumerate(polygons):
            v0 = points[path]
            v1 = np.roll(v0, -1, axis=0)
            n = np.sum((v0[:, [1, 2, 0]] - v1[:, [1, 2, 0]]) * (v0[:, [2, 0, 1]] + v1[:, [2, 0, 1]]), axis=0)
            polynormal.append(n / np.linalg.norm(n))  # Newell's method, as MuJoCo
            polyvertnum.append(len(path))
            polyvert += path
            for v in path:
                on[v].append(p)
    center = points.mean(0) if len(points) else np.zeros(3)  # inside the hull, where GJK starts
    return {
        "center": center,
        "vert": points - center,
        "graph": np.array(graph, np.int32),
        "polynormal": np.array(polynormal, np.float32).reshape(-1, 3),
        "polyvertnum": np.array(polyvertnum, np.int32),
        "polyvert": np.array(polyvert, np.int32),
        "polymapnum": np.array([len(p) for p in on], np.int32),
        "polymap": np.array([p for polys in on for p in polys], np.int32),
        "has_graph": faces is not None,
    }


__all__ = ["FAR", "ConvexScratch", "broadphase_kernel", "mesh_hull", "narrowphase_kernel"]
