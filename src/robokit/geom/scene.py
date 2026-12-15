# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportReturnType=false
# pyright: reportArgumentType=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportAttributeAccessIssue=false
"""`WarpScene`: one flat geom table, MuJoCo's types and sizes, for point-to-geom and geom-to-geom queries."""

import zlib
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload

import numpy as np
import trimesh
import warp as wp

from robokit.geom import gjk
from robokit.geom.convex import FAR, ConvexScratch, broadphase_kernel, mesh_hull, narrowphase_kernel
from robokit.geom.sdf_kernels import (
    BOX,
    CAPSULE,
    CYLINDER,
    ELLIPSOID,
    MAX_DIST,
    MESH,
    PLANE,
    SPHERE,
    VOLUME,
    SceneData,
    VolumeObservations,
    bounds_kernel,
    scene_box_kernel,
    scene_closest_func,
    scene_ray_func,
)
from robokit.geom.sdf_volume import SdfVolume
from robokit.utils.warp_utils import wp_device_type, wp_vec7


if TYPE_CHECKING:
    import torch

Device = Optional[Union[str, object]]
KINDS = {
    "plane": PLANE,
    "sphere": SPHERE,
    "capsule": CAPSULE,
    "ellipsoid": ELLIPSOID,
    "cylinder": CYLINDER,
    "box": BOX,
    "mesh": MESH,
    "volume": VOLUME,
}
REFINE_BAND_VOXELS = 4.0  # a baked mesh SDF refines on the BVH within this many voxels of the surface
# each row's fields: dtype, and its value on a padding row
_ROWS = {
    "type": (wp.int32, 0),
    "size": (wp.vec4, 0.0),
    "inv_pose": (wp.mat44, np.eye(4)),
    "scale": (wp.float32, 1.0),
    "mesh": (wp.uint64, 0),
    "volume": (wp.uint64, 0),
    "lo": (wp.vec3, 0.0),
    "hi": (wp.vec3, 0.0),
    "group": (wp.int32, 0),
    "frame": (wp.int32, -1),
    "rbound": (wp.float32, 0.0),
    "center": (wp.vec3, 0.0),
    "vertadr": (wp.int32, 0),
    "vertnum": (wp.int32, 0),
    "graphadr": (wp.int32, -1),
    "polyadr": (wp.int32, -1),
    "polynum": (wp.int32, 0),
}
# the hulls' arrays, each mesh row's at its addresses
_HULLS = {
    "vert": wp.vec3,
    "graph": wp.int32,
    "polynormal": wp.vec3,
    "polyvertadr": wp.int32,
    "polyvertnum": wp.int32,
    "polyvert": wp.int32,
    "polymapadr": wp.int32,
    "polymapnum": wp.int32,
    "polymap": wp.int32,
}


@wp.func
def _scene_of_func(i: int, scene_offsets: wp.array(dtype=wp.int32), scene_indices: wp.array(dtype=wp.int32)) -> int:
    """Query `i`'s scene: its index, else the CSR offsets' scene holding it (neither: scene 0)."""
    if scene_indices.shape[0] > 0:
        return scene_indices[i]
    s = int(0)
    hi = scene_offsets.shape[0] - 2
    while s < hi:
        mid = (s + hi + 1) // 2
        if scene_offsets[mid] <= i:
            s = mid
        else:
            hi = mid - 1
    return s


@lru_cache(maxsize=None)
def _query_kernel(key: tuple) -> Any:
    """`WarpScene.query_sdf`'s kernel: every static group's rows in one launch, a point a thread."""
    closest = scene_closest_func(key)

    def query(
        d: SceneData,
        points: wp.array(dtype=wp.vec3),
        scene_offsets: wp.array(dtype=wp.int32),
        scene_indices: wp.array(dtype=wp.int32),
        query_mask: wp.array(dtype=wp.int32),
        want_normal: bool,
        want_nj: bool,
        signed_dists: wp.array(dtype=wp.float32),
        normals: wp.array(dtype=wp.vec3),
        closest_points: wp.array(dtype=wp.vec3),
        closest_local: wp.array(dtype=wp.vec3),
        rows: wp.array(dtype=wp.int32),
        normal_jacobians: wp.array(dtype=wp.mat33),
        observed: wp.array(dtype=wp.bool),
    ):
        i = wp.tid()
        if query_mask.shape[0] > 0:
            if query_mask[i] == 0:
                signed_dists[i] = MAX_DIST
                if want_normal:
                    normals[i] = wp.vec3(0.0)
                    closest_points[i] = wp.vec3(0.0)
                if want_nj:
                    normal_jacobians[i] = wp.mat33(0.0)
                if observed.shape[0] > 0:
                    observed[i] = False
                return
        hit = closest(d, points[i], MAX_DIST, _scene_of_func(i, scene_offsets, scene_indices), want_normal, want_nj)
        signed_dists[i] = hit.dist
        if want_normal:
            normals[i] = hit.normal
            closest_points[i] = hit.closest
        if rows.shape[0] > 0:
            closest_local[i] = hit.closest_local
            rows[i] = hit.index
        if want_nj:
            normal_jacobians[i] = hit.normal_jacobian
        if observed.shape[0] > 0:
            observed[i] = hit.observed

    query.__name__ = query.__qualname__ = f"_query_{zlib.crc32(repr(key).encode()):x}"
    return wp.kernel(query, enable_backward=False, module="unique")


@lru_cache(maxsize=None)
def _ray_kernel(key: tuple) -> Any:
    """`WarpScene.query_ray`'s kernel: every group's rows in one launch, a ray a thread."""
    cast = scene_ray_func(key)

    def ray(
        d: SceneData,
        origins: wp.array(dtype=wp.vec3),
        directions: wp.array(dtype=wp.vec3),
        max_dist: float,
        scene_offsets: wp.array(dtype=wp.int32),
        scene_indices: wp.array(dtype=wp.int32),
        T_world_frame: wp.array2d(dtype=wp_vec7),
        per_instance: int,
        groups: int,
        dists: wp.array(dtype=wp.float32),
        normals: wp.array(dtype=wp.vec3),
        rows: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        s = _scene_of_func(i, scene_offsets, scene_indices)
        hit = cast(d, origins[i], wp.normalize(directions[i]), max_dist, s, T_world_frame, i // per_instance, groups)
        dists[i] = wp.where(hit.index >= 0, hit.dist, -1.0)
        normals[i] = hit.normal
        rows[i] = hit.index

    ray.__name__ = ray.__qualname__ = f"_ray_{zlib.crc32(repr(key).encode()):x}"
    return wp.kernel(ray, enable_backward=False, module="unique")


@lru_cache(maxsize=None)
def _depth_kernel(key: tuple) -> Any:
    """`WarpScene.render_depth`'s kernel: a pixel a thread, its ray cast as `query_ray` casts one."""
    cast = scene_ray_func(key)

    def depth_image(
        d: SceneData,
        T_world_camera: wp.mat44,
        intrinsics: wp.mat33,
        depth_max: float,
        s: int,
        no_frames: wp.array2d(dtype=wp_vec7),
        depth: wp.array2d(dtype=wp.float32),
    ):
        v, u = wp.tid()  # pyright: ignore[reportAssignmentType]
        ray = wp.normalize(
            wp.vec3(
                (float(u) - intrinsics[0, 2]) / intrinsics[0, 0], (float(v) - intrinsics[1, 2]) / intrinsics[1, 1], 1.0
            )
        )
        origin = wp.transform_point(T_world_camera, wp.vec3(0.0))
        hit = cast(d, origin, wp.transform_vector(T_world_camera, ray), depth_max / ray[2], s, no_frames, 0, -1)
        depth[v, u] = wp.where(hit.index >= 0, hit.dist * ray[2], 0.0)

    depth_image.__name__ = depth_image.__qualname__ = f"_depth_{zlib.crc32(repr(key).encode()):x}"
    return wp.kernel(depth_image, enable_backward=False, module="unique")


@wp.kernel(enable_backward=False)
def _inverse_kernel(poses: wp.array(dtype=wp.mat44), base: int, inv_pose: wp.array(dtype=wp.mat44)):
    i = wp.tid()
    inv_pose[base + i] = wp.inverse(poses[i])


class WarpScene:
    """One flat geom table in MuJoCo's types and sizes: point-to-geom queries on its static geoms, geom-to-geom on any.

    Example:
        >>> import numpy as np
        >>> import torch
        >>> import warp as wp
        >>> wp.init()
        >>> scene = WarpScene(device="cpu").add("sphere", [1.0])
        >>> signed_dists, _, _ = scene.query_sdf_torch(
        ...     torch.tensor([[2.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), torch.tensor([0, 2])
        ... )
        >>> bool(torch.allclose(signed_dists, torch.tensor([1.0, -0.5])))
        True
        >>> normal_jacobians = wp.empty(1, dtype=wp.mat33, device="cpu")
        >>> _ = scene.query_sdf(
        ...     wp.array([[2.0, 0.0, 0.0]], dtype=wp.vec3, device="cpu"),
        ...     scene_indices=wp.array([0], dtype=wp.int32, device="cpu"),
        ...     out_normal_jacobians=normal_jacobians,
        ... )
        >>> np.allclose(normal_jacobians.numpy()[0], np.diag([0.0, 0.5, 0.5]))
        True
        >>> pair = WarpScene(device="cpu").add("box", [[0.01] * 3], frames=[0]).add("sphere", [0.01], frames=[1])
        >>> from robokit.utils.warp_utils import wp_vec7
        >>> T_world_frame = wp.array([[[0, 0, 0, 1, 0, 0, 0], [0.03, 0, 0, 1, 0, 0, 0]]], dtype=wp_vec7, device="cpu")
        >>> pairs = wp.array([[0, 1]], dtype=wp.int32, device="cpu")
        >>> dist, x1, x2, normal = pair.collide(T_world_frame, pairs, margin=1.0)
        >>> round(float(dist.numpy()[0, 0]), 6), (normal.numpy()[0, 0].round(6) + 0.0).tolist()
        (0.01, [1.0, 0.0, 0.0])
    """

    def __init__(self, num_scenes: int = 1, device: Device = "cpu"):
        if num_scenes < 1:
            raise ValueError(f"num_scenes must be >= 1, got {num_scenes}.")
        self._num_scenes = int(num_scenes)
        self._device_wp = wp.get_device(str(device))
        self._groups: List[Dict[str, Any]] = []  # each add's type, rows and resources
        self._offsets = np.zeros((0, self._num_scenes + 1), np.int32)  # each group's rows in each scene
        self._observations: List[VolumeObservations] = []
        self._hulls = {
            k: np.zeros((0, 3) if t == wp.vec3 else 0, np.float32 if t == wp.vec3 else np.int32)
            for k, t in _HULLS.items()
        }
        self._scratch: Dict[Tuple[int, int], ConvexScratch] = {}  # (slots, EPA iterations): collide's scratch
        self._candidates: Dict[tuple, tuple] = {}  # (instances, pairs, type pairs): the broad phase's buffers
        self._graph_revision = 0
        self.pairs = np.zeros((0, 2), np.int32)  # `from_mujoco`'s colliding pairs
        self._none = wp.empty(0, dtype=wp.int32, device=self._device_wp), wp.empty((1, 1), wp_vec7, self._device_wp)
        self._upload({k: np.zeros((0, *_shape(t)), _np(t)) for k, (t, _) in _ROWS.items()})

    @property
    def device(self) -> wp_device_type:
        return self._device_wp

    @property
    def num_scenes(self) -> int:
        return self._num_scenes

    @property
    def num_groups(self) -> int:
        return len(self._groups)

    @property
    def graph_revision(self) -> int:
        """Monotonic revision of the resources captured graphs reference."""
        return self._graph_revision

    @property
    def data(self) -> SceneData:
        """The table, as `closest_func`'s function reads it."""
        return self._data

    @property
    def key(self) -> tuple:
        """Each static group's `(index, type, sdf, pose, scale)`: what `closest_func`'s function compiles in."""
        return tuple(
            (i, g["type"], g["sdf"], g["pose"], g["scale"]) for i, g in enumerate(self._groups) if g["frames"] is None
        )

    def kinds(self) -> List[str]:
        """Each group's kind, as `add` takes it."""
        names = {v: k for k, v in KINDS.items()}
        return [names[g["type"]] for g in self._groups]

    def closest_func(self) -> Any:
        """`closest(data, point, bound, scene, normal, normal_jacobian) -> SdfHit`: the nearest static geom."""
        return scene_closest_func(self.key)

    def add(
        self,
        kind: str,
        data: Any = None,
        scene_offsets: Optional[np.ndarray] = None,
        poses: Optional[Union[wp.array, np.ndarray]] = None,
        scales: Optional[Union[wp.array, np.ndarray]] = None,
        capacity: Optional[int] = None,
        frames: Optional[Sequence[int]] = None,
        enable_sdf: bool = False,
        sdf_voxel_size: float = 0.01,
        sdf_padding: float = 0.1,
        refine_band_voxels: float = REFINE_BAND_VOXELS,
    ) -> "WarpScene":
        """Append a group of geoms of one `kind`; `update(i, ...)` changes the i-th group in place.

        Args:
            kind: plane (below its z = 0), sphere, capsule, ellipsoid, cylinder, box, mesh (collides as a hull), volume.
            data: MuJoCo's sizes `(n, k)` (a plane: None), meshes (`wp.Mesh`, trimesh or paths), or `SdfVolume`s.
            scene_offsets: CSR boundaries of the geoms in each scene, length `num_scenes + 1` (default: all in one).
            poses: Each geom's `T_world_geom` (on frames: `T_frame_geom`), `(n, 4, 4)`; default the identity.
            scales: Each geom's uniform scale (point queries only).
            capacity: Rows to reserve, for `update`s to more geoms.
            frames: Each geom's frame in `collide`'s `T_world_frame`; static geoms (default) skip it.
            enable_sdf: A mesh's disk-cached baked SDF answers far queries, the BVH near the surface.
            sdf_voxel_size: The baked SDF's voxel size.
            sdf_padding: Its padding around the mesh.
            refine_band_voxels: The band, in voxels, where the BVH refines it.
        """
        t = KINDS[kind]
        n = _count(t, data, scene_offsets, frames)
        offsets = np.asarray([0, n] if scene_offsets is None else scene_offsets, np.int32).reshape(-1)
        if frames is None and len(offsets) != self._num_scenes + 1:
            raise ValueError(f"scene_offsets must have length {self._num_scenes + 1}, got {len(offsets)}.")
        if frames is None and offsets[-1] != n:
            raise ValueError(f"scene_offsets[-1] must equal the element count {n}, got {int(offsets[-1])}.")
        cap = n if capacity is None else int(capacity)
        if cap < n or n == 0:
            raise ValueError(f"Must pass at least one element, at most capacity {cap}; got {n}.")
        if frames is not None and t > MESH:
            raise ValueError("Only primitives and meshes go on frames.")
        g = {"type": t, "sdf": t == MESH and enable_sdf, "pose": poses is not None, "scale": scales is not None}
        g.update(count=n, capacity=cap, frames=None if frames is None else list(frames))
        g.update(sdf_voxel_size=sdf_voxel_size, sdf_padding=sdf_padding, band=refine_band_voxels * sdf_voxel_size)
        rows = _rows(t, cap, poses, frames)
        if scales is not None:
            rows["scale"][:n] = _numpy(scales).reshape(-1)
        hulls, observations = None, [VolumeObservations()] * cap
        if t < MESH:
            size = np.zeros((n, 4)) if data is None else np.asarray(data, np.float32).reshape(n, -1)
            rows["size"][:n, : size.shape[1]] = size
            a, b, c = rows["size"][:n, 0], rows["size"][:n, 1], rows["size"][:n, 2]
            rbound = {SPHERE: a, CAPSULE: a + b, ELLIPSOID: np.maximum(np.maximum(a, b), c), CYLINDER: np.hypot(a, b)}
            rows["rbound"][:n] = rbound.get(t, np.linalg.norm(rows["size"][:n, :3], axis=1) * (t == BOX))
        else:  # meshes on frames collide as their hulls; rays meet the BVHs of those with faces
            hulls = None if frames is None else [mesh_hull(_trimesh(m).vertices) for m in data]
            if frames is None or all(len(_trimesh(m).faces) for m in data):
                observations[:n] = self._resources(g, rows, data, len(self._observations))
        return self._add_rows(g, rows, offsets, observations, hulls)

    def update(
        self,
        i: int,
        data: Any = None,
        scene_offsets: Optional[np.ndarray] = None,
        poses: Optional[Union[wp.array, np.ndarray]] = None,
        scales: Optional[Union[wp.array, np.ndarray]] = None,
    ) -> None:
        """Change group `i` in place (a CUDA graph replays it): its sizes or meshes, scenes, poses or scales."""
        g, d = self._groups[i], self._data
        n = g["count"] if data is None else len(data)
        if scene_offsets is not None:
            n = int(np.asarray(scene_offsets).reshape(-1)[-1])
        if n > g["capacity"]:
            raise ValueError(f"update: {n} elements exceed capacity {g['capacity']}.")
        if scene_offsets is None and n != g["count"]:
            raise ValueError(f"update: count changed ({g['count']} -> {n}); pass scene_offsets.")
        base = g["base"]
        if scene_offsets is not None:
            offsets = np.asarray(scene_offsets, np.int32).reshape(-1)
            if len(offsets) != self._num_scenes + 1:
                raise ValueError(f"scene_offsets must have length {self._num_scenes + 1}, got {len(offsets)}.")
            self._offsets[i] = offsets + base
            wp.copy(d.offsets, wp.array(self._offsets, dtype=wp.int32, device=self._device_wp))
            g["count"] = n
        if poses is not None and n > 0:
            if not g["pose"]:
                raise ValueError("update: the group was added without poses; the update would be ignored.")
            if not isinstance(poses, wp.array):
                poses = wp.array(
                    np.asarray(poses, np.float32).reshape(-1, 4, 4), dtype=wp.mat44, device=self._device_wp
                )
            wp.launch(_inverse_kernel, n, [poses, base], [d.inv_pose], device=self._device_wp)
        if scales is not None and n > 0:
            if not g["scale"]:
                raise ValueError("update: the group was added without scales; the update would be ignored.")
            if not isinstance(scales, wp.array):
                scales = wp.array(np.asarray(scales, np.float32).reshape(-1), dtype=wp.float32, device=self._device_wp)
            wp.copy(d.scale, scales, dest_offset=base, count=n)
        if data is not None and g["frames"] is not None:
            raise ValueError("update: geoms on frames keep their sizes and meshes.")
        if data is not None and n > 0:
            rows = {k: getattr(d, k).numpy()[base : base + n] for k in ("size", "mesh", "volume", "lo", "hi")}
            if g["type"] < MESH:
                rows["size"][:, : np.shape(data)[-1] if np.ndim(data) > 1 else 1] = np.asarray(
                    data, np.float32
                ).reshape(n, -1)
            else:
                if self._device_wp.is_cuda:
                    wp.synchronize_device(self._device_wp)
                self._observations[base : base + n] = self._resources(g, rows, data, base)
                obs = wp.array(self._observations[base : base + n], dtype=VolumeObservations, device=self._device_wp)
                wp.copy(d.observations, obs, dest_offset=base, count=n)
                self._graph_revision += 1
            for k, v in rows.items():
                wp.copy(
                    getattr(d, k), wp.array(v, dtype=_ROWS[k][0], device=self._device_wp), dest_offset=base, count=n
                )
        self._refresh()

    # --- point to geom ---
    @overload
    def query_sdf(
        self,
        points: Union[wp.array, np.ndarray],
        scene_offsets: Optional[wp.array] = ...,
        scene_indices: Optional[wp.array] = ...,
        query_mask: Optional[wp.array] = ...,
        distance_only: Literal[False] = ...,
        out_signed_dists: Optional[wp.array] = ...,
        out_normals: Optional[wp.array] = ...,
        out_closest_points: Optional[wp.array] = ...,
        out_normal_jacobians: Optional[wp.array] = ...,
        out_observed: Optional[wp.array] = ...,
    ) -> Tuple[wp.array, wp.array, wp.array]: ...
    @overload
    def query_sdf(
        self,
        points: Union[wp.array, np.ndarray],
        scene_offsets: Optional[wp.array] = ...,
        scene_indices: Optional[wp.array] = ...,
        query_mask: Optional[wp.array] = ...,
        *,
        distance_only: Literal[True],
        out_signed_dists: Optional[wp.array] = ...,
        out_normals: Optional[wp.array] = ...,
        out_closest_points: Optional[wp.array] = ...,
        out_normal_jacobians: Optional[wp.array] = ...,
        out_observed: Optional[wp.array] = ...,
    ) -> wp.array: ...
    def query_sdf(
        self,
        points: Union[wp.array, np.ndarray],
        scene_offsets: Optional[wp.array] = None,
        scene_indices: Optional[wp.array] = None,
        query_mask: Optional[wp.array] = None,
        distance_only: bool = False,
        out_signed_dists: Optional[wp.array] = None,
        out_normals: Optional[wp.array] = None,
        out_closest_points: Optional[wp.array] = None,
        out_normal_jacobians: Optional[wp.array] = None,
        out_observed: Optional[wp.array] = None,
    ) -> Union[wp.array, Tuple[wp.array, wp.array, wp.array]]:
        """Query the scene SDF (min over its static geoms) at `points`, one launch.

        Args:
            points: Query points, any shape (flattened to n internally); a NumPy `(..., 3)` array is copied over.
            scene_offsets: CSR boundaries into the points, int32, num_scenes+1 long; or `scene_indices` (1 scene: none).
            scene_indices: Scene id of each point, int32.
            query_mask: Optional per-point gate, int32, length n: a point with mask 0 skips every geom (MAX_DIST).
            distance_only: Skip the normal/closest outputs and return only signed distances.
            out_signed_dists: Optional preallocated output, shape n; pass all `out_*` to avoid per-call allocation.
            out_normals: Optional preallocated output, shape n.
            out_closest_points: Optional preallocated output, shape n.
            out_normal_jacobians: Optional preallocated `wp.mat33` output of d(normal)/d(point), zero on mesh faces.
            out_observed: Optional device bool array, one per point; True where every sensor map observed the voxel.

        Returns:
            Flat `(n,)` views: `signed_dists` if `distance_only`, else `(signed_dists, normals, closest_points)`.
        """
        if (scene_offsets is None) == (scene_indices is None) and (scene_offsets is not None or self._num_scenes > 1):
            raise ValueError("query_sdf requires exactly one of scene_offsets or scene_indices (one scene: neither).")
        if isinstance(points, np.ndarray):
            points = wp.array(np.asarray(points, np.float32).reshape(-1, 3), dtype=wp.vec3, device=self._device_wp)
        if out_normal_jacobians is not None and distance_only:
            raise ValueError("normal Jacobians require distance_only=False.")
        n, dev = points.size, self._device_wp
        if out_observed is not None and (
            out_observed.dtype != wp.bool or out_observed.size != n or out_observed.device != dev
        ):
            raise ValueError("out_observed must be a bool array with one entry per point on the scene device.")
        flat = lambda a, t: wp.empty(0, dtype=t, device=dev) if a is None else a.reshape((n,))
        out = lambda a, t: wp.zeros(n, dtype=t, device=dev) if a is None else a.reshape((n,))
        signed = out(out_signed_dists, wp.float32)
        normals = closest = wp.empty(0, dtype=wp.vec3, device=dev)
        if not distance_only:
            normals, closest = out(out_normals, wp.vec3), out(out_closest_points, wp.vec3)
        offsets = wp.empty(0, dtype=wp.int32, device=dev) if scene_offsets is None else scene_offsets
        inputs = [self._data, points.reshape((n,)), offsets]
        inputs += [
            flat(scene_indices, wp.int32),
            flat(query_mask, wp.int32),
            not distance_only,
            out_normal_jacobians is not None,
        ]
        outputs = [
            signed,
            normals,
            closest,
            wp.empty(0, dtype=wp.vec3, device=dev),
            wp.empty(0, dtype=wp.int32, device=dev),
        ]
        outputs += [flat(out_normal_jacobians, wp.mat33), flat(out_observed, wp.bool)]
        wp.launch(_query_kernel(self.key), n, inputs, outputs, device=dev)
        return signed if distance_only else (signed, normals, closest)

    def query_ray(
        self,
        origins: Union[wp.array, np.ndarray],
        directions: Union[wp.array, np.ndarray],
        scene_offsets: Optional[wp.array] = None,
        scene_indices: Optional[wp.array] = None,
        max_dist: float = MAX_DIST,
        T_world_frame: Optional[wp.array] = None,
        groups: Optional[Sequence[int]] = None,
        out: Optional[Tuple[wp.array, wp.array, wp.array]] = None,
    ) -> Tuple[wp.array, wp.array, wp.array]:
        """Cast rays at the geoms, one launch: each ray's first surface, as MuJoCo's `mj_ray` finds it.

        Args:
            origins: Ray origins, any shape (flattened to n internally); a NumPy `(..., 3)` array is copied over.
            directions: Their directions, as `origins`; any length.
            scene_offsets: CSR boundaries into the rays, int32, num_scenes+1 long; or `scene_indices` (1 scene: none).
            scene_indices: Scene id of each ray, int32.
            max_dist: How far a ray looks.
            T_world_frame: Also the geoms on frames, each instance's `[batch, frames]` `wp_vec7`: the rays split evenly.
            groups: Only the geoms in these groups (`from_mujoco`'s MuJoCo groups, `add`'s 0); default every geom.
            out: Arrays of n to fill in place of new ones (no allocation: a captured graph may replay it).

        Returns:
            Flat `(n,)` arrays: the distance to each hit (-1: none), the surface's world normal there, the hit's row.

        Example:
            >>> scene = WarpScene(device="cpu").add("box", [[1.0, 1.0, 1.0]]).add("sphere", [0.5], poses=np.eye(4))
            >>> dists, normals, rows = scene.query_ray(
            ...     np.array([[3.0, 0, 0], [0, 3, 0]]), np.array([[-1.0, 0, 0], [0, 0, 1]])
            ... )
            >>> dists.numpy().round(6).tolist(), normals.numpy()[0].tolist(), rows.numpy().tolist()
            ([2.0, -1.0], [1.0, 0.0, 0.0], [0, -1])
        """
        if (scene_offsets is None) == (scene_indices is None) and (scene_offsets is not None or self._num_scenes > 1):
            raise ValueError("query_ray requires exactly one of scene_offsets or scene_indices (one scene: neither).")
        dev = self._device_wp
        rays = [
            wp.array(np.asarray(a, np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)
            if isinstance(a, np.ndarray)
            else a.reshape((a.size,))
            for a in (origins, directions)
        ]
        n = rays[0].size
        scenes = [self._none[0] if a is None else a for a in (scene_offsets, scene_indices)]
        if out is None:
            out = (wp.empty(n, dtype=float, device=dev), wp.empty(n, dtype=wp.vec3, device=dev), wp.empty(n, int, dev))
        outputs = [a.reshape((a.size,)) for a in out]
        key = self.key
        if T_world_frame is not None:  # the groups on frames, each its rows
            key += tuple(
                (i, g["type"], g["sdf"], g["pose"], g["scale"], (g["base"], g["base"] + g["count"]))
                for i, g in enumerate(self._groups)
                if g["frames"] is not None
            )
        mask = -1 if groups is None else sum(1 << g for g in groups)
        frames = (self._none[1], n) if T_world_frame is None else (T_world_frame, max(1, n // T_world_frame.shape[0]))
        inputs = [self._data, *rays, max_dist, *scenes, *frames, mask]
        wp.launch(_ray_kernel(key), n, inputs, outputs, device=dev)
        return out[0], out[1], out[2]

    def render_depth(
        self,
        intrinsics: Any,
        T_world_camera: Any,
        height: int,
        width: int,
        depth_max: float = 3.0,
        scene: int = 0,
    ) -> wp.array:
        """A pinhole camera's z-depth `(height, width)` of scene `scene`, its rays cast as `query_ray` casts them.

        Args:
            intrinsics: The camera matrix, 3x3.
            T_world_camera: The camera (x right, y down, z forward) in the world, 4x4.
            height: Image rows.
            width: Image columns.
            depth_max: The farthest depth; past it, or where nothing is hit, 0.
            scene: Which scene.

        Example:
            >>> T_world_camera = np.eye(4)
            >>> T_world_camera[2, 3] = -2.0  # 1.5 m in front of the box's face, looking along +z
            >>> K = np.array([[4.0, 0, 1.5], [0, 4.0, 1.5], [0, 0, 1]])
            >>> depth = WarpScene(device="cpu").add("box", [[0.5] * 3]).render_depth(K, T_world_camera, 4, 4)
            >>> round(float(depth.numpy()[1, 1]), 3), float(depth.numpy()[0, 0])  # the corner ray misses the box
            (1.5, 0.0)
        """
        depth = wp.zeros((height, width), dtype=wp.float32, device=self._device_wp)
        T = wp.mat44(*np.asarray(T_world_camera, np.float32).ravel())
        K = wp.mat33(*np.asarray(intrinsics, np.float32).ravel())
        inputs = [self._data, T, K, depth_max, scene, self._none[1]]
        wp.launch(_depth_kernel(self.key), depth.shape, inputs, [depth], device=self._device_wp)
        return depth

    def query_sdf_torch(
        self,
        query_points: "torch.Tensor",
        scene_offsets: "torch.Tensor",
        poses: Optional[Dict[int, "torch.Tensor"]] = None,
        scales: Optional[Dict[int, "torch.Tensor"]] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Differentiable scene SDF query: the distance rebuilt from the closest point, so gradients reach it.

        Args:
            query_points: Query points, shape (n, 3), differentiable.
            scene_offsets: CSR boundaries into the points, length num_scenes+1.
            poses: Optional `T_world_geom` overrides, `(count, 4, 4)` tensors keyed by group index, which get gradients.
            scales: Optional scale overrides, `(count,)` tensors keyed by group index, like `poses`.

        Returns:
            `(signed_dists, normals, closest_points)` torch tensors of shapes (n,), (n, 3), (n, 3).
        """
        import torch

        from robokit.xform.warp.torch_wrappers import inverse_tf_mat

        if scene_offsets.shape[0] != self._num_scenes + 1:
            raise ValueError(f"scene_offsets must have length {self._num_scenes + 1}, got {scene_offsets.shape[0]}.")
        poses, scales = poses or {}, scales or {}
        n, dev = query_points.shape[0], wp.device_from_torch(query_points.device)
        signed = torch.full((n,), MAX_DIST, device=query_points.device)
        normals, closest, local = (torch.zeros_like(query_points) for _ in range(3))
        if self._data.inv_pose.shape[0] == 0:  # no geoms (and Warp 1.8 can't view an empty array as a tensor)
            return signed, normals, closest
        inv = wp.to_torch(self._data.inv_pose).clone()
        scl = wp.to_torch(self._data.scale).clone()
        for i, T in poses.items():
            g = self._groups[i]
            inv = torch.cat([inv[: g["base"]], inverse_tf_mat(T), inv[g["base"] + len(T) :]])
        for i, s in scales.items():
            g = self._groups[i]
            scl = torch.cat([scl[: g["base"]], s, scl[g["base"] + len(s) :]])
        d = SceneData()
        for k in SceneData.vars:
            setattr(d, k, getattr(self._data, k))
        d.inv_pose = wp.from_torch(inv.detach().contiguous(), dtype=wp.mat44)
        d.scale = wp.from_torch(scl.detach().contiguous(), dtype=wp.float32)
        d.bounds, d.scene_box = wp.empty_like(d.bounds), wp.empty_like(d.scene_box)
        self._refresh(d)  # (the overrides' culling boxes)
        key = tuple((i, t, sdf, pose or i in poses, scale or i in scales) for i, t, sdf, pose, scale in self.key)
        rows = torch.full((n,), -1, dtype=torch.int32, device=query_points.device)
        inputs = [d, wp.from_torch(query_points.detach().contiguous(), dtype=wp.vec3)]
        inputs += [wp.from_torch(scene_offsets.to(torch.int32).contiguous(), dtype=wp.int32)]
        inputs += [wp.empty(0, dtype=wp.int32, device=dev)] * 2 + [True, False]
        outputs = [wp.from_torch(signed), *(wp.from_torch(a, dtype=wp.vec3) for a in (normals, closest, local))]
        outputs += [
            wp.from_torch(rows),
            wp.empty(0, dtype=wp.mat33, device=dev),
            wp.empty(0, dtype=wp.bool, device=dev),
        ]
        wp.launch(_query_kernel(key), n, inputs, outputs, device=dev)
        r = rows.long().clamp(min=0)
        local_points = (inv[r, :3, :3] @ query_points.unsqueeze(-1)).squeeze(-1) + inv[r, :3, 3]
        dist = torch.sign(signed) * torch.norm(local_points / scl[r, None] - local, dim=-1) * scl[r]
        return torch.where(rows >= 0, dist, signed), normals, closest

    # --- geom to geom ---
    def collide(
        self,
        T_world_frame: wp.array,
        pairs: wp.array,
        margin: float,
        out: Optional[Tuple[wp.array, wp.array, wp.array, wp.array]] = None,
        tolerance: float = 1.0e-6,
        iterations: int = 35,
        scratch_slots: int = 1 << 16,
    ) -> Tuple[wp.array, wp.array, wp.array, wp.array]:
        """Collide row `pairs` ([k, 2]) at `T_world_frame` ([batch, frames]) as MuJoCo Warp does, to `margin`.

        Args:
            T_world_frame: Each instance's frames, `[batch, frames]` `wp_vec7`.
            pairs: Row pairs `[k, 2]`.
            margin: The distance past which a pair is `convex.FAR`.
            out: Optional outputs, as returned.
            tolerance: MuJoCo's `ccd_tolerance`.
            iterations: MuJoCo's `ccd_iterations`.
            scratch_slots: EPA and multi-contact scratch slots (~7 KB each); a pair past them has no contact.

        Returns:
            dist: `[batch, k]` distances, `convex.FAR` past the margin.
            x1, x2: Each pair's points on its first and second geom.
            normal: Unit normals from the first geom to the second.
        """
        batch, k, dev = T_world_frame.shape[0], pairs.shape[0], self._device_wp
        result = out or (
            wp.empty((batch, k), dtype=wp.float32, device=dev),
            *(wp.empty((batch, k), dtype=wp.vec3, device=dev) for _ in range(3)),
        )
        if (scratch_slots, iterations) not in self._scratch:
            nv, nf, nh = gjk.epa_buffer_sizes(iterations)
            npoly = max([16, *self._hulls["polyvertnum"]])  # MuJoCo Warp's: a polygon's vertices, a vertex's polygons
            ndeg = max([3, *self._hulls["polymapnum"]])
            zeros = lambda m, t: wp.zeros((scratch_slots, m), dtype=t, device=dev)
            s = ConvexScratch()
            s.count = wp.zeros(1, dtype=wp.int32, device=dev)
            s.epa_vert, s.epa_vert_index = zeros(nv, wp.vec3), zeros(nv, wp.int32)
            s.epa_face, s.epa_pr, s.epa_norm2 = zeros(nf, wp.int32), zeros(nf, wp.vec3), zeros(nf, float)
            s.epa_horizon = zeros(nh, wp.int32)
            s.polygon, s.clipped = zeros(2 * npoly, wp.vec3), zeros(2 * npoly, wp.vec3)
            s.pnormal, s.pdist = zeros(npoly, wp.vec3), zeros(npoly, float)
            s.idx1, s.idx2 = zeros(ndeg, wp.int32), zeros(ndeg, wp.int32)
            s.n1, s.n2, s.endvert = zeros(ndeg, wp.vec3), zeros(ndeg, wp.vec3), zeros(ndeg, wp.vec3)
            s.face1, s.face2 = zeros(npoly, wp.vec3), zeros(npoly, wp.vec3)
            self._scratch[scratch_slots, iterations] = s
        types = sorted({g["type"] for g in self._groups})  # a narrowphase for each type pair, lower type first
        buckets = [(a, b) for a in types for b in types if a <= b and b != PLANE]
        if (batch, k, tuple(buckets)) not in self._candidates:
            bucket_of = np.zeros((VOLUME + 1, VOLUME + 1), np.int32)
            for n, (a, b) in enumerate(buckets):
                bucket_of[a, b] = n
            self._candidates[batch, k, tuple(buckets)] = (
                wp.array(bucket_of, dtype=wp.int32, device=dev),
                wp.empty((max(1, len(buckets)), batch * k), dtype=wp.int32, device=dev),
                wp.zeros(max(1, len(buckets)), dtype=wp.int32, device=dev),
            )
        bucket_of, candidates, count = self._candidates[batch, k, tuple(buckets)]
        scratch = self._scratch[scratch_slots, iterations]
        scratch.count.zero_()
        count.zero_()
        result[0].fill_(FAR)
        for r in result[1:]:
            r.zero_()
        wp.launch(
            broadphase_kernel,
            (k, batch),
            [T_world_frame, pairs, self._data, margin, bucket_of, candidates, count],
            device=dev,
        )
        warps = max(1, 16 * dev.sm_count)  # a few candidates spread over the device: 8 blocks of 2 warps an SM
        dim, args = 32 * max(-(-batch * k // 32), warps), [T_world_frame, pairs, self._data, margin, tolerance]
        for n, (a, b) in enumerate(buckets):
            inputs = [*args, iterations, scratch, n, candidates, count, warps]
            wp.launch(narrowphase_kernel(a, b), dim, inputs, list(result), device=dev, block_dim=64)
        return result

    @classmethod
    def from_mujoco(cls, mjm: Any, device: Device = "cpu") -> "WarpScene":
        """MuJoCo's geoms as rows in its order (static if welded to the world, a height field a mesh), `pairs`."""
        import mujoco  # pyright: ignore[reportMissingImports]

        scene = cls(1, device)
        hulls = {k: getattr(mjm, f"mesh_{k}") if hasattr(mjm, f"mesh_{k}") else [] for k in _HULLS}  # none before 3.3
        scene._hulls = {
            k: np.asarray(v, np.float32 if _HULLS[k] == wp.vec3 else np.int32).reshape(
                (-1, 3) if _HULLS[k] == wp.vec3 else -1
            )
            for k, v in hulls.items()
        }

        def poses(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
            """(n, 4, 4) poses from positions and wxyz quaternions."""
            w, x, y, z = quat.T
            T = np.tile(np.eye(4), (len(pos), 1, 1))
            T[:, :3, 3] = pos
            T[:, :3, :3] = np.stack(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ]
            ).transpose(2, 0, 1)
            return T

        T, T_parent_body = poses(mjm.geom_pos, mjm.geom_quat), poses(mjm.body_pos, mjm.body_quat)
        moving = np.zeros(mjm.nbody, bool)  # a body with a joint or mocap, or under one (parents first)
        T_world_body = np.tile(np.eye(4), (mjm.nbody, 1, 1))  # a static body's: welded, so its model pose chained
        for b in range(1, mjm.nbody):
            moving[b] = moving[mjm.body_parentid[b]] or mjm.body_jntnum[b] > 0 or mjm.body_mocapid[b] >= 0
            T_world_body[b] = T_world_body[mjm.body_parentid[b]] @ T_parent_body[b]
        static = ~moving[mjm.geom_bodyid]
        T[static] = T_world_body[mjm.geom_bodyid[static]] @ T[static]
        start = 0
        for g in range(1, mjm.ngeom + 1):  # runs of one type, static or on bodies
            if g < mjm.ngeom and mjm.geom_type[g] == mjm.geom_type[start] and static[g] == static[start]:
                continue
            t, rows = int(mjm.geom_type[start]), slice(start, g)
            hfield = t == mujoco.mjtGeom.mjGEOM_HFIELD and static[start]
            if (t not in KINDS.values() or t == VOLUME) and not hfield:
                raise ValueError(f"MuJoCo geom type {t} (geom {start}) is not supported.")
            frames = None if static[start] else mjm.geom_bodyid[rows]
            if hfield:
                scene.add("mesh", [_mujoco_hfield(mjm, i) for i in mjm.geom_dataid[rows]], poses=T[rows])
            elif t != MESH:
                scene.add({v: k for k, v in KINDS.items()}[t], mjm.geom_size[rows], poses=T[rows], frames=frames)
            else:  # meshes, static or on bodies, collide as MuJoCo's own hulls
                ids, n = mjm.geom_dataid[rows], g - start
                r = _rows(MESH, n, T[rows], frames)
                r["vertadr"], r["vertnum"], r["graphadr"] = (
                    mjm.mesh_vertadr[ids],
                    mjm.mesh_vertnum[ids],
                    mjm.mesh_graphadr[ids],
                )
                if len(scene._hulls["polynormal"]):  # else (MuJoCo 3.2) GJK alone, one contact point per pair
                    r["polyadr"], r["polynum"] = mjm.mesh_polyadr[ids], mjm.mesh_polynum[ids]
                box = mjm.geom_aabb[rows].reshape(-1, 2, 3)  # (center, half extents)
                r["lo"], r["hi"] = box[:, 0] - box[:, 1], box[:, 0] + box[:, 1]
                g_ = {
                    "type": MESH,
                    "sdf": False,
                    "pose": True,
                    "scale": False,
                    "count": n,
                    "capacity": n,
                    "frames": None if frames is None else list(frames),
                }
                meshes = [_wp_mesh(_mujoco_mesh(mjm, i), scene._device_wp) for i in ids]  # rays meet their BVHs
                r["mesh"][:n], g_["keep"] = [m.id for m in meshes], {0: (meshes, [])}
                scene._add_rows(g_, r, np.array([0, n], np.int32), [VolumeObservations()] * n, None)
            start = g
        wp.copy(
            scene._data.rbound, wp.array(mjm.geom_rbound.astype(np.float32), dtype=wp.float32, device=scene._device_wp)
        )
        wp.copy(scene._data.group, wp.array(mjm.geom_group.astype(np.int32), dtype=wp.int32, device=scene._device_wp))
        # MuJoCo Warp's filter (io.put_model): contype and conaffinity, no welded or parent-child pairs, excludes
        g1, g2 = np.triu_indices(mjm.ngeom, k=1)
        b1, b2 = mjm.geom_bodyid[g1], mjm.geom_bodyid[g2]
        w1, w2 = mjm.body_weldid[b1], mjm.body_weldid[b2]
        p1, p2 = mjm.body_weldid[mjm.body_parentid[w1]], mjm.body_weldid[mjm.body_parentid[w2]]
        filterparent = not (mjm.opt.disableflags & 2)  # mjDSBL_FILTERPARENT
        parent = filterparent & (w1 != 0) & (w2 != 0) & ((w1 == p2) | (w2 == p1))
        mask = (
            (mjm.geom_contype[g1] & mjm.geom_conaffinity[g2]) | (mjm.geom_contype[g2] & mjm.geom_conaffinity[g1])
        ) != 0
        dofless = (mjm.body_dofnum[w1] == 0) & (mjm.body_dofnum[w2] == 0)
        exclude = np.isin((b1 << 16) + b2, mjm.exclude_signature)
        keep = mask & (w1 != w2) & ~dofless & ~parent & ~exclude
        explicit = set(zip(np.minimum(mjm.pair_geom1, mjm.pair_geom2), np.maximum(mjm.pair_geom1, mjm.pair_geom2)))
        keep |= np.array([(a, b) in explicit for a, b in zip(g1, g2)], bool)
        scene.pairs = np.stack([g1[keep], g2[keep]], 1).astype(np.int32)
        return scene

    # --- the table ---
    def _resources(
        self, g: Dict[str, Any], rows: Dict[str, np.ndarray], data: list, at: int
    ) -> List[VolumeObservations]:
        """A mesh or volume group's GPU resources into `rows` (from row `at`); their volume observations."""
        dev, n = self._device_wp, len(data)
        g.setdefault("keep", {})
        observations = [VolumeObservations()] * n
        if g["type"] == VOLUME:
            volumes = list(data)
            for j, v in enumerate(volumes):
                observations[j] = VolumeObservations()
                observations[j].values, observations[j].unknown_is_occupied = v._fusion, v._unknown_is_occupied
            g["keep"][at] = volumes  # refs keep the GPU grids alive
        else:
            meshes = [m if isinstance(m, wp.Mesh) else _wp_mesh(_trimesh(m), dev) for m in data]
            rows["mesh"][:n] = [m.id for m in meshes]
            volumes = []
            if g["sdf"]:
                volumes = [
                    SdfVolume.from_mesh(m, g["sdf_voxel_size"], g["sdf_padding"], device=str(dev), cache=True)
                    for m in data
                ]
            else:
                points = [m.points.numpy() for m in meshes]
                rows["lo"][:n], rows["hi"][:n] = [p.min(0) for p in points], [p.max(0) for p in points]
            g["keep"][at] = (meshes, volumes)  # refs keep the GPU BVHs and grids alive
        if volumes:
            rows["volume"][:n] = [v.volume.id for v in volumes]
            rows["lo"][:n] = [np.asarray(v.aabb_min, np.float32).reshape(3) for v in volumes]
            rows["hi"][:n] = [np.asarray(v.aabb_max, np.float32).reshape(3) for v in volumes]
            rows["size"][:n, 0] = [float(v.padding) for v in volumes]
            rows["size"][:n, 1] = g["band"]
        return observations

    def _add_rows(
        self,
        g: Dict[str, Any],
        rows: Dict[str, np.ndarray],
        offsets: np.ndarray,
        observations: List[VolumeObservations],
        hulls: Optional[List[Dict[str, Any]]],
    ) -> "WarpScene":
        """Append group `g`'s rows, its geoms in each scene (`offsets`) and its meshes' hulls; upload the table."""
        old = {k: getattr(self._data, k).numpy() for k in _ROWS}
        g["base"] = len(old["type"])
        static = np.zeros(self._num_scenes + 1, np.int32) if g["frames"] is not None else offsets + g["base"]
        self._groups.append(g)
        self._offsets = np.concatenate([self._offsets, static[None]])
        self._observations += observations
        for j, h in enumerate(hulls or []):
            nv, H = len(h["vert"]), self._hulls
            rows["center"][j] = h["center"]
            rows["vertadr"][j], rows["vertnum"][j] = len(H["vert"]), nv
            rows["graphadr"][j] = len(H["graph"]) if h["has_graph"] else -1
            rows["polyadr"][j], rows["polynum"][j] = len(H["polyvertnum"]), len(h["polyvertnum"])
            rows["rbound"][j] = np.linalg.norm(h["vert"], axis=1).max(initial=0.0)
            polyvertadr = len(H["polyvert"]) + np.cumsum([0, *h["polyvertnum"]])[:-1]
            polymapadr = len(H["polymap"]) + np.cumsum([0, *h["polymapnum"]])[:-1]
            polyvert = np.asarray(h["polyvert"]) + 0  # (vertex ids, local to the mesh)
            add = {"vert": h["vert"], "graph": h["graph"], "polynormal": h["polynormal"], "polyvertadr": polyvertadr}
            add.update(polyvertnum=h["polyvertnum"], polyvert=polyvert, polymapadr=polymapadr)
            add.update(polymapnum=h["polymapnum"], polymap=h["polymap"])
            for k, v in add.items():
                H[k] = np.concatenate([H[k], np.asarray(v, H[k].dtype).reshape((-1, *H[k].shape[1:]))])
        self._upload({k: np.concatenate([old[k], rows[k]]) for k in _ROWS})
        self._graph_revision += 1
        return self

    def _upload(self, rows: Dict[str, np.ndarray]) -> None:
        dev, d = self._device_wp, SceneData()
        for k, (t, _) in _ROWS.items():
            setattr(d, k, wp.array(rows[k], dtype=t, device=dev))
        for k, t in _HULLS.items():  # never empty
            v = self._hulls[k]
            setattr(d, k, wp.array(np.concatenate([v, np.zeros((1, *v.shape[1:]), v.dtype)]), dtype=t, device=dev))
        d.observations = wp.array(self._observations or [VolumeObservations()], dtype=VolumeObservations, device=dev)
        offsets = self._offsets if len(self._offsets) else np.zeros((1, self._num_scenes + 1), np.int32)
        d.offsets = wp.array(offsets, dtype=wp.int32, device=dev)
        d.bounds = wp.empty((max(1, len(rows["type"])), 2), dtype=wp.vec3, device=dev)
        d.scene_box = wp.empty((len(offsets), self._num_scenes, 2), dtype=wp.vec3, device=dev)
        self._data = d
        self._refresh()

    def _refresh(self, d: Optional[SceneData] = None) -> None:
        """The static primitives' world boxes, each row's and each group's in each scene, at their current poses."""
        d, dev = self._data if d is None else d, self._device_wp
        if d.type.shape[0]:
            wp.launch(bounds_kernel, d.type.shape[0], [d], [d.bounds], device=dev)
        wp.launch(scene_box_kernel, d.scene_box.shape[:2], [d], [d.scene_box], device=dev)

    def __repr__(self) -> str:
        return f"WarpScene(num_scenes={self._num_scenes}, groups=[{','.join(self.kinds()) or 'empty'}])"


def _np(t: Any) -> Any:
    return {wp.int32: np.int32, wp.float32: np.float32, wp.uint64: np.uint64}.get(t, np.float32)


def _shape(t: Any) -> tuple:
    return {wp.vec3: (3,), wp.vec4: (4,), wp.mat44: (4, 4)}.get(t, ())


def _rows(t: int, n: int, poses: Any, frames: Optional[Sequence[int]]) -> Dict[str, np.ndarray]:
    """`n` rows of type `t`, posed (else at the identity) and on `frames` (else static)."""
    rows = {k: np.broadcast_to(np.asarray(v, _np(dt)), (n, *_shape(dt))).copy() for k, (dt, v) in _ROWS.items()}
    rows["type"][:] = t
    if poses is not None:
        T = _numpy(poses).reshape(-1, 4, 4)
        rows["inv_pose"][: len(T)] = np.linalg.inv(T)
    if frames is not None:
        rows["frame"][: len(frames)] = frames
    return rows


def _numpy(a: Any) -> np.ndarray:
    return np.asarray(a.numpy() if isinstance(a, wp.array) else a, np.float32)


def _count(t: int, data: Any, scene_offsets: Optional[np.ndarray], frames: Optional[Sequence[int]]) -> int:
    """A group's geom count: its data's, else (a plane) its offsets' or frames'."""
    if data is not None:
        return len(data)
    if scene_offsets is not None:
        return int(np.asarray(scene_offsets).reshape(-1)[-1])
    return 1 if frames is None else len(frames)


def _trimesh(m: Any) -> trimesh.Trimesh:
    if isinstance(m, str):
        return trimesh.load(m, process=False, force="mesh")
    if isinstance(m, wp.Mesh):
        return trimesh.Trimesh(m.points.numpy(), m.indices.numpy().reshape(-1, 3), process=False)
    return m


def _wp_mesh(m: trimesh.Trimesh, device: wp_device_type) -> wp.Mesh:
    return wp.Mesh(
        points=wp.array(np.asarray(m.vertices, np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(np.asarray(m.faces, np.int32).ravel(), dtype=int, device=device),
    )


def _mujoco_hfield(mjm: Any, i: int) -> trimesh.Trimesh:
    """Height field `i`'s closed prism: `mj_ray`'s cell triangles (diagonal (r, c) to (r+1, c+1)), sides, base."""
    nrow, ncol, (sx, sy, sz, base), adr = mjm.hfield_nrow[i], mjm.hfield_ncol[i], mjm.hfield_size[i], mjm.hfield_adr[i]
    x, y = np.meshgrid(np.linspace(-sx, sx, ncol), np.linspace(-sy, sy, nrow))  # row r at y, column c at x
    top = np.stack([x.ravel(), y.ravel(), mjm.hfield_data[adr : adr + nrow * ncol] * sz], 1)
    n, idx = nrow * ncol, np.arange(nrow * ncol).reshape(nrow, ncol)
    a, b, c, d = (v.ravel() for v in (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]))
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])  # the edge, counterclockwise
    p, q = ring, np.roll(ring, -1)
    faces = [np.stack(f, 1) for f in ((a, b, c), (a, c, d), (a + n, c + n, b + n), (a + n, d + n, c + n))]
    faces += [np.stack((p, p + n, q), 1), np.stack((q, p + n, q + n), 1)]  # each edge's side, out
    vertices = np.concatenate([top, top * [1, 1, 0] - [0, 0, base]])
    return trimesh.Trimesh(vertices, np.concatenate(faces), process=False)


def _mujoco_mesh(mjm: Any, i: int) -> trimesh.Trimesh:
    v0, nv, f0, nf = mjm.mesh_vertadr[i], mjm.mesh_vertnum[i], mjm.mesh_faceadr[i], mjm.mesh_facenum[i]
    return trimesh.Trimesh(mjm.mesh_vert[v0 : v0 + nv], mjm.mesh_face[f0 : f0 + nf], process=False)


__all__ = ["KINDS", "MAX_DIST", "REFINE_BAND_VOXELS", "WarpScene"]
