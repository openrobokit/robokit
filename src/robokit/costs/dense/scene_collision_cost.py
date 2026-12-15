# pyright: reportArgumentType=false
# pyright: reportOperatorIssue=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIncompatibleVariableOverride=false
"""Sphere-based robot collision against a `WarpScene`."""

from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.geom import MAX_DIST, SceneData, WarpScene
from robokit.geom.sdf_kernels import scene_closest_func, sphere_to_scene_signed_dist_from_query
from robokit.lie.se3_kernels import se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import Context, GradientCost, Packed
from robokit.opt.var_values import VarValues
from robokit.robo.fused import joint_pose, link_points, link_points_done
from robokit.robo.robot import Robot
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import (
    wp_device_type,
    wp_vec7,
)


PENALTY_SMOOTH = wp.constant(wp.int32(0))
PENALTY_PLAIN = wp.constant(wp.int32(1))
PENALTY_SURFACE_DISTANCE = wp.constant(wp.int32(2))
# Use sqrt(PENALTY_SMOOTH) as a residual whose half-square gives the least-squares potential.
PENALTY_SMOOTH_ROOT = wp.constant(wp.int32(3))


# --- device code ------------------------------------------------------------
@wp.func
def collision_penalty_func(
    signed_dist: float, margin: float, penalty_mode: wp.int32, use_sqrt: wp.bool, eps: float
) -> wp.vec2:
    """The collision residual of `signed_dist` and its derivative in it; `use_sqrt` takes its root, offset by `eps`."""
    penalty = wp.vec2(wp.float32(0.0), wp.float32(0.0))
    if penalty_mode == PENALTY_SURFACE_DISTANCE:
        if signed_dist < wp.float32(1.0e8):  # (an off sphere's, radius -1e9: none, as past the margin in the others)
            penalty = wp.vec2(wp.abs(signed_dist), wp.sign(signed_dist))
    elif penalty_mode == PENALTY_PLAIN:
        if signed_dist < margin:
            penalty = wp.vec2(margin - signed_dist, wp.float32(-1.0))
    elif penalty_mode == PENALTY_SMOOTH_ROOT:
        if signed_dist < wp.float32(0.0):
            root = wp.sqrt(wp.float32(0.5) * margin - signed_dist)
            penalty = wp.vec2(root, wp.float32(-0.5) / root)
        elif signed_dist <= margin:
            scale = wp.sqrt(wp.float32(0.5) / (margin + wp.float32(1e-6)))
            penalty = wp.vec2(scale * (margin - signed_dist), -scale)
    elif signed_dist < wp.float32(0.0):
        penalty = wp.vec2(wp.float32(0.5) * margin - signed_dist, wp.float32(-1.0))
    elif signed_dist <= margin:
        diff = signed_dist - margin
        inv_margin = wp.float32(1.0) / (margin + wp.float32(1e-6))
        penalty = wp.vec2(wp.float32(0.5) * inv_margin * diff * diff, inv_margin * diff)
    if use_sqrt:
        residual = wp.sqrt(penalty[0] + eps)
        derivative = penalty[1]
        if penalty[0] > wp.float32(0.0):
            derivative = penalty[1] * (wp.float32(0.5) / residual)
        penalty = wp.vec2(residual, derivative)
    return penalty


@wp.kernel
def sphere_collision_residual_apply_kernel(
    raw_signed_dists: wp.array2d(dtype=wp.float32),
    sphere_centers_world: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    sphere_indices: wp.array1d(dtype=wp.int32),
    radii_global: wp.array1d(dtype=wp.float32),
    on_tape: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    activation_dist: float,
    use_sqrt: wp.bool,
    eps: float,
    penalty_mode: wp.int32,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    instance, sphere_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    signed_dist = sphere_to_scene_signed_dist_from_query(
        raw_signed_dists,
        sphere_centers_world,
        closest_points,
        radii_global,
        on_tape,
        instance,
        sphere_indices[sphere_idx],
    )
    residual = collision_penalty_func(signed_dist, wp.float32(activation_dist), penalty_mode, use_sqrt, eps)[0]
    out_residual[instance, row_offset + sphere_idx] = residual_weight[sphere_idx] * residual


@wp.kernel
def _sphere_collision_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    sphere_centers_world: wp.array2d(dtype=wp.vec3),
    sphere_indices: wp.array1d(dtype=wp.int32),
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    raw_signed_dists: wp.array2d(dtype=wp.float32),
    raw_normals: wp.array2d(dtype=wp.vec3),
    closest_points: wp.array2d(dtype=wp.vec3),
    radii_global: wp.array1d(dtype=wp.float32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    activation_dist: float,
    use_sqrt: wp.bool,
    eps: float,
    penalty_mode: wp.int32,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, sphere_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    global_idx = sphere_indices[sphere_idx]
    signed_dist = sphere_to_scene_signed_dist_from_query(
        raw_signed_dists, sphere_centers_world, closest_points, radii_global, False, instance, global_idx
    )
    if penalty_mode != PENALTY_SURFACE_DISTANCE and signed_dist > wp.float32(activation_dist):
        out_jacobian[instance, row_offset + sphere_idx, col_idx] = wp.float32(0.0)
        return
    center = sphere_centers_world[instance, global_idx]
    scale = collision_penalty_func(signed_dist, wp.float32(activation_dist), penalty_mode, use_sqrt, eps)[1]
    column = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        instance,
        collision_spheres_link_indices[global_idx],
        col_idx,
        has_floating_base,
        center,
        -1,
        wp.vec3(0.0),
    )
    out_jacobian[instance, row_offset + sphere_idx, col_idx] = (
        residual_weight[sphere_idx] * scale * wp.dot(raw_normals[instance, global_idx], column)
    )


@wp.kernel
def _compute_sphere_skip_mask_kernel(
    link_signed_dists: wp.array2d(dtype=wp.float32),
    link_radii: wp.array1d(dtype=wp.float32),
    sphere_link_indices: wp.array1d(dtype=wp.int32),
    sphere_mask: wp.array1d(dtype=wp.int32),
    activation_dist: float,
    sphere_skip_mask_flat: wp.array1d(dtype=wp.int32),
):
    """Mark sphere queries that this term reads and that pass the link bounding-sphere filter."""
    instance, global_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    n_sph = sphere_link_indices.shape[0]
    link = sphere_link_indices[global_idx]
    signed_dist = link_signed_dists[instance, link]
    r = link_radii[link]
    if sphere_mask[global_idx] == 0 or signed_dist - r > wp.float32(activation_dist):
        sphere_skip_mask_flat[instance * n_sph + global_idx] = 0
    else:
        sphere_skip_mask_flat[instance * n_sph + global_idx] = 1


@wp.kernel
def _expand_scene_indices_kernel(
    scene_indices: wp.array1d(dtype=wp.int32),
    points_per_instance: int,
    scene_per_point: wp.array1d(dtype=wp.int32),
):
    point_idx = wp.tid()
    scene_per_point[point_idx] = scene_indices[point_idx // points_per_instance]


@wp.kernel
def _compute_collision_jtr_cost_and_gradient_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    sphere_centers_world: wp.array2d(dtype=wp.vec3),
    local_collision_sphere_radii: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    signed_dists: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec3),
    has_floating_base: wp.bool,
    residual_weight: wp.array1d(dtype=wp.float32),
    out_residual: wp.array2d(dtype=wp.float32),
    activation_dist: float,
    use_sqrt: wp.bool,
    eps: float,
    penalty_mode: wp.int32,
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array2d(dtype=wp.float32),
):
    instance, sphere_idx, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    sphere_global_idx = sphere_indices[sphere_idx]
    radius = local_collision_sphere_radii[sphere_global_idx]
    signed_dist = signed_dists[instance, sphere_global_idx]
    normal = normals[instance, sphere_global_idx]
    signed_dist = signed_dist - radius

    dres_dsd = collision_penalty_func(signed_dist, wp.float32(activation_dist), penalty_mode, use_sqrt, eps)[1]

    r = out_residual[instance, sphere_idx]

    if col_idx == 0:
        wp.atomic_add(out_cost, instance, wp.float32(0.5) * r * r)

    if dres_dsd == wp.float32(0.0):
        return

    center = sphere_centers_world[instance, sphere_global_idx]

    point_column = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        instance,
        collision_spheres_link_indices[sphere_global_idx],
        col_idx,
        has_floating_base,
        center,
        -1,
        wp.vec3(0.0),
    )
    dsd_dv = wp.dot(normal, point_column)
    weighted_jac = residual_weight[sphere_idx] * dres_dsd * dsd_dv
    contribution = weighted_jac * r
    if contribution != wp.float32(0.0):
        wp.atomic_add(out_gradient, instance, col_offset + col_idx, contribution)


@wp.kernel
def _compute_collision_direct_per_batch_sum_kernel(
    signed_dists: wp.array2d(dtype=wp.float32),
    local_collision_sphere_radii: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    margin: float,
    use_sqrt: wp.bool,
    eps: float,
    penalty_mode: wp.int32,
    num_frames: int,
    per_batch_sum: wp.array1d(dtype=wp.float32),
):
    b, t, s = wp.tid()  # type: ignore[misc]
    sphere_global_idx = sphere_indices[s]
    radius = local_collision_sphere_radii[sphere_global_idx]
    frame_global_idx = b * num_frames + t
    sd = signed_dists[frame_global_idx, sphere_global_idx]
    residual = collision_penalty_func(sd - radius, margin, penalty_mode, use_sqrt, eps)[0]
    wp.atomic_add(per_batch_sum, b, residual)


@wp.kernel
def _accumulate_collision_direct_cost_kernel(
    per_batch_sum: wp.array1d(dtype=wp.float32),
    weight_over_B: float,
    out_cost: wp.array1d(dtype=wp.float32),
):
    b = wp.tid()
    s = per_batch_sum[b]
    out_cost[b] = out_cost[b] + weight_over_B * s * s


@wp.kernel
def _compute_collision_direct_gradient_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    sphere_centers_world: wp.array2d(dtype=wp.vec3),
    local_collision_sphere_radii: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    signed_dists: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec3),
    has_floating_base: wp.bool,
    margin: float,
    use_sqrt: wp.bool,
    eps: float,
    penalty_mode: wp.int32,
    two_weight_over_B: float,
    per_batch_sum: wp.array1d(dtype=wp.float32),
    num_frames: int,
    single_tangent_dim: int,
    skip_endpoints: int,
    col_offset: int,
    out_gradient: wp.array2d(dtype=wp.float32),
):
    b, t, s, col = wp.tid()  # type: ignore[misc]
    if skip_endpoints != 0:
        if t == 0 or t == num_frames - 1:
            return

    sphere_global_idx = sphere_indices[s]
    frame_global_idx = b * num_frames + t
    radius = local_collision_sphere_radii[sphere_global_idx]
    sd = signed_dists[frame_global_idx, sphere_global_idx]
    dres_dsd = collision_penalty_func(sd - radius, margin, penalty_mode, use_sqrt, eps)[1]
    if dres_dsd == wp.float32(0.0):
        return

    center = sphere_centers_world[frame_global_idx, sphere_global_idx]
    normal = normals[frame_global_idx, sphere_global_idx]
    point_column = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        frame_global_idx,
        collision_spheres_link_indices[sphere_global_idx],
        col,
        has_floating_base,
        center,
        -1,
        wp.vec3(0.0),
    )

    sum_b = per_batch_sum[b]
    grad_contrib = two_weight_over_B * sum_b * dres_dsd * wp.dot(normal, point_column)

    grad_col = col_offset + t * single_tangent_dim + col
    wp.atomic_add(out_gradient, b, grad_col, grad_contrib)


# --- term -------------------------------------------------------------------
class SceneCollisionCost(RobotCost, FusedCost, GradientCost):
    """Penalize robot collision spheres that approach scene geometry."""

    precompute_collision_geometry = "sphere"

    def __init__(
        self,
        robot: Optional[Robot] = None,
        scene: Optional[Union[WarpScene, Context]] = None,
        scene_indices: Optional[Union[wp.array, Context]] = None,
        use_link_bounding_sphere_filter: bool = False,
        weight: Union[float, Sequence[float]] = 1.0,
        margin: Optional[float] = 0.02,
        sphere_indices: Optional[Union[Sequence[int], Context]] = None,
        residual_mode: Literal["abs", "sqrt_abs"] = "abs",
        residual_eps: float = 1e-6,
        penalty: Literal["smooth", "plain", "surface_distance"] = "smooth",
        skip_trajectory_endpoints: bool = True,  # preserve pinned trajectory endpoints
        movable_only: bool = False,  # without `sphere_indices`: only the spheres off the base link, which never moves
        name: str = "",
    ):
        self.name = name
        self.robot = robot
        self.scene = scene
        self.scene_indices = scene_indices
        self.use_link_bounding_sphere_filter = use_link_bounding_sphere_filter
        self.weight = weight
        self.margin = margin
        self.sphere_indices = sphere_indices
        self.residual_mode = residual_mode
        self.residual_eps = residual_eps
        self.penalty = penalty
        self.skip_trajectory_endpoints = skip_trajectory_endpoints
        self.movable_only = movable_only

        self._device: Optional[wp_device_type] = None
        self._sphere_indices_np: Optional[np.ndarray] = None
        self._residual_weight_np: Optional[np.ndarray] = None
        self._sphere_indices_wp: Optional[wp.array] = None
        self._sphere_mask_np: Optional[np.ndarray] = None  # 1 for spheres this term reads; None when it reads all
        self._sphere_mask_wp: Optional[wp.array] = None
        self._residual_weight_wp: Optional[wp.array] = None
        self._scene_indices_wp: Optional[wp.array] = None
        self._sphere_scene_per_point_wp: Optional[wp.array] = None
        self._scene_input_batch_size = 0
        self._link_scene_per_point_wp: Optional[wp.array] = None
        self._raw_signed_dists: Optional[wp.array] = None
        self._raw_normals: Optional[wp.array] = None
        self._raw_closest_points: Optional[wp.array] = None
        self._link_signed_dists: Optional[wp.array] = None
        self._sphere_skip_mask_flat: Optional[wp.array] = None
        self._num_spheres = 0
        self._cached_batch_size = 0
        # direct GD/L-BFGS cost and gradient buffers
        self._direct_signed_dists: Optional[wp.array] = None
        self._direct_normals: Optional[wp.array] = None
        self._direct_closest_points: Optional[wp.array] = None
        self._direct_scene_per_point_wp: Optional[wp.array] = None
        self._direct_link_scene_per_point_wp: Optional[wp.array] = None
        self._direct_per_batch_sum: Optional[wp.array] = None
        self._direct_dummy_T_world_base: Optional[wp.array] = None
        self._cached_direct_shape: Tuple[int, int] = (0, 0)
        self._jtr_residual_bufs: Dict[int, wp.array] = {}
        self._direct_link_signed_dists: Optional[wp.array] = None
        self._direct_skip_mask_flat: Optional[wp.array] = None

        if self.penalty not in {"smooth", "plain", "surface_distance"}:
            raise ValueError(f"Unsupported penalty: {self.penalty}")
        if self.robot is None or not self.active:
            return  # config-time stub, or nothing to check
        if not self.robot.spec.has_collision_spheres:
            raise RuntimeError("Robot has no collision spheres. Load with load_collision_spheres=True.")
        if self.scene_indices is not None and (self.scene_indices.dtype != wp.int32 or self.scene_indices.ndim != 1):
            raise TypeError("scene_indices must be a 1D wp.int32 array.")
        num_spheres = int(self.robot.spec.local_collision_sphere_centers.shape[0])
        self._num_spheres = num_spheres
        if self.sphere_indices is None and self.movable_only:
            self.sphere_indices = np.flatnonzero(self.robot.spec.collision_spheres_link_indices > 0)
        if self.sphere_indices is None:
            sphere_indices_np = np.arange(num_spheres, dtype=np.int32)
        else:
            sphere_indices_np = np.asarray(self.sphere_indices, dtype=np.int32)
            if sphere_indices_np.ndim != 1:
                raise ValueError("sphere_indices must be 1D.")
            if np.any(sphere_indices_np < 0) or np.any(sphere_indices_np >= num_spheres):
                raise ValueError("sphere_indices contains out-of-range indices.")
        self._sphere_indices_np = sphere_indices_np
        if len(np.unique(sphere_indices_np)) < num_spheres:  # a subset queries only its own spheres
            self._sphere_mask_np = np.zeros(num_spheres, dtype=np.int32)
            self._sphere_mask_np[sphere_indices_np] = 1
        residual_weight = np.ones((sphere_indices_np.shape[0],), dtype=np.float32)
        if isinstance(self.weight, (float, int)):
            residual_weight[:] = float(self.weight)
        else:
            weight_arr = np.asarray(self.weight, dtype=np.float32)
            if weight_arr.shape != (sphere_indices_np.shape[0],):
                raise ValueError(f"Expected weight shape ({sphere_indices_np.shape[0]},), got {weight_arr.shape}.")
            residual_weight[:] = weight_arr
        self._residual_weight_np = residual_weight

    @property
    def active(self) -> bool:
        """Whether the term adds cost: nonzero weight and a scene with geometry, or a helper's scene to come."""
        scene = self.scene
        return bool(np.any(self.weight)) and scene is not None and (isinstance(scene, Context) or bool(scene.key))

    def set_robot(self, robot: Robot):
        """Build a config-time stub, with fresh query buffers."""
        SceneCollisionCost.__init__(
            self,
            robot,
            self.scene,
            self.scene_indices,
            self.use_link_bounding_sphere_filter,
            self.weight,
            self.margin,
            self.sphere_indices,
            self.residual_mode,
            self.residual_eps,
            self.penalty,
            self.skip_trajectory_endpoints,
            self.movable_only,
            self.name,
        )

    @property
    def _penalty_mode(self) -> int:
        if self.penalty == "plain":
            return PENALTY_PLAIN
        if self.penalty == "surface_distance":
            return PENALTY_SURFACE_DISTANCE
        return PENALTY_SMOOTH

    margin = Packed(0.0, static=True)  # (distance below which a sphere adds cost; None: unfused)
    residual_eps = Packed(0.0)  # (the square-root residual's offset)

    residual_mode = Packed("abs", static=True)
    penalty = Packed("smooth", static=True)
    scene = Packed(None, revised=True)  # (its geometry: another scene, or an added obstacle, bumps its version)

    def set_scene_indices(self, scene_indices: wp.array):
        """Copy a per-query device scene mapping into stable query buffers."""
        if scene_indices.dtype != wp.int32 or scene_indices.ndim != 1:
            raise TypeError("scene_indices must be a 1D wp.int32 array.")
        batch_size = self._cached_batch_size or self._cached_direct_shape[0]
        if batch_size != 0 and (scene_indices.shape[0] == 0 or batch_size % scene_indices.shape[0]):
            raise ValueError(
                "scene_indices must have shape (batch_size,) or divide it (one scene per candidate group)."
            )
        if self._device is None and scene_indices is not self.scene_indices:
            self._bumps += 1  # (its fused args hold `scene_indices` itself)
        self.scene_indices = scene_indices
        if self._device is not None:
            if scene_indices.device != wp.get_device(self._device):
                raise ValueError(f"scene_indices must be on {wp.get_device(self._device)}, got {scene_indices.device}.")
            if self._scene_indices_wp is None:
                self._scene_indices_wp = wp.empty(self._cached_batch_size, dtype=wp.int32, device=self._device)
                self._sphere_scene_per_point_wp = wp.empty(
                    self._cached_batch_size * self._num_spheres, dtype=wp.int32, device=self._device
                )
                if self.use_link_bounding_sphere_filter:
                    self._link_scene_per_point_wp = wp.empty(
                        self._cached_batch_size * self.robot.spec.num_links, dtype=wp.int32, device=self._device
                    )
                self._cached_direct_shape = (0, 0)
                self._bumps += 1
            if scene_indices.shape[0] != self._scene_input_batch_size:
                self._bumps += 1  # (its fused args hold a prefix that long)
            self._scene_input_batch_size = scene_indices.shape[0]
            wp.copy(self._scene_indices_wp[: self._scene_input_batch_size], scene_indices)

    @property
    def residual_dim(self) -> int:
        if self.sphere_indices is None:
            return self._num_spheres
        return len(self.sphere_indices)

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items: its spheres (rounds of `width`)."""
        try:
            spec = state.spec  # (a robot state, or a wrapper forwarding to one)
        except AttributeError:
            return 0
        if self.robot is None or self.robot.spec is not spec:
            return 0
        return -(-len(spec.collision_sphere_radii) // width) if isinstance(self.scene, WarpScene) else 0

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """Its kept rows' staging (`item_rows`)."""
        n = 0 if self._sphere_indices_np is None else len(self._sphere_indices_np)
        return layout.item_rows_memory(n)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Its spheres (each one's joint, center there, weight, link), the robot's live radii, scenes, margin, scene."""
        spec = state.spec
        if self.robot is None or self.robot.spec is not spec or not isinstance(self.scene, WarpScene):
            return None
        idx = self._sphere_indices_np
        if self.margin is None or idx is None or not self.scene.key:  # (inactive, e.g. a scene without geometry)
            return None
        if len(idx) == 0:  # no spheres (`movable_only` on a robot with only base spheres): no rows
            return ()
        if len(np.unique(idx)) != len(idx) or (
            self.penalty == "surface_distance" and self.use_link_bounding_sphere_filter
        ):
            return None
        # each sphere's joint (its thread, -1 the base) and its center on that joint's frame
        joint = spec.link_parent_actuated_joint_indices
        offset = spec.link_parent_actuated_joint_transforms_matrix
        sph_link = np.asarray(spec.collision_spheres_link_indices)
        M = offset[sph_link]
        centers = np.einsum("nij,nj->ni", M[:, :3, :3], np.asarray(spec.local_collision_sphere_centers)) + M[:, :3, 3]
        idx = np.asarray(idx)  # the term's spheres
        device = state.device
        args = _SceneArgs()
        args.sph_id = wp.array(np.c_[joint[sph_link[idx]], idx].astype(np.int32), dtype=wp.vec2i, device=device)
        weight = np.asarray(self._residual_weight_np, np.float32)[:, None]
        args.sph = wp.array(np.c_[centers[idx], weight].astype(np.float32), dtype=wp.vec4, device=device)
        # the radii the unfused kernels read: a planner's attached objects and waypoint masks (-1e9: off) write them
        args.rad = spec.get_tensors(str(device)).collision_sphere_radii
        args.scene = wp.zeros(1, dtype=wp.int32, device=device)  # no scene indices: scene 0
        if self._device is not None and self._scene_indices_wp is not None:  # the term ran unfused: its copy
            args.scene = self._scene_indices_wp[: self._scene_input_batch_size]
        elif isinstance(self.scene_indices, wp.array):
            n = self.scene_indices.shape[0]
            if n == 0 or state.batch_size % n or self.scene_indices.device != wp.get_device(device):
                raise ValueError("scene_indices must be on its device with shape (batch_size,) or divide it.")
            args.scene = self.scene_indices
        args.margin, args.eps, args.d = float(self.margin), float(self.residual_eps), self.scene.data
        args.sph_link = wp.array(sph_link[idx].astype(np.int32), dtype=wp.int32, device=device)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The robot's spheres, the scene's groups, the sqrt mode, the penalty and the term's spheres."""
        penalty = {"plain": 1, "surface_distance": 2}.get(self.penalty, 0)
        spheres, sqrt = len(state.spec.collision_sphere_radii), self.residual_mode == "sqrt_abs"
        return spheres, self.scene.key, sqrt, penalty, len(self._sphere_indices_np)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """A row a sphere within the margin: its penetration, its derivative the nearest geom's normal at the sphere."""
        _, GEO, SNSQ, SNPEN, n = static
        closest, P = scene_closest_func(GEO), layout.Points

        def setup(p: Any, k: Any) -> int:  # the problem's scene
            return p.scene[k.problem // wp.max(1, k.num_problems // p.scene.shape[0])]

        def scan(p: Any, k: Any, scene: int, i: int, v: Any):  # sphere i: its center, nearest geom, residual, slope
            ids = p.sph_id[i]
            T = joint_pose(k, ids[0])
            c4 = p.sph[i]
            r = p.rad[ids[1]]
            c = se3_apply_func(T, wp.vec3(c4[0], c4[1], c4[2]))
            dist = float(wp.static(MAX_DIST))
            if wp.static(SNPEN != 2):  # past the margin a zero row: search only within it (an off sphere: nowhere)
                dist = wp.max(r + p.margin + 1.0e-6, 0.0)
            h = closest(p.d, c, dist, scene, True, False)  # the nearest geom's
            sd = h.dist - r
            spen = collision_penalty_func(sd, p.margin, wp.static(SNPEN), False, 0.0)
            ws = c4[3]
            res = ws * spen[0]
            scale = ws * spen[1]
            if wp.static(SNSQ):
                res = ws * wp.sqrt(spen[0] + p.eps)
                scale = wp.where(spen[0] > 0.0, scale * 0.5 / wp.sqrt(spen[0] + p.eps), scale)
            g = h.normal * wp.where(sd <= p.margin or wp.static(SNPEN == 2), scale, 0.0)
            on = res != 0.0 or wp.length_sq(g) != 0.0  # (else no row)
            return on, wp.vec4(c[0], c[1], c[2], res), wp.vec4(g[0], g[1], g[2], 0.0)

        def row(p: Any, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any):  # its residual, derivative along the normal
            d = link_points_done(k, link_points(k, P(), p.sph_link[i], 1.0, wp.vec3(a[0], a[1], a[2])))
            return a[3], wp.transpose(d) * wp.vec3(b[0], b[1], b[2])

        return layout.item_rows(setup, scan, row, n, _SceneArgs, static)

    def _ensure_allocation(self, var: RobotState) -> None:
        """Allocate once at the first batch seen; smaller batches run as a prefix, larger ones raise."""
        if self._device is None:
            self._init_buffers(var.batch_size, var.q.device)
        elif var.batch_size > self._cached_batch_size:
            raise ValueError(
                f"batch size {var.batch_size} exceeds the {self._cached_batch_size} this term was built for"
            )

    def _init_buffers(self, batch_size: int, device: wp_device_type):
        self._device = device
        self._cached_batch_size = batch_size
        n_sph, n_link = self._num_spheres, self.robot.spec.num_links

        self._scene_indices_wp = wp.zeros(batch_size, dtype=wp.int32, device=device)
        self._scene_input_batch_size = batch_size
        if self.scene_indices is not None:  # the caller's buffer, read directly
            n = self.scene_indices.shape[0]
            if n == 0 or batch_size % n:
                raise ValueError(
                    "scene_indices must have shape (batch_size,) or divide it (one scene per candidate group)."
                )
            if self.scene_indices.device != wp.get_device(device):
                raise ValueError(f"scene_indices must be on {wp.get_device(device)}, got {self.scene_indices.device}.")
            self._scene_input_batch_size = n
            self._scene_indices_wp = self.scene_indices
        self._sphere_scene_per_point_wp = wp.empty(batch_size * n_sph, dtype=wp.int32, device=device)
        self._bumps += 1  # (a new scene mapping: its fused args hold the old)

        self._sphere_indices_wp = wp.from_numpy(self._sphere_indices_np, dtype=wp.int32, device=device)
        self._residual_weight_wp = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        self._raw_signed_dists = wp.empty((batch_size, n_sph), dtype=wp.float32, device=device)
        self._raw_normals = wp.empty((batch_size, n_sph), dtype=wp.vec3, device=device)
        self._raw_closest_points = wp.empty((batch_size, n_sph), dtype=wp.vec3, device=device)
        mask = self._sphere_mask_np if self._sphere_mask_np is not None else np.ones(n_sph, dtype=np.int32)
        self._sphere_mask_wp = wp.from_numpy(mask, dtype=wp.int32, device=device)
        if self._sphere_mask_np is not None:  # static unless the link filter rewrites it per query
            self._sphere_skip_mask_flat = wp.from_numpy(np.tile(mask, batch_size), dtype=wp.int32, device=device)
        if self.use_link_bounding_sphere_filter:
            self._link_signed_dists = wp.empty((batch_size, n_link), dtype=wp.float32, device=device)
            self._sphere_skip_mask_flat = wp.empty((batch_size * n_sph,), dtype=wp.int32, device=device)
            self._link_scene_per_point_wp = wp.empty(batch_size * n_link, dtype=wp.int32, device=device)

    def _run_query(self, var: RobotState):
        spec_t = var.spec_tensors
        b, n_sph = var.batch_size, self._num_spheres
        candidates = max(
            1, b // self._scene_input_batch_size
        )  # elements per scene index: inputs broadcast over the candidates
        sphere_skip_mask: Optional[wp.array] = None
        if self._sphere_mask_np is not None:
            sphere_skip_mask = cast(wp.array, cast(wp.array, self._sphere_skip_mask_flat)[: b * n_sph])
        # buffers hold the capacity batch; a narrower live batch queries a prefix
        sphere_scene = cast(wp.array, self._sphere_scene_per_point_wp)[: b * n_sph]
        wp.launch(
            _expand_scene_indices_kernel,
            dim=b * n_sph,
            inputs=[self._scene_indices_wp, candidates * n_sph],
            outputs=[sphere_scene],
            device=self._device,
            record_tape=False,
        )

        if self.use_link_bounding_sphere_filter:
            n_link = self.robot.spec.num_links
            link_scene = cast(wp.array, self._link_scene_per_point_wp)[: b * n_link]
            wp.launch(
                _expand_scene_indices_kernel,
                dim=b * n_link,
                inputs=[self._scene_indices_wp, candidates * n_link],
                outputs=[link_scene],
                device=self._device,
                record_tape=False,
            )
            self.scene.query_sdf(
                var.link_bounding_sphere_centers_world,
                scene_indices=link_scene,
                out_signed_dists=cast(wp.array, self._link_signed_dists)[:b],
                distance_only=True,
            )
            wp.launch(
                kernel=_compute_sphere_skip_mask_kernel,
                dim=(b, n_sph),
                inputs=[
                    self._link_signed_dists,
                    spec_t.link_bounding_sphere_radii,
                    spec_t.collision_spheres_link_indices,
                    self._sphere_mask_wp,
                    self.margin,
                ],
                outputs=[self._sphere_skip_mask_flat],
                device=self._device,
                record_tape=False,
            )
            sphere_skip_mask = cast(wp.array, cast(wp.array, self._sphere_skip_mask_flat)[: b * n_sph])

        self.scene.query_sdf(
            var.collision_sphere_centers_world,
            scene_indices=sphere_scene,
            out_signed_dists=cast(wp.array, self._raw_signed_dists)[:b],
            out_normals=cast(wp.array, self._raw_normals)[:b],
            out_closest_points=cast(wp.array, self._raw_closest_points)[:b],
            query_mask=sphere_skip_mask,
        )

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        if var.is_trajectory:
            raise NotImplementedError("SceneCollisionCost does not support trajectory states yet.")
        self._ensure_allocation(var)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(var)

        if out_residual is None:
            out_residual = wp.empty((var.batch_size, self.residual_dim), dtype=wp.float32, device=self._device)
            row_offset = 0

        # Rebuild distance from closest points for gradients; scene queries have no adjoint and stay off tape.
        self._run_query(var)

        wp.launch(
            kernel=sphere_collision_residual_apply_kernel,
            dim=(var.batch_size, self.residual_dim),
            inputs=[
                self._raw_signed_dists,
                var.collision_sphere_centers_world,
                self._raw_closest_points,
                self._sphere_indices_wp,
                var.spec_tensors.collision_sphere_radii,
                var.collision_sphere_centers_world.requires_grad,  # a gradient probe wants the rebuilt distance
                self._residual_weight_wp,
                self.margin,
                self.residual_mode == "sqrt_abs",
                self.residual_eps,
                self._penalty_mode,
                row_offset,
            ],
            outputs=[out_residual],
            device=self._device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        var = var_values.get(self.var_key)
        assert var_values.tangent_offset(self.var_key) == 0
        if var.is_trajectory:
            raise NotImplementedError("SceneCollisionCost does not support trajectory states yet.")
        self._ensure_allocation(var)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(var)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)

        total_dofs = var.tangent_dim
        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (var.batch_size, self.residual_dim, total_dofs), dtype=wp.float32, device=self._device
            )
            row_offset = 0

        spec_t = var.spec_tensors
        wp.launch(
            kernel=_sphere_collision_jacobian_kernel,
            dim=(var.batch_size, self.residual_dim, total_dofs),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                var.collision_sphere_centers_world,
                self._sphere_indices_wp,
                spec_t.collision_spheres_link_indices,
                self._raw_signed_dists,
                self._raw_normals,
                self._raw_closest_points,
                spec_t.collision_sphere_radii,
                spec_t.link_ancestor_joints_mask,
                spec_t.column_joint_starts,
                spec_t.column_joint_indices,
                spec_t.column_joint_weights,
                var.has_floating_base,
                self._residual_weight_wp,
                self.margin,
                self.residual_mode == "sqrt_abs",
                self.residual_eps,
                self._penalty_mode,
                row_offset,
            ],
            outputs=[out_jacobian],
            device=self._device,
        )
        return out_jacobian

    # --- analytical cost and gradient ---
    def _init_direct_buffers(self, batch_size: int, num_frames: int, device: wp_device_type):
        BT = batch_size * num_frames
        self._device = device
        if self._sphere_indices_wp is None:
            self._sphere_indices_wp = wp.from_numpy(self._sphere_indices_np, dtype=wp.int32, device=device)
        if self._residual_weight_wp is None:
            self._residual_weight_wp = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        mask = self._sphere_mask_np if self._sphere_mask_np is not None else np.ones(self._num_spheres, dtype=np.int32)
        if self._sphere_mask_wp is None:
            self._sphere_mask_wp = wp.from_numpy(mask, dtype=wp.int32, device=device)
        self._direct_skip_mask_flat = None
        if self._sphere_mask_np is not None:  # static unless the link filter rewrites it per query
            self._direct_skip_mask_flat = wp.from_numpy(np.tile(mask, BT), dtype=wp.int32, device=device)
        self._direct_signed_dists = wp.empty((BT, self._num_spheres), dtype=wp.float32, device=device)
        self._direct_normals = wp.empty((BT, self._num_spheres), dtype=wp.vec3, device=device)
        self._direct_closest_points = wp.empty((BT, self._num_spheres), dtype=wp.vec3, device=device)
        self._direct_per_batch_sum = wp.zeros((batch_size,), dtype=wp.float32, device=device)
        if self.scene_indices is not None:  # the caller's buffer, read directly
            if self.scene_indices.shape[0] == 0 or batch_size % self.scene_indices.shape[0]:
                raise ValueError(
                    "scene_indices must have shape (batch_size,) or divide it (one scene per candidate group)."
                )
            if self.scene_indices.device != wp.get_device(device):
                raise ValueError(f"scene_indices must be on {wp.get_device(device)}, got {self.scene_indices.device}.")
            if self._scene_indices_wp is not self.scene_indices:
                self._scene_indices_wp, self._bumps = self.scene_indices, self._bumps + 1
                self._scene_input_batch_size = self.scene_indices.shape[0]
        elif self._scene_indices_wp is None or self._scene_indices_wp.shape != (batch_size,):
            self._scene_indices_wp = wp.zeros(batch_size, dtype=wp.int32, device=device)
            self._scene_input_batch_size, self._bumps = batch_size, self._bumps + 1
        self._direct_scene_per_point_wp = wp.empty(BT * self._num_spheres, dtype=wp.int32, device=device)
        self._direct_dummy_T_world_base = wp.empty((1,), dtype=wp_vec7, device=device)
        self._cached_direct_shape = (batch_size, num_frames)
        if self.use_link_bounding_sphere_filter:
            n_link = self.robot.spec.num_links
            self._direct_link_signed_dists = wp.empty((BT, n_link), dtype=wp.float32, device=device)
            self._direct_skip_mask_flat = wp.empty((BT * self._num_spheres,), dtype=wp.int32, device=device)
            self._direct_link_scene_per_point_wp = wp.empty(BT * n_link, dtype=wp.int32, device=device)

    def _ensure_direct_state(self, var: RobotState) -> Tuple[int, int]:
        B, T = (var.batch_size, var.shape[1]) if var.is_trajectory else (var.batch_size, 1)
        if self._cached_direct_shape != (B, T):
            self._init_direct_buffers(B, T, var.q.device)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(var)
        return B, T

    def _query_direct_sdf(self, var: RobotState, B: int, T: int):
        BT, per_scene = B * T, T * (B // self._scene_indices_wp.shape[0])  # a scene index covers a candidate group
        wp.launch(
            _expand_scene_indices_kernel,
            dim=BT * self._num_spheres,
            inputs=[self._scene_indices_wp, per_scene * self._num_spheres],
            outputs=[self._direct_scene_per_point_wp],
            device=self._device,
        )
        extra_kwargs: dict = {}
        if self._sphere_mask_np is not None:
            extra_kwargs["query_mask"] = self._direct_skip_mask_flat
        if self.use_link_bounding_sphere_filter:
            spec_t = var.spec_tensors
            n_link = self.robot.spec.num_links
            wp.launch(
                _expand_scene_indices_kernel,
                dim=BT * n_link,
                inputs=[self._scene_indices_wp, per_scene * n_link],
                outputs=[self._direct_link_scene_per_point_wp],
                device=self._device,
            )
            self.scene.query_sdf(
                var.link_bounding_sphere_centers_world,
                scene_indices=self._direct_link_scene_per_point_wp,
                out_signed_dists=self._direct_link_signed_dists,
                distance_only=True,
            )
            wp.launch(
                kernel=_compute_sphere_skip_mask_kernel,
                dim=(BT, self._num_spheres),
                inputs=[
                    self._direct_link_signed_dists,
                    spec_t.link_bounding_sphere_radii,
                    spec_t.collision_spheres_link_indices,
                    self._sphere_mask_wp,
                    self.margin,
                ],
                outputs=[self._direct_skip_mask_flat],
                device=self._device,
            )
            extra_kwargs["query_mask"] = self._direct_skip_mask_flat
        self.scene.query_sdf(
            var.collision_sphere_centers_world,
            out_signed_dists=self._direct_signed_dists,
            out_normals=self._direct_normals,
            out_closest_points=self._direct_closest_points,
            scene_indices=self._direct_scene_per_point_wp,
            **extra_kwargs,
        )

    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
        cost_form: Literal["squared_sum", "sum_squared"] = "squared_sum",
    ):
        """Compute the collision cost and an optional direct gradient from scene SDF queries at the selected spheres."""
        col_offset = var_values.tangent_offset(self.var_key)
        var = var_values.get(self.var_key)
        if out_gradient is None:
            # --- cost-only step ---
            B, T = self._ensure_direct_state(var)
            self._query_direct_sdf(var, B, T)
            spec_t = var.spec_tensors
            pen_weight = float(self._residual_weight_np[0]) if self._residual_weight_np is not None else 1.0
            weight_over_B = pen_weight / float(B)
            self._direct_per_batch_sum.zero_()
            wp.launch(
                kernel=_compute_collision_direct_per_batch_sum_kernel,
                dim=(B, T, self.residual_dim),
                inputs=[
                    self._direct_signed_dists,
                    spec_t.collision_sphere_radii,
                    self._sphere_indices_wp,
                    float(self.margin),
                    self.residual_mode == "sqrt_abs",
                    self.residual_eps,
                    self._penalty_mode,
                    int(T),
                    self._direct_per_batch_sum,
                ],
                device=self._device,
            )
            wp.launch(
                kernel=_accumulate_collision_direct_cost_kernel,
                dim=B,
                inputs=[self._direct_per_batch_sum, float(weight_over_B), out_cost],
                device=self._device,
            )
            return
        if cost_form == "sum_squared":
            self._compute_weighted_cost_and_gradient_jtr(
                var_values, out_cost=out_cost, out_gradient=out_gradient, col_offset=col_offset
            )
            return
        B, T = self._ensure_direct_state(var)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        self._query_direct_sdf(var, B, T)
        spec_t = var.spec_tensors
        pen_weight = float(self._residual_weight_np[0]) if self._residual_weight_np is not None else 1.0
        weight_over_B = pen_weight / float(B)
        self._direct_per_batch_sum.zero_()
        wp.launch(
            kernel=_compute_collision_direct_per_batch_sum_kernel,
            dim=(B, T, self.residual_dim),
            inputs=[
                self._direct_signed_dists,
                spec_t.collision_sphere_radii,
                self._sphere_indices_wp,
                float(self.margin),
                self.residual_mode == "sqrt_abs",
                self.residual_eps,
                self._penalty_mode,
                int(T),
                self._direct_per_batch_sum,
            ],
            device=self._device,
        )
        wp.launch(
            kernel=_accumulate_collision_direct_cost_kernel,
            dim=B,
            inputs=[self._direct_per_batch_sum, float(weight_over_B), out_cost],
            device=self._device,
        )
        single_tangent_dim = var.tangent_dim // T
        BT = B * T
        T_world_base_arg = var.T_world_base.reshape((BT,)) if var.has_floating_base else self._direct_dummy_T_world_base
        skip_endpoints = 1 if (var.is_trajectory and self.skip_trajectory_endpoints and T > 2) else 0
        wp.launch(
            kernel=_compute_collision_direct_gradient_kernel,
            dim=(B, T, self.residual_dim, single_tangent_dim),
            inputs=[
                var.S_world.reshape((BT, 6, var.spec.num_joints)),
                T_world_base_arg,
                var.collision_sphere_centers_world.reshape((BT, self._num_spheres)),
                spec_t.collision_sphere_radii,
                self._sphere_indices_wp,
                spec_t.collision_spheres_link_indices,
                spec_t.link_ancestor_joints_mask,
                spec_t.column_joint_starts,
                spec_t.column_joint_indices,
                spec_t.column_joint_weights,
                self._direct_signed_dists,
                self._direct_normals,
                var.has_floating_base,
                float(self.margin),
                self.residual_mode == "sqrt_abs",
                self.residual_eps,
                self._penalty_mode,
                float(2.0 * weight_over_B),
                self._direct_per_batch_sum,
                int(T),
                int(single_tangent_dim),
                int(skip_endpoints),
                int(col_offset),
            ],
            outputs=[out_gradient],
            device=self._device,
        )

    def _compute_weighted_cost_and_gradient_jtr(
        self,
        var_values: VarValues,
        out_cost: wp.array,
        out_gradient: wp.array,
        col_offset: int = 0,
    ):
        """Compute the per-pose Gauss-Newton cost and `Jᵀr`."""
        var = var_values.get(self.var_key)
        if var.is_trajectory:
            raise NotImplementedError("cost_form='sum_squared' requires per-pose state.")
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        # one buffer per batch size, so alternating solver widths never reallocate inside a graph capture
        if var.batch_size not in self._jtr_residual_bufs:
            self._jtr_residual_bufs[var.batch_size] = wp.empty(
                (var.batch_size, self.residual_dim), dtype=wp.float32, device=var.q.device
            )
        residual = self._jtr_residual_bufs[var.batch_size]
        self.compute_weighted_residual(var_values, out_residual=residual)
        spec_t = var.spec_tensors
        wp.launch(
            kernel=_compute_collision_jtr_cost_and_gradient_kernel,
            dim=(var.batch_size, self.residual_dim, var.tangent_dim),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                var.collision_sphere_centers_world,
                spec_t.collision_sphere_radii,
                self._sphere_indices_wp,
                spec_t.collision_spheres_link_indices,
                spec_t.link_ancestor_joints_mask,
                spec_t.column_joint_starts,
                spec_t.column_joint_indices,
                spec_t.column_joint_weights,
                self._raw_signed_dists,
                self._raw_normals,
                var.has_floating_base,
                self._residual_weight_wp,
                residual,
                self.margin,
                self.residual_mode == "sqrt_abs",
                self.residual_eps,
                self._penalty_mode,
                col_offset,
            ],
            outputs=[out_cost, out_gradient],
            device=self._device,
        )


__all__ = ["SceneCollisionCost"]


@wp.struct
class _SceneArgs:
    sph_id: wp.array1d(dtype=wp.vec2i)  # each sphere's joint (its thread) and index among the robot's
    sph: wp.array1d(dtype=wp.vec4)  # each sphere's center on that joint's frame, and weight
    rad: wp.array1d(dtype=wp.float32)  # the robot's sphere radii, live
    scene: wp.array1d(dtype=wp.int32)
    margin: float
    eps: float
    d: SceneData
    sph_link: wp.array1d(dtype=wp.int32)  # each sphere's link
