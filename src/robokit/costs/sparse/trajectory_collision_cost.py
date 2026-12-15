# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportCallIssue=false
# pyright: reportUndefinedVariable=false
# pyright: reportOptionalSubscript=false
"""Sparse trajectory extension of `SceneCollisionCost` with optional swept sampling."""

import zlib
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.scene_collision_cost import (
    PENALTY_PLAIN,
    PENALTY_SMOOTH_ROOT,
    PENALTY_SURFACE_DISTANCE,
    collision_penalty_func,
)
from robokit.costs.robot_cost import RobotCost
from robokit.geom.sdf_kernels import (
    BOX,
    MESH,
    SceneData,
    SdfHit,
    aabb_distance_func,
    box_sdf_func,
    closest_point_normal_func,
    closest_rows_func,
    scene_closest_func,
    sphere_distance_func,
)
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import (
    Context,
    GradientCost,
    Packed,
    SparseCost,
    SparsityPattern,
    _sparse_cost_deterministic_kernel,
    _sparse_gradient_csc_kernel,
    sparse_cost_and_gradient,
)
from robokit.robo.fused import joint_pose, link_points, link_points_done
from robokit.robo.robot_kernels import point_jacobian_column_func
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import (
    group_sum,
    row_sum32,
    warp_shuffle,
    wp_device_type,
    wp_vec6,
    wp_vec7,
)
from robokit.xform.warp.rotation_conversions import quaternion_apply_func


if TYPE_CHECKING:
    from robokit.geom import WarpScene
    from robokit.opt.var_values import VarValues
    from robokit.robo import Robot, RobotState


# --- device code ------------------------------------------------------------
@wp.func
def _transform_point_se3_func(T_world_link: wp_vec7, local_point: wp.vec3) -> wp.vec3:
    pos = wp.vec3(T_world_link[0], T_world_link[1], T_world_link[2])
    quat = wp.quat(T_world_link[4], T_world_link[5], T_world_link[6], T_world_link[3])
    return pos + wp.quat_rotate(quat, local_point)


@wp.func
def _frame_sphere_weight_func(
    frame_sphere_mask: wp.array3d(dtype=wp.bool),
    batch_idx: int,
    frame_idx: int,
    sphere_idx: int,
    solve_batch_size: int,
) -> float:
    mask_batch_idx = batch_idx // (solve_batch_size // frame_sphere_mask.shape[0])
    mask_sphere_idx = wp.min(sphere_idx, frame_sphere_mask.shape[2] - 1)
    return float(frame_sphere_mask[mask_batch_idx, frame_idx, mask_sphere_idx])


@wp.func
def _scene_index_func(
    scene_indices: wp.array2d(dtype=wp.int32),  # (scenes, frames) or (scenes, 1); empty: one scene
    solve_batch_size: int,
    batch_idx: int,
    frame_idx: int,
) -> int:
    scenes = scene_indices.shape[0]
    if scenes == 0:
        return 0
    source_batch_idx = batch_idx // wp.max(1, solve_batch_size // scenes)  # a batch narrower than the scenes
    return scene_indices[source_batch_idx, wp.where(scene_indices.shape[1] > 1, frame_idx, 0)]


@wp.func
def _margin_func(
    goal_distance: wp.array1d(dtype=wp.float32),
    goal_radius: float,
    sphere_margin: wp.array1d(dtype=wp.float32),
    batch_idx: int,
    batch_size: int,
    sphere_local_idx: int,
) -> float:
    # the sphere's own margin, tapered inside `goal_radius` of each query's joint goal
    margin = sphere_margin[sphere_local_idx]
    if goal_radius > 0.0:
        distance = goal_distance[batch_idx // wp.max(1, batch_size // goal_distance.shape[0])]
        margin = margin * wp.min(distance / wp.max(goal_radius, 1.0e-8), 1.0)
    return margin


@wp.kernel
def zero_collision_rows_kernel(
    offset: int,
    values: wp.array2d(dtype=wp.float32),
):
    batch_idx, column_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    values[batch_idx, offset + column_idx] = 0.0


@lru_cache(maxsize=None)
def _build_query_kernels(groups: tuple, sweep_steps: int):
    """Build the residual and Jacobian-cache kernels of a scene's static groups; the sweep compiles in, unrolled."""
    scene_closest = scene_closest_func(groups)

    def residual_kernel(
        T_world_link: wp.array3d(dtype=wp_vec7),
        local_collision_sphere_centers: wp.array1d(dtype=wp.vec3),
        collision_sphere_radii: wp.array1d(dtype=wp.float32),
        collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
        sphere_indices: wp.array1d(dtype=wp.int32),
        d: SceneData,
        scene_indices: wp.array2d(dtype=wp.int32),  # (scenes, frames) or (scenes, 1); empty: one scene
        goal_distance: wp.array1d(dtype=wp.float32),
        goal_radius: float,
        sphere_margin: wp.array1d(dtype=wp.float32),
        residual_weight: wp.array1d(dtype=wp.float32),
        frame_sphere_mask: wp.array3d(dtype=wp.bool),
        penalty_mode: wp.int32,
        row_offset: int,
        num_spheres: int,
        out_residual: wp.array2d(dtype=wp.float32),
    ):
        batch_idx, frame_idx, sphere_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
        residual_idx = frame_idx * num_spheres + sphere_local_idx
        scale = residual_weight[residual_idx] * _frame_sphere_weight_func(
            frame_sphere_mask, batch_idx, frame_idx, sphere_local_idx, T_world_link.shape[0]
        )
        if scale == 0.0:  # a masked or weightless row skips its scene query
            out_residual[batch_idx, row_offset + residual_idx] = 0.0
            return
        sphere_global_idx = sphere_indices[sphere_local_idx]
        link_idx = collision_spheres_link_indices[sphere_global_idx]
        local_center = local_collision_sphere_centers[sphere_global_idx]
        radius = collision_sphere_radii[sphere_global_idx]
        center = _transform_point_se3_func(T_world_link[batch_idx, frame_idx, link_idx], local_center)
        prev_center = center
        if sweep_steps > 0:
            prev_frame = wp.max(frame_idx - 1, 0)
            prev_center = _transform_point_se3_func(T_world_link[batch_idx, prev_frame, link_idx], local_center)

        si = _scene_index_func(scene_indices, T_world_link.shape[0], batch_idx, frame_idx)
        eta = _margin_func(
            goal_distance, goal_radius, sphere_margin, batch_idx, T_world_link.shape[0], sphere_local_idx
        )
        everywhere = penalty_mode == PENALTY_SURFACE_DISTANCE  # this penalty scores at any distance
        segment, _normal = sphere_distance_func(prev_center, 0.0, center, 0.0)  # the distance the sphere moves
        bound = wp.where(everywhere, 1.0e6, radius + eta + segment)  # the samples lie within the segment
        sample_bound = wp.where(everywhere, 1.0e6, radius + eta)  # a sample beyond its margin scores nothing
        # keep the largest residual over this frame's position, then the samples from the previous frame's
        residual = float(0.0)
        clear = float(0.0)
        for s in range(sweep_steps + 1):
            t = wp.where(s == 0, 1.0, float(s) / float(sweep_steps + 1))
            limit = wp.where(s == 0, bound, sample_bound)
            if s == 0 or (1.0 - t) * segment > clear:  # nor does one within this position's clearance
                hit = scene_closest(d, prev_center + t * (center - prev_center), limit, si, False, False)
                if s == 0:
                    if not everywhere and hit.dist >= bound:
                        break  # a miss: nothing on the segment scores
                    clear = wp.where(everywhere, 0.0, wp.max(hit.dist - radius - eta, 0.0))
                if everywhere or hit.dist < limit:
                    residual = wp.max(
                        residual, collision_penalty_func(hit.dist - radius, eta, penalty_mode, False, 0.0)[0]
                    )
        # This row scores the whole segment into `frame_idx`, so zeroing the last row drops the segment.
        out_residual[batch_idx, row_offset + residual_idx] = scale * residual

    def jacobian_kernel(
        T_world_link: wp.array3d(dtype=wp_vec7),
        local_collision_sphere_centers: wp.array1d(dtype=wp.vec3),
        collision_sphere_radii: wp.array1d(dtype=wp.float32),
        collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
        sphere_indices: wp.array1d(dtype=wp.int32),
        d: SceneData,
        scene_indices: wp.array2d(dtype=wp.int32),  # (scenes, frames) or (scenes, 1); empty: one scene
        num_spheres: int,
        goal_distance: wp.array1d(dtype=wp.float32),
        goal_radius: float,
        sphere_margin: wp.array1d(dtype=wp.float32),
        penalty_mode: int,
        frame_sphere_mask: wp.array3d(dtype=wp.bool),
        cache_world_center: wp.array1d(dtype=wp.vec3),
        cache_signed_dist_normal: wp.array1d(dtype=wp.vec4),
        cache_sweep_fraction: wp.array1d(dtype=wp.float32),
        cache_slope: wp.array1d(dtype=wp.float32),  # the residual's slope in the distance, 0 for none
    ):
        batch_idx, frame_idx, sphere_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
        sphere_global_idx = sphere_indices[sphere_local_idx]
        link_idx = collision_spheres_link_indices[sphere_global_idx]
        local_center = local_collision_sphere_centers[sphere_global_idx]
        world_center = _transform_point_se3_func(T_world_link[batch_idx, frame_idx, link_idx], local_center)
        cache_idx = (batch_idx * T_world_link.shape[1] + frame_idx) * num_spheres + sphere_local_idx
        cache_world_center[cache_idx] = world_center  # a neighbouring frame's sweep may still start here
        mask = _frame_sphere_weight_func(
            frame_sphere_mask, batch_idx, frame_idx, sphere_local_idx, T_world_link.shape[0]
        )
        if mask == 0.0:  # a masked sphere skips its scene query: far from everything, no cost or gradient
            cache_signed_dist_normal[cache_idx] = wp.vec4(1.0e6, 0.0, 0.0, 0.0)
            cache_sweep_fraction[cache_idx] = 1.0
            cache_slope[cache_idx] = 0.0
            return

        si = _scene_index_func(scene_indices, T_world_link.shape[0], batch_idx, frame_idx)
        radius = collision_sphere_radii[sphere_global_idx]
        eta = _margin_func(
            goal_distance, goal_radius, sphere_margin, batch_idx, T_world_link.shape[0], sphere_local_idx
        )
        prev_center = world_center
        if sweep_steps > 0 and frame_idx > 0:
            prev_center = _transform_point_se3_func(T_world_link[batch_idx, frame_idx - 1, link_idx], local_center)
        everywhere = penalty_mode == PENALTY_SURFACE_DISTANCE  # this penalty scores at any distance
        segment, _normal = sphere_distance_func(prev_center, 0.0, world_center, 0.0)  # the distance the sphere moves
        bound = wp.where(everywhere, 1.0e6, radius + eta + segment)  # the samples lie within the segment
        sample_bound = wp.where(everywhere, 1.0e6, radius + eta)  # a sample beyond its margin scores nothing
        # cache the largest-residual sample, this frame's position first, and where it lies on the segment
        best = float(-1.0)
        hit = SdfHit()
        sample = world_center
        fraction = float(1.0)
        clear = float(0.0)
        for s in range(sweep_steps + 1):
            t = wp.where(s == 0, 1.0, float(s) / float(sweep_steps + 1))
            limit = wp.where(s == 0, bound, sample_bound)
            if s == 0 or (1.0 - t) * segment > clear:  # nor does one within this position's clearance
                p = wp.where(s == 0, world_center, prev_center + t * (world_center - prev_center))
                candidate = scene_closest(d, p, limit, si, True, False)
                if s == 0 and not everywhere and candidate.dist >= bound:  # a miss: as a masked sphere
                    cache_signed_dist_normal[cache_idx] = wp.vec4(1.0e6, 0.0, 0.0, 0.0)
                    cache_sweep_fraction[cache_idx] = 1.0
                    cache_slope[cache_idx] = 0.0
                    return
                residual = collision_penalty_func(candidate.dist - radius, eta, penalty_mode, False, 0.0)[0]
                if (everywhere or candidate.dist < limit) and residual > best:
                    best = residual
                    hit = candidate
                    sample = p
                    fraction = t
                if s == 0:
                    clear = wp.where(everywhere, 0.0, wp.max(candidate.dist - radius - eta, 0.0))
        grad = closest_point_normal_func(sample, hit.closest, hit.dist, hit.normal, 1.0e-8)
        cache_signed_dist_normal[cache_idx] = wp.vec4(hit.dist, grad[0], grad[1], grad[2])
        cache_sweep_fraction[cache_idx] = fraction
        cache_slope[cache_idx] = mask * collision_penalty_func(hit.dist - radius, eta, penalty_mode, False, 0.0)[1]

    crc = zlib.crc32(repr((groups, sweep_steps)).encode())
    residual_kernel.__name__ = residual_kernel.__qualname__ = f"_traj_residual_{crc:x}"
    jacobian_kernel.__name__ = jacobian_kernel.__qualname__ = f"_traj_jacobian_{crc:x}"
    return wp.kernel(residual_kernel, module="unique"), wp.kernel(jacobian_kernel, module="unique")


@wp.func
def _eta_metric_func(sph_dist: float, eta: float, delta: wp.vec3) -> wp.vec4:
    """Cost and gradient of an eta-inflated sphere's penetration `sph_dist`: quadratic inside eta, then linear."""
    if sph_dist <= 0.0:
        return wp.vec4(0.0)
    if sph_dist > eta:
        return wp.vec4(sph_dist - 0.5 * eta, delta[0], delta[1], delta[2])
    scale = sph_dist / eta
    return wp.vec4(0.5 / eta * sph_dist * sph_dist, scale * delta[0], scale * delta[1], scale * delta[2])


@wp.func
def _sample_cost_func(p: wp.vec3, w: float, eta: float, hit: SdfHit) -> wp.vec4:
    """One object, one sample: (cost, gradient) of a sphere of radius `w` at `p`, given the object's closest point."""
    grad_sd = closest_point_normal_func(p, hit.closest, hit.dist, hit.normal, 1.0e-8)
    return _eta_metric_func(w - hit.dist, eta, -grad_sd)


@wp.kernel
def compute_traj_collision_jacobian_pattern_kernel(
    num_spheres: int,
    row_cols: wp.array2d(dtype=wp.int32),  # (num_spheres, K) each row's actuated columns, -1 padded
    single_tangent_dim: int,
    base_dim: int,
    blocks: int,
    row_offset: int,
    nnz_offset: int,
    row_indices: wp.array1d(dtype=wp.int32),
    col_indices: wp.array1d(dtype=wp.int32),
):
    frame_idx, sphere_local_idx, col_grid_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    cols_per_residual = row_cols.shape[1] + base_dim
    endpoint = col_grid_idx // cols_per_residual
    col_local_idx = col_grid_idx % cols_per_residual
    if frame_idx == 0 and endpoint > 0:
        return
    source_frame = frame_idx - endpoint

    residual_idx = row_offset + frame_idx * num_spheres + sphere_local_idx
    frame_block = frame_idx * blocks - int(blocks == 2 and frame_idx > 0)
    row_blocks = blocks if frame_idx > 0 else 1
    nnz_idx = (
        nnz_offset
        + (frame_block * num_spheres + sphere_local_idx * row_blocks + endpoint) * cols_per_residual
        + col_local_idx
    )
    row_indices[nnz_idx] = residual_idx

    if col_local_idx < row_cols.shape[1]:  # a padding entry repeats the row's first column, its value always 0
        col = wp.max(row_cols[sphere_local_idx, col_local_idx], wp.max(row_cols[sphere_local_idx, 0], 0))
        col_indices[nnz_idx] = source_frame * single_tangent_dim + base_dim + col
    else:
        base_col = col_local_idx - row_cols.shape[1]
        col_indices[nnz_idx] = source_frame * single_tangent_dim + base_col


@wp.kernel
def compute_traj_collision_jacobian_cached_kernel(
    T_world_base: wp.array1d(dtype=wp_vec7),  # [batch * frames]
    S_world: wp.array3d(dtype=wp.float32),  # [batch * frames, 6, joints]
    collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    row_cols: wp.array2d(dtype=wp.int32),  # (num_spheres, K) each row's actuated columns, -1 padded
    cache_world_center: wp.array1d(dtype=wp.vec3),
    cache_signed_dist_normal: wp.array1d(dtype=wp.vec4),
    cache_sweep_fraction: wp.array1d(dtype=wp.float32),
    cache_slope: wp.array1d(dtype=wp.float32),  # the masked residual's slope in the distance
    residual_weight: wp.array1d(dtype=wp.float32),
    num_spheres: int,
    num_frames: int,
    num_actuated: int,
    base_dim: int,
    blocks: int,
    nnz_offset: int,
    values: wp.array2d(dtype=wp.float32),
):
    batch_idx, frame_idx, sphere_local_idx, col_grid_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    cache_idx = (batch_idx * num_frames + frame_idx) * num_spheres + sphere_local_idx
    cols_per_residual = row_cols.shape[1] + base_dim
    endpoint = col_grid_idx // cols_per_residual
    col_grid_idx = col_grid_idx % cols_per_residual
    if frame_idx == 0 and endpoint > 0:
        return
    source_frame = frame_idx - endpoint

    frame_block = frame_idx * blocks - int(blocks == 2 and frame_idx > 0)
    row_blocks = blocks if frame_idx > 0 else 1
    nnz_idx = (
        nnz_offset
        + (frame_block * num_spheres + sphere_local_idx * row_blocks + endpoint) * cols_per_residual
        + col_grid_idx
    )
    # the row's columns onto real Jacobian columns: its actuated ones, then any floating base's
    col_local_idx = num_actuated + (col_grid_idx - row_cols.shape[1])
    if col_grid_idx < row_cols.shape[1]:
        col_local_idx = row_cols[sphere_local_idx, col_grid_idx]
    slope = cache_slope[cache_idx]
    fraction = float(1.0)
    if blocks == 2:
        fraction = cache_sweep_fraction[cache_idx]
        if endpoint == 1:
            fraction = 1.0 - fraction
    if slope == 0.0 or fraction == 0.0 or col_local_idx < 0:  # most rows (far from the scene), and padding: zero
        values[batch_idx, nnz_idx] = 0.0
        return

    link_idx = collision_spheres_link_indices[sphere_indices[sphere_local_idx]]
    world_center = cache_world_center[(batch_idx * num_frames + source_frame) * num_spheres + sphere_local_idx]
    signed_dist_normal = cache_signed_dist_normal[cache_idx]
    normal = wp.vec3(signed_dist_normal[1], signed_dist_normal[2], signed_dist_normal[3])
    is_base = col_local_idx >= num_actuated  # the actuated columns come first, then any floating base
    point_velocity = point_jacobian_column_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        column_joint_starts,
        column_joint_indices,
        column_joint_weights,
        batch_idx * num_frames + source_frame,
        link_idx,
        wp.where(is_base, col_local_idx - num_actuated, col_local_idx),
        is_base,
        world_center,
        -1,
        wp.vec3(0.0),
    )
    dsd_dv = wp.dot(normal, point_velocity)
    values[batch_idx, nnz_idx] = slope * residual_weight[frame_idx * num_spheres + sphere_local_idx] * dsd_dv * fraction


_SWEPT_THREADS = 128  # CUDA threads per frame: sphere slots of _SWEPT_LANES lanes
_SWEPT_LANES = 2  # threads per sphere, each taking every other object
_MAX_JACOBIAN_COLS = 31  # the frame cost and every column share one 32-wide row sum
_frame_sums = wp.types.vector(length=32, dtype=wp.float32)


@lru_cache(maxsize=None)
def _swept_object_cost_func(kind: int, sdf: bool, pose: bool, scale: bool) -> Any:
    """One sphere's swept cost on row `obj` of `kind`: (cost, gradient at `p1`), the swept frame kernel's; 0 if far."""
    closest = closest_rows_func(kind, sdf, pose, scale)

    def cost(
        p0: wp.vec3,  # the sphere's center at the previous frame, this frame and the next
        p1: wp.vec3,
        p2: wp.vec3,
        w: float,  # its radius plus the margin
        eta: float,  # the margin
        back_dist: float,  # the gaps the sweep samples, zero when the neighbor's sphere already overlaps this one
        fwd_dist: float,
        reach: float,  # the distance from `p1` past which no sample is nearer than `w`
        d: SceneData,
        obj: int,
        sweep_steps: int,  # the samples on each side
    ) -> wp.vec4:
        back_len = back_dist + 2.0 * w
        fwd_len = fwd_dist + 2.0 * w
        hit = closest(d, p1, reach, obj, obj + 1, True, False)
        if hit.dist >= reach:
            return wp.vec4(0.0)
        sum_pt = _sample_cost_func(p1, w, eta, hit)
        jump_mid = float(0.0)
        if back_dist > 0.0 or fwd_dist > 0.0:
            jump_mid = wp.max(wp.abs(hit.dist) - w, w)
        for direction in range(2):  # sweep backwards, then forwards, preserving accumulation order
            gap = wp.where(direction == 0, back_dist, fwd_dist)
            length = wp.where(direction == 0, back_len, fwd_len)
            endpoint = wp.where(direction == 0, p0, p2)
            if gap > 0.0 and jump_mid < gap / 2.0:
                jump = jump_mid
                for _sample in range(sweep_steps):
                    if jump < length / 2.0:
                        k0 = 1.0 - jump / length
                        pi = k0 * p1 + (1.0 - k0) * endpoint
                        hit_i = closest(d, pi, 1.0e6, obj, obj + 1, True, False)  # its distance sets the jump
                        sum_pt += _sample_cost_func(pi, w, eta, hit_i)
                        jump += wp.max(wp.abs(hit_i.dist), w)
        return sum_pt

    cost.__name__ = cost.__qualname__ = f"_swept_cost_{kind}{int(sdf)}{int(pose)}{int(scale)}"
    return wp.func(cost)


@wp.func
def _swept_box_cost_func(
    p0: wp.vec3,
    p1: wp.vec3,
    p2: wp.vec3,
    w: float,
    eta: float,
    back_dist: float,
    fwd_dist: float,
    reach: float,
    prm: wp.vec4,
    T_obj_world: wp.mat44,
    enable_inv_poses: bool,
    sweep_steps: int,
) -> wp.vec4:
    """`_swept_object_cost_func` on an unscaled box, its samples taken in the box's frame.

    Args:
        p0: The sphere's center at the previous frame.
        p1: Its center at this frame.
        p2: Its center at the next frame.
        w: Its radius plus the margin.
        eta: The margin.
        back_dist: The gap the backward sweep samples.
        fwd_dist: The gap the forward sweep samples.
        reach: The distance from `p1` past which no sample is nearer than `w`.
        prm: The box's half extents.
        T_obj_world: The object frame from the world's.
        enable_inv_poses: Whether it has a pose.
        sweep_steps: The samples on each side.
    """
    back_len = back_dist + 2.0 * w
    fwd_len = fwd_dist + 2.0 * w
    q1 = wp.vec3(p1)
    if enable_inv_poses:
        q1 = wp.transform_point(T_obj_world, p1)
    half = wp.vec3(prm[0], prm[1], prm[2])
    if aabb_distance_func(q1, -half, half) >= reach:  # the distance alone first: most boxes stop here
        return wp.vec4(0.0)
    hit = box_sdf_func(q1, half)
    if hit[0] >= reach:
        return wp.vec4(0.0)
    q0, q2 = wp.vec3(p0), wp.vec3(p2)
    if enable_inv_poses:
        q0, q2 = wp.transform_point(T_obj_world, p0), wp.transform_point(T_obj_world, p2)
    sum_pt = _eta_metric_func(w - hit[0], eta, -wp.vec3(hit[1], hit[2], hit[3]))
    jump_mid = float(0.0)
    if back_dist > 0.0 or fwd_dist > 0.0:
        jump_mid = wp.max(wp.abs(hit[0]) - w, w)
    for direction in range(2):  # sweep backwards, then forwards, preserving accumulation order
        gap = wp.where(direction == 0, back_dist, fwd_dist)
        length = wp.where(direction == 0, back_len, fwd_len)
        endpoint = wp.where(direction == 0, q0, q2)
        if gap > 0.0 and jump_mid < gap / 2.0:
            jump = jump_mid
            for _sample in range(sweep_steps):
                if jump < length / 2.0:
                    k0 = 1.0 - jump / length
                    hit_i = box_sdf_func(k0 * q1 + (1.0 - k0) * endpoint, half)
                    sum_pt += _eta_metric_func(w - hit_i[0], eta, -wp.vec3(hit_i[1], hit_i[2], hit_i[3]))
                    jump += wp.max(wp.abs(hit_i[0]), w)
    if enable_inv_poses:  # its gradient back in the world: `T_obj_world`'s rotation, transposed
        g = wp.vec3(sum_pt[1], sum_pt[2], sum_pt[3])
        for c in range(3):
            sum_pt[c + 1] = T_obj_world[0, c] * g[0] + T_obj_world[1, c] * g[1] + T_obj_world[2, c] * g[2]
    return sum_pt


@wp.func
def _speed_metric_func(cost: float, grad: wp.vec3, p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, dt: float) -> wp.vec4:
    """CHOMP's speed metric: the cost and gradient along the path, scaled by the sphere's speed."""
    vel = (0.5 / dt) * (p2 - p0)
    speed, v = sphere_distance_func(wp.vec3(0.0), 0.0, vel, 0.0)  # the velocity's length and direction
    if speed < 0.001:
        return wp.vec4(cost, grad[0], grad[1], grad[2])
    acc = (1.0 / (dt * dt)) * (p0 + p2 - 2.0 * p1)
    curvature = acc / (speed * speed)
    orth_grad = grad - wp.dot(v, grad) * v
    orth_curve = cost * (curvature - wp.dot(v, curvature) * v)
    scaled = speed * (orth_grad - orth_curve)
    return wp.vec4(speed * cost, scaled[0], scaled[1], scaled[2])


@lru_cache(maxsize=None)
def _build_swept_frame_kernel(n_cols: int, groups: tuple, n_active: int) -> wp.Kernel:
    """Compile a scene's static groups and a column layout with static accumulator indexing."""
    cols_vector = wp.types.vector(length=max(1, n_cols), dtype=wp.float32)
    swept = _swept_groups_func(groups, 0, 0, wp.array(dtype=wp.vec4))  # unstaged

    @wp.kernel(module="unique")
    def swept_frame_kernel(
        sphere_centers: wp.array3d(dtype=wp.vec3),  # [batch, frames, spheres], world
        collision_sphere_radii: wp.array1d(dtype=wp.float32),
        sphere_indices: wp.array1d(dtype=wp.int32),
        d: SceneData,
        scene_indices: wp.array2d(dtype=wp.int32),  # (scenes, frames) or (scenes, 1); empty: one scene
        goal_distance: wp.array1d(dtype=wp.float32),
        goal_radius: float,
        sphere_margin: wp.array1d(dtype=wp.float32),
        speed_dt: wp.array1d(dtype=wp.float32),
        sweep_steps: int,
        T_world_base: wp.array1d(dtype=wp_vec7),  # [batch * frames]
        S_world: wp.array3d(dtype=wp.float32),  # [batch * frames, 6, joints]
        collision_spheres_link_indices: wp.array1d(dtype=wp.int32),
        link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
        column_joint_starts: wp.array1d(dtype=wp.int32),
        column_joint_indices: wp.array1d(dtype=wp.int32),
        column_joint_weights: wp.array1d(dtype=wp.float32),
        active_cols: wp.array1d(dtype=wp.int32),
        residual_weight: wp.array1d(dtype=wp.float32),
        frame_sphere_mask: wp.array3d(dtype=wp.bool),
        num_actuated: int,
        threads: int,  # per frame: _SWEPT_THREADS on CUDA, 1 on CPU
        lanes: int,  # per sphere: _SWEPT_LANES on CUDA, 1 on CPU
        row_offset: int,
        nnz_offset: int,
        no_boxes: wp.array1d(dtype=wp.vec4),  # (none staged: None)
        out_residual: wp.array2d(dtype=wp.float32),
        values: wp.array2d(dtype=wp.float32),
    ):
        """Swept sphere-object costs as one `sqrt(cost)` residual per frame, matching the per-sphere gradient."""
        tid = wp.tid()
        row, thread = tid // threads, tid % threads
        num_frames = sphere_centers.shape[1]
        num_spheres = sphere_indices.shape[0]
        cols_per_residual = num_actuated + n_cols - n_active  # the actuated joints plus any floating base
        batch_idx, frame_idx = row // num_frames, row % num_frames
        slots = threads // lanes
        slot, sub = thread // lanes, thread % lanes
        si = _scene_index_func(scene_indices, sphere_centers.shape[0], batch_idx, frame_idx)
        frame_cost = float(0.0)
        slopes = cols_vector()
        for first in range(0, num_spheres, slots):
            sphere_local_idx = wp.min(first + slot, num_spheres - 1)
            sphere_global_idx = sphere_indices[sphere_local_idx]
            weight = _frame_sphere_weight_func(
                frame_sphere_mask, batch_idx, frame_idx, sphere_local_idx, sphere_centers.shape[0]
            )
            weight *= residual_weight[frame_idx * num_spheres + sphere_local_idx]
            p1 = sphere_centers[batch_idx, frame_idx, sphere_global_idx]
            eta = _margin_func(
                goal_distance, goal_radius, sphere_margin, batch_idx, sphere_centers.shape[0], sphere_local_idx
            )
            w = collision_sphere_radii[sphere_global_idx] + eta
            p0 = p1
            p2 = p1
            back_dist = float(0.0)
            fwd_dist = float(0.0)
            if frame_idx > 0:
                p0 = sphere_centers[batch_idx, frame_idx - 1, sphere_global_idx]
                back_dist, _normal = sphere_distance_func(p0, 0.0, p1, 2.0 * w)  # the gap between the two spheres
                back_dist = wp.max(0.0, back_dist)
            if frame_idx < num_frames - 1:
                p2 = sphere_centers[batch_idx, frame_idx + 1, sphere_global_idx]
                fwd_dist, _normal = sphere_distance_func(p1, 0.0, p2, 2.0 * w)
                fwd_dist = wp.max(0.0, fwd_dist)
            total = wp.vec4(0.0)
            if first + slot < num_spheres and weight != 0.0:
                reach = w + 0.5 * wp.max(back_dist + 2.0 * w, fwd_dist + 2.0 * w)  # (an object past it adds nothing)
                total = swept(
                    p0, p1, p2, w, eta, back_dist, fwd_dist, reach, d, si, sweep_steps, sub, lanes, 0, no_boxes, total
                )
            # Every lane reaches the shuffle, including masked and padded sphere slots.
            for k in range(4):
                total[k] = group_sum(total[k], lanes)
            if sub != 0 or first + slot >= num_spheres or weight == 0.0:
                continue
            if total[0] > 0.0 and back_dist > 0.0 and fwd_dist > 0.0:
                dt = speed_dt[batch_idx // (wp.max(1, sphere_centers.shape[0] // speed_dt.shape[0]))]
                total = _speed_metric_func(total[0], wp.vec3(total[1], total[2], total[3]), p0, p1, p2, dt)
            grad = wp.vec3(total[1], total[2], total[3])
            cost = total[0]
            frame_cost += weight * weight * wp.max(cost, 0.0)
            if cost > 0.0:
                for col_grid_idx in range(wp.static(n_cols)):
                    col_local_idx = num_actuated + col_grid_idx - n_active
                    if col_grid_idx < n_active:
                        col_local_idx = active_cols[col_grid_idx]
                    is_base = col_grid_idx >= n_active
                    point_velocity = point_jacobian_column_func(
                        S_world,
                        T_world_base,
                        link_ancestor_joints_mask,
                        column_joint_starts,
                        column_joint_indices,
                        column_joint_weights,
                        row,
                        collision_spheres_link_indices[sphere_global_idx],
                        wp.where(is_base, col_grid_idx - n_active, col_local_idx),
                        is_base,
                        p1,
                        -1,
                        wp.vec3(0.0),
                    )
                    slopes[col_grid_idx] += weight * weight * 0.5 * wp.dot(grad, point_velocity)
        if threads > 1:  # the frame's sums: lane k of every warp holds the sum of value k
            sums = _frame_sums()
            sums[0] = frame_cost
            for k in range(wp.static(n_cols)):
                sums[1 + k] = slopes[k]
            total_k = row_sum32(sums)
            frame_cost = warp_shuffle(total_k, 0)
            for k in range(wp.static(n_cols)):
                slopes[k] = warp_shuffle(total_k, 1 + k)
        if thread != 0:
            return
        residual = wp.sqrt(frame_cost)
        if out_residual.shape[0] > 0:
            out_residual[batch_idx, row_offset + frame_idx] = residual
        for col_grid_idx in range(wp.static(n_cols)):
            col_local_idx = num_actuated + col_grid_idx - n_active
            if col_grid_idx < n_active:
                col_local_idx = active_cols[col_grid_idx]
            values[batch_idx, nnz_offset + frame_idx * cols_per_residual + col_local_idx] = wp.where(
                residual > 0.0, slopes[col_grid_idx] / residual, 0.0
            )

    return cast(wp.Kernel, swept_frame_kernel)


@wp.kernel
def cached_residual_kernel(
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    cache_signed_dist_normal: wp.array1d(dtype=wp.vec4),
    goal_distance: wp.array1d(dtype=wp.float32),
    goal_radius: float,
    sphere_margin: wp.array1d(dtype=wp.float32),
    residual_weight: wp.array1d(dtype=wp.float32),
    frame_sphere_mask: wp.array3d(dtype=wp.bool),
    penalty_mode: wp.int32,
    num_frames: int,
    num_spheres: int,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    # reuse signed distances cached by the Jacobian pass
    batch_idx, frame_idx, sphere_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    sphere_global_idx = sphere_indices[sphere_local_idx]
    radius = collision_sphere_radii[sphere_global_idx]
    cache_idx = (batch_idx * num_frames + frame_idx) * num_spheres + sphere_local_idx
    signed_dist_normal = cache_signed_dist_normal[cache_idx]
    eta = _margin_func(goal_distance, goal_radius, sphere_margin, batch_idx, out_residual.shape[0], sphere_local_idx)
    residual = collision_penalty_func(signed_dist_normal[0] - radius, eta, penalty_mode, False, 0.0)[0]
    residual_idx = frame_idx * num_spheres + sphere_local_idx
    mask = _frame_sphere_weight_func(frame_sphere_mask, batch_idx, frame_idx, sphere_local_idx, out_residual.shape[0])
    out_residual[batch_idx, row_offset + residual_idx] = mask * residual_weight[residual_idx] * residual


@wp.kernel
def _link_push_kernel(
    cache_world_center: wp.array1d(dtype=wp.vec3),
    cache_signed_dist_normal: wp.array1d(dtype=wp.vec4),
    cache_sweep_fraction: wp.array1d(dtype=wp.float32),
    cache_slope: wp.array1d(dtype=wp.float32),
    residual_weight: wp.array1d(dtype=wp.float32),
    residuals: wp.array2d(dtype=wp.float32),
    sphere_slot: wp.array1d(dtype=wp.int32),
    num_frames: int,
    num_spheres: int,
    blocks: int,
    row_offset: int,
    push: wp.array3d(dtype=wp_vec6),  # (B, F, links): each link's force and moment about the world origin
):
    """Push each sloped row's residual times its Jacobian row onto its sphere's link, as a force and moment."""
    batch_idx, frame_idx, sphere_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    cache_idx = (batch_idx * num_frames + frame_idx) * num_spheres + sphere_local_idx
    slope = cache_slope[cache_idx]
    if slope == 0.0:
        return
    row = frame_idx * num_spheres + sphere_local_idx
    scale = slope * residual_weight[row] * residuals[batch_idx, row_offset + row]
    signed_dist_normal = cache_signed_dist_normal[cache_idx]
    normal = wp.vec3(signed_dist_normal[1], signed_dist_normal[2], signed_dist_normal[3])
    fraction = float(1.0)
    if blocks == 2:
        fraction = cache_sweep_fraction[cache_idx]
    for endpoint in range(wp.where(frame_idx > 0, blocks, 1)):
        force = scale * wp.where(endpoint == 0, fraction, 1.0 - fraction) * normal
        center = cache_world_center[(batch_idx * num_frames + frame_idx - endpoint) * num_spheres + sphere_local_idx]
        moment = wp.cross(center, force)
        wrench = wp_vec6(force[0], force[1], force[2], moment[0], moment[1], moment[2])
        wp.atomic_add(push, batch_idx, frame_idx - endpoint, sphere_slot[sphere_local_idx], wrench)


@wp.kernel
def _push_gradient_kernel(
    S_world: wp.array4d(dtype=wp.float32),
    push: wp.array3d(dtype=wp_vec6),
    active_cols: wp.array1d(dtype=wp.int32),
    col_joint_starts: wp.array1d(dtype=wp.int32),
    col_joint_indices: wp.array1d(dtype=wp.int32),
    col_joint_weights: wp.array1d(dtype=wp.float32),
    col_slots: wp.array2d(dtype=wp.int32),  # (active, K) the links (push slots) each active column moves, -1 pad
    slot_link: wp.array1d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    offset: int,
    frame_dim: int,
    gradient: wp.array2d(dtype=wp.float32),
):
    """Each active column's gradient at a frame: its joints' motion against the pushes on the links they move."""
    batch_idx, frame_idx, a = wp.tid()  # pyright: ignore[reportAssignmentType]
    col, g = active_cols[a], float(0.0)
    for x in range(col_slots.shape[1]):
        slot = col_slots[a, x]
        if slot >= 0:
            wrench = push[batch_idx, frame_idx, slot]
            for k in range(col_joint_starts[col], col_joint_starts[col + 1]):
                joint = col_joint_indices[k]
                if link_ancestor_joints_mask[slot_link[slot], joint]:
                    for d in range(6):  # the joint's world twist against the link's force and moment
                        g += col_joint_weights[k] * S_world[batch_idx, frame_idx, d, joint] * wrench[d]
    if g != 0.0:
        gradient[batch_idx, offset + frame_idx * frame_dim + col] += g


@wp.kernel
def max_penetration_kernel(
    collision_sphere_radii: wp.array1d(dtype=wp.float32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    sphere_mask: wp.array1d(dtype=wp.float32),
    frame_sphere_mask: wp.array3d(dtype=wp.bool),
    cache_sdf_normal: wp.array1d(dtype=wp.vec4),
    num_frames: int,
    num_spheres: int,
    out: wp.array1d(dtype=wp.float32),
):
    # max-reduce cached penetration after the fixed start while masking root spheres
    batch_idx, interior_idx, sphere_local_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    frame_idx = interior_idx + 1
    radius = collision_sphere_radii[sphere_indices[sphere_local_idx]]
    cache_idx = (batch_idx * num_frames + frame_idx) * num_spheres + sphere_local_idx
    batch_size = cache_sdf_normal.shape[0] // (num_frames * num_spheres)  # the cache's, not `out`'s
    mask = _frame_sphere_weight_func(frame_sphere_mask, batch_idx, frame_idx, sphere_local_idx, batch_size)
    pen = mask * sphere_mask[sphere_local_idx] * (radius - cache_sdf_normal[cache_idx][0])
    if pen > 0.0:
        wp.atomic_max(out, batch_idx, pen)


# --- term -------------------------------------------------------------------
class TrajectoryCollisionCost(RobotCost, SparseCost, GradientCost, FusedCost):
    """Trajectory sphere costs against the scene's static geoms, swept between waypoints by `sweep_steps`."""

    direct_gradient = False
    """True: no Jacobian values; an L-BFGS's Jᵀr calls `add_weighted_gradient` (fixed base, no speed metric)."""
    _scene = Packed(None, revised=True)  # (another scene, or an added obstacle, bumps its version)
    frame_sphere_mask = Packed(None)  # (its rows' mask; another array, resized, bumps its version)
    _scene_indices_wp = Packed(None)  # (each problem's scenes; likewise)

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        scene: Optional[Union["WarpScene", Context]] = None,
        num_frames: Optional[int] = None,
        weight: Union[float, Sequence[float]] = 20.0,
        margin: Union[float, Sequence[float], np.ndarray] = 0.1,
        sphere_indices: Optional[Union[Sequence[int], np.ndarray, Context]] = None,
        scene_indices: Optional[Union[wp.array, Context]] = None,
        active_actuated_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
        sweep_steps: int = 0,
        penalty: Literal["smooth", "plain", "surface_distance"] = "plain",
        groups: Optional[Sequence[int]] = None,  # only these scene groups (default: every static one)
        frame_sphere_mask: Optional[Union[np.ndarray, wp.array, Context]] = None,
        speed_dt: Optional[Union[wp.array, Context]] = None,  # set: scale the swept cost by each sphere's speed
        free_goal_frame: bool = False,
        name: str = "",
        goal_radius: float = 0.0,  # >0: the margin tapers inside this joint distance of each query's goal
        goal_distance: Optional[Union[wp.array, Context]] = None,  # each query's start-to-goal joint distance
    ):
        self.name = name
        self.goal_distance = goal_distance
        self.robot, self._scene = robot, scene
        if num_frames is not None:
            self.num_frames = num_frames
        self.weight, self.margin = weight, margin
        self.sweep_steps, self.penalty, self.free_goal_frame = sweep_steps, penalty, free_goal_frame
        self.speed_dt = speed_dt
        self.goal_radius = goal_radius
        self.scene_indices_arg = scene_indices
        self._groups = groups
        self._sphere_indices_np = sphere_indices
        self._active_cols_np = active_actuated_indices
        self._frame_sphere_mask_np = frame_sphere_mask
        if robot is None:
            return
        if scene is None or num_frames is None:
            raise ValueError("A built collision term requires a scene and num_frames.")
        if not robot.spec.has_collision_spheres:
            raise RuntimeError("Robot has no collision spheres. Load with load_collision_spheres=True.")
        if penalty not in {"smooth", "plain", "surface_distance"}:
            raise ValueError(f"Unsupported penalty: {penalty}")
        if goal_radius > 0.0 and not isinstance(goal_distance, wp.array):
            raise ValueError("goal_radius needs goal_distance, each query's start-to-goal joint distance.")

        num_total_spheres = int(robot.spec.local_collision_sphere_centers.shape[0])
        if sphere_indices is None:
            self._sphere_indices_np = np.arange(num_total_spheres, dtype=np.int32)
        else:
            self._sphere_indices_np = np.asarray(sphere_indices, dtype=np.int32)
        self.num_spheres = len(self._sphere_indices_np)

        # restrict Jacobian work to optimized actuated columns
        num_actuated = robot.spec.num_actuated_joints
        if active_actuated_indices is None:
            self._active_cols_np = np.arange(num_actuated, dtype=np.int32)
        else:
            self._active_cols_np = np.asarray(active_actuated_indices, dtype=np.int32)
        self._n_active = len(self._active_cols_np)

        # a sequence gives each selected sphere its own margin, e.g. 0 for feet standing on the floor
        self._sphere_margin_np = np.broadcast_to(np.asarray(margin, dtype=np.float32), (self.num_spheres,)).copy()
        residual_weight = np.ones(self.num_spheres, dtype=np.float32)
        if isinstance(weight, (float, int)):
            residual_weight[:] = float(weight)
        else:
            residual_weight[:] = np.asarray(weight, dtype=np.float32)
        self._residual_weight_np = np.tile(residual_weight, num_frames)
        if free_goal_frame and sweep_steps == 0:
            self._residual_weight_np[-self.num_spheres :] = 0.0
        mask = np.ones((1, num_frames, self.num_spheres), dtype=np.bool_)
        self._frame_sphere_mask_shared = frame_sphere_mask if isinstance(frame_sphere_mask, wp.array) else None
        if frame_sphere_mask is not None:
            mask = (
                frame_sphere_mask
                if self._frame_sphere_mask_shared is None
                else np.ones(frame_sphere_mask.shape, np.bool_)
            )
            mask = np.asarray(mask, dtype=np.bool_)
            if mask.ndim == 2:
                mask = mask[None]
            if mask.shape[1] != num_frames or mask.shape[2] not in (1, self.num_spheres):
                raise ValueError(
                    f"frame_sphere_mask must end with ({num_frames}, {self.num_spheres} or 1), got {mask.shape}."
                )
            mask = np.broadcast_to(mask, (len(mask), num_frames, self.num_spheres))  # one column covers every sphere
        self._frame_sphere_mask_np = np.ascontiguousarray(mask)
        self._frame_sphere_mask_arg: Optional[wp.array] = None

        self._scene_indices_arg = None if scene_indices is None else self._scene_rows(scene_indices)

        self.device: Optional[wp_device_type] = None
        self._sphere_indices_wp: Optional[wp.array] = None
        self.residual_weight = None
        self.frame_sphere_mask = self._scene_indices_wp = None
        self._jac_cache_world_center: Optional[wp.array] = None
        self._jac_cache_signed_dist_normal: Optional[wp.array] = None
        self._jac_cache_sweep_fraction: Optional[wp.array] = None
        self._jac_cache_slope: Optional[wp.array] = None

    @property
    def _key(self) -> tuple:
        """Its scene's static groups (its `groups`), as now: an obstacle added since, too (`_data`'s table)."""
        return tuple(g for g in self._scene.key if self._groups is None or g[0] in self._groups)

    @property
    def _data(self) -> Any:
        """Its scene's table, as now (an added obstacle replaces it; an update edits it in place)."""
        return self._scene.data

    @property
    def active(self) -> bool:
        """Whether the term adds cost: nonzero weight, a scene, and at least one selected sphere."""
        spheres = self._sphere_indices_np
        return bool(np.any(self.weight)) and self._scene is not None and (spheres is None or np.size(spheres) > 0)

    def resolve(self, var_values: "VarValues", context: Mapping[Context, Any]):
        """Build for the robot and horizon in `var_values`, sharing a Warp `frame_sphere_mask`, unless inactive."""
        super().resolve(var_values, context)
        if not self.active:
            return
        state = var_values.get(self.var_key)
        TrajectoryCollisionCost.__init__(
            self,
            state.robot,
            self._scene,
            state.q.shape[1],
            weight=self.weight,
            margin=self.margin,
            sphere_indices=self._sphere_indices_np,
            scene_indices=self.scene_indices_arg,
            active_actuated_indices=self._active_cols_np,
            sweep_steps=self.sweep_steps,
            penalty=self.penalty,
            groups=self._groups,
            frame_sphere_mask=self._frame_sphere_mask_np,
            speed_dt=self.speed_dt,
            free_goal_frame=self.free_goal_frame,
            name=self.name,
            goal_radius=self.goal_radius,
            goal_distance=self.goal_distance,
        )

    @property
    def _penalty_mode(self) -> int:
        if self.penalty == "smooth":
            # this term is consumed as a residual, so it needs the root of the potential
            return PENALTY_SMOOTH_ROOT
        if self.penalty == "surface_distance":
            return PENALTY_SURFACE_DISTANCE
        return PENALTY_PLAIN

    def init_buffers(self, device: wp_device_type):
        """Upload the stable sphere, column and scene arrays; the query caches grow on first use."""
        self.device = device
        self._sphere_indices_wp = wp.from_numpy(self._sphere_indices_np, dtype=wp.int32, device=device)
        self._active_cols_wp = wp.from_numpy(self._active_cols_np, dtype=wp.int32, device=device)
        self.residual_weight = wp.from_numpy(self._residual_weight_np, dtype=wp.float32, device=device)
        self._sphere_margin_wp = wp.from_numpy(self._sphere_margin_np, dtype=wp.float32, device=device)
        if self._frame_sphere_mask_shared is not None:
            self.frame_sphere_mask = self._frame_sphere_mask_shared
        elif self._frame_sphere_mask_arg is None:
            self.frame_sphere_mask = wp.from_numpy(self._frame_sphere_mask_np, dtype=wp.bool, device=device)
        else:
            if self._frame_sphere_mask_arg.device != wp.get_device(device):
                raise ValueError(
                    f"frame_sphere_mask must be on {wp.get_device(device)}, got {self._frame_sphere_mask_arg.device}."
                )
            self.frame_sphere_mask = wp.clone(self._frame_sphere_mask_arg)
        movable = self.robot.spec.collision_spheres_link_indices[self._sphere_indices_np] > 0
        self._pen_sphere_mask_wp = wp.from_numpy(movable.astype(np.float32), dtype=wp.float32, device=device)
        if self._scene_indices_arg is not None:
            if self._scene_indices_arg.device != wp.get_device(device):
                raise ValueError(
                    f"scene_indices must be on {wp.get_device(device)}, got {self._scene_indices_arg.device}."
                )
            self._scene_indices_wp = self._scene_indices_arg  # the caller's buffer, read directly
        self._cache_size = 0  # query caches grow on first use, to the runtime batch
        self._jac_cache_world_center = self._jac_cache_signed_dist_normal = self._jac_cache_sweep_fraction = None
        # each row's actuated columns (the active ones its sphere's link moves), each active column's links; -1 pads
        spec = self.robot.spec
        moves = spec.link_ancestor_joints_mask.astype(int) @ (spec.joints_to_actuated_mapping != 0) > 0
        links = spec.collision_spheres_link_indices[self._sphere_indices_np]
        slot_link = np.unique(links)
        cols = [np.arange(spec.num_actuated_joints)]  # the speed metric's one row per frame: every column
        if self.speed_dt is None:
            cols = [np.intersect1d(np.flatnonzero(moves[link]), self._active_cols_np) for link in links]
        tables = []
        for rows in (cols, [np.flatnonzero(moves[slot_link, c]) for c in np.asarray(self._active_cols_np)]):
            table = np.full((len(rows), max([1, *map(len, rows)])), -1, np.int32)
            for i, row in enumerate(rows):
                table[i, : len(row)] = row
            tables.append(wp.from_numpy(table, dtype=wp.int32, device=device))
        self._row_cols_wp, self._col_slots_wp = tables
        self._slot_link_wp = wp.from_numpy(slot_link.astype(np.int32), dtype=wp.int32, device=device)
        self._sphere_slot_wp = wp.from_numpy(
            np.searchsorted(slot_link, links).astype(np.int32), dtype=wp.int32, device=device
        )
        self._push = None  # the direct gradient's pushes, grown on first use
        # the helper's buffer, read directly; without a taper the kernels never read it
        self._goal_distance_wp = (
            self.goal_distance if self.goal_radius > 0.0 else wp.zeros(1, dtype=wp.float32, device=device)
        )

    def accumulate_max_penetration(self, out: wp.array):
        """Max-accumulate penetration into `out` from the latest Jacobian query cache, over the batch it holds."""
        n = self._cache_size
        if self._key:
            wp.launch(
                kernel=max_penetration_kernel,
                dim=(
                    n // (self.num_frames * self.num_spheres),
                    self.num_frames - 2 if self.free_goal_frame and self.sweep_steps == 0 else self.num_frames - 1,
                    self.num_spheres,
                ),
                inputs=[
                    self.robot.spec.get_tensors(str(self.device)).collision_sphere_radii,
                    self._sphere_indices_wp,
                    self._pen_sphere_mask_wp,
                    self.frame_sphere_mask,
                    self._jac_cache_signed_dist_normal[:n],
                    self.num_frames,
                    self.num_spheres,
                ],
                outputs=[out],
                device=self.device,
            )

    def set_frame_sphere_mask(self, frame_sphere_mask: wp.array):
        """Set the active `(batch, frame, selected sphere)` collision rows."""
        if frame_sphere_mask.dtype != wp.bool or frame_sphere_mask.ndim != 3:
            raise TypeError("frame_sphere_mask must be a 3D wp.bool array.")
        if frame_sphere_mask.shape[1] != self.num_frames or frame_sphere_mask.shape[2] not in (1, self.num_spheres):
            raise ValueError(
                f"frame_sphere_mask must end with ({self.num_frames}, 1 or {self.num_spheres}), "
                f"got {frame_sphere_mask.shape}."
            )
        self._frame_sphere_mask_arg = frame_sphere_mask
        if self.device is None:
            return
        if frame_sphere_mask.device != wp.get_device(self.device):
            raise ValueError(
                f"frame_sphere_mask must be on {wp.get_device(self.device)}, got {frame_sphere_mask.device}."
            )
        if frame_sphere_mask.shape != self.frame_sphere_mask.shape:
            self.frame_sphere_mask = wp.clone(frame_sphere_mask)
        else:
            wp.copy(self.frame_sphere_mask, frame_sphere_mask)

    @property
    def _jacobian_blocks(self) -> int:
        """Column blocks per swept row: this frame's, plus the segment start's when a plain sweep moves both."""
        return 2 if self.sweep_steps > 0 and self.speed_dt is None else 1

    @property
    def _block_rows(self) -> int:
        # the speed-metric cost is summed per frame: L-BFGS sees the same cost and gradient with fewer rows
        return self.num_frames * (1 if self.speed_dt is not None else self.num_spheres)

    @property
    def residual_dim(self) -> int:
        """One block of rows; an empty scene keeps it, zeros."""
        return self._block_rows

    def _launch_speed_frames(
        self,
        robot_state: "RobotState",
        out_residual: Optional[wp.array],
        row_offset: int,
        values: Optional[wp.array],
        nnz_offset: int,
    ) -> None:
        """The per-frame speed-metric residual (`out_residual`) and/or Jacobian values (`values`), one launch."""
        if not robot_state.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(robot_state)
        spec_tensors = robot_state.spec_tensors
        base_dim = 6 if bool(robot_state.has_floating_base) else 0
        n_cols = self._n_active + base_dim if values is not None else 0
        if n_cols > _MAX_JACOBIAN_COLS:
            raise ValueError(f"the speed-metric cost supports at most {_MAX_JACOBIAN_COLS} Jacobian columns")
        cuda = robot_state.q.device.is_cuda
        threads = _SWEPT_THREADS if cuda else 1
        if self._key:
            wp.launch(
                kernel=_build_swept_frame_kernel(n_cols, self._key, self._n_active),
                dim=int(robot_state.q.shape[0]) * self.num_frames * threads,
                inputs=[
                    robot_state.collision_sphere_centers_world,
                    spec_tensors.collision_sphere_radii,
                    self._sphere_indices_wp,
                    self._data,
                    self._scene_indices_wp,
                    self._goal_distance_wp,
                    self.goal_radius,
                    self._sphere_margin_wp,
                    self.speed_dt,
                    self.sweep_steps,
                    robot_state.T_world_base.flatten(),
                    robot_state.S_world.reshape((-1, 6, robot_state.S_world.shape[-1])) if values is not None else None,
                    spec_tensors.collision_spheres_link_indices,
                    spec_tensors.link_ancestor_joints_mask,
                    spec_tensors.column_joint_starts,
                    spec_tensors.column_joint_indices,
                    spec_tensors.column_joint_weights,
                    self._active_cols_wp,
                    self.residual_weight,
                    self.frame_sphere_mask,
                    self.robot.spec.num_actuated_joints,
                    threads,
                    _SWEPT_LANES if cuda else 1,
                    row_offset,
                    nnz_offset,
                    None,
                ],
                outputs=[out_residual, values],
                block_dim=threads if cuda else 256,
                device=robot_state.q.device,
            )

    @property
    def _fused(self) -> bool:
        """Fused on primitives, or unswept on primitives and plain meshes."""
        plain = all(g[1] <= MESH and not g[2] for g in self._key)
        return bool(self._key) and plain and (self.sweep_steps == 0 or all(g[1] < MESH for g in self._key))

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items: a frame's spheres."""
        return len(self._sphere_indices_np) if self._fused else 0

    def get_reach(self, layout: FusedLayout) -> int:
        """A frame's swept cost reads its neighbors' spheres."""
        return max(1, super().get_reach(layout))

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """A frame's world spheres, its neighbors' read past its own (`item_rows`)."""
        return (
            layout.item_rows_memory(0, staged=len(self._sphere_indices_np), reach=1, per_block=True)
            if self._key
            else (0, 0)
        )

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Each sphere's joint, center on it and link, the scene and weights; primitives or plain meshes."""
        if layout.blocks != self.num_frames or not self.active:
            return None
        if layout.accumulate == "gauss_newton" and self.sweep_steps > 0 and self.speed_dt is None:
            return None  # (a swept sphere's row moves its segment's both frames)
        if not self._key:  # an empty scene: no rows
            return ()
        if not self._fused:
            return None
        if self.device is None:
            self.init_buffers(state.device)
        spec, device = state.spec, state.device
        sg = self._sphere_indices_np
        links = np.asarray(spec.collision_spheres_link_indices)[sg]
        offset = spec.link_parent_actuated_joint_transforms_matrix[links]
        centers = np.einsum("nij,nj->ni", offset[:, :3, :3], np.asarray(spec.local_collision_sphere_centers)[sg])
        var_values = layout.var_values  # the motion plan's step: its `TimingVar`, data the terms read
        dt = var_values.get(VarKey.TIMING).dt if VarKey.TIMING in var_values else self.speed_dt
        args = _FusedSweptArgs()
        args.sph_thread = wp.array(spec.link_parent_actuated_joint_indices[links], dtype=wp.int32, device=device)
        radii = np.asarray(spec.collision_sphere_radii, np.float32)[sg]
        args.sph = wp.array(np.c_[centers + offset[:, :3, 3], radii].astype(np.float32), dtype=wp.vec4, device=device)
        args.sph_link = wp.array(links.astype(np.int32), dtype=wp.int32, device=device)
        args.d, args.scene_indices = self._data, self._scene_indices_wp
        args.goal_distance, args.goal_radius = self._goal_distance_wp, float(self.goal_radius)
        args.sphere_margin, args.speed_dt, args.residual_weight = self._sphere_margin_wp, dt, self.residual_weight
        if args.speed_dt is None:  # the per-sphere rows: no speed metric
            args.speed_dt = self._goal_distance_wp
        args.frame_sphere_mask = self.frame_sphere_mask
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """Its spheres, scene key, sweep steps, speed metric, penalty and active columns (None: every one)."""
        cols = None if len(self._active_cols_np) == state.spec.num_actuated_joints else tuple(self._active_cols_np)
        static = (len(self._sphere_indices_np), self._key, int(self.sweep_steps), self.speed_dt is not None)
        return (*static, int(self._penalty_mode), cols)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """A frame's spheres as the unfused kernels: a row each (its next frame's slope in it), or the speed metric."""
        NS, GEO, SWEEP_STEPS, SPEED, PENALTY, COLS = static
        F, P, SWEEP = layout.blocks, layout.Points, SWEEP_STEPS > 0
        NEXT = SWEEP and not SPEED  # the next frame's row of each sphere: this frame its segment's start
        best_sample, swept = _best_sample_func(GEO), _swept_groups_func(GEO, 0, 0, wp.array(dtype=wp.vec4))

        def setup(p: _FusedSweptArgs, k: Any) -> wp.vec4i:  # its batch element, frame, batch and scene
            B, b, f = k.num_problems // F, k.problem // F, k.problem % F
            return wp.vec4i(b, f, B, _scene_index_func(p.scene_indices, B, b, f))

        def value(p: _FusedSweptArgs, k: Any, ctx: wp.vec4i, j: int) -> wp.vec4:  # sphere j's world center, radius
            T = joint_pose(k, p.sph_thread[j])
            c = p.sph[j]
            pw = quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), wp.vec3(c[0], c[1], c[2]))
            return wp.vec4(pw[0] + T[0], pw[1] + T[1], pw[2] + T[2], c[3])

        def scan(p: _FusedSweptArgs, k: Any, ctx: wp.vec4i, i: int, v: Any):  # its row: center, residual; slope
            b, f, B, si = ctx[0], ctx[1], ctx[2], ctx[3]
            c1 = v[NS + i]  # this frame's center, the previous frame's and the next's
            p1 = wp.vec3(c1[0], c1[1], c1[2])
            p0 = wp.vec3(p1)
            p2 = wp.vec3(p1)
            if f > 0:
                c0 = v[i]
                p0 = wp.vec3(c0[0], c0[1], c0[2])
            if f < F - 1:
                c2 = v[2 * NS + i]
                p2 = wp.vec3(c2[0], c2[1], c2[2])
            weight = _frame_sphere_weight_func(p.frame_sphere_mask, b, f, i, B) * p.residual_weight[f * NS + i]
            eta = _margin_func(p.goal_distance, p.goal_radius, p.sphere_margin, b, B, i)
            r, g = float(0.0), wp.vec3()  # its residual, its derivative along p1
            if wp.static(SPEED):  # the frame's swept, speed-scaled cost (`swept_frame_kernel`): r = weight sqrt(cost)
                w = c1[3] + eta
                back_gap, _normal = sphere_distance_func(p0, 0.0, p1, 2.0 * w)  # the gaps between the spheres
                fwd_gap, _normal = sphere_distance_func(p1, 0.0, p2, 2.0 * w)
                back_dist = wp.where(f > 0, wp.max(0.0, back_gap), 0.0)
                fwd_dist = wp.where(f < F - 1, wp.max(0.0, fwd_gap), 0.0)
                total = wp.vec4(0.0)
                if weight != 0.0:
                    # every sample lies within half a segment of p1: an object past `reach` adds nothing
                    reach = w + 0.5 * wp.max(back_dist + 2.0 * w, fwd_dist + 2.0 * w)
                    total = swept(
                        p0, p1, p2, w, eta, back_dist, fwd_dist, reach, p.d, si, SWEEP_STEPS, 0, 1, 0, p.sph, total
                    )
                    if total[0] > 0.0 and back_dist > 0.0 and fwd_dist > 0.0:
                        dt = p.speed_dt[b // wp.max(1, B // p.speed_dt.shape[0])]
                        total = _speed_metric_func(total[0], wp.vec3(total[1], total[2], total[3]), p0, p1, p2, dt)
                r = weight * wp.sqrt(wp.max(total[0], 0.0))
                g = wp.where(r != 0.0, 0.5 * weight * weight / r, 0.0) * wp.vec3(total[1], total[2], total[3])
            elif weight != 0.0:  # the sphere's row: its segment's deepest sample
                hit = best_sample(p0, p1, c1[3], eta, SWEEP and f > 0, SWEEP_STEPS, PENALTY, p.d, si)
                pen = collision_penalty_func(hit[0] - c1[3], eta, PENALTY, False, 0.0)
                r = weight * pen[0]
                g = (weight * pen[1] * hit[4]) * wp.vec3(hit[1], hit[2], hit[3])
            if wp.static(NEXT):  # the next frame's row r_n, g_n (this frame its start): r g + r_n g_n here, one row
                rn, gn = float(0.0), wp.vec3()
                if f < F - 1:
                    wn = _frame_sphere_weight_func(p.frame_sphere_mask, b, f + 1, i, B)
                    wn *= p.residual_weight[(f + 1) * NS + i]
                    if wn != 0.0:
                        sin = _scene_index_func(p.scene_indices, B, b, f + 1)
                        hit = best_sample(p1, p2, c1[3], eta, True, SWEEP_STEPS, PENALTY, p.d, sin)
                        pen = collision_penalty_func(hit[0] - c1[3], eta, PENALTY, False, 0.0)
                        rn = wn * pen[0]
                        gn = (wn * pen[1] * (1.0 - hit[4])) * wp.vec3(hit[1], hit[2], hit[3])
                keep = wp.where(r != 0.0, 1, wp.where(rn != 0.0 and wp.length_sq(gn) > 0.0, 2, 0))
                if r != 0.0:
                    g += (rn / r) * gn
                else:  # its derivative alone: r = 1 (not counted), g = r_n g_n
                    g = rn * gn
                r = wp.where(r != 0.0, r, 1.0)
            else:
                keep = r != 0.0
            return keep, wp.vec4(p1[0], p1[1], p1[2], r), wp.vec4(g[0], g[1], g[2], 0.0)

        def row(p: _FusedSweptArgs, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any):  # r, its derivative along g at p1
            d = link_points(k, P(), p.sph_link[i], 1.0, wp.vec3(a[0], a[1], a[2]))
            return a[3], link_points_done(k, d, wp.vec3(b[0], b[1], b[2]))

        return layout.item_rows(
            setup, scan, row, NS, _FusedSweptArgs, static, stage=(value, NS, 1), columns=COLS, local=True,
            partial=NEXT, root_sum_square=SPEED, per_block=True,
        )  # fmt: skip

    def _scene_rows(self, scene_indices: wp.array) -> wp.array:
        """Scenes shaped `(batch,)` or `(batch, frames)` as the kernels' `(batch, frames or 1)` rows."""
        if scene_indices.dtype != wp.int32 or scene_indices.ndim not in (1, 2):
            raise TypeError("scene_indices must be a 1D or 2D wp.int32 array.")
        if scene_indices.ndim == 2 and scene_indices.shape[1] != self.num_frames:
            raise ValueError(f"2D scene_indices must have shape (batch, {self.num_frames}).")
        return scene_indices.reshape((scene_indices.shape[0], scene_indices.size // scene_indices.shape[0]))

    def set_scene_indices(self, scene_indices: wp.array):
        """Set scenes shaped `(batch,)` or per-frame scenes shaped `(batch, frames)`."""
        rows = self._scene_rows(scene_indices)
        self._scene_indices_arg = rows
        if self.device is not None:
            if scene_indices.device != wp.get_device(self.device):
                raise ValueError(f"scene_indices must be on {wp.get_device(self.device)}, got {scene_indices.device}.")
            if self._scene_indices_wp is None or rows.shape != self._scene_indices_wp.shape:
                # resizing replaces the stable buffer; only safe before graph capture
                self._scene_indices_wp = wp.clone(rows)
            else:
                wp.copy(self._scene_indices_wp, rows)

    def compute_weighted_cost_and_gradient(
        self,
        var_values: "VarValues",
        *args: object,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
        **kwargs: object,
    ):
        """Compute sparse cost and optional gradient with one scene query, reusing the Jacobian's cache."""
        if out_gradient is None:
            sparse_cost_and_gradient(self, var_values, *args, out_cost=out_cost, **kwargs)
            return
        self._build_sparse_gradient_buffers(var_values)
        self.compute_weighted_sparse_jacobian_values(
            var_values,
            out_jacobian_values=self._sparse_jac_buf,
            nnz_offset=0,
            query_penetration=False,  # scoring refreshes penetration; the speed-metric gradient does not read it
            out_residual=self._sparse_residual_buf if self.speed_dt is not None else None,
        )
        if not self._key:
            self.compute_weighted_residual(var_values, out_residual=self._sparse_residual_buf, row_offset=0)
        elif self.speed_dt is None:
            self._cached_residuals(var_values, self._sparse_residual_buf, 0)
        wp.launch(
            kernel=_sparse_cost_deterministic_kernel,
            dim=var_values.batch_size,
            inputs=[self._sparse_residual_buf, out_cost, self.residual_dim],
            device=var_values.device,
        )
        col_offset = var_values.tangent_offset(self.var_key)
        wp.launch(
            kernel=_sparse_gradient_csc_kernel,
            dim=(var_values.batch_size, self._sparse_num_cols),
            inputs=[
                self._sparse_residual_buf,
                self._sparse_jac_buf,
                self._sparse_col_perm,
                self._sparse_col_nnz_starts,
                self._sparse_pattern.row_indices,
                col_offset,
            ],
            outputs=[out_gradient],
            device=var_values.device,
        )

    def fill_residual_and_jacobian(
        self,
        var_values: "VarValues",
        out_residual: wp.array,
        row_offset: int,
        out_jacobian: Optional[wp.array] = None,
        nnz_offset: int = 0,
    ):
        """Fill residuals and sparse values from one shared scene query."""
        if self.direct_gradient and self._key:  # the caches the gradient reads, and the residuals: no values
            self._query_collision_distances(var_values)
            self._cached_residuals(var_values, out_residual, row_offset)
            return
        if out_jacobian is None or not self._key:
            super().fill_residual_and_jacobian(
                var_values, out_residual, row_offset, out_jacobian=out_jacobian, nnz_offset=nnz_offset
            )
            return
        if self.speed_dt is not None:  # the per-frame residual comes with the Jacobian values
            self.compute_weighted_sparse_jacobian_values(
                var_values,
                out_jacobian_values=out_jacobian,
                nnz_offset=nnz_offset,
                query_penetration=False,
                out_residual=out_residual,
                row_offset=row_offset,
            )
            return
        self.compute_weighted_sparse_jacobian_values(
            var_values, out_jacobian_values=out_jacobian, nnz_offset=nnz_offset, query_penetration=False
        )
        self._cached_residuals(var_values, out_residual, row_offset)

    def _cached_residuals(self, var_values: "VarValues", out_residual: wp.array, row_offset: int):
        """The residual rows from the Jacobian query cache."""
        n = self._cache_size
        if self._key:
            wp.launch(
                kernel=cached_residual_kernel,
                dim=(var_values.batch_size, self.num_frames, self.num_spheres),
                inputs=[
                    var_values.get(VarKey.ROBOT).spec_tensors.collision_sphere_radii,
                    self._sphere_indices_wp,
                    self._jac_cache_signed_dist_normal[:n],
                    self._goal_distance_wp,
                    self.goal_radius,
                    self._sphere_margin_wp,
                    self.residual_weight,
                    self.frame_sphere_mask,
                    self._penalty_mode,
                    self.num_frames,
                    self.num_spheres,
                    row_offset,
                ],
                outputs=[out_residual],
                device=var_values.device,
            )

    def compute_weighted_residual(
        self,
        var_values: "VarValues",
        *args: object,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        """Compute trajectory collision residuals for every frame and selected sphere."""
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)
        if not robot_state.is_fk_computed:
            self.robot.forward_kinematics(robot_state)

        kernel_device = out_residual.device if out_residual is not None else self.device
        spec_tensors = robot_state.spec_tensors
        actual_batch = int(robot_state.q.shape[0])
        if out_residual is None:
            out_residual = wp.empty((actual_batch, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        if not self._key:
            wp.launch(
                kernel=zero_collision_rows_kernel,
                dim=(actual_batch, self.residual_dim),
                inputs=[row_offset],
                outputs=[out_residual],
                device=kernel_device,
            )
            return out_residual

        if self.speed_dt is not None:
            self._launch_speed_frames(robot_state, out_residual, row_offset, None, 0)
            return out_residual
        wp.launch(
            kernel=_build_query_kernels(self._key, self.sweep_steps)[0],
            dim=(actual_batch, self.num_frames, self.num_spheres),
            inputs=[
                robot_state.T_world_link,
                spec_tensors.local_collision_sphere_centers,
                spec_tensors.collision_sphere_radii,
                spec_tensors.collision_spheres_link_indices,
                self._sphere_indices_wp,
                self._data,
                self._scene_indices_wp,
                self._goal_distance_wp,
                self.goal_radius,
                self._sphere_margin_wp,
                self.residual_weight,
                self.frame_sphere_mask,
                self._penalty_mode,
                row_offset,
                self.num_spheres,
            ],
            outputs=[out_residual],
            device=kernel_device,
        )
        return out_residual

    def compute_sparse_jacobian_pattern(
        self,
        var_values: "VarValues",
        *args: object,
        offset: int = 0,
        out_row_indices: Optional[wp.array] = None,
        out_col_indices: Optional[wp.array] = None,
        nnz_offset: int = 0,
        **kwargs: object,
    ) -> SparsityPattern:
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)

        kernel_device = robot_state.q.device
        if self.direct_gradient and self._key:
            pattern = SparsityPattern()
            pattern.row_indices = pattern.col_indices = wp.zeros(0, dtype=wp.int32, device=kernel_device)
            return pattern
        num_actuated = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(robot_state.has_floating_base) else 0
        row_cols = self._row_cols_wp
        cols_per_residual = row_cols.shape[1] + base_dim
        blocks = self._jacobian_blocks
        rows_per_frame = self._block_rows // self.num_frames
        block_nnz = (1 + (self.num_frames - 1) * blocks) * rows_per_frame * cols_per_residual
        nnz = block_nnz

        row_indices = (
            wp.empty(nnz, dtype=wp.int32, device=kernel_device) if out_row_indices is None else out_row_indices
        )
        col_indices = (
            wp.empty(nnz, dtype=wp.int32, device=kernel_device) if out_col_indices is None else out_col_indices
        )

        wp.launch(
            kernel=compute_traj_collision_jacobian_pattern_kernel,
            dim=(self.num_frames, rows_per_frame, cols_per_residual * blocks),
            inputs=[
                rows_per_frame,
                row_cols,
                num_actuated + base_dim,
                base_dim,
                blocks,
                offset,
                nnz_offset,
            ],
            outputs=[row_indices, col_indices],
            device=kernel_device,
        )

        pattern = SparsityPattern()
        pattern.row_indices = row_indices
        pattern.col_indices = col_indices
        return pattern

    def add_weighted_gradient(
        self,
        var_values: "VarValues",
        residuals: wp.array,
        row_offset: int,
        gradient: wp.array,
    ):
        """Add this term's Jᵀr at the last fill's caches into `gradient`, by the pushes each link takes."""
        robot_state = var_values.get(VarKey.ROBOT)
        if robot_state.has_floating_base or self.speed_dt is not None:
            raise ValueError("direct_gradient needs a fixed base and no speed metric")
        if not robot_state.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(robot_state)
        spec, device, b = self.robot.spec, robot_state.q.device, int(robot_state.q.shape[0])
        shape = (b, self.num_frames, self._slot_link_wp.shape[0])
        if self._push is None or self._push.shape[0] < b:
            self._push = wp.zeros(shape, dtype=wp_vec6, device=device)
        push = self._push[:b]
        push.zero_()
        n = self._cache_size
        if self._key:
            caches = (
                self._jac_cache_world_center,
                self._jac_cache_signed_dist_normal,
                self._jac_cache_sweep_fraction,
                self._jac_cache_slope,
            )
            wp.launch(
                _link_push_kernel,
                (b, self.num_frames, self.num_spheres),
                [
                    *[c[:n] for c in caches],
                    *(self.residual_weight, residuals, self._sphere_slot_wp, self.num_frames, self.num_spheres),
                    *(self._jacobian_blocks, row_offset),
                ],
                [push],
                device=device,
            )
        wp.launch(
            _push_gradient_kernel,
            (b, self.num_frames, len(self._active_cols_np)),
            [
                *(robot_state.S_world, push, self._active_cols_wp, robot_state.spec_tensors.column_joint_starts),
                robot_state.spec_tensors.column_joint_indices,
                *(robot_state.spec_tensors.column_joint_weights, self._col_slots_wp, self._slot_link_wp),
                *(robot_state.spec_tensors.link_ancestor_joints_mask, var_values.tangent_offset(self.var_key)),
                spec.num_actuated_joints,
            ],
            [gradient],
            device=device,
        )

    def _query_collision_distances(self, var_values: "VarValues"):
        """Fill each geometry's sphere-distance cache for the Jacobian and `accumulate_max_penetration`."""
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)
        if not robot_state.is_fk_computed:
            self.robot.forward_kinematics(robot_state)
        spec_tensors = robot_state.spec_tensors
        b, f, s = int(robot_state.q.shape[0]), self.num_frames, self.num_spheres
        n = self._cache_size = b * f * s
        if self._jac_cache_world_center is None or self._jac_cache_world_center.shape[0] < n:
            device = robot_state.q.device
            self._jac_cache_world_center = wp.empty((n,), dtype=wp.vec3, device=device)
            self._jac_cache_signed_dist_normal = wp.empty((n,), dtype=wp.vec4, device=device)
            self._jac_cache_sweep_fraction = wp.empty((n,), dtype=wp.float32, device=device)
            self._jac_cache_slope = wp.empty((n,), dtype=wp.float32, device=device)
        wp.launch(
            kernel=_build_query_kernels(self._key, self.sweep_steps)[1],
            dim=(b, f, s),
            inputs=[
                robot_state.T_world_link,
                spec_tensors.local_collision_sphere_centers,
                spec_tensors.collision_sphere_radii,
                spec_tensors.collision_spheres_link_indices,
                self._sphere_indices_wp,
                self._data,
                self._scene_indices_wp,
                self.num_spheres,
                self._goal_distance_wp,
                self.goal_radius,
                self._sphere_margin_wp,
                self._penalty_mode,
                self.frame_sphere_mask,
            ],
            outputs=[
                c[:n]
                for c in (
                    self._jac_cache_world_center,
                    self._jac_cache_signed_dist_normal,
                    self._jac_cache_sweep_fraction,
                    self._jac_cache_slope,
                )
            ],
            device=robot_state.q.device,
        )

    def compute_weighted_sparse_jacobian_values(
        self,
        var_values: "VarValues",
        *args: object,
        out_jacobian_values: Optional[wp.array] = None,
        offset: int = 0,
        nnz_offset: int = 0,
        query_penetration: bool = True,  # False: skip the penetration query only scoring reads
        out_residual: Optional[wp.array] = None,  # speed metric: the residual too, from the same launch
        row_offset: int = 0,
        **kwargs: object,
    ) -> wp.array:
        """Compute sparse trajectory collision Jacobian values, caching each geometry's sphere centers and normals."""
        robot_state = var_values.get(VarKey.ROBOT)
        if self.device is None:
            self.init_buffers(robot_state.q.device)
        if not robot_state.is_fk_computed:
            self.robot.forward_kinematics(robot_state)
        if not robot_state.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(robot_state)

        kernel_device = robot_state.q.device
        spec_tensors = robot_state.spec_tensors
        num_actuated = self.robot.spec.num_actuated_joints
        base_dim = 6 if bool(robot_state.has_floating_base) else 0
        row_cols = self._row_cols_wp
        cols_per_residual = row_cols.shape[1] + base_dim
        blocks = self._jacobian_blocks
        block_nnz = (1 + (self.num_frames - 1) * blocks) * (self._block_rows // self.num_frames) * cols_per_residual
        nnz = block_nnz
        b, f, s = int(robot_state.q.shape[0]), self.num_frames, self.num_spheres

        if out_jacobian_values is None:
            out_jacobian_values = wp.empty((b, nnz), dtype=wp.float32, device=kernel_device)

        if not self._key:
            wp.launch(
                kernel=zero_collision_rows_kernel,
                dim=(b, nnz),
                inputs=[nnz_offset],
                outputs=[out_jacobian_values],
                device=kernel_device,
            )
            return out_jacobian_values
        # leave locked columns stale because the optimizer masks them after assembly

        if self.speed_dt is None or query_penetration:
            self._query_collision_distances(var_values)
        if self.speed_dt is not None:
            self._launch_speed_frames(robot_state, out_residual, row_offset, out_jacobian_values, nnz_offset)
            return out_jacobian_values
        n = self._cache_size
        caches = (
            self._jac_cache_world_center,
            self._jac_cache_signed_dist_normal,
            self._jac_cache_sweep_fraction,
            self._jac_cache_slope,
        )
        wp.launch(
            kernel=compute_traj_collision_jacobian_cached_kernel,
            dim=(b, f, s, cols_per_residual * blocks),
            inputs=[
                robot_state.T_world_base.flatten(),
                robot_state.S_world.reshape((-1, 6, robot_state.S_world.shape[-1])),
                spec_tensors.collision_spheres_link_indices,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.column_joint_starts,
                spec_tensors.column_joint_indices,
                spec_tensors.column_joint_weights,
                self._sphere_indices_wp,
                row_cols,
                *[c[:n] for c in caches],
                self.residual_weight,
                self.num_spheres,
                f,
                num_actuated,
                base_dim,
                blocks,
                nnz_offset,
            ],
            outputs=[out_jacobian_values],
            device=kernel_device,
        )
        return out_jacobian_values


# --- fused ------------------------------------------------------------------
@wp.struct
class _FusedSweptArgs:
    sph_thread: wp.array1d(dtype=wp.int32)  # each selected sphere's joint thread, -1 the base
    sph: wp.array1d(dtype=wp.vec4)  # its center on that joint's frame, its radius
    sph_link: wp.array1d(dtype=wp.int32)  # its link
    d: SceneData
    scene_indices: wp.array2d(dtype=wp.int32)
    goal_distance: wp.array1d(dtype=wp.float32)
    goal_radius: float
    sphere_margin: wp.array1d(dtype=wp.float32)
    speed_dt: wp.array1d(dtype=wp.float32)
    residual_weight: wp.array1d(dtype=wp.float32)  # (frames * spheres)
    frame_sphere_mask: wp.array3d(dtype=wp.bool)


_vec5 = wp.types.vector(length=5, dtype=wp.float32)


@lru_cache(maxsize=None)
def _best_sample_func(groups: tuple) -> Any:
    """`best(prev, center, radius, eta, sweep, steps, penalty_mode, data, scene) -> (dist, normal, fraction)`."""
    closest = scene_closest_func(groups)

    def best(
        prev: wp.vec3, center: wp.vec3, radius: float, eta: float, sweep: bool, steps: int, penalty_mode: int,
        d: SceneData, si: int,
    ) -> _vec5:  # fmt: skip
        """The segment's largest-residual sample, as the Jacobian pass caches it: distance, normal, sweep fraction."""
        hit = closest(d, center, 1e6, si, True, False)
        sample = wp.vec3(center)  # (a copy: the loop reassigns it, and a tuple assignment would alias `center`)
        fraction = float(1.0)
        if sweep:
            segment, _normal = sphere_distance_func(prev, 0.0, center, 0.0)  # the distance the sphere moves
            if penalty_mode == PENALTY_SURFACE_DISTANCE or hit.dist < radius + eta + segment:
                top = collision_penalty_func(hit.dist - radius, eta, penalty_mode, False, 0.0)[0]
                for step in range(steps):
                    t = float(step + 1) / float(steps + 1)
                    p = prev + t * (center - prev)
                    candidate = closest(d, p, 1e6, si, True, False)
                    residual = collision_penalty_func(candidate.dist - radius, eta, penalty_mode, False, 0.0)[0]
                    if residual > top:
                        top = residual
                        hit = candidate
                        sample = p
                        fraction = t
        grad = closest_point_normal_func(sample, hit.closest, hit.dist, hit.normal, 1.0e-8)
        return _vec5(hit.dist, grad[0], grad[1], grad[2], fraction)

    best.__name__ = best.__qualname__ = f"_best_sample_{zlib.crc32(repr(groups).encode()):x}"
    return wp.func(best)


@lru_cache(maxsize=None)
def _swept_groups_func(groups: tuple, stage: int, boxes: int, shared: Any) -> Any:
    """`swept(p0, p1, p2, w, eta, back, fwd, reach, d, si, steps, sub, step, staged, shared, total)`: plus its costs.

    Args:
        groups: Each static group's `(index, type, sdf, pose, scale)`, `WarpScene.key`.
        stage: The first group's world boxes staged in shared memory (0: none).
        boxes: Where the staged boxes start in shared memory.
        shared: The type of the block's shared vec4s (unstaged: any vec4 array).
    """
    # the groups before the last, then the last (no loop: each `wp.static` resolves at definition, not codegen)
    grp, kind, _sdf, pose, scale = groups[-1]
    cost = _swept_object_cost_func(*groups[-1][1:])
    chained = len(groups) > 1  # (alone, `rest` is a stand-in: `wp.static(None)` would resolve only at codegen)
    rest = _swept_groups_func(groups[:-1], stage, boxes, shared) if chained else cost

    def swept(
        p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, w: float, eta: float, back_dist: float, fwd_dist: float, reach: float,
        d: SceneData, si: int, sweep_steps: int, sub: int, step: int, staged: int, shared_vec4: shared, total: wp.vec4,
    ) -> wp.vec4:  # fmt: skip
        """Scene `si`'s objects' swept costs, in pairs `sub`, `sub + step`, ... within `reach`, added to `total`."""
        if wp.static(chained):
            total = wp.static(rest)(
                p0, p1, p2, w, eta, back_dist, fwd_dist, reach, d, si,
                sweep_steps, sub, step, staged, shared_vec4, total,
            )  # fmt: skip
        first = d.offsets[grp, si]
        count = d.offsets[grp, si + 1] - first
        for i in range(2 * sub, count, 2 * step):  # two objects at a time: their staged world boxes' tests independent
            near = int(0)
            for e in range(2):  # no nearer than `reach`, skipped
                far = bool(False)
                if wp.static(stage > 0):
                    j = wp.min(i + e, wp.max(staged - 1, 0))
                    lo, hi = shared_vec4[boxes + 2 * j], shared_vec4[boxes + 2 * j + 1]
                    gap = aabb_distance_func(p1, wp.vec3(lo[0], lo[1], lo[2]), wp.vec3(hi[0], hi[1], hi[2]))
                    far = i + e < staged and gap >= reach
                near |= wp.where(i + e < count and not far, 1 << e, 0)
            for e in range(2):
                obj = first + i + e
                if (near >> e) & 1 != 0:
                    if wp.static(kind == BOX and not scale):  # (samples in its frame)
                        T_obj_world = wp.mat44()
                        if wp.static(pose):
                            T_obj_world = d.inv_pose[obj]
                        sum_pt = _swept_box_cost_func(
                            p0, p1, p2, w, eta, back_dist, fwd_dist, reach, d.size[obj],
                            T_obj_world, wp.static(pose), sweep_steps,
                        )  # fmt: skip
                    else:
                        sum_pt = wp.static(cost)(p0, p1, p2, w, eta, back_dist, fwd_dist, reach, d, obj, sweep_steps)
                    if sum_pt[0] > 0.0:
                        total += sum_pt
        return total

    name = f"_swept_groups_{zlib.crc32(repr((groups, stage, boxes)).encode()):x}"
    swept.__name__ = swept.__qualname__ = name
    return wp.func(swept)
