# pyright: reportCallIssue=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportIncompatibleVariableOverride=false
"""Robot self-collision residuals using spheres, capsules or convex geoms."""

from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Sequence, Set, Tuple, Union, cast

import numpy as np
import trimesh
import warp as wp

from robokit.costs.robot_cost import RobotCost
from robokit.geom import WarpScene
from robokit.geom.sdf_kernels import capsule_bounding_sphere_func, capsule_distance_func, sphere_distance_func
from robokit.lie.se3_kernels import se3_apply_func
from robokit.opt.fused import FusedCost, FusedLayout
from robokit.opt.optimizer import GradientCost, Packed
from robokit.opt.var_values import VarValues
from robokit.robo.fused import joint_pose, link_points, link_points_done
from robokit.robo.robot_kernels import accumulate_point_jacobian_func, transform_link_points_kernel
from robokit.robo.robot_spec import CollisionGeom, JointType
from robokit.robo.robot_state import RobotState
from robokit.utils.warp_utils import wp_device_type, wp_vec7


if TYPE_CHECKING:
    from robokit.robo.robot import Robot
    from robokit.robo.robot_spec import RobotSpec
    from robokit.robo.robot_state import RobotState


# --- public API -------------------------------------------------------------
def compute_active_collision_pairs(
    spec: "RobotSpec",
    ignored_link_pairs: Optional[Set[Tuple[int, int]]] = None,
    geom_link_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute non-rigid, non-adjacent collision-geometry pairs.

    Args:
        spec: Robot specification.
        ignored_link_pairs: Explicit link pairs to skip instead of adjacency filtering.
        geom_link_indices: Link index per geometry, the spheres' by default; `arange(num_links)` for a capsule per link.

    Returns:
        Geometry index pairs, shape `[num_pairs, 2]`.
    """
    sphere_link = spec.collision_spheres_link_indices if geom_link_indices is None else geom_link_indices
    num_links = len(spec.link_parent_joint_indices)
    if ignored_link_pairs is not None:
        skip = np.eye(num_links, dtype=bool)  # skip[a, b]: never test links a and b against each other
        for la, lb in ignored_link_pairs:
            skip[la, lb] = skip[lb, la] = True
    else:
        joint_types, parent_joints = spec.joint_types, spec.parent_joint_indices

        def _get_nonfixed_ancestor(j: int) -> int:
            while j >= 0 and joint_types[j] == JointType.FIXED:
                j = int(parent_joints[j])
            return j

        # links welded to the same moving body, or on bodies one joint apart, never collide
        body_of = np.array([_get_nonfixed_ancestor(int(j)) for j in spec.link_parent_joint_indices], dtype=np.int32)
        skip = body_of[:, None] == body_of[None, :]
        for j in range(len(joint_types)):
            if joint_types[j] != JointType.FIXED:
                child, parent = body_of == j, body_of == _get_nonfixed_ancestor(int(parent_joints[j]))
                skip |= np.outer(child, parent) | np.outer(parent, child)

    i, j = np.triu_indices(len(sphere_link), k=1)
    keep = ~skip[sphere_link[i], sphere_link[j]]
    return np.stack([i[keep], j[keep]], axis=1).astype(np.int32)


# --- device code ------------------------------------------------------------
@wp.func
def _penalty_func(surface_dist: float, margin: float, use_sqrt: wp.bool, eps: float) -> wp.vec2:
    """`max(margin - d, 0)`, or its square root offset by `eps` when `use_sqrt`, and its derivative in `d`."""
    penalty = wp.vec2(wp.float32(0.0), wp.float32(0.0))
    if surface_dist < margin:
        penalty = wp.vec2(margin - surface_dist, wp.float32(-1.0))
    if use_sqrt:
        residual = wp.sqrt(penalty[0] + eps)
        derivative = penalty[1]
        if penalty[0] > wp.float32(0.0):
            derivative = penalty[1] * (wp.float32(0.5) / residual)
        penalty = wp.vec2(residual, derivative)
    return penalty


@wp.kernel
def _compute_link_pair_penetration_kernel(
    link_bounding_sphere_centers_world: wp.array2d(dtype=wp.vec3),
    link_bounding_sphere_radii: wp.array1d(dtype=wp.float32),
    link_pair_indices: wp.array2d(dtype=wp.int32),
    margin: float,
    penetration_out: wp.array2d(dtype=wp.float32),
):
    instance, link_pair_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    link_a = link_pair_indices[link_pair_idx, 0]
    link_b = link_pair_indices[link_pair_idx, 1]
    surface, _normal = sphere_distance_func(
        link_bounding_sphere_centers_world[instance, link_a],
        link_bounding_sphere_radii[link_a],
        link_bounding_sphere_centers_world[instance, link_b],
        link_bounding_sphere_radii[link_b],
    )
    penetration_out[instance, link_pair_idx] = wp.float32(margin) - surface


@wp.kernel
def _reset_selection_kernel(
    max_k: int,
    selected_link_pair_out: wp.array2d(dtype=wp.int32),
    selected_count: wp.array1d(dtype=wp.int32),
):
    # reset one selection slot per thread
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    selected_link_pair_out[instance, k] = -1
    if k == 0:
        selected_count[instance] = 0


@wp.func
def _compute_pair_shuffle_key_func(penetration: float, pair_idx: int) -> float:
    # keep selection repeatable for the same configuration
    return wp.randf(wp.rand_init(wp.int32(penetration * wp.float32(1000.0)), pair_idx))


@wp.kernel
def _select_active_link_pairs_kernel(
    link_pair_penetration: wp.array2d(dtype=wp.float32),
    max_k: int,
    selected_link_pair_out: wp.array2d(dtype=wp.int32),
    selected_count: wp.array1d(dtype=wp.int32),
):
    # let penetrating pairs claim available slots
    instance, l = wp.tid()  # pyright: ignore[reportAssignmentType]
    if link_pair_penetration[instance, l] <= wp.float32(0.0):
        return
    slot = wp.atomic_add(selected_count, instance, 1)
    if slot < max_k:
        selected_link_pair_out[instance, slot] = l


@wp.kernel
def _compute_selected_pair_keys_kernel(
    link_pair_penetration: wp.array2d(dtype=wp.float32),
    selected_link_pair: wp.array2d(dtype=wp.int32),
    keys: wp.array2d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    l = selected_link_pair[instance, k]
    if l >= 0:
        keys[instance, k] = _compute_pair_shuffle_key_func(link_pair_penetration[instance, l], l)


@wp.kernel
def _sort_selected_link_pairs_kernel(
    selected_link_pair: wp.array2d(dtype=wp.int32),
    keys: wp.array2d(dtype=wp.float32),
    selected_count: wp.array1d(dtype=wp.int32),
    max_k: int,
    sorted_link_pair: wp.array2d(dtype=wp.int32),
):
    # remove nondeterministic atomic claim order: each claimed pair writes itself at its (key, pair) rank
    instance, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    n = wp.min(selected_count[instance], max_k)
    if i >= n:
        sorted_link_pair[instance, i] = -1
        return
    l_i = selected_link_pair[instance, i]
    key_i = keys[instance, i]
    rank = int(0)
    for j in range(n):
        l_j = selected_link_pair[instance, j]
        key_j = keys[instance, j]
        if key_j < key_i or (key_j == key_i and l_j < l_i):
            rank += 1
    sorted_link_pair[instance, rank] = l_i


_PAIR_CHUNKS = 16  # the sphere pairs of one link pair are scanned in this many parallel chunks


@wp.kernel
def _find_chunk_most_penetrating_pair_kernel(
    selected_link_pair: wp.array2d(dtype=wp.int32),
    link_pair_offsets: wp.array1d(dtype=wp.int32),
    sorted_pair_indices: wp.array2d(dtype=wp.int32),
    world_centers: wp.array2d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    chunk_surface: wp.array3d(dtype=wp.float32),
    chunk_pair: wp.array3d(dtype=wp.int32),
):
    instance, k, c = wp.tid()  # pyright: ignore[reportAssignmentType]
    l = selected_link_pair[instance, k]
    best_surface = wp.float32(1.0e10)
    best_p = int(-1)
    if l >= 0:
        start = link_pair_offsets[l]
        end = link_pair_offsets[l + 1]
        size = (end - start + chunk_surface.shape[2] - 1) // chunk_surface.shape[2]
        for p in range(start + c * size, wp.min(start + (c + 1) * size, end)):
            i = sorted_pair_indices[p, 0]
            j = sorted_pair_indices[p, 1]
            surface, _normal = sphere_distance_func(
                world_centers[instance, i], radii[i], world_centers[instance, j], radii[j]
            )
            if surface < best_surface:
                best_surface = surface
                best_p = p
    chunk_surface[instance, k, c] = best_surface
    chunk_pair[instance, k, c] = best_p


@wp.kernel
def _find_most_penetrating_sphere_pair_kernel(
    selected_link_pair: wp.array2d(dtype=wp.int32),
    link_pair_offsets: wp.array1d(dtype=wp.int32),
    sorted_pair_indices: wp.array2d(dtype=wp.int32),
    chunk_surface: wp.array3d(dtype=wp.float32),
    chunk_pair: wp.array3d(dtype=wp.int32),
    active_sphere_pairs_out: wp.array3d(dtype=wp.int32),
):
    # the first strict minimum over the chunks, in order, is the first strict minimum over all pairs
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    l = selected_link_pair[instance, k]
    if l < 0:
        active_sphere_pairs_out[instance, k, 0] = -1
        active_sphere_pairs_out[instance, k, 1] = -1
        return
    best_p = link_pair_offsets[l]
    best_surface = wp.float32(1.0e10)
    for c in range(chunk_surface.shape[2]):
        if chunk_surface[instance, k, c] < best_surface:
            best_surface = chunk_surface[instance, k, c]
            best_p = chunk_pair[instance, k, c]
    active_sphere_pairs_out[instance, k, 0] = sorted_pair_indices[best_p, 0]
    active_sphere_pairs_out[instance, k, 1] = sorted_pair_indices[best_p, 1]


@wp.kernel
def _compute_self_collision_residual_kernel(
    active_sphere_pairs: wp.array3d(dtype=wp.int32),
    world_centers: wp.array2d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    idx_i = active_sphere_pairs[instance, k, 0]
    if idx_i < 0:
        out_residual[instance, row_offset + k] = wp.float32(0.0)
        return
    idx_j = active_sphere_pairs[instance, k, 1]
    surface_dist, _normal = sphere_distance_func(
        world_centers[instance, idx_i], radii[idx_i], world_centers[instance, idx_j], radii[idx_j]
    )
    penalty = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)
    out_residual[instance, row_offset + k] = weight * penalty[0]


@wp.kernel
def _compute_self_collision_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    world_centers: wp.array2d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    sphere_link_indices: wp.array1d(dtype=wp.int32),
    active_sphere_pairs: wp.array3d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joint_actuated_columns: wp.array1d(dtype=wp.int32),
    joint_actuated_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    idx_i = active_sphere_pairs[instance, k, 0]
    if idx_i < 0:
        return  # buffer is zero-init; nothing to write
    idx_j = active_sphere_pairs[instance, k, 1]

    center_i = world_centers[instance, idx_i]
    center_j = world_centers[instance, idx_j]
    surface_dist, normal = sphere_distance_func(center_i, radii[idx_i], center_j, radii[idx_j])
    if wp.float32(margin) - surface_dist <= wp.float32(0.0):
        return  # buffer is zero-init

    scale = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)[1]
    weighted_scale = weight * scale

    row = row_offset + k
    link_i = sphere_link_indices[idx_i]
    link_j = sphere_link_indices[idx_j]
    accumulate_point_jacobian_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        joint_actuated_columns,
        joint_actuated_weights,
        has_floating_base,
        instance,
        link_i,
        center_i,
        link_j,
        center_j,
        -normal,
        weighted_scale,
        out_jacobian,
        row,
        0,
    )


@wp.kernel
def _compute_capsule_link_pair_penetration_kernel(
    a_world: wp.array2d(dtype=wp.vec3),
    b_world: wp.array2d(dtype=wp.vec3),
    capsule_radii: wp.array1d(dtype=wp.float32),
    link_pair_indices: wp.array2d(dtype=wp.int32),
    margin: float,
    penetration_out: wp.array2d(dtype=wp.float32),
):
    # broad-phase capsule link pairs with bounding spheres
    instance, lp = wp.tid()  # pyright: ignore[reportAssignmentType]
    li = link_pair_indices[lp, 0]
    lj = link_pair_indices[lp, 1]
    center_i, bound_i = capsule_bounding_sphere_func(a_world[instance, li], b_world[instance, li], capsule_radii[li])
    center_j, bound_j = capsule_bounding_sphere_func(a_world[instance, lj], b_world[instance, lj], capsule_radii[lj])
    surface, _normal = sphere_distance_func(center_i, bound_i, center_j, bound_j)
    penetration_out[instance, lp] = wp.float32(margin) - surface


@wp.kernel
def _compute_capsule_self_collision_residual_kernel(
    selected_link_pair: wp.array2d(dtype=wp.int32),
    link_pair_indices: wp.array2d(dtype=wp.int32),
    a_world: wp.array2d(dtype=wp.vec3),
    b_world: wp.array2d(dtype=wp.vec3),
    capsule_radii: wp.array1d(dtype=wp.float32),
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    lp = selected_link_pair[instance, k]
    if lp < 0:
        out_residual[instance, row_offset + k] = wp.float32(0.0)
        return
    li = link_pair_indices[lp, 0]
    lj = link_pair_indices[lp, 1]
    surface_dist, _x_i, _x_j, _normal = capsule_distance_func(
        a_world[instance, li], b_world[instance, li], capsule_radii[li],
        a_world[instance, lj], b_world[instance, lj], capsule_radii[lj],
    )  # fmt: skip
    penalty = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)
    out_residual[instance, row_offset + k] = weight * penalty[0]


@wp.kernel
def _compute_capsule_self_collision_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    selected_link_pair: wp.array2d(dtype=wp.int32),
    link_pair_indices: wp.array2d(dtype=wp.int32),
    a_world: wp.array2d(dtype=wp.vec3),
    b_world: wp.array2d(dtype=wp.vec3),
    capsule_radii: wp.array1d(dtype=wp.float32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joint_actuated_columns: wp.array1d(dtype=wp.int32),
    joint_actuated_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    lp = selected_link_pair[instance, k]
    if lp < 0:
        return  # buffer is zero-init; nothing to write
    link_i = link_pair_indices[lp, 0]
    link_j = link_pair_indices[lp, 1]

    # the envelope theorem gives the point-distance gradient at fixed witness points
    surface_dist, x_i, x_j, normal = capsule_distance_func(
        a_world[instance, link_i], b_world[instance, link_i], capsule_radii[link_i],
        a_world[instance, link_j], b_world[instance, link_j], capsule_radii[link_j],
    )  # fmt: skip
    if wp.float32(margin) - surface_dist <= wp.float32(0.0):
        return  # buffer is zero-init

    scale = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)[1]
    weighted_scale = weight * scale

    accumulate_point_jacobian_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        joint_actuated_columns,
        joint_actuated_weights,
        has_floating_base,
        instance,
        link_i,
        x_i,
        link_j,
        x_j,
        -normal,
        weighted_scale,
        out_jacobian,
        row_offset + k,
        0,
    )


@wp.kernel
def _compute_geom_link_pair_penetration_kernel(
    dist: wp.array2d(dtype=wp.float32),
    link_pair_offsets: wp.array1d(dtype=wp.int32),
    margin: float,
    penetration_out: wp.array2d(dtype=wp.float32),
    deepest_pair_out: wp.array2d(dtype=wp.int32),
):
    # each link pair's deepest geom pair, among the geom pairs sorted by link pair
    instance, lp = wp.tid()  # pyright: ignore[reportAssignmentType]
    best = link_pair_offsets[lp]
    for p in range(best + 1, link_pair_offsets[lp + 1]):
        if dist[instance, p] < dist[instance, best]:
            best = p
    penetration_out[instance, lp] = wp.float32(margin) - dist[instance, best]
    deepest_pair_out[instance, lp] = best


@wp.kernel
def _compute_geom_self_collision_residual_kernel(
    selected_link_pair: wp.array2d(dtype=wp.int32),
    deepest_pair: wp.array2d(dtype=wp.int32),
    dist: wp.array2d(dtype=wp.float32),
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_residual: wp.array2d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    lp = selected_link_pair[instance, k]
    if lp < 0:
        out_residual[instance, row_offset + k] = wp.float32(0.0)
        return
    surface_dist = dist[instance, deepest_pair[instance, lp]]
    penalty = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)
    out_residual[instance, row_offset + k] = weight * penalty[0]


@wp.kernel
def _compute_geom_self_collision_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    selected_link_pair: wp.array2d(dtype=wp.int32),
    deepest_pair: wp.array2d(dtype=wp.int32),
    sorted_pair_indices: wp.array2d(dtype=wp.int32),
    geom_link: wp.array1d(dtype=wp.int32),
    dist: wp.array2d(dtype=wp.float32),
    point_i: wp.array2d(dtype=wp.vec3),
    point_j: wp.array2d(dtype=wp.vec3),
    normal: wp.array2d(dtype=wp.vec3),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joint_actuated_columns: wp.array1d(dtype=wp.int32),
    joint_actuated_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    row_offset: int,
    out_jacobian: wp.array3d(dtype=wp.float32),
):
    instance, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    lp = selected_link_pair[instance, k]
    if lp < 0:
        return  # buffer is zero-init; nothing to write
    p = deepest_pair[instance, lp]
    penetration = wp.float32(margin) - dist[instance, p]
    if penetration <= wp.float32(0.0):
        return  # buffer is zero-init
    # the contact's points move along its normal: d(distance) = -normal . (velocity of point i - velocity of point j)
    weighted_scale = weight * _penalty_func(dist[instance, p], wp.float32(margin), use_sqrt, eps)[1]
    accumulate_point_jacobian_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        joint_actuated_columns,
        joint_actuated_weights,
        has_floating_base,
        instance,
        geom_link[sorted_pair_indices[p, 0]],
        point_i[instance, p],
        geom_link[sorted_pair_indices[p, 1]],
        point_j[instance, p],
        -normal[instance, p],
        weighted_scale,
        out_jacobian,
        row_offset + k,
        0,
    )


@wp.kernel
def _compute_link_sphere_cost_and_gradient_kernel(
    S_world: wp.array3d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    world_centers: wp.array2d(dtype=wp.vec3),
    radii: wp.array1d(dtype=wp.float32),
    pair_indices: wp.array2d(dtype=wp.int32),
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joint_actuated_columns: wp.array1d(dtype=wp.int32),
    joint_actuated_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: wp.bool,
    margin: float,
    weight: float,
    use_sqrt: wp.bool,
    eps: float,
    col_offset: int,
    out_cost: wp.array1d(dtype=wp.float32),
    out_gradient: wp.array3d(dtype=wp.float32),  # [batch, 1, columns]
):
    instance, pair_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    link_i = pair_indices[pair_idx, 0]
    link_j = pair_indices[pair_idx, 1]
    point_i = world_centers[instance, link_i]
    point_j = world_centers[instance, link_j]
    surface_dist, normal = sphere_distance_func(point_i, radii[link_i], point_j, radii[link_j])
    if wp.float32(margin) - surface_dist <= wp.float32(0.0):
        return

    penalty = _penalty_func(surface_dist, wp.float32(margin), use_sqrt, eps)
    r = weight * penalty[0]
    scale = penalty[1]

    wp.atomic_add(out_cost, instance, wp.float32(0.5) * r * r)

    contribution_factor = weight * scale * r

    accumulate_point_jacobian_func(
        S_world,
        T_world_base,
        link_ancestor_joints_mask,
        joint_actuated_columns,
        joint_actuated_weights,
        has_floating_base,
        instance,
        link_i,
        point_i,
        link_j,
        point_j,
        -normal,
        contribution_factor,
        out_gradient,
        0,
        col_offset,
    )


# --- term -------------------------------------------------------------------
class SelfCollisionCost(RobotCost, FusedCost, GradientCost):
    """Penalize up to `max_active_pairs` link pairs within `margin`, each by its deepest pair of collision geometry.

    Args:
        representation: Collision spheres, a capsule per link, a sphere per link, or convex `geoms` ("geom").
        geoms: "geom" only: `WarpScene.collide` collides them (default: the robot's `spec.collision_geoms`).
        pairs: "geom" only: geom index pairs; by default geoms on links neither welded, one joint apart, nor ignored.

    Example:
        >>> from robokit.costs.cost import VarKey
        >>> from robokit.robo import Robot
        >>> from robokit.robo.robot_spec import RobotSpec
        >>> xml = '<mujoco><worldbody><body name="a"><geom type="box" size=".1 .1 .1"/><body name="b" pos=".15 0 0">'
        >>> xml += '<joint axis="0 0 1"/><geom size=".1"/></body></body></worldbody></mujoco>'
        >>> robot = Robot(RobotSpec.parse(xml, load_meshes=True))
        >>> task = SelfCollisionCost(robot, margin=0.02, representation="geom", filter_adjacent_links=False)
        >>> q = wp.zeros((1, 1), dtype=wp.float32)
        >>> residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: robot.state(q=q)})).numpy()
        >>> round(float(residual.max()), 4)  # the sphere 0.05 deep in the box, plus the margin
        0.07
    """

    row_bounds = True  # (a score's bounds: its rows' logical ones)
    SUPPORTS_AUTODIFF = False  # the pair selection and the capsule kernel give the tape nothing usable

    residual_mode = Packed("abs", static=True)
    margin = Packed(0.0)  # (pairs within it add cost)
    weight = Packed(1.0)
    residual_eps = Packed(0.0)  # (the square-root residual's offset)

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        weight: float = 1.0,
        margin: float = 0.02,
        representation: Literal["sphere", "capsule", "link_sphere", "geom"] = "sphere",
        # link sphere uses one synthesized sphere per link
        link_sphere_radius: Union[float, Literal["auto"]] = "auto",
        link_sphere_center: Literal["bounding", "origin"] = "bounding",
        residual_mode: Literal["abs", "sqrt_abs"] = "abs",
        residual_eps: float = 1e-6,
        filter_adjacent_links: bool = True,
        max_active_pairs: int = 50,
        geoms: Optional[Sequence[CollisionGeom]] = None,
        pairs: Optional[Sequence[Tuple[int, int]]] = None,
        name: str = "",
    ):
        self.name = name
        self.robot = robot
        self.weight = weight
        self.margin = margin
        self.representation = representation
        self.link_sphere_radius = link_sphere_radius
        self.link_sphere_center = link_sphere_center
        self.residual_mode = residual_mode
        self.residual_eps = residual_eps
        self.filter_adjacent_links = filter_adjacent_links
        self.max_active_pairs = max_active_pairs
        self.geoms = geoms
        self.pairs = pairs

        self._device: Optional[wp_device_type] = None
        self._pair_indices_np: Optional[np.ndarray] = None
        self._num_pairs = 0
        self._link_pair_indices_np: Optional[np.ndarray] = None
        self._link_pair_indices_wp: Optional[wp.array] = None
        self._num_link_pairs = 0
        self._link_pair_offsets_np: Optional[np.ndarray] = None
        self._link_pair_offsets_wp: Optional[wp.array] = None
        self._sorted_pair_indices_np: Optional[np.ndarray] = None
        self._sorted_pair_indices_wp: Optional[wp.array] = None
        self._link_pair_penetration_wp: Optional[wp.array] = None
        self._selected_link_pair_wp: Optional[wp.array] = None
        self._selected_count_wp: Optional[wp.array] = None
        self._selected_pair_keys_wp: Optional[wp.array] = None
        self._sorted_link_pair_wp: Optional[wp.array] = None
        self._chunk_surface_wp: Optional[wp.array] = None
        self._chunk_pair_wp: Optional[wp.array] = None
        self._active_sphere_pairs_wp: Optional[wp.array] = None
        self._batch_buffers: Dict[int, Tuple[wp.array, ...]] = {}
        self._pair_indices_wp: Optional[wp.array] = None
        self._link_sphere_centers_local_np: Optional[np.ndarray] = None
        self._link_sphere_centers_local_wp: Optional[wp.array] = None
        self._link_sphere_radii_np: Optional[np.ndarray] = None
        self._link_sphere_radii_wp: Optional[wp.array] = None
        self._link_sphere_centers_world_wp: Optional[wp.array] = None
        self._sphere_revision = -1  # the spec's `sphere_revision` its link spheres hold (`_refresh_radii`)
        self._world_batch = 0
        self._cost_grad_scratch_wp: Optional[wp.array] = None
        self._geom_link_np: Optional[np.ndarray] = None
        self._geom_link_wp: Optional[wp.array] = None
        self._convex: Optional[WarpScene] = None
        self._contact_buffers: Dict[int, Tuple[wp.array, ...]] = {}
        # reuse active pairs between residual and Jacobian calls at the same configuration
        self._selection_valid = False

        if self.robot is None:
            return  # config-time stub
        self.precompute_collision_geometry = self.representation if self.representation in ("sphere", "capsule") else ""
        if self.max_active_pairs < 1:
            raise ValueError("max_active_pairs must be >= 1.")
        spec = self.robot.spec

        if self.representation == "sphere":
            if not spec.has_collision_spheres:
                raise ValueError("Robot has no collision spheres.")
            if len(spec.local_collision_sphere_centers) < 2:
                raise ValueError("Expected at least two collision spheres.")
            geom_link = spec.collision_spheres_link_indices
            candidates = self._geom_pairs(spec, None)
        elif self.representation == "geom":
            self.geoms = list(spec.collision_geoms if self.geoms is None else self.geoms)
            if len(self.geoms) < 2:
                raise ValueError("Expected at least two collision geoms.")
            geom_link = np.array([spec.link_names.index(g.link_name) for g in self.geoms], np.int32)
            self._geom_link_np = geom_link
            given = None if self.pairs is None else np.asarray(self.pairs, np.int32).reshape(-1, 2)
            candidates = self._geom_pairs(spec, geom_link) if given is None else given
        else:
            if self.representation == "capsule" and not spec.has_link_capsules:
                raise ValueError("Robot has no link capsules; load it with load_meshes=True.")
            if self.representation == "link_sphere" and not spec.has_collision_spheres:
                raise ValueError("Robot has no collision spheres (needed for link_sphere bounding geometry).")
            geom_link = np.arange(spec.num_links)
            candidates = self._geom_pairs(spec, geom_link)
            if self.representation == "capsule":
                # drop links without fitted capsules
                radii = spec.link_capsule_radii
                candidates = candidates[(radii[candidates[:, 0]] > 0.0) & (radii[candidates[:, 1]] > 0.0)]

        self._pair_indices_np = candidates.astype(np.int32)
        self._num_pairs = len(self._pair_indices_np)
        self._build_link_pair_csr(self._pair_indices_np, geom_link, spec.num_links)

        self._refresh_radii()  # (link_sphere: `_link_sphere_centers_local_np`, `_link_sphere_radii_np`)

    def _refresh_radii(self):
        """Its link spheres taken anew once the spec's spheres moved (`sphere_revision`), its device arrays in place."""
        spec = self.robot.spec
        if self.representation != "link_sphere" or self._sphere_revision == spec.sphere_revision:
            return
        self._sphere_revision = spec.sphere_revision
        bounding, auto = self.link_sphere_center == "bounding", self.link_sphere_radius == "auto"
        centers = spec.local_link_bounding_sphere_centers if bounding else np.zeros((spec.num_links, 3))
        radii = spec.link_bounding_sphere_radii if auto else np.full(spec.num_links, float(self.link_sphere_radius))
        self._link_sphere_centers_local_np = centers.astype(np.float32)
        self._link_sphere_radii_np = radii.astype(np.float32)
        if self._link_sphere_radii_wp is not None:  # (in place: graphs recorded on them read these)
            cast(wp.array, self._link_sphere_centers_local_wp).assign(self._link_sphere_centers_local_np)
            self._link_sphere_radii_wp.assign(self._link_sphere_radii_np)

    def _geom_pairs(self, spec: "RobotSpec", geom_link_indices: Optional[np.ndarray]) -> np.ndarray:
        """Return candidate geometry pairs: adjacency filter (if on) composed with the spec ignore pairs."""
        # spec pairs only apply while filtering is on: filter_adjacent_links=False still means all pairs
        geom_link = spec.collision_spheres_link_indices if geom_link_indices is None else geom_link_indices
        if self.filter_adjacent_links:
            pairs = compute_active_collision_pairs(spec, geom_link_indices=geom_link_indices)
            ignored = {(int(a), int(b)) for a, b in spec.self_collision_ignored_pairs}
        else:
            i, j = np.triu_indices(len(geom_link), k=1)
            pairs = np.stack([i, j], axis=1).astype(np.int32)
            ignored = set()
        if ignored and len(pairs) > 0:
            ignored_both = ignored | {(j, i) for i, j in ignored}
            link_pairs = [(int(geom_link[i]), int(geom_link[j])) for i, j in pairs]
            keep = [li != lj and (li, lj) not in ignored_both for li, lj in link_pairs]
            pairs = pairs[np.asarray(keep, dtype=bool)]
        return pairs

    def _build_link_pair_csr(self, pairs: np.ndarray, geom_link: np.ndarray, num_links: int):
        """Group geometry pairs by link pair for narrow-phase selection."""
        if len(pairs) == 0:
            self._link_pair_indices_np = np.zeros((0, 2), dtype=np.int32)
            self._num_link_pairs = 0
            self._sorted_pair_indices_np = np.zeros((0, 2), dtype=np.int32)
            self._link_pair_offsets_np = np.zeros((1,), dtype=np.int32)
            return
        li = geom_link[pairs[:, 0]].astype(np.int64)
        lj = geom_link[pairs[:, 1]].astype(np.int64)
        key = np.minimum(li, lj) * num_links + np.maximum(li, lj)
        uniq_key, inverse = np.unique(key, return_inverse=True)
        link_pair_indices = np.empty((len(uniq_key), 2), dtype=np.int32)
        link_pair_indices[:, 0] = (uniq_key // num_links).astype(np.int32)
        link_pair_indices[:, 1] = (uniq_key % num_links).astype(np.int32)
        self._link_pair_indices_np = link_pair_indices
        self._num_link_pairs = len(link_pair_indices)
        order = np.argsort(inverse, kind="stable")
        self._sorted_pair_indices_np = pairs[order].astype(np.int32)
        counts = np.bincount(inverse, minlength=self._num_link_pairs)
        self._link_pair_offsets_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)

    def set_robot(self, robot: "Robot"):
        """Build a config-time stub's collision pairs with the configured settings."""
        SelfCollisionCost.__init__(
            self,
            robot,
            self.weight,
            self.margin,
            self.representation,
            self.link_sphere_radius,
            self.link_sphere_center,
            self.residual_mode,
            self.residual_eps,
            self.filter_adjacent_links,
            self.max_active_pairs,
            self.geoms,
            self.pairs,
        )

    def _init_buffers(self, device: wp_device_type):
        self._device = device
        self._link_pair_indices_wp = wp.from_numpy(self._link_pair_indices_np, dtype=wp.int32, device=device)
        self._link_pair_offsets_wp = wp.from_numpy(self._link_pair_offsets_np, dtype=wp.int32, device=device)
        self._sorted_pair_indices_wp = wp.from_numpy(self._sorted_pair_indices_np, dtype=wp.int32, device=device)

        if self._link_sphere_centers_local_np is not None:
            self._pair_indices_wp = wp.from_numpy(self._pair_indices_np, dtype=wp.int32, device=device)
            self._link_sphere_centers_local_wp = wp.from_numpy(
                self._link_sphere_centers_local_np, dtype=wp.vec3, device=device
            )
            self._link_sphere_radii_wp = wp.from_numpy(self._link_sphere_radii_np, dtype=wp.float32, device=device)
        if self._geom_link_np is not None:
            geoms = self.geoms or []
            self._geom_link_wp = wp.from_numpy(self._geom_link_np, dtype=wp.int32, device=device)
            self._convex = WarpScene(device=device)
            for link, g in zip(self._geom_link_np, geoms):  # a geom a row, on its link
                data = [trimesh.Trimesh(g.vertices)] if g.type == "mesh" else [g.size]
                self._convex.add(g.type, data, poses=np.asarray(g.T_link_geom)[None], frames=[int(link)])

    def _ensure_batch_buffers(self, batch_size: int, device: wp_device_type):
        # Cache each batch width; reallocating during capture frees buffers recorded by line search.
        if batch_size not in self._batch_buffers:
            L, K = max(1, self._num_link_pairs), self.max_active_pairs
            self._batch_buffers[batch_size] = (
                wp.empty((batch_size, L), dtype=wp.float32, device=device),
                wp.empty((batch_size, K), dtype=wp.int32, device=device),
                wp.empty((batch_size,), dtype=wp.int32, device=device),
                wp.empty((batch_size, K, 2), dtype=wp.int32, device=device),
                wp.empty((batch_size, K), dtype=wp.float32, device=device),
                wp.empty((batch_size, K), dtype=wp.int32, device=device),
                wp.empty((batch_size, K, _PAIR_CHUNKS), dtype=wp.float32, device=device),
                wp.empty((batch_size, K, _PAIR_CHUNKS), dtype=wp.int32, device=device),
            )
        (
            self._link_pair_penetration_wp,
            self._selected_link_pair_wp,
            self._selected_count_wp,
            self._active_sphere_pairs_wp,
            self._selected_pair_keys_wp,
            self._sorted_link_pair_wp,
            self._chunk_surface_wp,
            self._chunk_pair_wp,
        ) = self._batch_buffers[batch_size]

    def _select_link_pairs(self, batch_size: int, kernel_device: wp_device_type):
        """Select and sort the active link pairs."""
        wp.launch(
            kernel=_reset_selection_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[self.max_active_pairs],
            outputs=[self._selected_link_pair_wp, self._selected_count_wp],
            device=kernel_device,
        )
        wp.launch(
            kernel=_select_active_link_pairs_kernel,
            dim=(batch_size, self._num_link_pairs),
            inputs=[self._link_pair_penetration_wp, self.max_active_pairs],
            outputs=[self._selected_link_pair_wp, self._selected_count_wp],
            device=kernel_device,
        )
        wp.launch(
            kernel=_compute_selected_pair_keys_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[self._link_pair_penetration_wp, self._selected_link_pair_wp],
            outputs=[self._selected_pair_keys_wp],
            device=kernel_device,
        )
        wp.launch(
            kernel=_sort_selected_link_pairs_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[
                self._selected_link_pair_wp,
                self._selected_pair_keys_wp,
                self._selected_count_wp,
                self.max_active_pairs,
            ],
            outputs=[self._sorted_link_pair_wp],
            device=kernel_device,
        )
        wp.copy(self._selected_link_pair_wp, self._sorted_link_pair_wp)

    def _transform_link_spheres(self, var: "RobotState", kernel_device: wp_device_type):
        """Transform synthesized link spheres, as the spec's spheres are now, to the world frame."""
        self._refresh_radii()
        batch_size = var.batch_size
        num_links = self.robot.spec.num_links
        if self._link_sphere_centers_world_wp is None or self._world_batch != batch_size:
            self._link_sphere_centers_world_wp = wp.empty((batch_size, num_links), dtype=wp.vec3, device=kernel_device)
            self._world_batch = batch_size
        wp.launch(
            kernel=transform_link_points_kernel,
            dim=(batch_size, num_links),
            inputs=[
                var.T_world_link.reshape((batch_size, num_links)),
                self._link_sphere_centers_local_wp,
                var.spec_tensors.link_identity_indices,
            ],
            outputs=[self._link_sphere_centers_world_wp],
            device=kernel_device,
        )

    def _prepare_sphere_geometry(
        self, var: "RobotState", kernel_device: wp_device_type
    ) -> Tuple[wp.array, wp.array, wp.array, wp.array, wp.array]:
        """Return narrow- and broad-phase sphere geometry."""
        spec_tensors = var.spec_tensors
        if self.representation == "link_sphere":
            self._transform_link_spheres(var, kernel_device)
            c, r = self._link_sphere_centers_world_wp, self._link_sphere_radii_wp
            assert c is not None
            assert r is not None
            return c, r, spec_tensors.link_identity_indices, c, r
        if not var.is_collision_spheres_computed:
            self.robot.transform_collision_spheres(var)
        num_links = self.robot.spec.num_links
        return (
            var.collision_sphere_centers_world,
            spec_tensors.collision_sphere_radii,
            spec_tensors.collision_spheres_link_indices,
            var.link_bounding_sphere_centers_world.reshape((var.batch_size, num_links)),
            spec_tensors.link_bounding_sphere_radii,
        )

    def _compute_active_sphere_pairs(
        self,
        var: "RobotState",
        kernel_device: wp_device_type,
        reuse: bool,
        narrow_centers: wp.array,
        narrow_radii: wp.array,
        bound_centers: wp.array,
        bound_radii: wp.array,
    ) -> wp.array:
        """Return the selected sphere pairs, optionally reusing the prior selection."""
        if reuse and self._selection_valid:
            self._selection_valid = False
            assert self._active_sphere_pairs_wp is not None
            return self._active_sphere_pairs_wp

        batch_size = var.batch_size
        self._ensure_batch_buffers(batch_size, kernel_device)
        active_sphere_pairs = self._active_sphere_pairs_wp
        assert active_sphere_pairs is not None

        wp.launch(
            kernel=_compute_link_pair_penetration_kernel,
            dim=(batch_size, self._num_link_pairs),
            inputs=[bound_centers, bound_radii, self._link_pair_indices_wp, self.margin],
            outputs=[self._link_pair_penetration_wp],
            device=kernel_device,
        )
        self._select_link_pairs(batch_size, kernel_device)
        wp.launch(
            kernel=_find_chunk_most_penetrating_pair_kernel,
            dim=(batch_size, self.max_active_pairs, _PAIR_CHUNKS),
            inputs=[
                self._selected_link_pair_wp,
                self._link_pair_offsets_wp,
                self._sorted_pair_indices_wp,
                narrow_centers,
                narrow_radii,
            ],
            outputs=[self._chunk_surface_wp, self._chunk_pair_wp],
            device=kernel_device,
        )
        wp.launch(
            kernel=_find_most_penetrating_sphere_pair_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[
                self._selected_link_pair_wp,
                self._link_pair_offsets_wp,
                self._sorted_pair_indices_wp,
                self._chunk_surface_wp,
                self._chunk_pair_wp,
            ],
            outputs=[active_sphere_pairs],
            device=kernel_device,
        )
        self._selection_valid = True
        return active_sphere_pairs

    def _compute_active_link_pairs(self, var: "RobotState", kernel_device: wp_device_type, reuse: bool) -> wp.array:
        """The selected capsule or geom link pairs, or the prior ones if `reuse`; geoms fill `_contact_buffers`."""
        if reuse and self._selection_valid:
            self._selection_valid = False
            assert self._selected_link_pair_wp is not None
            return self._selected_link_pair_wp

        batch_size = var.batch_size
        num_links = self.robot.spec.num_links
        spec_tensors = var.spec_tensors
        self._ensure_batch_buffers(batch_size, kernel_device)

        if self.representation == "geom":
            if batch_size not in self._contact_buffers:
                P, L = self._num_pairs, max(1, self._num_link_pairs)
                self._contact_buffers[batch_size] = (
                    wp.empty((batch_size, P), dtype=wp.float32, device=kernel_device),
                    *(wp.empty((batch_size, P), dtype=wp.vec3, device=kernel_device) for _ in range(3)),
                    wp.empty((batch_size, L), dtype=wp.int32, device=kernel_device),
                )
            contacts = self._contact_buffers[batch_size]
            self._convex.collide(
                var.T_world_link.reshape((batch_size, num_links)),
                self._sorted_pair_indices_wp,
                self.margin,
                out=contacts[:4],
            )
            wp.launch(
                kernel=_compute_geom_link_pair_penetration_kernel,
                dim=(batch_size, self._num_link_pairs),
                inputs=[contacts[0], self._link_pair_offsets_wp, self.margin],
                outputs=[self._link_pair_penetration_wp, contacts[4]],
                device=kernel_device,
            )
        else:
            wp.launch(
                kernel=_compute_capsule_link_pair_penetration_kernel,
                dim=(batch_size, self._num_link_pairs),
                inputs=[
                    var.link_capsule_endpoint_a_world.reshape((batch_size, num_links)),
                    var.link_capsule_endpoint_b_world.reshape((batch_size, num_links)),
                    spec_tensors.link_capsule_radii,
                    self._link_pair_indices_wp,
                    self.margin,
                ],
                outputs=[self._link_pair_penetration_wp],
                device=kernel_device,
            )
        self._select_link_pairs(batch_size, kernel_device)
        self._selection_valid = True
        assert self._selected_link_pair_wp is not None
        return self._selected_link_pair_wp

    @property
    def residual_dim(self) -> int:
        return self.max_active_pairs

    def get_item_count(self, state: Any, width: int) -> int:
        """Its items: its rows, a selected link pair each; none while its link pairs outnumber its spheres and links."""
        try:
            spec = state.spec  # (a robot state, or a wrapper forwarding to one)
        except AttributeError:
            return 0
        if self.representation != "sphere" or self.robot is None or self.robot.spec is not spec:
            return 0
        return (
            self.max_active_pairs
            if 0 < self._num_link_pairs <= len(spec.collision_sphere_radii) + spec.num_links
            else 0
        )

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        """A problem's spheres and link bounds, its near link pairs (`item_rows`)."""
        spec = state.spec
        if self.representation != "sphere" or self._num_link_pairs == 0:
            return 0, 0
        staged = len(spec.collision_spheres_link_indices) + spec.num_links
        return layout.item_rows_memory(self._num_link_pairs, self.max_active_pairs, staged)

    def fused_args(self, state: Any, layout: FusedLayout) -> Optional[Any]:
        """Its spheres and link bounds (each one's joint, center there), radii (spheres' live), pairs and ranges."""
        spec = state.spec
        if self.representation != "sphere" or self._num_link_pairs == 0:
            return None
        if self.robot is None or self.robot.spec is not spec:
            return None
        if len(set(layout.bounds)) > 1:  # a score's per-row bounds: unfused rows are slots in shuffled order, not pairs
            return None
        sph_link = np.asarray(spec.collision_spheres_link_indices)
        count = np.bincount(sph_link, minlength=spec.num_links)
        together = all(np.ptp(np.nonzero(sph_link == link)[0]) + 1 == count[link] for link in np.unique(sph_link))
        pairs = cast(np.ndarray, self._link_pair_indices_np)
        whole = np.array_equal(np.diff(cast(np.ndarray, self._link_pair_offsets_np)), count[pairs].prod(1))
        if not together or not whole or count.max() > 32:
            return None
        # a link pair's sphere pairs: every sphere of the link listed first against every sphere of the other
        ranges = {int(link): (int(np.argmax(sph_link == link)), int(count[link])) for link in np.unique(sph_link)}
        lpr = []
        for la, lb in pairs.tolist():
            (a, ia), (b, ib) = sorted(((ranges[la], la), (ranges[lb], lb)))
            lpr.append((*a, *b, ia, ib))
        lpr = np.array(lpr, np.int32)
        # each sphere's joint (its thread, -1 the base) and its center on that joint's frame
        joint = spec.link_parent_actuated_joint_indices
        offset = spec.link_parent_actuated_joint_transforms_matrix
        M = offset[sph_link]
        centers = np.einsum("nij,nj->ni", M[:, :3, :3], np.asarray(spec.local_collision_sphere_centers)) + M[:, :3, 3]
        bounds = np.asarray(spec.local_link_bounding_sphere_centers)  # each link's bound, on its joint's frame
        bounds = np.einsum("nij,nj->ni", offset[:, :3, :3], bounds) + offset[:, :3, 3]
        lnk_r = np.asarray(spec.link_bounding_sphere_radii, np.float32)
        device = state.device
        args = _SelfArgs()
        args.sph_thread = wp.array(joint[sph_link], dtype=wp.int32, device=device)
        args.sph = wp.array(np.c_[centers, np.zeros(len(centers))].astype(np.float32), dtype=wp.vec4, device=device)
        # the radii the unfused kernels read: a planner's waypoint masks (-1e9: off) write them
        args.rad = spec.get_tensors(str(device)).collision_sphere_radii
        args.lnk_thread = wp.array(joint, dtype=wp.int32, device=device)
        args.lnk = wp.array(bounds.astype(np.float32), dtype=wp.vec3, device=device)
        args.lnk_r = wp.array(lnk_r, dtype=wp.float32, device=device)
        args.lnk_rb = wp.array(lnk_r + 1e-5, dtype=wp.float32, device=device)
        args.lp = wp.array(pairs.astype(np.int32), dtype=wp.int32, device=device)
        args.lpr = wp.array(lpr, dtype=wp.int32, device=device)
        args.weight, args.margin, args.eps = float(self.weight), float(self.margin), float(self.residual_eps)
        args.sph_link = wp.array(sph_link.astype(np.int32), dtype=wp.int32, device=device)
        return args

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        """The spheres, links, link pairs, rows, the sqrt mode and the most spheres on a link."""
        spec = state.spec
        sph_link = np.asarray(spec.collision_spheres_link_indices)
        smax = int(np.bincount(sph_link, minlength=spec.num_links).max())
        sqrt = self.residual_mode == "sqrt_abs"
        return len(sph_link), spec.num_links, self._num_link_pairs, self.max_active_pairs, sqrt, smax

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Any:
        """A row for each near link pair's closest sphere pair, zero beyond the margin."""
        NSPH, NLNK, NLP, MAXK, SCSQ, SMAX = static
        P = layout.Points

        def setup(p: _SelfArgs, k: Any) -> int:
            return 0

        def value(p: _SelfArgs, k: Any, ctx: int, i: int) -> wp.vec4:  # sphere i, or link i - NSPH's bound, posed
            j = p.lnk_thread[wp.max(i - NSPH, 0)]
            c = wp.vec4(0.0)
            if i < NSPH:
                j = p.sph_thread[i]
                s = p.sph[i]
                c = wp.vec4(s[0], s[1], s[2], p.rad[i])
            else:
                lc = p.lnk[i - NSPH]
                c = wp.vec4(lc[0], lc[1], lc[2], 0.0)
            T = joint_pose(k, j)
            pw = se3_apply_func(T, wp.vec3(c[0], c[1], c[2]))
            return wp.vec4(pw[0], pw[1], pw[2], c[3])

        def scan(p: _SelfArgs, k: Any, ctx: int, q: int, v: Any):  # link pair q: its bounds within the margin
            la = p.lp[q, 0]
            lb = p.lp[q, 1]
            ca = v[NSPH + la]
            cb = v[NSPH + lb]
            pen = p.lnk_r[la] + p.lnk_r[lb] + p.margin - wp.length(wp.vec3(ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]))
            CA = v[NSPH + p.lpr[q, 4]]  # each link's bound (in sphere order) and its reach
            CB = v[NSPH + p.lpr[q, 5]]
            RA = p.lnk_rb[p.lpr[q, 4]] + p.margin
            RB = p.lnk_rb[p.lpr[q, 5]] + p.margin
            return pen > 0.0, wp.vec4(CA[0], CA[1], CA[2], RA), wp.vec4(CB[0], CB[1], CB[2], RB)

        def key(p: _SelfArgs, k: Any, q: int, a: wp.vec4, b: wp.vec4, v: Any, ii: int):
            """The first link's sphere `ii` near the other's bound: its closest sphere pair (the first), its gap."""
            a0 = p.lpr[q, 0]
            b0 = p.lpr[q, 2]
            best = float(wp.static(1.0e8 if SCSQ else 1.0e10))  # (sqrt: none near still a row, sqrt(eps), as unfused)
            bp = a0 * NSPH + b0
            if ii < p.lpr[q, 1]:
                ci = v[a0 + ii]
                if wp.length(wp.vec3(ci[0] - b[0], ci[1] - b[1], ci[2] - b[2])) - ci[3] < b[3]:
                    for jj in range(p.lpr[q, 3]):
                        c2 = v[b0 + jj]
                        d = wp.length(wp.vec3(ci[0] - c2[0], ci[1] - c2[1], ci[2] - c2[2])) - ci[3] - c2[3]
                        if d < best:
                            best = d
                            bp = (a0 + ii) * NSPH + b0 + jj
            return best, bp

        def row(p: _SelfArgs, k: Any, q: int, a: wp.vec4, b: wp.vec4, v: Any, bp: int):
            """The closest sphere pair's penetration past the margin; its derivative along their normal."""
            si = bp // NSPH
            sj = bp % NSPH
            c4i = v[si]
            c4j = v[sj]
            ci3 = wp.vec3(c4i[0], c4i[1], c4i[2])
            cj3 = wp.vec3(c4j[0], c4j[1], c4j[2])
            dv = ci3 - cj3
            dist = wp.length(dv)
            pen = p.margin - (dist - c4i[3] - c4j[3])
            res = wp.max(pen, 0.0)
            drs = wp.where(pen > 0.0, -1.0, 0.0)
            if wp.static(SCSQ):
                res = wp.sqrt(res + p.eps)
                drs = wp.where(pen > 0.0, -0.5 / res, 0.0)
            dc = link_points(k, link_points(k, P(), p.sph_link[si], 1.0, ci3), p.sph_link[sj], -1.0, cj3)
            nrm = dv / wp.max(dist, 1.0e-8)
            return p.weight * res, link_points_done(k, dc, nrm * (p.weight * drs))

        # the first MAXK link pairs whose bounds come within the margin, in order: a row each
        return layout.item_rows(setup, scan, row, NLP, _SelfArgs, static, MAXK, (value, NSPH + NLNK), (key, SMAX))

    def compute_weighted_residual(
        self,
        var_values: VarValues,
        out_residual: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        """Compute self-collision residuals for the most active link pairs, from their closest spheres or capsules."""
        var = var_values.get(self.var_key)
        if self._device is None:
            self._init_buffers(var.q.device)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)

        batch_size = var.batch_size
        kernel_device = out_residual.device if out_residual is not None else self._device
        spec_tensors = var.spec_tensors

        if out_residual is None:
            out_residual = wp.empty((batch_size, self.residual_dim), dtype=wp.float32, device=kernel_device)
            row_offset = 0

        if self._num_pairs == 0 or self._num_link_pairs == 0:
            return out_residual

        use_sqrt = self.residual_mode == "sqrt_abs"
        num_links = self.robot.spec.num_links

        if self.representation == "geom":
            selected_link_pair = self._compute_active_link_pairs(var, kernel_device, reuse=False)
            dist, *_, deepest_pair = self._contact_buffers[batch_size]
            wp.launch(
                kernel=_compute_geom_self_collision_residual_kernel,
                dim=(batch_size, self.max_active_pairs),
                inputs=[
                    selected_link_pair,
                    deepest_pair,
                    dist,
                    self.margin,
                    self.weight,
                    use_sqrt,
                    self.residual_eps,
                    row_offset,
                ],
                outputs=[out_residual],
                device=kernel_device,
            )
            return out_residual

        if self.representation == "capsule":
            if not var.is_capsules_computed:
                self.robot.transform_collision_capsules(var)
            selected_link_pair = self._compute_active_link_pairs(var, kernel_device, reuse=False)
            wp.launch(
                kernel=_compute_capsule_self_collision_residual_kernel,
                dim=(batch_size, self.max_active_pairs),
                inputs=[
                    selected_link_pair,
                    self._link_pair_indices_wp,
                    var.link_capsule_endpoint_a_world.reshape((batch_size, num_links)),
                    var.link_capsule_endpoint_b_world.reshape((batch_size, num_links)),
                    spec_tensors.link_capsule_radii,
                    self.margin,
                    self.weight,
                    use_sqrt,
                    self.residual_eps,
                    row_offset,
                ],
                outputs=[out_residual],
                device=kernel_device,
            )
            return out_residual

        narrow_centers, narrow_radii, _, bound_centers, bound_radii = self._prepare_sphere_geometry(var, kernel_device)
        active_sphere_pairs = self._compute_active_sphere_pairs(
            var, kernel_device, False, narrow_centers, narrow_radii, bound_centers, bound_radii
        )
        wp.launch(
            kernel=_compute_self_collision_residual_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[
                active_sphere_pairs,
                narrow_centers,
                narrow_radii,
                self.margin,
                self.weight,
                use_sqrt,
                self.residual_eps,
                row_offset,
            ],
            outputs=[out_residual],
            device=kernel_device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self,
        var_values: VarValues,
        out_jacobian: Optional[wp.array] = None,
        row_offset: int = 0,
    ) -> wp.array:
        """Compute the analytic self-collision Jacobian, reusing the residual's active pairs when available."""
        var = var_values.get(self.var_key)
        assert var_values.tangent_offset(self.var_key) == 0
        if self._device is None:
            self._init_buffers(var.q.device)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)

        batch_size = var.batch_size
        total_dofs = var.tangent_dim
        kernel_device = out_jacobian.device if out_jacobian is not None else self._device
        spec_tensors = var.spec_tensors

        if out_jacobian is None:
            out_jacobian = wp.zeros(
                (batch_size, self.residual_dim, total_dofs),
                dtype=wp.float32,
                device=kernel_device,
            )
            row_offset = 0

        if self._num_pairs == 0 or self._num_link_pairs == 0:
            return out_jacobian

        use_sqrt = self.residual_mode == "sqrt_abs"
        num_links = self.robot.spec.num_links

        if self.representation == "geom":
            selected_link_pair = self._compute_active_link_pairs(var, kernel_device, reuse=True)
            dist, point_i, point_j, normal, deepest_pair = self._contact_buffers[batch_size]
            wp.launch(
                kernel=_compute_geom_self_collision_jacobian_kernel,
                dim=(batch_size, self.max_active_pairs),
                inputs=[
                    var.S_world,
                    var.T_world_base.flatten(),
                    selected_link_pair,
                    deepest_pair,
                    self._sorted_pair_indices_wp,
                    self._geom_link_wp,
                    dist,
                    point_i,
                    point_j,
                    normal,
                    spec_tensors.link_ancestor_joints_mask,
                    spec_tensors.joint_actuated_columns,
                    spec_tensors.joint_actuated_weights,
                    var.has_floating_base,
                    self.margin,
                    self.weight,
                    use_sqrt,
                    self.residual_eps,
                    row_offset,
                ],
                outputs=[out_jacobian],
                device=kernel_device,
            )
            return out_jacobian

        if self.representation == "capsule":
            if not var.is_capsules_computed:
                self.robot.transform_collision_capsules(var)
            selected_link_pair = self._compute_active_link_pairs(var, kernel_device, reuse=True)
            wp.launch(
                kernel=_compute_capsule_self_collision_jacobian_kernel,
                dim=(batch_size, self.max_active_pairs),
                inputs=[
                    var.S_world,
                    var.T_world_base.flatten(),
                    selected_link_pair,
                    self._link_pair_indices_wp,
                    var.link_capsule_endpoint_a_world.reshape((batch_size, num_links)),
                    var.link_capsule_endpoint_b_world.reshape((batch_size, num_links)),
                    spec_tensors.link_capsule_radii,
                    spec_tensors.link_ancestor_joints_mask,
                    spec_tensors.joint_actuated_columns,
                    spec_tensors.joint_actuated_weights,
                    var.has_floating_base,
                    self.margin,
                    self.weight,
                    use_sqrt,
                    self.residual_eps,
                    row_offset,
                ],
                outputs=[out_jacobian],
                device=kernel_device,
            )
            return out_jacobian

        narrow_centers, narrow_radii, link_indices, bound_centers, bound_radii = self._prepare_sphere_geometry(
            var, kernel_device
        )
        active_sphere_pairs = self._compute_active_sphere_pairs(
            var, kernel_device, True, narrow_centers, narrow_radii, bound_centers, bound_radii
        )
        wp.launch(
            kernel=_compute_self_collision_jacobian_kernel,
            dim=(batch_size, self.max_active_pairs),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                narrow_centers,
                narrow_radii,
                link_indices,
                active_sphere_pairs,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.joint_actuated_columns,
                spec_tensors.joint_actuated_weights,
                var.has_floating_base,
                self.margin,
                self.weight,
                use_sqrt,
                self.residual_eps,
                row_offset,
            ],
            outputs=[out_jacobian],
            device=kernel_device,
        )
        return out_jacobian

    def compute_weighted_cost_and_gradient(
        self,
        var_values: VarValues,
        out_cost: wp.array,
        out_gradient: Optional[wp.array] = None,
    ):
        """Compute the fused link-sphere cost and, optionally, its gradient over the active link pairs."""
        if self.representation != "link_sphere":
            raise NotImplementedError("compute_weighted_cost_and_gradient is only implemented for link_sphere.")
        var = var_values.get(self.var_key)
        col_offset = var_values.tangent_offset(self.var_key)
        if self._device is None:
            self._init_buffers(var.q.device)
        if not var.is_fk_computed:
            self.robot.forward_kinematics(var)
        if not var.is_motion_subspace_computed:
            self.robot.compute_motion_subspace(var)
        if self._num_pairs == 0:
            return
        self._transform_link_spheres(var, self._device)

        # use full-width scratch storage because the fused kernel always writes gradients
        if out_gradient is None:
            width = col_offset + var.tangent_dim
            if self._cost_grad_scratch_wp is None or self._cost_grad_scratch_wp.shape != (var.batch_size, width):
                self._cost_grad_scratch_wp = wp.zeros((var.batch_size, width), dtype=wp.float32, device=self._device)
            out_gradient = self._cost_grad_scratch_wp

        use_sqrt = self.residual_mode == "sqrt_abs"
        spec_tensors = var.spec_tensors
        wp.launch(
            kernel=_compute_link_sphere_cost_and_gradient_kernel,
            dim=(var.batch_size, self._num_pairs),
            inputs=[
                var.S_world,
                var.T_world_base.flatten(),
                self._link_sphere_centers_world_wp,
                self._link_sphere_radii_wp,
                self._pair_indices_wp,
                spec_tensors.link_ancestor_joints_mask,
                spec_tensors.joint_actuated_columns,
                spec_tensors.joint_actuated_weights,
                var.has_floating_base,
                self.margin,
                self.weight,
                use_sqrt,
                self.residual_eps,
                col_offset,
            ],
            outputs=[out_cost, out_gradient.reshape((out_gradient.shape[0], 1, out_gradient.shape[1]))],
            device=self._device,
        )


__all__ = ["SelfCollisionCost", "compute_active_collision_pairs"]


@wp.struct
class _SelfArgs:
    sph_thread: wp.array1d(dtype=wp.int32)  # each sphere's joint (its thread), center there (and 0)
    sph: wp.array1d(dtype=wp.vec4)
    rad: wp.array1d(dtype=wp.float32)  # the robot's sphere radii, live
    lnk_thread: wp.array1d(dtype=wp.int32)  # each link's bounding sphere: its thread, center there, radius
    lnk: wp.array1d(dtype=wp.vec3)
    lnk_r: wp.array1d(dtype=wp.float32)
    lnk_rb: wp.array1d(dtype=wp.float32)  # the radius, never too tight for pruning
    lp: wp.array2d(dtype=wp.int32)  # the link pairs
    lpr: wp.array2d(dtype=wp.int32)  # each one's sphere ranges: first link's start and count, the other's, the links
    weight: float
    margin: float
    eps: float
    sph_link: wp.array1d(dtype=wp.int32)  # each sphere's link
