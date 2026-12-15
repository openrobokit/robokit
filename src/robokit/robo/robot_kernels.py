# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportReturnType=false
# pyright: reportCallIssue=false
from typing import Any

import warp as wp

from robokit.lie.se3_kernels import (
    se3_adjoint_func,
    se3_exp_map_func,
    se3_exp_map_to_matrix_func,
    se3_from_matrix_func,
    se3_inverse_func,
    se3_multiply_func,
)
from robokit.utils.warp_utils import warp_shuffle, warp_sync, wp_vec6, wp_vec7
from robokit.xform.warp.rotation_conversions import quaternion_apply_func, quaternion_to_matrix_func


# --- center of mass ---------------------------------------------------------
@wp.func
def compute_link_com_world_func(T: wp_vec7, com_local: wp.vec3) -> wp.vec3:
    """World position of one link's CoM, given the link's world pose `T` and its link-local CoM."""
    q_wxyz = wp.vec4(T[3], T[4], T[5], T[6])
    link_pos = wp.vec3(T[0], T[1], T[2])
    return link_pos + quaternion_apply_func(q_wxyz, com_local)


@wp.func
def compute_body_com_world_func(
    T_world_link: wp.array2d(dtype=wp_vec7),  # [num_elements, num_links]
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    total_mass_inv: float,
    idx: int,
) -> wp.vec3:
    """Whole-body CoM (mass-weighted average of link CoMs) for instance `idx`, in world frame."""
    num_links = T_world_link.shape[1]
    com = wp.vec3(0.0, 0.0, 0.0)
    for link_idx in range(num_links):
        m = link_masses[link_idx]
        if m > 0.0:
            com += m * compute_link_com_world_func(T_world_link[idx, link_idx], link_local_com[link_idx])
    return com * total_mass_inv


@wp.kernel
def compute_com_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),  # [num_elements, num_links]
    link_masses: wp.array1d(dtype=wp.float32),
    link_local_com: wp.array1d(dtype=wp.vec3),
    total_mass_inv: float,
    com_out: wp.array1d(dtype=wp.vec3),  # [num_elements]
):
    idx = wp.tid()
    com_out[idx] = compute_body_com_world_func(T_world_link, link_masses, link_local_com, total_mass_inv, idx)


# --- inverse dynamics -------------------------------------------------------
MAX_DYNAMICS_JOINTS = 16  # of all joints, fixed ones included: `rnea_func`'s vectors' length


@wp.func
def rnea_func(
    q: Any,  # actuated joint positions, velocities and accelerations, each a vector of `MAX_DYNAMICS_JOINTS`
    qd: Any,
    qdd: Any,
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_multipliers: wp.array1d(dtype=wp.float32),  # [num_joints]
    mimic_offsets: wp.array1d(dtype=wp.float32),  # [num_joints]
    joint_types: wp.array1d(dtype=wp.int32),  # [num_joints]
    joint_axes: wp.array1d(dtype=wp.vec3),  # [num_joints]
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),  # [num_joints]
    parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    link_masses: wp.array1d(dtype=wp.float32),  # [num_links]
    link_local_com: wp.array1d(dtype=wp.vec3),  # [num_links]
    link_inertias: wp.array1d(dtype=wp.mat33),  # [num_links], about each CoM
) -> wp.types.vector(length=MAX_DYNAMICS_JOINTS, dtype=wp.float32):
    """Actuated joint efforts at (q, qd, qdd) under gravity along the base link's -z (9.81 m/s^2), by RNEA."""
    num_joints = joint_types.shape[0]
    w_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float)  # each joint frame's angular velocity, in it
    dw_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float)  # and its angular and linear accelerations
    dv_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float)
    t_rows = wp.matrix(
        shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float
    )  # each joint's frame in its parent's (rotation xyzw)
    r_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 4), dtype=float)
    for i in range(num_joints):  # outward: each joint frame's velocity and accelerations, the base's going up
        j = topological_order_joint_indices[i]
        actuated, mimic = actuated_joint_indices[j], mimic_actuated_joint_indices[j]
        pos, vel, acc = float(0.0), float(0.0), float(0.0)
        if mimic != -1:
            k = mimic_multipliers[j]
            pos, vel, acc = q[mimic] * k + mimic_offsets[j], qd[mimic] * k, qdd[mimic] * k
        elif actuated != -1:
            pos, vel, acc = q[actuated], qd[actuated], qdd[actuated]
        X, axis, jtype = parent_joint_transforms[j], joint_axes[j], joint_types[j]
        t, r = wp.vec3(X[0], X[1], X[2]), wp.quat(X[4], X[5], X[6], X[3])
        if jtype == 2:  # REVOLUTE
            r = r * wp.quat_from_axis_angle(axis, pos)
        elif jtype == 1:  # PRISMATIC
            t = t + wp.quat_rotate(r, axis * pos)
        w, dw, dv = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0, 0.0, 9.81)
        parent = parent_joint_indices[j]
        if parent != -1:
            w, dw, dv = w_rows[parent], dw_rows[parent], dv_rows[parent]
        dv = wp.quat_rotate_inv(r, dv + wp.cross(dw, t) + wp.cross(w, wp.cross(w, t)))
        w, dw = wp.quat_rotate_inv(r, w), wp.quat_rotate_inv(r, dw)
        if jtype == 2:
            dw = dw + wp.cross(w, axis * vel) + axis * acc
            w = w + axis * vel
        elif jtype == 1:
            dv = dv + 2.0 * wp.cross(w, axis * vel) + axis * acc
        w_rows[j] = w
        dw_rows[j] = dw
        dv_rows[j] = dv
        t_rows[j] = t
        r_rows[j] = wp.vec4(r[0], r[1], r[2], r[3])
    f_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float)  # each joint frame's wrench, about its origin
    n_rows = wp.matrix(shape=(MAX_DYNAMICS_JOINTS, 3), dtype=float)
    for link in range(link_parent_joint_indices.shape[0]):  # the links' inertial wrenches, on their joints' frames
        lj = link_parent_joint_indices[link]
        if lj != -1:
            lw, ldw, com, inertia = w_rows[lj], dw_rows[lj], link_local_com[link], link_inertias[link]
            force = link_masses[link] * (dv_rows[lj] + wp.cross(ldw, com) + wp.cross(lw, wp.cross(lw, com)))
            f_rows[lj] = f_rows[lj] + force
            n_rows[lj] = n_rows[lj] + inertia * ldw + wp.cross(lw, inertia * lw) + wp.cross(com, force)
    tau = wp.vector(length=MAX_DYNAMICS_JOINTS, dtype=float)
    for i in range(num_joints):  # inward: each joint's effort, its wrench passed to its parent
        bj = topological_order_joint_indices[num_joints - 1 - i]
        bf, bn, bt = f_rows[bj], n_rows[bj], joint_types[bj]
        effort = wp.where(bt == 2, wp.dot(bn, joint_axes[bj]), wp.where(bt == 1, wp.dot(bf, joint_axes[bj]), 0.0))
        if mimic_actuated_joint_indices[bj] != -1:
            mimic_in = mimic_actuated_joint_indices[bj]
            tau[mimic_in] = tau[mimic_in] + effort * mimic_multipliers[bj]
        elif actuated_joint_indices[bj] != -1:
            actuated_in = actuated_joint_indices[bj]
            tau[actuated_in] = tau[actuated_in] + effort
        bp = parent_joint_indices[bj]
        if bp != -1:
            br = wp.quat(r_rows[bj, 0], r_rows[bj, 1], r_rows[bj, 2], r_rows[bj, 3])
            f_parent = wp.quat_rotate(br, bf)
            f_rows[bp] = f_rows[bp] + f_parent
            n_rows[bp] = n_rows[bp] + wp.quat_rotate(br, bn) + wp.cross(t_rows[bj], f_parent)
    return tau


# --- sequential forward kinematics ------------------------------------------
@wp.func
def _compute_joint_poses_func(
    actuated_joint_positions: wp.array1d(dtype=wp.float32),  # [num_actuated_joints]
    T_world_base: wp_vec7,
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_multipliers: wp.array1d(dtype=wp.float32),  # [num_joints]
    mimic_offsets: wp.array1d(dtype=wp.float32),  # [num_joints]
    joint_twists: wp.array1d(dtype=wp_vec6),  # [num_joints]
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),  # [num_joints]
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    T_world_joint: wp.array1d(dtype=wp_vec7),  # [num_joints]
):
    num_joints = joint_twists.shape[0]
    for i in range(num_joints):
        joint_idx = topological_order_joint_indices[i]
        parent_joint_idx = parent_joint_indices[joint_idx]

        if mimic_actuated_joint_indices[joint_idx] == -1:  # not mimic
            if actuated_joint_indices[joint_idx] == -1:  # not actuated
                joint_pos = 0.0
            else:
                joint_pos = actuated_joint_positions[actuated_joint_indices[joint_idx]]
        else:
            mimic_idx = mimic_actuated_joint_indices[joint_idx]
            joint_pos = actuated_joint_positions[mimic_idx] * mimic_multipliers[joint_idx] + mimic_offsets[joint_idx]

        log_transform = joint_twists[joint_idx] * joint_pos
        T_delta = se3_exp_map_func(log_transform, wp.float(1e-4))
        T_parent_joint = se3_multiply_func(parent_joint_transforms[joint_idx], T_delta)

        if parent_joint_idx == -1:
            T_world_parent = T_world_base
        else:
            T_world_parent = T_world_joint[parent_joint_idx]

        T_world_joint[joint_idx] = se3_multiply_func(T_world_parent, T_parent_joint)


@wp.func
def _compute_link_poses_func(
    T_world_joint: wp.array1d(dtype=wp_vec7),  # [num_joints]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    T_world_base: wp_vec7,
    T_world_link: wp.array1d(dtype=wp_vec7),  # [num_links]
):
    num_links = link_parent_joint_indices.shape[0]
    for link_idx in range(num_links):
        joint_idx = link_parent_joint_indices[link_idx]
        if joint_idx == -1:
            T_world_link[link_idx] = T_world_base
        else:
            T_world_link[link_idx] = T_world_joint[joint_idx]


@wp.kernel
def compute_forward_kinematics_sequential_kernel(
    actuated_joint_positions: wp.array2d(dtype=wp.float32),  # [num_instances, num_actuated_joints]
    T_world_base: wp.array1d(dtype=wp_vec7),  # [num_instances]
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_multipliers: wp.array1d(dtype=wp.float32),  # [num_joints]
    mimic_offsets: wp.array1d(dtype=wp.float32),  # [num_joints]
    joint_twists: wp.array1d(dtype=wp_vec6),  # [num_joints]
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),  # [num_joints]
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    T_world_joint: wp.array2d(dtype=wp_vec7),  # [num_instances, num_joints]
    T_world_link: wp.array2d(dtype=wp_vec7),  # [num_instances, num_links]
):
    """Warp kernel for forward kinematics. Each thread computes the forward kinematics for one instance."""
    idx = wp.tid()

    _compute_joint_poses_func(
        actuated_joint_positions[idx],
        T_world_base[idx],
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_twists,
        parent_joint_transforms,
        topological_order_joint_indices,
        parent_joint_indices,
        T_world_joint[idx],
    )
    _compute_link_poses_func(
        T_world_joint[idx],
        link_parent_joint_indices,
        T_world_base[idx],
        T_world_link[idx],
    )


# --- sequential forward kinematics, matrix ----------------------------------
@wp.func
def _compute_joint_poses_matrix_func(
    actuated_joint_positions: wp.array1d(dtype=wp.float32),  # [num_actuated_joints]
    T_world_base: wp.mat44,
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_multipliers: wp.array1d(dtype=wp.float32),  # [num_joints]
    mimic_offsets: wp.array1d(dtype=wp.float32),  # [num_joints]
    joint_twists: wp.array1d(dtype=wp_vec6),  # [num_joints]
    parent_joint_transforms: wp.array1d(dtype=wp.mat44),  # [num_joints]
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    T_world_joint: wp.array1d(dtype=wp.mat44),  # [num_joints]
):
    num_joints = joint_twists.shape[0]
    for i in range(num_joints):
        joint_idx = topological_order_joint_indices[i]
        parent_joint_idx = parent_joint_indices[joint_idx]

        if mimic_actuated_joint_indices[joint_idx] == -1:  # not mimic
            if actuated_joint_indices[joint_idx] == -1:  # not actuated
                joint_pos = 0.0
            else:
                joint_pos = actuated_joint_positions[actuated_joint_indices[joint_idx]]
        else:
            mimic_idx = mimic_actuated_joint_indices[joint_idx]
            joint_pos = actuated_joint_positions[mimic_idx] * mimic_multipliers[joint_idx] + mimic_offsets[joint_idx]

        log_transform = joint_twists[joint_idx] * joint_pos
        T_delta = se3_exp_map_to_matrix_func(log_transform, wp.float(1e-4))
        T_parent_static = parent_joint_transforms[joint_idx]

        T_parent_joint = T_parent_static * T_delta

        if parent_joint_idx == -1:
            T_world_parent = T_world_base
        else:
            T_world_parent = T_world_joint[parent_joint_idx]

        T_world_joint[joint_idx] = T_world_parent * T_parent_joint


@wp.func
def _compute_link_poses_matrix_func(
    T_world_joint: wp.array1d(dtype=wp.mat44),  # [num_joints]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    T_world_base: wp.mat44,
    T_world_link: wp.array1d(dtype=wp.mat44),  # [num_links]
):
    num_links = link_parent_joint_indices.shape[0]
    for link_idx in range(num_links):
        joint_idx = link_parent_joint_indices[link_idx]
        if joint_idx == -1:
            T_world_link[link_idx] = T_world_base
        else:
            T_world_link[link_idx] = T_world_joint[joint_idx]


@wp.kernel
def compute_forward_kinematics_matrix_sequential_kernel(
    actuated_joint_positions: wp.array2d(dtype=wp.float32),  # [num_instances, num_actuated_joints]
    T_world_base: wp.array1d(dtype=wp.mat44),  # [num_instances]
    actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    mimic_multipliers: wp.array1d(dtype=wp.float32),  # [num_joints]
    mimic_offsets: wp.array1d(dtype=wp.float32),  # [num_joints]
    joint_twists: wp.array1d(dtype=wp_vec6),  # [num_joints]
    parent_joint_transforms: wp.array1d(dtype=wp.mat44),  # [num_joints]
    topological_order_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_joints]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    T_world_joint: wp.array2d(dtype=wp.mat44),  # [num_instances, num_joints]
    T_world_link: wp.array2d(dtype=wp.mat44),  # [num_instances, num_links]
):
    """Warp kernel for forward kinematics via matrix. Each thread computes the forward kinematics for one instance."""
    idx = wp.tid()

    _compute_joint_poses_matrix_func(
        actuated_joint_positions[idx],
        T_world_base[idx],
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_twists,
        parent_joint_transforms,
        topological_order_joint_indices,
        parent_joint_indices,
        T_world_joint[idx],
    )
    _compute_link_poses_matrix_func(
        T_world_joint[idx],
        link_parent_joint_indices,
        T_world_base[idx],
        T_world_link[idx],
    )


# --- two-pass forward kinematics --------------------------------------------
@wp.func
def _compute_joint_local_transform_func(
    i: int,
    j: int,
    q: wp.array2d(dtype=wp.float32),
    actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),
) -> wp_vec7:
    mimic_idx, actuated_idx = mimic_actuated_joint_indices[j], actuated_joint_indices[j]  # loaded at once
    value = float(0.0)
    if q.shape[1] > 0:  # (no actuated joints: every joint fixed)
        value = q[i, wp.max(wp.where(mimic_idx == -1, actuated_idx, mimic_idx), 0)]
    joint_pos = wp.where(actuated_idx == -1, 0.0, value)
    if mimic_idx != -1:
        joint_pos = value * mimic_multipliers[j] + mimic_offsets[j]

    jtype = joint_types[j]
    axis = joint_axes[j]
    if jtype == 2:  # REVOLUTE
        half = joint_pos * 0.5
        c = wp.cos(half)
        s = wp.sin(half)
        X_j = wp_vec7(0.0, 0.0, 0.0, c, axis[0] * s, axis[1] * s, axis[2] * s)
    elif jtype == 1:  # PRISMATIC
        X_j = wp_vec7(axis[0] * joint_pos, axis[1] * joint_pos, axis[2] * joint_pos, 1.0, 0.0, 0.0, 0.0)
    else:  # FIXED
        X_j = wp_vec7(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    return se3_multiply_func(parent_joint_transforms[j], X_j)


@wp.kernel
def compute_forward_kinematics_local_kernel(
    q: wp.array2d(dtype=wp.float32),
    actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),
    X_local: wp.array2d(dtype=wp_vec7),
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    X_local[i, j] = _compute_joint_local_transform_func(
        i,
        j,
        q,
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_types,
        joint_axes,
        parent_joint_transforms,
    )


@wp.kernel
def compute_forward_kinematics_accum_kernel(
    X_local: wp.array2d(dtype=wp_vec7),
    T_world_base: wp.array1d(dtype=wp_vec7),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),
    joint_twists: wp.array1d(dtype=wp_vec6),
    with_subspace: int,  # also each link's parent joint's motion subspace column
    sphere_centers: wp.array1d(dtype=wp.vec3),  # [num_spheres], link-local
    sphere_link_indices: wp.array1d(dtype=wp.int32),  # [num_spheres]
    link_bounds: wp.array1d(dtype=wp.vec3),  # [num_links], link-local bounding sphere centers
    T_world_joint: wp.array2d(dtype=wp_vec7),
    T_world_link: wp.array2d(dtype=wp_vec7),
    S_world: wp.array3d(dtype=wp.float32),  # [batch, 6, num_joints], with_subspace only
    world_spheres: wp.array2d(dtype=wp.vec3),  # [batch, num_spheres], launched past the links only
    world_link_bounds: wp.array2d(dtype=wp.vec3),  # [batch, num_links], likewise
):
    """Compose local joint chains per link, then collision/link-bounding spheres when the launch covers them."""
    i, p = wp.tid()  # pyright: ignore[reportAssignmentType]
    num_links = link_parent_joint_indices.shape[0]
    num_spheres = sphere_centers.shape[0]
    point = p - num_links
    link = p
    if point >= 0:
        link = wp.where(point < num_spheres, sphere_link_indices[wp.min(point, num_spheres - 1)], point - num_spheres)
    j = link_parent_joint_indices[link]
    Xw = T_world_base[i]
    if j != -1:
        Xw = X_local[i, j]
        parent = parent_joint_indices[j]
        while parent != -1:
            Xw = se3_multiply_func(X_local[i, parent], Xw)
            parent = parent_joint_indices[parent]
        Xw = se3_multiply_func(T_world_base[i], Xw)
    if point < 0:
        T_world_link[i, link] = Xw
        if j != -1:
            T_world_joint[i, j] = Xw
            if with_subspace != 0:
                world_twist = se3_adjoint_func(Xw) * joint_twists[j]
                for row in range(6):
                    S_world[i, row, j] = world_twist[row]
        return
    local_point = link_bounds[link]
    if point < num_spheres:
        local_point = sphere_centers[point]
    world_point = quaternion_apply_func(wp.vec4(Xw[3], Xw[4], Xw[5], Xw[6]), local_point) + wp.vec3(Xw[0], Xw[1], Xw[2])
    if point < num_spheres:
        world_spheres[i, point] = world_point
    else:
        world_link_bounds[i, link] = world_point


@wp.func
def warp_joint_pose(T_world_joint: wp_vec7, T_world_base: wp_vec7, first_thread: int, joint: int) -> wp_vec7:
    """Joint `joint`'s world pose, read from its thread (`first_thread + joint`) of the CUDA warp; the base for -1."""
    T = warp_shuffle(T_world_joint, first_thread + wp.max(joint, 0))
    if joint < 0:
        T = T_world_base
    return T


@wp.func
def move_joint(
    q: wp.array2d(dtype=wp.float32),
    velocity: wp.array2d(dtype=wp.float32),
    velocity_offset: int,
    num_frames: int,
    single_tangent_dim: int,
    tangent_mask: wp.array1d(dtype=wp.float32),
    has_tangent_mask: wp.bool,
    weight_decay: float,
    max_step: float,  # > 0: each joint moves at most this far
    clamp_limits: wp.array2d(dtype=wp.float32),
    clamp: wp.bool,  # project onto the limits, whatever the tangent mask
    write_applied: wp.bool,
    out_q: wp.array2d(dtype=wp.float32),
    out_velocity: wp.array2d(dtype=wp.float32),  # the move that happened, which the limits can cut short
    i: int,
    j: int,
):
    """Element `i`'s joint `j` moved by its velocity: masked, decayed, at most `max_step`, projected on request."""
    batch_idx = i // num_frames
    frame_idx = i % num_frames
    vel_idx = velocity_offset + frame_idx * single_tangent_dim + j
    mask = wp.float32(1.0)
    if has_tangent_mask:
        mask = tangent_mask[vel_idx]
    value = joint_step(q[i, j], mask * (velocity[batch_idx, vel_idx] - weight_decay * q[i, j]), max_step)
    if clamp:
        value = wp.clamp(value, clamp_limits[j, 0], clamp_limits[j, 1])
    if write_applied:
        out_velocity[batch_idx, vel_idx] = value - q[i, j]
    out_q[i, j] = value


@wp.struct
class JointMove:
    """`RobotState.integrate`'s arguments, for the forward kinematics kernel to move the joints first."""

    q: wp.array2d(dtype=wp.float32)  # empty: nothing to move
    velocity: wp.array2d(dtype=wp.float32)
    velocity_offset: int
    num_frames: int
    single_tangent_dim: int
    tangent_mask: wp.array1d(dtype=wp.float32)
    has_tangent_mask: wp.bool
    weight_decay: float
    max_step: float
    clamp_limits: wp.array2d(dtype=wp.float32)
    clamp: wp.bool
    write_applied: wp.bool
    base: wp.array1d(dtype=wp_vec7)
    out_velocity: wp.array2d(dtype=wp.float32)


@wp.kernel
def compute_forward_kinematics_warp_kernel(
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp_vec7),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),
    joint_twists: wp.array1d(dtype=wp_vec6),
    with_subspace: int,  # also each joint's motion subspace column
    sphere_centers: wp.array1d(dtype=wp.vec3),  # [num_spheres], link-local; empty without points
    sphere_link_indices: wp.array1d(dtype=wp.int32),  # [num_spheres]
    link_bounds: wp.array1d(dtype=wp.vec3),  # [num_links], link-local bounding sphere centers
    move: JointMove,  # `RobotState.integrate`'s move into `q` (and a fixed base's poses), run first; else empty
    T_world_joint: wp.array2d(dtype=wp_vec7),
    T_world_link: wp.array2d(dtype=wp_vec7),
    S_world: wp.array3d(dtype=wp.float32),  # [batch, 6, num_joints], with_subspace only
    world_spheres: wp.array2d(dtype=wp.vec3),  # [batch, num_spheres], with points only
    world_link_bounds: wp.array2d(dtype=wp.vec3),  # [batch, num_links], likewise
):
    """Forward kinematics, a CUDA warp an instance (<= 32 joints): lane j moves joint j, pointer-jumps its chain."""
    tid = wp.tid()
    i, lane = tid // 32, tid % 32
    if move.q.shape[0] > 0:
        if lane == 0 and move.base.shape[0] > 0:
            T_world_base[i] = move.base[i]
        if lane < q.shape[1]:
            move_joint(
                move.q,
                move.velocity,
                move.velocity_offset,
                move.num_frames,
                move.single_tangent_dim,
                move.tangent_mask,
                move.has_tangent_mask,
                move.weight_decay,
                move.max_step,
                move.clamp_limits,
                move.clamp,
                move.write_applied,
                q,
                move.out_velocity,
                i,
                lane,
            )
        warp_sync()  # (the warp's writes visible to its lanes)
    num_joints = parent_joint_indices.shape[0]
    j = wp.min(lane, num_joints - 1)
    chain = _compute_joint_local_transform_func(
        i,
        j,
        q,
        actuated_joint_indices,
        mimic_actuated_joint_indices,
        mimic_multipliers,
        mimic_offsets,
        joint_types,
        joint_axes,
        parent_joint_transforms,
    )
    ancestor = wp.where(lane < num_joints, parent_joint_indices[j], -1)  # the chain covers ancestor's child to j
    for _round in range(5):
        above = warp_shuffle(chain, wp.max(ancestor, 0))
        next_ancestor = warp_shuffle(ancestor, wp.max(ancestor, 0))
        if ancestor != -1:
            chain = se3_multiply_func(above, chain)
            ancestor = next_ancestor
    base = T_world_base[i]
    Xw = se3_multiply_func(base, chain)
    if lane < num_joints:
        T_world_joint[i, j] = Xw
        if with_subspace != 0:
            world_twist = se3_adjoint_func(Xw) * joint_twists[j]
            for row in range(6):
                S_world[i, row, j] = world_twist[row]
    num_links = link_parent_joint_indices.shape[0]
    num_spheres = sphere_centers.shape[0]
    num_points = num_links + wp.where(num_spheres > 0, num_spheres + num_links, 0)
    for first in range(0, num_points, 32):  # links, then spheres and bounding spheres, whole warps at a time
        p = wp.min(first + lane, num_points - 1)
        point = p - num_links
        link = p
        if point >= 0:
            link = wp.where(
                point < num_spheres, sphere_link_indices[wp.min(point, num_spheres - 1)], point - num_spheres
            )
        joint = link_parent_joint_indices[link]
        local_point = wp.vec3(0.0)  # loaded beside the joint, not after its pose
        if num_spheres > 0:
            local_point = wp.where(
                point < num_spheres, sphere_centers[wp.clamp(point, 0, num_spheres - 1)], link_bounds[link]
            )
        T = warp_joint_pose(Xw, base, 0, joint)
        if first + lane < num_points:
            if point < 0:
                T_world_link[i, link] = T
            else:
                world_point = quaternion_apply_func(wp.vec4(T[3], T[4], T[5], T[6]), local_point) + wp.vec3(
                    T[0], T[1], T[2]
                )
                if point < num_spheres:
                    world_spheres[i, point] = world_point
                else:
                    world_link_bounds[i, link] = world_point


@wp.kernel
def compute_forward_kinematics_matrix_local_kernel(
    q: wp.array2d(dtype=wp.float32),
    actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_actuated_joint_indices: wp.array1d(dtype=wp.int32),
    mimic_multipliers: wp.array1d(dtype=wp.float32),
    mimic_offsets: wp.array1d(dtype=wp.float32),
    joint_types: wp.array1d(dtype=wp.int32),
    joint_axes: wp.array1d(dtype=wp.vec3),
    parent_joint_transforms: wp.array1d(dtype=wp.mat44),
    X_local: wp.array2d(dtype=wp.mat44),
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mimic_actuated_joint_indices[j] == -1:
        if actuated_joint_indices[j] == -1:
            joint_pos = 0.0
        else:
            joint_pos = q[i, actuated_joint_indices[j]]
    else:
        mimic_idx = mimic_actuated_joint_indices[j]
        joint_pos = q[i, mimic_idx] * mimic_multipliers[j] + mimic_offsets[j]

    jtype = joint_types[j]
    axis = joint_axes[j]
    if jtype == 2:  # REVOLUTE
        half = joint_pos * 0.5
        c = wp.cos(half)
        s = wp.sin(half)
        quat = wp.vec4(c, axis[0] * s, axis[1] * s, axis[2] * s)
        R = quaternion_to_matrix_func(quat)
        # fmt: off
        T_delta = wp.mat44(
            R[0, 0], R[0, 1], R[0, 2], 0.0,
            R[1, 0], R[1, 1], R[1, 2], 0.0,
            R[2, 0], R[2, 1], R[2, 2], 0.0,
            0.0,     0.0,     0.0,     1.0,
        )
        # fmt: on
    elif jtype == 1:  # PRISMATIC
        # fmt: off
        T_delta = wp.mat44(
            1.0, 0.0, 0.0, axis[0] * joint_pos,
            0.0, 1.0, 0.0, axis[1] * joint_pos,
            0.0, 0.0, 1.0, axis[2] * joint_pos,
            0.0, 0.0, 0.0, 1.0,
        )
        # fmt: on
    else:  # FIXED
        T_delta = wp.identity(n=4, dtype=wp.float32)
    X_local[i, j] = parent_joint_transforms[j] * T_delta


@wp.kernel
def compute_forward_kinematics_matrix_accum_kernel(
    X_local: wp.array2d(dtype=wp.mat44),
    T_world_base: wp.array1d(dtype=wp.mat44),
    parent_joint_indices: wp.array1d(dtype=wp.int32),
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),
    T_world_joint: wp.array2d(dtype=wp.mat44),
    T_world_link: wp.array2d(dtype=wp.mat44),
):
    i, link_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    j = link_parent_joint_indices[link_idx]
    if j == -1:
        T_world_link[i, link_idx] = T_world_base[i]
        return

    Xw = X_local[i, j]
    parent = parent_joint_indices[j]
    while parent != -1:
        Xw = X_local[i, parent] * Xw
        parent = parent_joint_indices[parent]

    Xw = T_world_base[i] * Xw
    T_world_joint[i, j] = Xw
    T_world_link[i, link_idx] = Xw


# --- integration ------------------------------------------------------------
@wp.func
def joint_step(q: float, move: float, max_step: float) -> float:
    """`q` moved by `move`, at most `max_step` when that is > 0."""
    if max_step > 0.0:
        move = wp.clamp(move, -max_step, max_step)
    return q + move


@wp.func
def base_step(T_world_base: wp_vec7, xi: wp_vec6, mask: wp_vec6, eps: wp.float32) -> wp_vec7:
    """`T_world_base` moved by the body twist `xi`: masked rotation twists zeroed, masked world translations kept."""
    xi_masked = wp_vec6(xi[0], xi[1], xi[2], xi[3] * mask[3], xi[4] * mask[4], xi[5] * mask[5])
    T = se3_multiply_func(T_world_base, se3_exp_map_func(xi_masked, eps))
    for axis in range(3):
        if mask[axis] == 0.0:
            T[axis] = T_world_base[axis]
    return T


@wp.kernel
def integrate_joint_positions_kernel(
    q: wp.array2d(dtype=wp.float32),
    velocity: wp.array2d(dtype=wp.float32),
    velocity_offset: int,
    num_frames: int,
    single_tangent_dim: int,
    tangent_mask: wp.array1d(dtype=wp.float32),
    has_tangent_mask: wp.bool,
    weight_decay: float,
    max_step: float,
    clamp_limits: wp.array2d(dtype=wp.float32),
    clamp: wp.bool,
    write_applied: wp.bool,
    base: wp.array1d(dtype=wp_vec7),  # a fixed base's poses to copy into `out_base`, or empty
    out_q: wp.array2d(dtype=wp.float32),
    out_velocity: wp.array2d(dtype=wp.float32),
    out_base: wp.array1d(dtype=wp_vec7),
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if j == 0 and base.shape[0] > 0:
        out_base[i] = base[i]
    move_joint(
        q,
        velocity,
        velocity_offset,
        num_frames,
        single_tangent_dim,
        tangent_mask,
        has_tangent_mask,
        weight_decay,
        max_step,
        clamp_limits,
        clamp,
        write_applied,
        out_q,
        out_velocity,
        i,
        j,
    )


@wp.kernel
def clamp_joint_positions_kernel(
    q: wp.array2d(dtype=wp.float32),
    joint_limits: wp.array2d(dtype=wp.float32),
    num_frames: int,
    single_tangent_dim: int,
    velocity_offset: int,
    tangent_mask: wp.array1d(dtype=wp.float32),
    has_tangent_mask: wp.bool,
):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    mask = wp.float32(1.0)
    if has_tangent_mask:
        mask = tangent_mask[(i % num_frames) * single_tangent_dim + velocity_offset + j]
    if mask != 0.0:
        q[i, j] = wp.clamp(q[i, j], joint_limits[j, 0], joint_limits[j, 1])


@wp.kernel
def integrate_floating_base_kernel(
    T_world_base: wp.array(dtype=wp_vec7),
    velocity: wp.array2d(dtype=wp.float32),
    tangent_mask: wp.array1d(dtype=wp.float32),
    has_tangent_mask: wp.bool,
    num_frames: int,
    single_tangent_dim: int,
    eps: wp.float32,
    out_T_world_base: wp.array(dtype=wp_vec7),
):
    i = wp.tid()
    batch_idx = i // num_frames
    frame_idx = i % num_frames
    vel_offset = frame_idx * single_tangent_dim
    xi_base = wp_vec6(
        velocity[batch_idx, vel_offset + 0],
        velocity[batch_idx, vel_offset + 1],
        velocity[batch_idx, vel_offset + 2],
        velocity[batch_idx, vel_offset + 3],
        velocity[batch_idx, vel_offset + 4],
        velocity[batch_idx, vel_offset + 5],
    )
    mask = wp_vec6(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    if has_tangent_mask:
        for axis in range(6):
            mask[axis] = tangent_mask[vel_offset + axis]
    out_T_world_base[i] = base_step(T_world_base[i], xi_base, mask, eps)


# --- motion subspace and jacobians ------------------------------------------
@wp.kernel
def compute_motion_subspace_kernel(
    T_world_joint: wp.array2d(dtype=wp_vec7),
    joint_twists: wp.array1d(dtype=wp_vec6),
    S_world: wp.array3d(dtype=wp.float32),
):
    instance, joint_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    world_twist = se3_adjoint_func(T_world_joint[instance, joint_idx]) * joint_twists[joint_idx]
    S_world[instance, 0, joint_idx] = world_twist[0]
    S_world[instance, 1, joint_idx] = world_twist[1]
    S_world[instance, 2, joint_idx] = world_twist[2]
    S_world[instance, 3, joint_idx] = world_twist[3]
    S_world[instance, 4, joint_idx] = world_twist[4]
    S_world[instance, 5, joint_idx] = world_twist[5]


@wp.func
def point_jacobian_column_func(
    S_world: wp.array3d(dtype=wp.float32),  # [instance, 6, joints]: each joint's world twist
    T_world_base: wp.array1d(dtype=wp_vec7),  # [instance]
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    column_joint_starts: wp.array1d(dtype=wp.int32),  # the spec tensors' actuated column -> joints map
    column_joint_indices: wp.array1d(dtype=wp.int32),
    column_joint_weights: wp.array1d(dtype=wp.float32),
    instance: int,
    link_idx: int,
    col_idx: int,
    has_floating_base: bool,
    point: wp.vec3,
    other_link_idx: int,
    other_point: wp.vec3,
) -> wp.vec3:
    """d(point - other_point) / d(column `col_idx`), `other_link_idx` -1 the world; base body twists come first."""
    if has_floating_base and col_idx < 6:
        unit = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        unit[col_idx] = wp.float32(1.0)
        twist = se3_adjoint_func(T_world_base[instance]) * unit
        angular = wp.vec3(twist[3], twist[4], twist[5])
        if other_link_idx >= 0:  # both points move with the base
            return wp.cross(angular, point - other_point)
        return wp.vec3(twist[0], twist[1], twist[2]) + wp.cross(angular, point)
    linear = wp.vec3(0.0)
    angular = wp.vec3(0.0)
    other_linear = wp.vec3(0.0)
    other_angular = wp.vec3(0.0)
    actuated_idx = col_idx - wp.where(has_floating_base, 6, 0)
    for k in range(column_joint_starts[actuated_idx], column_joint_starts[actuated_idx + 1]):
        joint_idx = column_joint_indices[k]
        moves = link_ancestor_joints_mask[link_idx, joint_idx]
        other_moves = False
        if other_link_idx >= 0:
            other_moves = link_ancestor_joints_mask[other_link_idx, joint_idx]
        if moves or other_moves:
            w = column_joint_weights[k]
            joint_linear = w * wp.vec3(
                S_world[instance, 0, joint_idx], S_world[instance, 1, joint_idx], S_world[instance, 2, joint_idx]
            )
            joint_angular = w * wp.vec3(
                S_world[instance, 3, joint_idx], S_world[instance, 4, joint_idx], S_world[instance, 5, joint_idx]
            )
            if moves:
                linear += joint_linear
                angular += joint_angular
            if other_moves:
                other_linear += joint_linear
                other_angular += joint_angular
    return (linear + wp.cross(angular, point)) - (other_linear + wp.cross(other_angular, other_point))


@wp.func
def accumulate_point_jacobian_func(
    S_world: wp.array3d(dtype=wp.float32),  # [instance, 6, joints]: each joint's world twist
    T_world_base: wp.array1d(dtype=wp_vec7),  # [instance]
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),
    joint_actuated_columns: wp.array1d(dtype=wp.int32),  # the spec tensors' joint -> actuated column map
    joint_actuated_weights: wp.array1d(dtype=wp.float32),
    has_floating_base: bool,
    instance: int,
    link_idx: int,
    point: wp.vec3,
    other_link_idx: int,
    other_point: wp.vec3,
    direction: wp.vec3,
    scale: float,
    out: wp.array3d(dtype=wp.float32),
    out_row: int,
    out_col: int,
):
    """Add `scale * direction . d(point - other_point) / d(column)` to `out[instance, out_row, out_col + column]`."""
    base_dofs = int(0)
    if has_floating_base:
        base_dofs = 6
        adjoint = se3_adjoint_func(T_world_base[instance])
        for col in range(6):
            unit = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            unit[col] = wp.float32(1.0)
            twist = adjoint * unit
            angular = wp.vec3(twist[3], twist[4], twist[5])
            velocity = wp.vec3(twist[0], twist[1], twist[2]) + wp.cross(angular, point)
            if other_link_idx >= 0:  # both points move with the base
                velocity = wp.cross(angular, point - other_point)
            wp.atomic_add(out, instance, out_row, out_col + col, scale * wp.dot(direction, velocity))  # pyright: ignore[reportCallIssue]
    for joint_idx in range(S_world.shape[2]):
        col = joint_actuated_columns[joint_idx]
        if col < 0:
            continue
        moves = link_ancestor_joints_mask[link_idx, joint_idx]
        other_moves = False
        if other_link_idx >= 0:
            other_moves = link_ancestor_joints_mask[other_link_idx, joint_idx]
        if moves or other_moves:
            linear = wp.vec3(
                S_world[instance, 0, joint_idx], S_world[instance, 1, joint_idx], S_world[instance, 2, joint_idx]
            )
            angular = wp.vec3(
                S_world[instance, 3, joint_idx], S_world[instance, 4, joint_idx], S_world[instance, 5, joint_idx]
            )
            velocity = wp.vec3(0.0)
            if moves:
                velocity = linear + wp.cross(angular, point)
            if other_moves:
                velocity = velocity - (linear + wp.cross(angular, other_point))
            value = scale * joint_actuated_weights[joint_idx] * wp.dot(direction, velocity)  # pyright: ignore[reportCallIssue]
            wp.atomic_add(out, instance, out_row, out_col + base_dofs + col, value)


@wp.kernel
def compute_link_jacobian_kernel(
    S_world: wp.array3d(dtype=wp.float32),  # [batch, 6, num_joints]
    T_world_link: wp.array2d(dtype=wp_vec7),  # [batch, num_links]
    T_world_base: wp.array1d(dtype=wp_vec7),  # [batch]
    ancestor_mask: wp.array1d(dtype=wp.bool),  # [num_joints]
    joints_to_actuated: wp.array2d(dtype=wp.float32),  # [num_joints, num_actuated]
    reference_frame: wp.int32,  # 0 = spatial, 1 = body
    has_floating_base: wp.bool,
    link_idx: wp.int32,
    J_out: wp.array3d(dtype=wp.float32),  # [batch, 6, total_dofs]
):
    instance, col_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    batch = S_world.shape[0]
    total_dofs = J_out.shape[2]

    if instance >= batch or col_idx >= total_dofs:
        return

    num_joints = S_world.shape[2]
    base_dofs = 6 if has_floating_base else 0

    # get the transform for this link
    T_world_frame = T_world_link[instance, link_idx]

    if col_idx < base_dofs:
        # compute J_base column
        base_dof = col_idx
        unit_vec = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        unit_vec[base_dof] = 1.0

        if reference_frame == 0:  # spatial frame
            # J_base = Adj(T_world_base)
            result_col = se3_adjoint_func(T_world_base[instance]) * unit_vec
        else:  # body frame
            # J_base = Adj(T_frame_base) = Adj(T_frame_world * T_world_base)
            T_frame_world = se3_inverse_func(T_world_frame)
            T_frame_base = se3_multiply_func(T_frame_world, T_world_base[instance])
            result_col = se3_adjoint_func(T_frame_base) * unit_vec

        for row in range(6):
            J_out[instance, row, col_idx] = result_col[row]

    else:
        # compute J_joints column
        actuated_idx = col_idx - base_dofs
        num_actuated = joints_to_actuated.shape[1]

        if actuated_idx >= num_actuated:
            return

        # accumulate contribution from all joints
        spatial_col = wp_vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        for joint_idx in range(num_joints):
            if ancestor_mask[joint_idx]:
                weight = joints_to_actuated[joint_idx, actuated_idx]
                if weight != 0.0:
                    for row in range(6):
                        spatial_col[row] += S_world[instance, row, joint_idx] * weight

        # apply reference frame transformation
        if reference_frame == 1:  # body frame
            # J_body = Adj(T_frame_world) * J_spatial
            T_frame_world = se3_inverse_func(T_world_frame)
            body_col = se3_adjoint_func(T_frame_world) * spatial_col
            for row in range(6):
                J_out[instance, row, col_idx] = body_col[row]
        else:  # spatial frame
            for row in range(6):
                J_out[instance, row, col_idx] = spatial_col[row]


# --- state accept -----------------------------------------------------------
@wp.kernel
def accept_state_forward_kinematics_kernel(
    accept_mask: wp.array1d(dtype=wp.int32),
    src_q: wp.array2d(dtype=wp.float32),
    dst_q: wp.array2d(dtype=wp.float32),
    src_base: wp.array1d(dtype=wp_vec7),  # floating base only
    dst_base: wp.array1d(dtype=wp_vec7),
    src_joint: wp.array2d(dtype=wp_vec7),
    dst_joint: wp.array2d(dtype=wp_vec7),
    src_link: wp.array2d(dtype=wp_vec7),
    dst_link: wp.array2d(dtype=wp_vec7),
    elements_per_batch: int,
):
    """Copy an accepted element's q and FK results, one thread per element and column."""
    idx, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    if accept_mask[idx // elements_per_batch] != 1:
        return
    if j < src_q.shape[1]:
        dst_q[idx, j] = src_q[idx, j]
    if j < src_joint.shape[1]:
        dst_joint[idx, j] = src_joint[idx, j]
    if j < src_link.shape[1]:
        dst_link[idx, j] = src_link[idx, j]
    if j == 0 and src_base.shape[0] > 0:  # one base per element: trajectories carry a base per frame
        dst_base[idx] = src_base[idx]


# --- point transforms -------------------------------------------------------
@wp.kernel
def transform_collision_points_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),  # [num_instances, num_links]
    sphere_centers: wp.array1d(dtype=wp.vec3),  # [num_spheres], link-local
    sphere_link_indices: wp.array1d(dtype=wp.int32),  # [num_spheres]
    link_bounds: wp.array1d(dtype=wp.vec3),  # [num_links], link-local bounding sphere centers
    world_spheres: wp.array2d(dtype=wp.vec3),  # [num_instances, num_spheres]
    world_link_bounds: wp.array2d(dtype=wp.vec3),  # [num_instances, num_links]
):
    """The collision sphere centers, then each link's bounding sphere center, in world frame: one launch for both."""
    instance, point_idx = wp.tid()  # pyright: ignore[reportAssignmentType]
    num_spheres = sphere_centers.shape[0]
    link_idx = point_idx - num_spheres
    local_point = link_bounds[wp.max(link_idx, 0)]
    if point_idx < num_spheres:
        link_idx = sphere_link_indices[point_idx]
        local_point = sphere_centers[point_idx]
    T_world_link_i = T_world_link[instance, link_idx]
    world_point = quaternion_apply_func(
        wp.vec4(T_world_link_i[3], T_world_link_i[4], T_world_link_i[5], T_world_link_i[6]), local_point
    ) + wp.vec3(T_world_link_i[0], T_world_link_i[1], T_world_link_i[2])
    if point_idx < num_spheres:
        world_spheres[instance, point_idx] = world_point
    else:
        world_link_bounds[instance, link_idx] = world_point


@wp.kernel
def transform_link_points_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),  # [num_instances, num_links]
    local_points: wp.array1d(dtype=wp.vec3),  # [num_points]
    point_link_indices: wp.array1d(dtype=wp.int32),  # [num_points]
    world_points: wp.array2d(dtype=wp.vec3),  # [num_instances, num_points]
):
    """Transform link-local points to world frame via T_world_link; one thread per point per instance."""
    instance, point_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    link_idx = point_link_indices[point_idx]

    T_world_link_i = T_world_link[instance, link_idx]
    t = wp.vec3(T_world_link_i[0], T_world_link_i[1], T_world_link_i[2])
    quat_wxyz = wp.vec4(T_world_link_i[3], T_world_link_i[4], T_world_link_i[5], T_world_link_i[6])

    local_point = local_points[point_idx]
    world_point = quaternion_apply_func(quat_wxyz, local_point) + t

    world_points[instance, point_idx] = world_point


@wp.kernel
def transform_link_points_matrix_kernel(
    T_world_link: wp.array2d(dtype=wp.mat44),  # [num_instances, num_links]
    local_points: wp.array1d(dtype=wp.vec3),  # [num_points]
    point_link_indices: wp.array1d(dtype=wp.int32),  # [num_points]
    world_points: wp.array2d(dtype=wp.vec3),  # [num_instances, num_points]
):
    """Transform link-local points to world frame via 4x4 matrices; one thread per point per instance."""
    instance, point_idx = wp.tid()  # pyright: ignore[reportAssignmentType]

    link_idx = point_link_indices[point_idx]
    T_world_link_i = T_world_link[instance, link_idx]

    local_point = local_points[point_idx]
    homo_point = wp.vec4(local_point[0], local_point[1], local_point[2], 1.0)
    world_homo = T_world_link_i * homo_point

    world_points[instance, point_idx] = wp.vec3(world_homo[0], world_homo[1], world_homo[2])


# --- forward kinematics matrix backward -------------------------------------
@wp.kernel
def compute_forward_kinematics_matrix_backward_kernel(
    # forward outputs
    T_world_joint: wp.array2d(dtype=wp.mat44),  # [num_instances, num_joints]
    T_world_link: wp.array2d(dtype=wp.mat44),  # [num_instances, num_links]
    T_world_base: wp.array1d(dtype=wp.mat44),  # [num_instances]
    # grad of output
    grad_T_world_link: wp.array2d(dtype=wp.mat44),  # [num_instances, num_links]
    # robot spec arrays
    joint_twists: wp.array1d(dtype=wp_vec6),  # [num_joints]
    link_ancestor_joints_mask: wp.array2d(dtype=wp.bool),  # [num_links, num_joints]
    joints_to_actuated: wp.array2d(dtype=wp.float32),  # [num_joints, num_actuated]
    link_parent_joint_indices: wp.array1d(dtype=wp.int32),  # [num_links]
    # outputs
    grad_q: wp.array2d(dtype=wp.float32),  # [num_instances, num_actuated]
    grad_base: wp.array2d(dtype=wp.float32),  # [num_instances, 16] (flattened mat44)
):
    instance = wp.tid()
    num_links = T_world_link.shape[1]
    num_joints = joint_twists.shape[0]
    num_actuated = joints_to_actuated.shape[1]

    # precompute per-link cross_sum_l and grad_col3_l (translation gradient); also accumulate grad_base over links

    for a in range(num_actuated):
        grad_val = float(0.0)
        for l in range(num_links):
            g = grad_T_world_link[instance, l]
            T_world_link_i = T_world_link[instance, l]

            # cross_sum = sum_{k=0..3} T_col_k x grad_col_k
            cross_sum = wp.vec3(0.0, 0.0, 0.0)
            for k in range(4):
                t_col = wp.vec3(T_world_link_i[0, k], T_world_link_i[1, k], T_world_link_i[2, k])
                g_col = wp.vec3(g[0, k], g[1, k], g[2, k])
                cross_sum = cross_sum + wp.cross(t_col, g_col)

            grad_col3 = wp.vec3(g[0, 3], g[1, 3], g[2, 3])

            # accumulate joint contributions for this link
            for j in range(num_joints):
                if link_ancestor_joints_mask[l, j]:
                    weight = joints_to_actuated[j, a]
                    if weight != 0.0:
                        # compute S_world_j inline
                        T_world_joint_i = se3_from_matrix_func(T_world_joint[instance, j])
                        s_world = se3_adjoint_func(T_world_joint_i) * joint_twists[j]
                        v_j = wp.vec3(s_world[0], s_world[1], s_world[2])
                        omega_j = wp.vec3(s_world[3], s_world[4], s_world[5])
                        grad_val = grad_val + weight * (wp.dot(omega_j, cross_sum) + wp.dot(v_j, grad_col3))  # type: ignore[call-overload]
        grad_q[instance, a] = grad_val

    # grad_base: dL/dT_base = sum_l grad_T_link_l @ (T_base^{-1} @ T_link_l)^T
    T_b = T_world_base[instance]
    # compute T_base_inv (rigid body inverse: R^T, -R^T t)
    R_b = wp.mat33(T_b[0, 0], T_b[0, 1], T_b[0, 2], T_b[1, 0], T_b[1, 1], T_b[1, 2], T_b[2, 0], T_b[2, 1], T_b[2, 2])
    t_b = wp.vec3(T_b[0, 3], T_b[1, 3], T_b[2, 3])
    R_b_inv = wp.transpose(R_b)
    t_b_inv = -(R_b_inv * t_b)
    # fmt: off
    T_base_world = wp.mat44(
        R_b_inv[0, 0], R_b_inv[0, 1], R_b_inv[0, 2], t_b_inv[0],
        R_b_inv[1, 0], R_b_inv[1, 1], R_b_inv[1, 2], t_b_inv[1],
        R_b_inv[2, 0], R_b_inv[2, 1], R_b_inv[2, 2], t_b_inv[2],
        0.0,           0.0,           0.0,           1.0,
    )
    # fmt: on

    grad_b = wp.mat44(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for l in range(num_links):
        T_rel = T_base_world * T_world_link[instance, l]
        g = grad_T_world_link[instance, l]
        # grad_b += g @ T_rel^T
        grad_b = grad_b + g * wp.transpose(T_rel)

    for r in range(4):
        for c in range(4):
            grad_base[instance, r * 4 + c] = grad_b[r, c]
