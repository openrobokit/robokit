# pyright: reportOperatorIssue=false
# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
"""Warp kernels for humanoid retargeting."""

from typing import TYPE_CHECKING, List, Optional

import warp as wp

from robokit.lie.se3 import se3_identity
from robokit.lie.se3_kernels import se3_multiply_func
from robokit.utils.warp_utils import wp_device_type, wp_vec7
from robokit.xform.warp.rotation_conversions import (
    quaternion_apply_func,
    quaternion_multiply_func,
)


if TYPE_CHECKING:
    from robokit.helpers.humanoid_retargeting.config import TargetArrays
    from robokit.robo import Robot
    from robokit.robo.robot_state import RobotState


# --- functions ---
@wp.func
def compute_target_func(
    root: wp_vec7,
    joint: wp_vec7,
    height_scale: wp.float32,
    target_scale: wp.float32,
    root_scale: wp.float32,
    rotation_offset: wp.vec4,
    position_offset: wp.vec3,
) -> wp_vec7:
    root_position = wp.vec3(root[0], root[1], root[2])
    joint_position = wp.vec3(joint[0], joint[1], joint[2])
    position = root_position * root_scale * height_scale
    position += (joint_position - root_position) * target_scale * height_scale
    joint_rotation = wp.vec4(joint[3], joint[4], joint[5], joint[6])
    rotation = quaternion_multiply_func(joint_rotation, rotation_offset)
    position += quaternion_apply_func(rotation, position_offset)
    return wp_vec7(
        position[0],
        position[1],
        position[2],
        rotation[0],
        rotation[1],
        rotation[2],
        rotation[3],
    )


# --- kernels ---
@wp.kernel
def compute_targets_kernel(
    T_world_human: wp.array2d(dtype=wp_vec7),
    human_heights: wp.array1d(dtype=wp.float32),
    target_joint_indices: wp.array1d(dtype=wp.int32),
    target_scales: wp.array1d(dtype=wp.float32),
    rotation_offsets: wp.array1d(dtype=wp.vec4),
    position_offsets: wp.array1d(dtype=wp.vec3),
    origin_joint_indices: wp.array1d(dtype=wp.int32),
    task_joint_indices: wp.array1d(dtype=wp.int32),
    origin_scales: wp.array1d(dtype=wp.float32),
    task_scales: wp.array1d(dtype=wp.float32),
    T_world_target: wp.array2d(dtype=wp_vec7),
    T_world_base_target: wp.array1d(dtype=wp_vec7),
    target_vectors: wp.array3d(dtype=wp.float32),
    num_pose_targets: int,
    num_vector_targets: int,
    root_joint_index: int,
    root_target_index: int,
    root_scale: wp.float32,
    human_height_assumption: wp.float32,
    num_frames: int,
):
    instance_index, target_index = wp.tid()  # pyright: ignore[reportAssignmentType]
    scale = human_height_assumption / human_heights[instance_index // num_frames]
    root = T_world_human[instance_index, root_joint_index]

    if target_index < num_pose_targets:
        target = compute_target_func(
            root,
            T_world_human[instance_index, target_joint_indices[target_index]],
            scale,
            target_scales[target_index],
            root_scale,
            rotation_offsets[target_index],
            position_offsets[target_index],
        )
        T_world_target[instance_index, target_index] = target
        return

    vector_index = target_index - num_pose_targets
    if vector_index < num_vector_targets:
        origin = T_world_human[instance_index, origin_joint_indices[vector_index]]
        task = T_world_human[instance_index, task_joint_indices[vector_index]]
        target_vectors[instance_index, vector_index, 0] = (
            task[0] * task_scales[vector_index] - origin[0] * origin_scales[vector_index]
        ) * scale
        target_vectors[instance_index, vector_index, 1] = (
            task[1] * task_scales[vector_index] - origin[1] * origin_scales[vector_index]
        ) * scale
        target_vectors[instance_index, vector_index, 2] = (
            task[2] * task_scales[vector_index] - origin[2] * origin_scales[vector_index]
        ) * scale
        return

    if root_target_index >= 0:  # the base: the solve's robot is rooted at the root target's link
        T_world_base_target[instance_index] = compute_target_func(
            root,
            T_world_human[instance_index, target_joint_indices[root_target_index]],
            scale,
            target_scales[root_target_index],
            root_scale,
            rotation_offsets[root_target_index],
            position_offsets[root_target_index],
        )
    else:
        root_position = wp.vec3(root[0], root[1], root[2]) * root_scale * scale
        T_world_base_target[instance_index] = wp_vec7(
            root_position[0],
            root_position[1],
            root_position[2],
            root[3],
            root[4],
            root[5],
            root[6],
        )


def target_inputs(targets: "TargetArrays", device: wp_device_type) -> List[wp.array]:
    """`compute_targets_kernel`'s per-target arrays (joint, scale, rotation and position offset) on `device`."""
    return [
        wp.from_numpy(targets.joint_indices, dtype=wp.int32, device=device),
        wp.from_numpy(targets.scales, dtype=wp.float32, device=device),
        wp.from_numpy(targets.rotation_offsets, dtype=wp.vec4, device=device),
        wp.from_numpy(targets.position_offsets, dtype=wp.vec3, device=device),
    ]


@wp.kernel
def compute_init_states_kernel(
    previous_q: wp.array2d(dtype=wp.float32),
    midrange_q: wp.array1d(dtype=wp.float32),
    joint_limits: wp.array2d(dtype=wp.float32),
    candidate_tangent: wp.array2d(dtype=wp.float32),
    T_world_base_target: wp.array1d(dtype=wp_vec7),
    candidate_q: wp.array2d(dtype=wp.float32),
    candidate_base: wp.array1d(dtype=wp_vec7),
    num_local_candidates: int,
    num_candidates: int,
):
    """Seed humanoid candidates with the base at the target, local ones near `previous_q` and the rest at midrange."""
    batch_index, candidate_index, value_index = wp.tid()  # pyright: ignore[reportAssignmentType]
    candidate_row = batch_index * num_candidates + candidate_index
    if value_index == 0:
        candidate_base[candidate_row] = T_world_base_target[batch_index]
        return
    dof_index = value_index - 1
    if candidate_index <= num_local_candidates:
        q = previous_q[batch_index, dof_index]
    else:
        q = midrange_q[dof_index]
    q += candidate_tangent[candidate_row, candidate_tangent.shape[1] - candidate_q.shape[1] + dof_index]
    candidate_q[candidate_row, dof_index] = wp.clamp(q, joint_limits[dof_index, 0], joint_limits[dof_index, 1])


@wp.kernel
def set_solution_state_kernel(
    solution_q: wp.array2d(dtype=wp.float32),
    solution_base: wp.array1d(dtype=wp_vec7),
    joint_limits: wp.array2d(dtype=wp.float32),
    max_dq: wp.array1d(dtype=wp.float32),
    previous_q: wp.array2d(dtype=wp.float32),
    previous_base: wp.array1d(dtype=wp_vec7),
    output: wp.array2d(dtype=wp.float32),
    clamp_velocity: int,
):
    batch_index, value_index = wp.tid()  # pyright: ignore[reportAssignmentType]
    if value_index < 7:
        output[batch_index, value_index] = solution_base[batch_index][value_index]
        if value_index == 0:
            previous_base[batch_index] = solution_base[batch_index]
        return

    dof_index = value_index - 7
    q = solution_q[batch_index, dof_index]
    if clamp_velocity != 0:
        previous = previous_q[batch_index, dof_index]
        q = previous + wp.clamp(q - previous, -max_dq[dof_index], max_dq[dof_index])
    q = wp.clamp(q, joint_limits[dof_index, 0], joint_limits[dof_index, 1])
    output[batch_index, value_index] = q
    previous_q[batch_index, dof_index] = q


@wp.kernel
def init_windows_kernel(
    T_world_base_target: wp.array1d(dtype=wp_vec7),
    window_start: wp.array1d(dtype=wp.int32),
    q0: wp.array1d(dtype=wp.float32),
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
):
    """Start every window at `q0`, its base at its first frame's base target."""
    w, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    q[w, j] = q0[j]
    if j == 0:
        T_world_base[w] = T_world_base_target[window_start[w]]


@wp.kernel
def window_rows_kernel(
    window_start: wp.array1d(dtype=wp.int32),
    window_length: wp.array1d(dtype=wp.int32),
    step: int,
    rows: wp.array1d(dtype=wp.int32),
):
    """Each window's frame at `step`, holding its last frame past its end."""
    w = wp.tid()
    rows[w] = window_start[w] + wp.min(step, window_length[w] - 1)


@wp.kernel
def store_step_kernel(
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    step: int,
    window_q: wp.array3d(dtype=wp.float32),
    window_base: wp.array2d(dtype=wp_vec7),
):
    w, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    window_q[step, w, j] = q[w, j]
    if j == 0:
        window_base[step, w] = T_world_base[w]


@wp.kernel
def stitch_windows_kernel(
    window_q: wp.array3d(dtype=wp.float32),
    window_base: wp.array2d(dtype=wp_vec7),
    window_start: wp.array1d(dtype=wp.int32),
    window_core: wp.array1d(dtype=wp.int32),
    window_length: wp.array1d(dtype=wp.int32),
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
):
    """Write each window's core frames into the frame-major solution."""
    t, w = wp.tid()  # pyright: ignore[reportAssignmentType]
    f = window_start[w] + t
    if f >= window_core[w] and t < window_length[w]:
        for j in range(q.shape[1]):
            q[f, j] = window_q[t, w, j]
        T_world_base[f] = window_base[t, w]


@wp.kernel
def blend_windows_kernel(
    window_q: wp.array3d(dtype=wp.float32),
    window_base: wp.array2d(dtype=wp_vec7),
    window_start: wp.array1d(dtype=wp.int32),
    window_core: wp.array1d(dtype=wp.int32),
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
):
    """Cross-fade each window's lead-in frames from the previous window's core into its own solution."""
    t, w = wp.tid()  # pyright: ignore[reportAssignmentType]
    n = window_core[w] - window_start[w]
    if t < n:
        f = window_start[w] + t
        a = float(t + 1) / float(n + 1)
        for j in range(q.shape[1]):
            q[f, j] = (1.0 - a) * q[f, j] + a * window_q[t, w, j]
        old = T_world_base[f]
        new = window_base[t, w]
        s = wp.where(old[3] * new[3] + old[4] * new[4] + old[5] * new[5] + old[6] * new[6] < 0.0, -1.0, 1.0)
        mix = wp_vec7()
        for i in range(7):
            weight = float(1.0)
            if i >= 3:
                weight = s
            mix[i] = (1.0 - a) * old[i] + a * weight * new[i]
        norm = wp.sqrt(mix[3] * mix[3] + mix[4] * mix[4] + mix[5] * mix[5] + mix[6] * mix[6])
        for i in range(3, 7):
            mix[i] = mix[i] / norm
        T_world_base[f] = mix


@wp.kernel
def contact_kernel(
    targets: wp.array2d(dtype=wp_vec7),
    clip_hi: wp.array1d(dtype=wp.int32),
    span: int,
    col: wp.array1d(dtype=wp.int32),
    height: float,
    step: float,
    contact: wp.array2d(dtype=wp.int32),
):
    """Per clip and foot: down while within `height` of its clip's lowest and of its frame's lowest target, slow."""
    c, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    lo = c * span
    hi = clip_hi[lo]
    low = float(1e9)
    for t in range(lo, hi):
        low = wp.min(low, targets[t, col[k]][2])
    prev = targets[lo, col[k]]
    for t in range(lo, hi):
        x = targets[t, col[k]]
        d = wp.vec2(x[0] - prev[0], x[1] - prev[1])
        frame = float(1e9)  # (a handstand's feet are far over its hands)
        for j in range(targets.shape[1]):
            frame = wp.min(frame, targets[t, j][2])
        down = x[2] < low + height and x[2] < frame + height
        contact[t, k] = wp.where(down and wp.dot(d, d) < step * step, 1, 0)
        prev = x


@wp.kernel
def lift_kernel(
    rows: wp.array1d(dtype=wp.int32),
    lift: wp.array1d(dtype=wp.float32),
    sign: float,
    targets: wp.array2d(dtype=wp_vec7),
):
    """Per window and target: its current frame's target raised by `sign` times the window's `lift`."""
    w, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    x = targets[rows[w], j]
    x[2] = x[2] + sign * lift[w]
    targets[rows[w], j] = x


@wp.kernel
def anchor_kernel(
    T_world_link: wp.array2d(dtype=wp_vec7),
    held: wp.array1d(dtype=wp.int32),
    rows: wp.array1d(dtype=wp.int32),
    contact: wp.array2d(dtype=wp.int32),
    link: wp.array1d(dtype=wp.int32),
    targets: wp.array2d(dtype=wp_vec7),
    anchor: wp.array2d(dtype=wp.vec3),
    lift: wp.array1d(dtype=wp.float32),
):
    """Per window and foot, the next frame's hold (z 1, else 0): where it landed, let go once up."""
    w, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    f = rows[w]
    a = anchor[w, k]
    T = T_world_link[w, held[k]]
    if contact[f, k] == 0:
        a = wp.vec3()
    elif a[2] == 0.0:
        a = wp.vec3(T[0], T[1], 1.0)
    anchor[w, k] = a
    any_down = int(0)
    for i in range(contact.shape[1]):
        any_down = wp.max(any_down, contact[f, i])
    if k == 0 and any_down != 0:  # how far the links sit over their targets: the next steps' targets rise that much
        s = float(0.0)
        for j in range(link.shape[0]):
            s += T_world_link[w, link[j]][2] - targets[f, j][2]
        lift[w] = s / float(link.shape[0])


@wp.kernel
def post_kernel(
    q: wp.array2d(dtype=wp.float32),
    T_world_base: wp.array1d(dtype=wp_vec7),
    clip_lo: wp.array1d(dtype=wp.int32),
    clip_hi: wp.array1d(dtype=wp.int32),
    taps: wp.array1d(dtype=wp.float32),  # the smoothing's, from the centre out
    joint_limits: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
    out_q: wp.array2d(dtype=wp.float32),
):
    """Smooth, clamp and pack each clip frame (padding: `pad_kernel`)."""
    f = wp.tid()
    lo = clip_lo[f]
    hi = clip_hi[f]
    if f >= hi:
        return
    radius = taps.shape[0] - 1
    for j in range(q.shape[1]):
        acc = float(0.0)
        for k in range(-radius, radius + 1):
            acc += taps[wp.abs(k)] * q[wp.clamp(f + k, lo, hi - 1), j]
        out_q[f, j] = wp.clamp(acc, joint_limits[j, 0], joint_limits[j, 1])
    ref = T_world_base[f]
    mix = wp_vec7()
    for k in range(-radius, radius + 1):
        x = T_world_base[wp.clamp(f + k, lo, hi - 1)]
        sign = wp.where(ref[3] * x[3] + ref[4] * x[4] + ref[5] * x[5] + ref[6] * x[6] < 0.0, -1.0, 1.0)
        for i in range(7):
            mix[i] = mix[i] + taps[wp.abs(k)] * x[i] * wp.where(i >= 3, sign, 1.0)
    norm = wp.sqrt(mix[3] * mix[3] + mix[4] * mix[4] + mix[5] * mix[5] + mix[6] * mix[6])
    for i in range(3, 7):
        mix[i] = mix[i] / norm
    for i in range(7):
        out[f, i] = mix[i]


@wp.kernel
def pad_kernel(clip_hi: wp.array1d(dtype=wp.int32), out: wp.array2d(dtype=wp.float32)):
    """Each padding frame's row: its clip's last frame's."""
    f, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    if f >= clip_hi[f]:
        out[f, i] = out[clip_hi[f] - 1, i]


@wp.kernel
def take_joints_kernel(out: wp.array2d(dtype=wp.float32), q: wp.array2d(dtype=wp.float32)):
    """Each frame's joint angles out of its `(7 + dofs)` row."""
    f, j = wp.tid()  # pyright: ignore[reportAssignmentType]
    q[f, j] = out[f, 7 + j]


@wp.kernel
def root_base_kernel(T_base_link: wp.array2d(dtype=wp_vec7), root: int, out: wp.array2d(dtype=wp.float32)):
    """Each frame's base moved to the robot's own root, link `root` of the re-rooted robot that solved it."""
    f = wp.tid()
    T_world_base = wp_vec7(out[f, 0], out[f, 1], out[f, 2], out[f, 3], out[f, 4], out[f, 5], out[f, 6])
    T_world_root = se3_multiply_func(T_world_base, T_base_link[f, root])
    for k in range(7):
        out[f, k] = T_world_root[k]


@wp.kernel
def hold_feet_kernel(
    targets: wp.array2d(dtype=wp_vec7),
    cols: wp.array1d(dtype=wp.int32),
    height: float,
    step: float,
    first: int,
    last: wp.array2d(dtype=wp.vec3),
    shift: wp.array2d(dtype=wp.vec2),
):
    """Per batch and ankle target: while low and slow, held where it landed; once up, eased back (`shift`)."""
    b, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    x = targets[b, cols[k]]
    p = wp.vec3(x[0], x[1], x[2])
    o = shift[b, k]
    prev = last[b, k]
    if first != 0:
        o = wp.vec2()
        prev = p
    d = wp.vec2(p[0] - prev[0], p[1] - prev[1])
    if p[2] < height and wp.dot(d, d) < step * step:
        o = o - d
    else:
        o = o * 0.8
    o = o * wp.min(wp.length(o), 0.15) / wp.max(wp.length(o), 1e-9)  # (at most 15 cm off the human's)
    last[b, k] = p
    shift[b, k] = o
    x[0] = x[0] + o[0]
    x[1] = x[1] + o[1]
    targets[b, cols[k]] = x


def to_own_root(robot: "Robot", root: int, out: wp.array, state: Optional["RobotState"]) -> "RobotState":
    """Move `out`'s `(rows, 7 + dofs)` bases from re-rooted `robot`'s root to its link `root`; `state`: reused rows."""
    rows, dofs = out.shape[0], out.shape[1] - 7
    if state is None or state.q.shape != (rows, dofs):
        q = wp.zeros((rows, dofs), dtype=wp.float32, device=out.device)
        state = robot.state(q=q, T_world_base=se3_identity(rows, device=out.device))
    wp.launch(take_joints_kernel, dim=(rows, dofs), inputs=[out], outputs=[state.q], device=out.device)
    state.invalidate()
    T_base_link = robot.forward_kinematics(state).T_world_link
    wp.launch(root_base_kernel, dim=rows, inputs=[T_base_link, root], outputs=[out], device=out.device)
    return state
