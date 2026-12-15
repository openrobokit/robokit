# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
"""Warp kernels of the motion planner: seeds, waypoint IK picks, frame splits, retries and timing."""

import warp as wp

from robokit.lie.se3_kernels import se3_interpolate_func
from robokit.utils.warp_utils import row_sync, warp_max, wp_vec7


# --- path helpers -----------------------------------------------------------
@wp.func
def _detour_func(alpha: float, peak: float) -> float:
    """A smooth bump from 0 at both ends of the path to 1 at `peak`."""
    t = wp.where(alpha <= peak, 0.5 * alpha / peak, 0.5 + 0.5 * (alpha - peak) / (1.0 - peak))
    return 16.0 * t * t * (1.0 - t) * (1.0 - t)


# --- goals and waypoint IK --------------------------------------------------
@wp.kernel
def _pin_inactive_joints_kernel(
    start_q: wp.array2d(dtype=wp.float32),
    active_joint_mask: wp.array1d(dtype=wp.float32),
    num_candidates: int,
    target_q: wp.array2d(dtype=wp.float32),
):
    batch_idx, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    if active_joint_mask[dof] == 0.0:
        target_q[batch_idx, dof] = start_q[batch_idx // num_candidates, dof]


@wp.kernel
def _expand_ik_goal_candidates_kernel(
    ik_goal_q: wp.array2d(dtype=wp.float32),
    goal_offset: int,
    num_goal_candidates: int,
    total_goal_candidates: int,
    num_trajectory_candidates: int,
    best_detour_goals: int,  # the detour half (second) takes the first goals again, with new detours: a retry round
    valid_count: wp.array1d(dtype=wp.int32),
    ik_goal_base: wp.array1d(dtype=wp_vec7),  # each candidate's goal base pose comes along with its joints
    target_q_per_candidate: wp.array2d(dtype=wp.float32),
    target_base_per_candidate: wp.array1d(dtype=wp_vec7),
):
    batch_idx, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    instance = batch_idx // num_trajectory_candidates
    trajectory_candidate = batch_idx % num_trajectory_candidates
    repeats = num_trajectory_candidates // num_goal_candidates
    goal = goal_offset + trajectory_candidate // repeats
    if best_detour_goals != 0 and trajectory_candidate >= num_trajectory_candidates // 2:
        goal = (trajectory_candidate - num_trajectory_candidates // 2) // repeats
    if valid_count[instance] > 0:  # only valid IK goals seed trajectories while there are any
        goal = goal % valid_count[instance]
    row = instance * total_goal_candidates + goal
    target_q_per_candidate[batch_idx, dof] = ik_goal_q[row, dof]
    if dof == 0:
        target_base_per_candidate[batch_idx] = ik_goal_base[row]


@wp.kernel
def _blend_kernel(
    a: wp.array2d(dtype=wp.float32), b: wp.array2d(dtype=wp.float32), alpha: float, out: wp.array2d(dtype=wp.float32)
):
    row, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[row, dof] = (1.0 - alpha) * a[row, dof] + alpha * b[row, dof]


@wp.kernel
def _waypoint_rows_kernel(
    waypoint_q: wp.array3d(dtype=wp.float32),  # (batch, >= waypoints - 1, dofs): the waypoints before the goal
    target_q: wp.array2d(dtype=wp.float32),  # (rows, dofs): each guess's goal
    start_base: wp.array1d(dtype=wp_vec7),
    target_base: wp.array1d(dtype=wp_vec7),
    num_candidates: int,
    rows_q: wp.array3d(dtype=wp.float32),  # (rows, waypoints, dofs)
    rows_base: wp.array2d(dtype=wp_vec7),
):
    """Each guess's waypoints: its query's, then its own goal."""
    row, waypoint, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    last = rows_q.shape[1] - 1
    if waypoint == last:
        rows_q[row, waypoint, dof] = target_q[row, dof]
    else:
        rows_q[row, waypoint, dof] = waypoint_q[row // num_candidates, waypoint, dof]
    if dof == 0 and waypoint == 0:
        rows_base[row, 0] = start_base[row // num_candidates]
    if dof == 0 and waypoint == last:
        rows_base[row, last] = target_base[row]


@wp.kernel
def _pick_ik_kernel(
    pool_q: wp.array2d(dtype=wp.float32),  # (batch * answers, dofs)
    pool_base: wp.array1d(dtype=wp_vec7),
    valid_count: wp.array1d(dtype=wp.int32),
    waypoint: int,
    after: int,  # the next waypoint with joints
    rows_q: wp.array3d(dtype=wp.float32),
    rows_base: wp.array2d(dtype=wp_vec7),
):
    """Each guess's IK answer nearest the blend of its neighbors; only valid answers while there are any."""
    row = wp.tid()
    query = row // (rows_q.shape[0] // valid_count.shape[0])
    answers = pool_q.shape[0] // valid_count.shape[0]
    first = query * answers
    count = wp.where(valid_count[query] > 0, valid_count[query], answers)
    alpha = 1.0 / float(after - waypoint + 1)  # by place in the list
    best = int(0)
    best_distance = float(1.0e30)
    for answer in range(count):
        distance = float(0.0)
        for dof in range(rows_q.shape[2]):
            blend = (1.0 - alpha) * rows_q[row, waypoint - 1, dof] + alpha * rows_q[row, after, dof]
            distance += (pool_q[first + answer, dof] - blend) * (pool_q[first + answer, dof] - blend)
        if distance < best_distance:
            best_distance = distance
            best = answer
    for dof in range(rows_q.shape[2]):
        rows_q[row, waypoint, dof] = pool_q[first + best, dof]
    rows_base[row, waypoint] = pool_base[first + best]


# --- seeds ------------------------------------------------------------------
@wp.kernel
def _seed_kernel(
    waypoint_q: wp.array3d(dtype=wp.float32),  # (guesses, waypoints, dofs); out rows repeat each guess's
    frames: wp.array1d(dtype=wp.int32),  # each waypoint's frame
    locked: wp.array1d(dtype=wp.int32),  # each segment: the target links that keep its straight line, as bits
    dof_links: wp.array1d(dtype=wp.int32),  # each joint's target links as bits
    rng_seed: int,
    active_joint_mask: wp.array1d(dtype=wp.float32),
    joint_limits: wp.array2d(dtype=wp.float32),
    sample_range: float,
    num_candidates: int,
    num_direct_candidates: int,
    random_peaks: int,  # 0: every detour peaks mid-segment; 1: random peaks, every other candidate bending twice
    out: wp.array3d(dtype=wp.float32),
):
    """Each guess's waypoints joined, held segments straight and free ones smooth; later candidates detour on free."""
    row, frame, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    repeats = out.shape[0] // waypoint_q.shape[0]  # detour samples per guess, each a size
    segment = int(0)
    while segment < locked.shape[0] - 1 and frames[segment + 1] <= frame:
        segment += 1
    start = waypoint_q[row // repeats, segment, dof]
    if active_joint_mask[dof] == 0.0:
        out[row, frame, dof] = start
        return
    target = waypoint_q[row // repeats, segment + 1, dof]
    span = wp.float32(frames[segment + 1] - frames[segment])
    alpha = wp.float32(frame - frames[segment]) / span
    direct = start + alpha * (target - start)
    held = (locked[segment] & dof_links[dof]) != 0
    if not held and frames.shape[0] > 2:  # between waypoints: a quintic, at each the harmonic mean of its sides' slopes
        slope = (target - start) / span
        before, after = float(0.0), float(0.0)
        if segment > 0:
            before = (start - waypoint_q[row // repeats, segment - 1, dof]) / wp.float32(
                frames[segment] - frames[segment - 1]
            )
        if segment + 2 < frames.shape[0]:
            after = (waypoint_q[row // repeats, segment + 2, dof] - target) / wp.float32(
                frames[segment + 2] - frames[segment + 1]
            )
        v0 = wp.where(before * slope > 0.0, 2.0 * before * slope / (before + slope), 0.0) * span
        v1 = wp.where(slope * after > 0.0, 2.0 * slope * after / (slope + after), 0.0) * span
        a3 = alpha * alpha * alpha
        a4, a5 = a3 * alpha, a3 * alpha * alpha
        direct = start + (10.0 * a3 - 15.0 * a4 + 6.0 * a5) * (target - start)
        direct += (alpha - 6.0 * a3 + 8.0 * a4 - 3.0 * a5) * v0 + (-4.0 * a3 + 7.0 * a4 - 3.0 * a5) * v1
    candidate = row % (num_candidates * repeats)
    if candidate < num_direct_candidates or held:
        out[row, frame, dof] = direct
        return
    stream = row * locked.shape[0] + segment  # one per row and segment
    random_state = wp.rand_init(wp.int32(rng_seed), wp.int32(stream * out.shape[2] + dof))
    joint_range = joint_limits[dof, 1] - joint_limits[dof, 0]
    size = float(candidate % repeats + 1) / float(repeats)  # consecutive candidates cycle through detour sizes
    offset = (wp.randf(random_state) - 0.5) * sample_range * size * joint_range
    # detours peak mid-segment, or at a random peak the joints share, with every other candidate bending twice
    twice = random_peaks != 0 and candidate % 2 == 1
    r = wp.randf(wp.rand_init(wp.int32(rng_seed), wp.int32(stream)))
    peak = wp.where(random_peaks != 0, wp.where(twice, 0.1 + 0.3 * r, 0.25 + 0.5 * r), 0.5)
    q = direct + _detour_func(alpha, peak) * offset
    if twice:  # the second bend draws from another stream
        late = wp.randf(wp.rand_init(wp.int32(rng_seed + 7919), wp.int32(stream)))
        late_offset = wp.randf(wp.rand_init(wp.int32(rng_seed + 7919), wp.int32(stream * out.shape[2] + dof)))
        q += _detour_func(alpha, 0.6 + 0.3 * late) * (late_offset - 0.5) * sample_range * size * joint_range
    out[row, frame, dof] = wp.clamp(q, joint_limits[dof, 0], joint_limits[dof, 1])


@wp.kernel
def _seed_base_kernel(
    waypoint_base: wp.array2d(dtype=wp_vec7),  # (guesses, waypoints)
    frames: wp.array1d(dtype=wp.int32),
    known: wp.array1d(dtype=wp.int32),  # waypoints with a base pose; the base between them is interpolated
    out: wp.array2d(dtype=wp_vec7),
):
    """Each guess's floating-base path, lerped and slerped between the waypoints with a base pose."""
    row, frame = wp.tid()  # pyright: ignore[reportAssignmentType]
    left = int(0)
    for waypoint in range(frames.shape[0] - 1):
        if known[waypoint] != 0 and frames[waypoint] <= frame:
            left = waypoint
    right = left + 1
    while known[right] == 0:
        right += 1
    alpha = wp.float32(frame - frames[left]) / wp.float32(frames[right] - frames[left])
    out[row, frame] = se3_interpolate_func(waypoint_base[row, left], waypoint_base[row, right], alpha)


@wp.kernel
def _min_distance_kernel(
    sphere_signed_dists: wp.array1d(dtype=wp.float32),
    eff_radii: wp.array1d(dtype=wp.float32),
    points_per_seed: int,
    seed_distance: wp.array1d(dtype=wp.float32),
):
    """Each seed's least sphere distance, a block per seed with its lanes over the seed's points: no atomics."""
    seed, lane = wp.tid()  # pyright: ignore[reportAssignmentType]
    least = float(1.0e9)
    for k in range(lane, points_per_seed, wp.block_dim()):
        pt = seed * points_per_seed + k
        least = wp.min(least, sphere_signed_dists[pt] - eff_radii[pt % eff_radii.shape[0]])
    least = wp.tile_extract(wp.tile_min(wp.tile(least)), 0)
    if lane == 0:
        seed_distance[seed] = wp.min(seed_distance[seed], least)


@wp.kernel
def _set_detour_seed_kernel(
    seeds: wp.array3d(dtype=wp.float32),
    seed_distance: wp.array1d(dtype=wp.float32),
    seeds_per_candidate: int,
    num_candidates: int,
    num_direct_candidates: int,
    target_q_per_candidate: wp.array2d(dtype=wp.float32),
    lanes: int,  # threads per candidate: a CUDA warp's 32, or 1 on CPU
    traj_q_init: wp.array3d(dtype=wp.float32),
):
    tid = wp.tid()
    row, lane = tid // lanes, tid % lanes
    candidate = row % num_candidates
    if candidate < num_direct_candidates:  # a direct path, unless an earlier candidate already goes to its goal
        repeated = int(0)
        for other in range(row - candidate, row):
            gap = float(0.0)
            for dof in range(target_q_per_candidate.shape[1]):
                gap = wp.max(gap, wp.abs(target_q_per_candidate[other, dof] - target_q_per_candidate[row, dof]))
            if gap < 1.0e-3:  # rad
                repeated = 1
        if repeated == 0:
            return
    # Shortest free seed, else farthest from obstacles; lanes scan strided seeds and agree on the first winner.
    first = row * seeds_per_candidate
    shortest = float(1.0e30)
    shortest_k = float(1.0e9)
    farthest = float(-1.0e30)
    farthest_k = float(1.0e9)
    for k in range(first + lane, first + seeds_per_candidate, lanes):
        if seed_distance[k] > farthest:
            farthest = seed_distance[k]
            farthest_k = float(k)
        if seed_distance[k] >= 0.0:
            length = float(0.0)
            for frame in range(seeds.shape[1] - 1):
                step = float(0.0)
                for dof in range(seeds.shape[2]):
                    step += (seeds[k, frame + 1, dof] - seeds[k, frame, dof]) * (
                        seeds[k, frame + 1, dof] - seeds[k, frame, dof]
                    )
                length += wp.sqrt(step)
            if length < shortest:
                shortest = length
                shortest_k = float(k)
    shortest_all = -warp_max(-shortest)
    best = -warp_max(-wp.where(shortest == shortest_all, shortest_k, 1.0e9))
    if shortest_all >= 1.0e30:
        farthest_all = warp_max(farthest)
        best = -warp_max(-wp.where(farthest == farthest_all, farthest_k, 1.0e9))
    k = int(best)
    for element in range(lane, seeds.shape[1] * seeds.shape[2], lanes):
        frame, dof = element // seeds.shape[2], element % seeds.shape[2]
        traj_q_init[row, frame, dof] = seeds[k, frame, dof]


# --- frame splits -----------------------------------------------------------
@wp.kernel
def _hold_kernel(
    path: wp.array3d(dtype=wp.float32),
    frames: wp.array1d(dtype=wp.int32),
    fixed: wp.array1d(dtype=wp.int32),
    out: wp.array3d(dtype=wp.float32),
):
    """Hold each fixed segment at its start, and shift the frames after it to meet it."""
    row, frame, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    shift = float(0.0)
    for segment in range(fixed.shape[0]):
        left = frames[segment]
        right = frames[segment + 1]
        if fixed[segment] != 0:
            if frame >= left and frame <= right:
                out[row, frame, dof] = path[row, left, dof] - shift
                return
            if frame > right:
                shift += path[row, right, dof] - path[row, left, dof]
    out[row, frame, dof] = path[row, frame, dof] - shift


@wp.kernel
def _resplit_kernel(
    need: wp.array2d(dtype=wp.float32),  # (1, frames): each frame's step under the limits
    frames: wp.array1d(dtype=wp.int32),  # each waypoint's frame
    fixed: wp.array1d(dtype=wp.int32),  # each segment: 1 keeps its frames
    elapsed: wp.array1d(dtype=wp.float32),  # scratch: the time needed up to each frame
    new_frames: wp.array1d(dtype=wp.int32),
    at: wp.array1d(dtype=wp.float32),  # each new frame's place on the old frames
):
    """Waypoint frames spread by the time each segment needs, one at least; one thread."""
    steps = need.shape[1] - 1
    segments = fixed.shape[0]
    elapsed[0] = 0.0
    for f in range(steps):
        elapsed[f + 1] = elapsed[f] + need[0, f] + need[0, f + 1] + 2.0e-9
    total = float(0.0)
    spare = steps  # frames beyond one per moving segment
    for s in range(segments):
        if fixed[s] != 0:
            spare -= frames[s + 1] - frames[s]
        else:
            total += elapsed[frames[s + 1]] - elapsed[frames[s]]
            spare -= 1
    left = steps
    for s in range(segments):  # each segment's frame count, for now
        count = frames[s + 1] - frames[s]
        if fixed[s] == 0:
            count = 1 + int(wp.floor((elapsed[frames[s + 1]] - elapsed[frames[s]]) / total * float(spare)))
        new_frames[s + 1] = count
        left -= count
    for _ in range(left):  # the largest remainders take the frames left
        best = int(-1)
        best_remainder = float(-1.0)
        for s in range(segments):
            share = (elapsed[frames[s + 1]] - elapsed[frames[s]]) / total * float(spare)
            remainder = share - wp.floor(share)
            if fixed[s] == 0 and new_frames[s + 1] == 1 + int(wp.floor(share)) and remainder > best_remainder:
                best = s
                best_remainder = remainder
        new_frames[best + 1] += 1
    new_frames[0] = 0
    k = int(0)
    for s in range(segments):
        new_frames[s + 1] += new_frames[s]
        count = new_frames[s + 1] - new_frames[s]
        for j in range(count):
            if fixed[s] != 0:
                at[new_frames[s] + j] = float(frames[s] + j)
            else:  # even steps of needed time, mapped back to frames
                a = elapsed[frames[s]]
                e = a + (elapsed[frames[s + 1]] - a) * float(j) / float(count)
                while k < steps - 1 and elapsed[k + 1] <= e:
                    k += 1
                at[new_frames[s] + j] = float(k) + (e - elapsed[k]) / (elapsed[k + 1] - elapsed[k])
    at[steps] = float(steps)


@wp.kernel
def _resample_kernel(
    path: wp.array3d(dtype=wp.float32), at: wp.array1d(dtype=wp.float32), out: wp.array3d(dtype=wp.float32)
):
    """Linear interpolation at fractional frames."""
    row, frame, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    i = wp.min(int(at[frame]), path.shape[1] - 2)
    w = at[frame] - float(i)
    out[row, frame, dof] = (1.0 - w) * path[row, i, dof] + w * path[row, i + 1, dof]


@wp.kernel
def _resample_base_kernel(
    path: wp.array2d(dtype=wp_vec7), at: wp.array1d(dtype=wp.float32), out: wp.array2d(dtype=wp_vec7)
):
    """Base poses lerped and slerped at fractional frames."""
    row, frame = wp.tid()  # pyright: ignore[reportAssignmentType]
    i = wp.min(int(at[frame]), path.shape[1] - 2)
    out[row, frame] = se3_interpolate_func(path[row, i], path[row, i + 1], at[frame] - float(i))


@wp.kernel
def _frame_flags_kernel(
    frames: wp.array1d(dtype=wp.int32),
    locked: wp.array1d(dtype=wp.int32),  # each segment: the target links its inner frames hold, as bits
    check: wp.array1d(dtype=wp.int32),  # each segment: 1 checks world collision
    lock_goal: int,
    spheres: wp.array2d(dtype=wp.int32),  # each segment: 1 checks each sphere
    pairs: wp.array2d(dtype=wp.int32),  # each segment: each link pair's reference waypoint + 1, 0 off
    named: wp.array1d(dtype=wp.int32),  # each waypoint's target links as bits, -1 all
    held: wp.array1d(dtype=wp.int32),  # each frame's held target links as bits
    checked: wp.array1d(dtype=wp.int32),
    sphere_active: wp.array2d(dtype=wp.int32),
    reference_frames: wp.array2d(dtype=wp.int32),
):
    """Flag each frame of a split with its held links, collision check, checked spheres and pairs' reference frames."""
    frame = wp.tid()
    last = frames.shape[0] - 1
    segment = int(0)
    while segment < last - 1 and frames[segment + 1] < frame:
        segment += 1
    hold = int(0)
    for k in range(last):  # a waypoint holds its links, and those both its segments hold
        if frames[k] == frame:
            hold = named[k] | wp.where(k > 0, locked[wp.max(k - 1, 0)] & locked[wp.min(k, last - 1)], 0)
    if frame > frames[segment] and frame < frames[segment + 1]:
        hold = locked[segment]
    held[frame] = wp.where(frame == frames[last] and lock_goal != 0, -1, hold)
    checked[frame] = wp.where(frame == 0, 1, check[segment])
    inner = frame == frames[segment + 1] and segment < last - 1
    for k in range(spheres.shape[1]):
        sphere_active[frame, k] = spheres[segment, k] * wp.where(inner, spheres[wp.min(segment + 1, last - 1), k], 1)
    for k in range(pairs.shape[1]):
        reference_frames[frame, k] = wp.where(pairs[segment, k] != 0, frames[wp.max(pairs[segment, k] - 1, 0)], -1)


@wp.kernel
def _line_frames_kernel(
    frames: wp.array1d(dtype=wp.int32),  # each waypoint's frame
    start: wp.array3d(dtype=wp.vec3),  # (batch, segments, links): where each segment's line starts
    axis: wp.array3d(dtype=wp.vec4),  # (batch, segments, links): its direction and weight, 0 off a line
    targets: wp.array4d(dtype=wp.float32),  # (batch, frames, links, 3)
    axes: wp.array4d(dtype=wp.float32),  # (batch, frames, links, 4)
):
    """Each frame of a segment that moves its links on lines, and a waypoint a line runs through: that line."""
    b, f, k = wp.tid()  # pyright: ignore[reportAssignmentType]
    last = frames.shape[0] - 1
    s = int(0)
    while s < last - 1 and frames[s + 1] <= f:
        s += 1
    p, a = start[b, s, k], axis[b, s, k]
    on = f > frames[s] and f < frames[s + 1]
    if f == frames[s] and s > 0:  # a waypoint inside one line
        on = axis[b, s - 1, k][3] > 0.0 and a[3] > 0.0
    for c in range(3):
        targets[b, f, k, c] = p[c]
    for c in range(4):
        axes[b, f, k, c] = wp.where(on, a[c], 0.0)


@wp.kernel
def _line_reseed_kernel(
    T_world_link: wp.array3d(dtype=wp_vec7),  # (rows, frames, links)
    frames: wp.array1d(dtype=wp.int32),  # each waypoint's frame
    axes: wp.array4d(dtype=wp.float32),  # (batch, frames, tools, 4): each frame's line, weight 0 off one
    tools: wp.array1d(dtype=wp.int32),  # the target links
    joint_links: wp.array1d(dtype=wp.int32),  # each joint's target links as bits, -1 for none of them
    q: wp.array3d(dtype=wp.float32),
):
    """A line's frames between waypoints on the joint-space line between them, as far along as the plan's link is."""
    row, f, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    b = row // wp.max(1, q.shape[0] // axes.shape[0])
    last = frames.shape[0] - 1
    s = int(0)
    while s < last - 1 and frames[s + 1] <= f:
        s += 1
    first, end = frames[s], frames[s + 1]
    if f <= first or f >= end or joint_links[dof] < 0:
        return
    for k in range(tools.shape[0]):
        if (joint_links[dof] >> k) & 1 != 0 and axes[b, f, k, 3] > 0.0:
            ta, te, tf = (
                T_world_link[row, first, tools[k]],
                T_world_link[row, end, tools[k]],
                T_world_link[row, f, tools[k]],
            )
            pa = wp.vec3(ta[0], ta[1], ta[2])
            span = wp.vec3(te[0], te[1], te[2]) - pa
            along = wp.dot(wp.vec3(tf[0], tf[1], tf[2]) - pa, span) / wp.max(wp.dot(span, span), 1.0e-12)
            alpha = wp.clamp(along, 0.0, 1.0)
            q[row, f, dof] = (1.0 - alpha) * q[row, first, dof] + alpha * q[row, end, dof]


@wp.kernel
def _held_radii_kernel(
    radii: wp.array1d(dtype=wp.float32),
    spheres: wp.array2d(dtype=wp.int32),  # each segment: 1 checks each sphere
    segment: int,
    out: wp.array1d(dtype=wp.float32),
):
    """The radii of the spheres `segment` checks, -1e9 (never colliding) for the others."""
    k = wp.tid()
    out[k] = wp.where(spheres[segment, k] != 0, radii[k], -1.0e9)


@wp.kernel
def _collision_mask_kernel(
    base: wp.array3d(dtype=wp.bool),
    checked: wp.array1d(dtype=wp.int32),
    sphere_active: wp.array2d(dtype=wp.int32),
    sphere_indices: wp.array1d(dtype=wp.int32),
    out: wp.array3d(dtype=wp.bool),
):
    row, frame, sphere = wp.tid()  # pyright: ignore[reportAssignmentType]
    active = sphere_active[frame, sphere_indices[sphere]] != 0
    out[row, frame, sphere] = base[row, frame, sphere] and checked[frame] != 0 and active


# --- stages and retries -----------------------------------------------------
@wp.kernel
def _score_condition_kernel(
    best_scores: wp.array1d(dtype=wp.float32), feasible: int, condition: wp.array1d(dtype=wp.int32)
):
    """condition = 1 when some query's best score is feasible (`feasible` 1) or infeasible (`feasible` 0)."""
    batch_idx = wp.tid()
    if (best_scores[batch_idx] < 1.0e6) == (feasible != 0):
        condition[0] = 1


@wp.kernel
def _set_best_retry_result_kernel(
    scores: wp.array1d(dtype=wp.float32),
    q: wp.array3d(dtype=wp.float32),
    base: wp.array2d(dtype=wp_vec7),
    start_distance: wp.array1d(dtype=wp.float32),
    best_score: wp.array1d(dtype=wp.float32),
    condition: wp.array1d(dtype=wp.int32),
    final_q: wp.array3d(dtype=wp.float32),
    final_base: wp.array2d(dtype=wp_vec7),
):
    batch, lane = wp.tid()  # pyright: ignore[reportAssignmentType]  # a block per query, its lanes over the frames
    better = scores[batch] < best_score[batch]
    row_sync()  # every lane compared before the score is replaced
    if better:
        for frame in range(lane, q.shape[1], wp.block_dim()):
            final_base[batch, frame] = base[batch, frame]
            for dof in range(q.shape[2]):
                final_q[batch, frame, dof] = q[batch, frame, dof]
    if lane == 0:
        best = wp.where(better, scores[batch], best_score[batch])
        best_score[batch] = best
        # Retry infeasible plans (score ≥1e6), except a colliding start that retries cannot fix.
        if best >= 1.0e6 and start_distance[batch] >= 0.0:
            wp.atomic_max(condition, 0, 1)


@wp.kernel
def _select_fastest_kernel(
    q: wp.array3d(dtype=wp.float32),  # (batch * candidates, frames, dofs)
    scores: wp.array1d(dtype=wp.float32),
    timed_q: wp.array3d(dtype=wp.float32),  # (batch * candidates, samples, dofs): each candidate's time-optimal plan
    duration: wp.array1d(dtype=wp.float32),  # its motion time
    span: wp.array1d(dtype=wp.float32),  # the time all its samples span
    penetration: wp.array1d(dtype=wp.float32),  # its timed samples' deepest scene penetration
    best_q: wp.array3d(dtype=wp.float32),
    best_score: wp.array1d(dtype=wp.float32),
    best_timed_q: wp.array3d(dtype=wp.float32),
    best_duration: wp.array1d(dtype=wp.float32),  # its span; -1 when no candidate is feasible
):
    """Each query's shortest feasible candidate (score < 1e6, timed within 100 s, clear), a thread per sample."""
    batch, sample = wp.tid()  # pyright: ignore[reportAssignmentType]
    best = int(-1)
    num_candidates = q.shape[0] // best_q.shape[0]
    for c in range(num_candidates):
        row = batch * num_candidates + c
        valid = scores[row] < 1.0e6 and duration[row] < 100.0 and penetration[row] <= 0.0
        if valid and (best < 0 or duration[row] < duration[batch * num_candidates + best]):
            best = c
    row = batch * num_candidates + best
    if sample == 0:
        best_duration[batch] = wp.where(best >= 0, span[row], -1.0)
        if best >= 0:
            best_score[batch] = duration[row]
        else:
            best_score[batch] = wp.max(best_score[batch], 1.0e6)
    if best < 0:
        return
    for dof in range(timed_q.shape[2]):
        if sample < timed_q.shape[1]:
            best_timed_q[batch, sample, dof] = timed_q[row, sample, dof]
        if sample < q.shape[1]:
            best_q[batch, sample, dof] = q[row, sample, dof]


@wp.kernel
def _fallback_kernel(
    q: wp.array3d(dtype=wp.float32),  # (batch * candidates, frames, dofs): the last stage's candidates
    scores: wp.array1d(dtype=wp.float32),
    first_q: wp.array3d(dtype=wp.float32),  # the first stage's
    first_scores: wp.array1d(dtype=wp.float32),
    merged_scores: wp.array1d(dtype=wp.float32),
):
    """A candidate the last stage left infeasible falls back to the first stage's, when that one was feasible."""
    row, frame = wp.tid()  # pyright: ignore[reportAssignmentType]
    back = scores[row] >= 1.0e6 and first_scores[row] < 1.0e6
    if frame == 0:
        merged_scores[row] = wp.where(back, first_scores[row], scores[row])
    if back:
        for dof in range(q.shape[2]):
            q[row, frame, dof] = first_q[row, frame, dof]


@wp.kernel
def _keep_timed_kernel(
    scores: wp.array1d(dtype=wp.float32),
    best_score: wp.array1d(dtype=wp.float32),  # before this round's plans are kept: kept where scores are below it
    strict: int,  # 0: also where they equal it
    timed_q: wp.array3d(dtype=wp.float32),
    duration: wp.array1d(dtype=wp.float32),
    final_timed_q: wp.array3d(dtype=wp.float32),
    final_duration: wp.array1d(dtype=wp.float32),
    missing: wp.array1d(dtype=wp.int32),  # set when a kept plan has no timing
):
    """Keep the timing of each query's kept plan; flag a kept plan the round could not time."""
    batch, sample = wp.tid()  # pyright: ignore[reportAssignmentType]
    if scores[batch] > best_score[batch] or (strict != 0 and scores[batch] == best_score[batch]):
        return
    for dof in range(timed_q.shape[2]):
        final_timed_q[batch, sample, dof] = timed_q[batch, sample, dof]
    if sample == 0:
        final_duration[batch] = duration[batch]
        if duration[batch] < 0.0:
            wp.atomic_max(missing, 0, 1)


@wp.kernel
def _unpack_replay_kernel(
    staged: wp.array2d(dtype=wp.float32),  # (queries, dofs + 7 * links + 1): start, goal poses, scene index
    start_q: wp.array2d(dtype=wp.float32),
    goal: wp.array2d(dtype=wp.float32),  # the goal poses' floats
    scene_indices: wp.array1d(dtype=wp.int32),
):
    """Scatter one upload of a replayed plan's start, goal and scene to the buffers its graph reads."""
    row = wp.tid()
    dofs = start_q.shape[1]
    for j in range(dofs):
        start_q[row, j] = staged[row, j]
    for j in range(goal.shape[1]):
        goal[row, j] = staged[row, dofs + j]
    scene_indices[row] = int(staged[row, dofs + goal.shape[1]])


# --- executed history --------------------------------------------------------
@wp.kernel
def _append_q_history_kernel(
    q_history: wp.array3d(dtype=wp.float32),
    start_q: wp.array2d(dtype=wp.float32),
):
    batch, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    q_history[batch, 0, dof] = q_history[batch, 1, dof]
    q_history[batch, 1, dof] = q_history[batch, 2, dof]
    q_history[batch, 2, dof] = start_q[batch, dof]


# --- straight paths ---------------------------------------------------------
@wp.kernel
def _track_targets_kernel(
    start: wp.array2d(dtype=wp_vec7), goal: wp.array2d(dtype=wp_vec7), alpha: float, out: wp.array2d(dtype=wp_vec7)
):
    """Each target link's pose `alpha` of the way along its straight path."""
    row, link = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[row, link] = se3_interpolate_func(start[row, link], goal[row, link], alpha)


@wp.kernel
def _track_step_kernel(
    prev_q: wp.array2d(dtype=wp.float32),
    q: wp.array2d(dtype=wp.float32),
    reached: wp.array1d(dtype=wp.bool),
    max_joint_step: float,
    frame: int,
    q_traj: wp.array3d(dtype=wp.float32),
    success: wp.array1d(dtype=wp.bool),
):
    """Store a frame's joints; a row fails where the frame missed its poses or a joint jumped (another posture)."""
    row = wp.tid()
    for dof in range(q.shape[1]):
        q_traj[row, frame, dof] = q[row, dof]
        if wp.abs(q[row, dof] - prev_q[row, dof]) > max_joint_step:
            success[row] = False
    if not reached[row]:
        success[row] = False
