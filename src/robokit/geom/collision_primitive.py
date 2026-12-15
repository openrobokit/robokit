# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportAttributeAccessIssue=false, reportReturnType=false
# ruff: noqa: PLR1714, PLR1716
# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""MuJoCo Warp's sphere, capsule, cylinder and box pair colliders, ported verbatim from mujoco-warp 3.17.0."""

from typing import Tuple

import warp as wp

from robokit.geom.gjk import safe_div


MJ_MINVAL = 1.0e-15  # mujoco.mjMINVAL
MJ_MAXVAL = 1.0e10  # mujoco.mjMAXVAL

mat23f = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


@wp.func
def normalize_with_norm(x: wp.vec3) -> Tuple[wp.vec3, float]:
    norm = wp.length(x)
    if norm == 0.0:
        return x, 0.0
    return x / norm, norm


@wp.func
def plane_sphere(
    plane_normal: wp.vec3, plane_pos: wp.vec3, sphere_pos: wp.vec3, sphere_radius: float
) -> Tuple[float, wp.vec3]:
    dist = wp.dot(sphere_pos - plane_pos, plane_normal) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + 0.5 * dist)
    return dist, pos


@wp.func
def sphere_sphere(
    # In:
    pos1: wp.vec3,
    radius1: float,
    pos2: wp.vec3,
    radius2: float,
) -> Tuple[float, wp.vec3, wp.vec3]:
    """Sphere-sphere collision calculation.

    Args:
      pos1: Center position of the first sphere.
      radius1: Radius of the first sphere.
      pos2: Center position of the second sphere.
      radius2: Radius of the second sphere.

    Returns:
      - Distance between sphere surfaces (negative if overlapping).
      - Contact position.
      - Contact normal vector.
    """
    dir = pos2 - pos1
    dist = wp.length(dir)
    if dist == 0.0:
        n = wp.vec3(1.0, 0.0, 0.0)
    else:
        n = dir / dist
    dist = dist - (radius1 + radius2)
    pos = pos1 + n * (radius1 + 0.5 * dist)
    return dist, pos, n


@wp.func
def sphere_capsule(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> Tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-capsule collision.

    Args:
      sphere_pos: Center position of the sphere.
      sphere_radius: Radius of the sphere.
      capsule_pos: Center position of the capsule.
      capsule_axis: Axis direction of the capsule.
      capsule_radius: Radius of the capsule.
      capsule_half_length: Half length of the capsule.

    Returns:
      - Vector of contact distances.
      - Matrix of contact positions (one per row).
      - Matrix of contact normal vectors (one per row).
    """
    # Project the sphere center directly onto the capsule centerline.
    offset = sphere_pos - capsule_pos
    projection = wp.clamp(
        wp.dot(capsule_axis, offset),
        -capsule_half_length,
        capsule_half_length,
    )
    pt = capsule_pos + capsule_axis * projection

    # Use sphere-sphere collision between sphere and closest point
    return sphere_sphere(sphere_pos, sphere_radius, pt, capsule_radius)


@wp.func
def capsule_capsule(
    # In:
    cap1_pos: wp.vec3,
    cap1_axis: wp.vec3,
    cap1_radius: float,
    cap1_half_length: float,
    cap2_pos: wp.vec3,
    cap2_axis: wp.vec3,
    cap2_radius: float,
    cap2_half_length: float,
    margin: float,
) -> Tuple[wp.vec2, mat23f, mat23f]:
    """Core contact geometry calculation for capsule-capsule collision.

    Args:
      cap1_pos: Center position of the first capsule.
      cap1_axis: Axis direction of the first capsule.
      cap1_radius: Radius of the first capsule.
      cap1_half_length: Half length of the first capsule.
      cap2_pos: Center position of the second capsule.
      cap2_axis: Axis direction of the second capsule.
      cap2_radius: Radius of the second capsule.
      cap2_half_length: Half length of the second capsule.
      margin: Collision margin for filtering contacts.

    Returns:
      - Vector of contact distances (wp.inf for invalid contacts).
      - Matrix of contact positions (one per row).
      - Matrix of contact normal vectors (one per row).
    """
    contact_dist = wp.vec2(wp.inf, wp.inf)
    contact_pos = mat23f()
    contact_normal = mat23f()

    # calculate scaled axes and center difference
    axis1 = cap1_axis * cap1_half_length
    axis2 = cap2_axis * cap2_half_length
    dif = cap1_pos - cap2_pos

    # compute matrix coefficients and determinant
    ma = wp.dot(axis1, axis1)
    mb = -wp.dot(axis1, axis2)
    mc = wp.dot(axis2, axis2)
    u = -wp.dot(axis1, dif)
    v = wp.dot(axis2, dif)
    det = ma * mc - mb * mb

    # non-parallel axes: 1 contact
    if wp.abs(det) >= MJ_MINVAL:
        inv_det = 1.0 / det
        x1 = (mc * u - mb * v) * inv_det
        x2 = (ma * v - mb * u) * inv_det

        if x1 > 1.0:
            x1 = 1.0
            x2 = (v - mb) / mc
        elif x1 < -1.0:
            x1 = -1.0
            x2 = (v + mb) / mc

        if x2 > 1.0:
            x2 = 1.0
            x1 = wp.clamp((u - mb) / ma, -1.0, 1.0)
        elif x2 < -1.0:
            x2 = -1.0
            x1 = wp.clamp((u + mb) / ma, -1.0, 1.0)

        # find nearest points
        vec1 = cap1_pos + axis1 * x1
        vec2 = cap2_pos + axis2 * x2

        dist, pos, normal = sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            contact_dist[0] = dist
            contact_pos[0] = pos
            contact_normal[0] = normal

    # parallel axes: test all 4 endpoint pairs, keep first 2 that pass margin check
    else:
        contact_count = 0

        # x1 = 1: test positive end of capsule 1
        vec1 = cap1_pos + axis1
        x2 = wp.clamp((v - mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            contact_dist[contact_count] = dist
            contact_pos[contact_count] = pos
            contact_normal[contact_count] = normal
            contact_count += 1

        # x1 = -1: test negative end of capsule 1
        vec1 = cap1_pos - axis1
        x2 = wp.clamp((v + mb) / mc, -1.0, 1.0)
        vec2 = cap2_pos + axis2 * x2
        dist, pos, normal = sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        if dist <= margin:
            contact_dist[contact_count] = dist
            contact_pos[contact_count] = pos
            contact_normal[contact_count] = normal
            contact_count += 1

        # x2 = 1: test positive end of capsule 2
        if contact_count < 2:
            vec2 = cap2_pos + axis2
            x1 = wp.clamp((u - mb) / ma, -1.0, 1.0)
            vec1 = cap1_pos + axis1 * x1
            dist, pos, normal = sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
            if dist <= margin:
                contact_dist[contact_count] = dist
                contact_pos[contact_count] = pos
                contact_normal[contact_count] = normal
                contact_count += 1

        # x2 = -1: test negative end of capsule 2
        if contact_count < 2:
            vec2 = cap2_pos - axis2
            x1 = wp.clamp((u + mb) / ma, -1.0, 1.0)
            vec1 = cap1_pos + axis1 * x1
            dist, pos, normal = sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
            if dist <= margin:
                contact_dist[contact_count] = dist
                contact_pos[contact_count] = pos
                contact_normal[contact_count] = normal

    return contact_dist, contact_pos, contact_normal


@wp.func
def sphere_cylinder(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> Tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-cylinder collision.

    Args:
      sphere_pos: Center position of the sphere.
      sphere_radius: Radius of the sphere.
      cylinder_pos: Center position of the cylinder.
      cylinder_axis: Axis direction of the cylinder.
      cylinder_radius: Radius of the cylinder.
      cylinder_half_height: Half height of the cylinder.

    Returns:
      - Vector of contact distances.
      - Matrix of contact positions (one per row).
      - Matrix of contact normal vectors (one per row).
    """
    vec = sphere_pos - cylinder_pos
    x = wp.dot(vec, cylinder_axis)

    a_proj = cylinder_axis * x
    p_proj = vec - a_proj
    p_proj_sqr = wp.dot(p_proj, p_proj)

    collide_side = wp.abs(x) < cylinder_half_height
    collide_cap = p_proj_sqr < (cylinder_radius * cylinder_radius)

    if collide_side and collide_cap:
        dist_cap = cylinder_half_height - wp.abs(x)
        dist_radius = cylinder_radius - wp.sqrt(p_proj_sqr)

        if dist_cap < dist_radius:
            collide_side = False
        else:
            collide_cap = False

    # side collision
    if collide_side:
        pos_target = cylinder_pos + a_proj
        return sphere_sphere(sphere_pos, sphere_radius, pos_target, cylinder_radius)
    # cap collision
    elif collide_cap:
        if x > 0.0:
            # top cap
            pos_cap = cylinder_pos + cylinder_axis * cylinder_half_height
            plane_normal = cylinder_axis
        else:
            # bottom cap
            pos_cap = cylinder_pos - cylinder_axis * cylinder_half_height
            plane_normal = -cylinder_axis

        dist, pos = plane_sphere(plane_normal, pos_cap, sphere_pos, sphere_radius)
        return dist, pos, -plane_normal  # flip normal after position calculation
    # corner collision
    else:
        inv_len = safe_div(1.0, wp.sqrt(p_proj_sqr))
        p_proj = p_proj * (cylinder_radius * inv_len)

        cap_offset = cylinder_axis * (wp.sign(x) * cylinder_half_height)
        pos_corner = cylinder_pos + cap_offset + p_proj

        return sphere_sphere(sphere_pos, sphere_radius, pos_corner, 0.0)


@wp.func
def sphere_box(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
) -> Tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-box collision.

    Args:
      sphere_pos: Center position of the sphere.
      sphere_radius: Radius of the sphere.
      box_pos: Center position of the box.
      box_rot: Rotation matrix of the box.
      box_size: Half-extents of the box along each axis.

    Returns:
      - Vector of contact distances.
      - Contact positions.
      - Contact normal vectors.
    """
    center = wp.transpose(box_rot) @ (sphere_pos - box_pos)

    clamped = wp.max(-box_size, wp.min(box_size, center))
    clamped_dir, dist = normalize_with_norm(clamped - center)

    # sphere center inside box
    if dist <= MJ_MINVAL:
        closest = 2.0 * (box_size[0] + box_size[1] + box_size[2])
        k = wp.int32(0)
        for i in range(6):
            face_dist = wp.abs(wp.where(i % 2, 1.0, -1.0) * box_size[i // 2] - center[i // 2])
            if closest > face_dist:
                closest = face_dist
                k = i

        nearest = wp.vec3(0.0)
        nearest[k // 2] = wp.where(k % 2, -1.0, 1.0)
        pos = center + nearest * (sphere_radius - closest) / 2.0
        contact_normal = box_rot @ nearest
        contact_distance = -closest - sphere_radius

    else:
        deepest = center + clamped_dir * sphere_radius
        pos = 0.5 * (clamped + deepest)
        contact_normal = box_rot @ clamped_dir
        contact_distance = dist - sphere_radius

    contact_position = box_pos + box_rot @ pos

    return contact_distance, contact_position, contact_normal


@wp.func
def capsule_box(
    # In:
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
) -> Tuple[wp.vec2, mat23f, mat23f]:
    """Core contact geometry calculation for capsule-box collision.

    Args:
      capsule_pos: Center position of the capsule.
      capsule_axis: Axis direction of the capsule.
      capsule_radius: Radius of the capsule.
      capsule_half_length: Half length of the capsule.
      box_pos: Center position of the box.
      box_rot: Rotation matrix of the box.
      box_size: Half-extents of the box along each axis.

    Returns:
      - Vector of contact distances (MJ_MAXVAL for unpopulated contacts).
      - Matrix of contact positions (one per row).
      - Matrix of contact normal vectors (one per row).
    """
    # Based on the mjc implementation
    boxmatT = wp.transpose(box_rot)
    pos = boxmatT @ (capsule_pos - box_pos)
    axis = boxmatT @ capsule_axis
    halfaxis = axis * capsule_half_length  # halfaxis is the capsule direction
    axisdir = wp.int32(halfaxis[0] > 0.0) + 2 * wp.int32(halfaxis[1] > 0.0) + 4 * wp.int32(halfaxis[2] > 0.0)

    # keep track of closest point
    bestdist = wp.float32(1.0e32)
    bestsegmentpos = wp.float32(-12)

    # cltype: encoded collision configuration
    # cltype / 3 == 0 : lower corner is closest to the capsule
    #            == 2 : upper corner is closest to the capsule
    #            == 1 : middle of the edge is closest to the capsule
    # cltype % 3 == 0 : lower corner is closest to the box
    #            == 2 : upper corner is closest to the box
    #            == 1 : middle of the capsule is closest to the box
    cltype = wp.int32(-4)

    # clface: index of the closest face of the box to the capsule
    # -1: no face is closest (edge or corner is closest)
    # 0, 1, 2: index of the axis perpendicular to the closest face
    clface = wp.int32(-12)

    # first: consider cases where a face of the box is closest
    for i in range(-1, 2, 2):
        axisTip = pos + wp.float32(i) * halfaxis
        boxPoint = wp.vec3(axisTip)

        n_out = wp.int32(0)
        ax_out = wp.int32(-1)

        for j in range(3):
            if boxPoint[j] < -box_size[j]:
                n_out += 1
                ax_out = j
                boxPoint[j] = -box_size[j]
            elif boxPoint[j] > box_size[j]:
                n_out += 1
                ax_out = j
                boxPoint[j] = box_size[j]

        if n_out > 1:
            continue

        dist = wp.length_sq(boxPoint - axisTip)

        if dist < bestdist:
            bestdist = dist
            bestsegmentpos = wp.float32(i)
            cltype = -2 + i
            clface = ax_out

    # second: consider cases where an edge of the box is closest
    clcorner = wp.int32(-123)  # which corner is the closest
    cledge = wp.int32(-123)  # which axis
    bestboxpos = wp.float32(0.0)

    for i in range(8):
        for j in range(3):
            if (i & (1 << j)) != 0:
                continue

            c2 = wp.int32(-123)

            # box_pt is the starting point (corner) on the box
            box_pt = wp.cw_mul(
                wp.vec3(
                    wp.where(i & 1, 1.0, -1.0),
                    wp.where(i & 2, 1.0, -1.0),
                    wp.where(i & 4, 1.0, -1.0),
                ),
                box_size,
            )
            box_pt[j] = 0.0

            # find closest point between capsule and the edge
            dif = box_pt - pos

            u = -box_size[j] * dif[j]
            v = wp.dot(halfaxis, dif)
            ma = box_size[j] * box_size[j]
            mb = -box_size[j] * halfaxis[j]
            mc = capsule_half_length * capsule_half_length
            det = ma * mc - mb * mb
            if wp.abs(det) < MJ_MINVAL:
                continue

            idet = 1.0 / det
            # sX : X=1 means middle of segment. X=0 or 2 one or the other end

            x1 = wp.float32((mc * u - mb * v) * idet)
            x2 = wp.float32((ma * v - mb * u) * idet)

            s1 = wp.int32(1)
            s2 = wp.int32(1)

            if x1 > 1:
                x1 = 1.0
                s1 = 2
                x2 = safe_div(v - mb, mc)
            elif x1 < -1:
                x1 = -1.0
                s1 = 0
                x2 = safe_div(v + mb, mc)

            x2_over = x2 > 1.0
            if x2_over or x2 < -1.0:
                if x2_over:
                    x2 = 1.0
                    s2 = 2
                    x1 = safe_div(u - mb, ma)
                else:
                    x2 = -1.0
                    s2 = 0
                    x1 = safe_div(u + mb, ma)

                if x1 > 1:
                    x1 = 1.0
                    s1 = 2
                elif x1 < -1:
                    x1 = -1.0
                    s1 = 0

            dif -= halfaxis * x2
            dif[j] += box_size[j] * x1

            # encode relative positions of the closest points
            ct = s1 * 3 + s2

            dif_sq = wp.length_sq(dif)
            if dif_sq < bestdist - MJ_MINVAL:
                bestdist = dif_sq
                bestsegmentpos = x2
                bestboxpos = x1
                # ct<6 means closest point on box is at lower end or middle of edge
                c2 = ct // 6

                clcorner = i + (1 << j) * c2  # index of closest box corner
                cledge = j  # axis index of closest box edge
                cltype = ct  # encoded collision configuration

    best = wp.float32(0.0)

    p = wp.vec2(pos.x, pos.y)
    dd = wp.vec2(halfaxis.x, halfaxis.y)
    s = wp.vec2(box_size[0], box_size[1])
    secondpos = wp.float32(-4.0)

    uu = dd.x * s.y
    vv = dd.y * s.x
    w_neg = dd.x * p.y - dd.y * p.x < 0

    best = wp.float32(-1.0)

    ee1 = uu - vv
    ee2 = uu + vv

    if wp.abs(ee1) > best:
        best = wp.abs(ee1)
        c1 = wp.where((ee1 < 0) == w_neg, 0, 3)

    if wp.abs(ee2) > best:
        best = wp.abs(ee2)
        c1 = wp.where((ee2 > 0) == w_neg, 1, 2)

    if cltype == -4:  # invalid type
        return wp.vec2(MJ_MAXVAL), mat23f(), mat23f()

    if cltype >= 0 and cltype // 3 != 1:  # closest to a corner of the box
        c1 = axisdir ^ clcorner
        # Calculate relative orientation between capsule and corner
        # There are two possible configurations:
        # 1. Capsule axis points toward/away from corner
        # 2. Capsule axis aligns with a face or edge
        if c1 != 0 and c1 != 7:  # create second contact point
            if c1 == 1 or c1 == 2 or c1 == 4:
                mul = 1
            else:
                mul = -1
                c1 = 7 - c1

            # "de" and "dp" distance from first closest point on the capsule to both ends of it
            # mul is a direction along the capsule's axis

            if c1 == 1:
                ax = 0
                ax1 = 1
                ax2 = 2
            elif c1 == 2:
                ax = 1
                ax1 = 2
                ax2 = 0
            elif c1 == 4:
                ax = 2
                ax1 = 0
                ax2 = 1

            if axis[ax] * axis[ax] > 0.5:  # second point along the edge of the box
                m = 2.0 * safe_div(box_size[ax], wp.abs(halfaxis[ax]))
                secondpos = min(1.0 - wp.float32(mul) * bestsegmentpos, m)
            else:  # second point along a face of the box
                # check for overshoot again
                m = 2.0 * min(
                    safe_div(box_size[ax1], wp.abs(halfaxis[ax1])),
                    safe_div(box_size[ax2], wp.abs(halfaxis[ax2])),
                )
                secondpos = -min(1.0 + wp.float32(mul) * bestsegmentpos, m)
            secondpos *= wp.float32(mul)

    elif cltype >= 0 and cltype // 3 == 1:  # we are on box's edge
        # Calculate relative orientation between capsule and edge
        # Two possible configurations:
        # - T configuration: c1 = 2^n (no additional contacts)
        # - X configuration: c1 != 2^n (potential additional contacts)
        c1 = axisdir ^ clcorner
        c1 &= 7 - (1 << cledge)  # mask out edge axis to determine configuration

        if c1 == 1 or c1 == 2 or c1 == 4:  # create second contact point
            if cledge == 0:
                ax1 = 1
                ax2 = 2
            if cledge == 1:
                ax1 = 2
                ax2 = 0
            if cledge == 2:
                ax1 = 0
                ax2 = 1
            ax = cledge

            # find which face the capsule has a lower angle, and switch the axis
            if wp.abs(axis[ax1]) > wp.abs(axis[ax2]):
                ax1 = ax2
            ax2 = 3 - ax - ax1

            # mul determines direction along capsule axis for second contact point
            if c1 & (1 << ax2):
                mul = 1
                secondpos = 1.0 - bestsegmentpos
            else:
                mul = -1
                secondpos = 1.0 + bestsegmentpos

            # now find out whether we point towards the opposite side or towards one of the sides
            # and also find the farthest point along the capsule that is above the box

            e1 = 2.0 * safe_div(box_size[ax2], wp.abs(halfaxis[ax2]))
            secondpos = min(e1, secondpos)

            if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0):
                e2 = 1.0 - bestboxpos
            else:
                e2 = 1.0 + bestboxpos

            e1 = box_size[ax] * safe_div(e2, wp.abs(halfaxis[ax]))

            secondpos = min(e1, secondpos)
            secondpos *= wp.float32(mul)

    elif cltype < 0:
        # similarly we handle the case when one capsule's end is closest to a face of the box
        # and find where is the other end pointing to and clamping to the farthest point
        # of the capsule that's above the box
        # if the closest point is inside the box there's no need for a second point

        if clface != -1:  # create second contact point
            mul = wp.where(cltype == -3, 1, -1)
            secondpos = 2.0

            tmp1 = pos - halfaxis * wp.float32(mul)

            for i in range(3):
                if i != clface:
                    ha_r = safe_div(wp.float32(mul), halfaxis[i])
                    e1 = (box_size[i] - tmp1[i]) * ha_r
                    if 0 < e1 and e1 < secondpos:
                        secondpos = e1

                    e1 = (-box_size[i] - tmp1[i]) * ha_r
                    if 0 < e1 and e1 < secondpos:
                        secondpos = e1

            secondpos *= wp.float32(mul)

    # create sphere in original orientation at first contact point
    s1_pos_l = pos + halfaxis * bestsegmentpos
    s1_pos_g = box_rot @ s1_pos_l + box_pos

    # collide with sphere using core function
    dist1, pos1, normal1 = sphere_box(s1_pos_g, capsule_radius, box_pos, box_rot, box_size)

    if secondpos > -3:  # secondpos was modified
        s2_pos_l = pos + halfaxis * (secondpos + bestsegmentpos)
        s2_pos_g = box_rot @ s2_pos_l + box_pos

        # collide with sphere using core function
        dist2, pos2, normal2 = sphere_box(s2_pos_g, capsule_radius, box_pos, box_rot, box_size)
    else:
        dist2 = MJ_MAXVAL
        pos2 = wp.vec3()
        normal2 = wp.vec3()

    return (
        wp.vec2(dist1, dist2),
        mat23f(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2]),
        mat23f(normal1[0], normal1[1], normal1[2], normal2[0], normal2[1], normal2[2]),
    )
