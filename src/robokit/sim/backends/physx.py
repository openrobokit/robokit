# pyright: reportArgumentType=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportOperatorIssue=false
# pyright: reportOptionalSubscript=false
# pyright: reportIndexIssue=false
# pyright: reportMissingImports=false
"""`PhysXSim`: MuJoCo models' worlds on GPU PhysX (ovphysx), read and written as MuJoCo's data fields."""

import math
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.types import vec10

from robokit.sim.backend import PhysXConfig
from robokit.sim.backends.engine import EngineSim
from robokit.sim.base import _mask_kernel, mjmath


DEG = 180.0 / math.pi
_ROOT = ["rootPosition", "rootOrientation", "rootLinearVelocity", "rootAngularVelocity"]
_DRIVE = ["jointPositionTarget", "jointVelocityTarget", "jointActuationForce"]


# --- kernels ---------------------------------------------------------------
@wp.func
def _vec3(a: wp.array(dtype=float), r: int) -> wp.vec3:
    return wp.vec3(a[3 * r], a[3 * r + 1], a[3 * r + 2])


@wp.kernel
def _pull_roots_kernel(
    pos: wp.array(dtype=float),
    quat: wp.array(dtype=float),
    lin: wp.array(dtype=float),
    ang: wp.array(dtype=float),
    rows: wp.array2d(dtype=int),
    link: wp.array(dtype=int),
    qadr: wp.array(dtype=int),
    dadr: wp.array(dtype=int),
    com: wp.array2d(dtype=wp.vec3),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
):
    """A free tree's root pose (xyzw) and centre-of-mass velocity to MuJoCo's free joint (wxyz, origin, local)."""
    w, t = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, a, d = rows[w, t], qadr[t], dadr[t]
    q = wp.normalize(wp.quat(quat[4 * r], quat[4 * r + 1], quat[4 * r + 2], quat[4 * r + 3]))
    p, om = _vec3(pos, r), _vec3(ang, r)
    v = _vec3(lin, r) - wp.cross(om, wp.quat_rotate(q, com[w, link[t]]))
    om = wp.quat_rotate_inv(q, om)
    for k in range(3):
        qpos[w, a + k] = p[k]
        qvel[w, d + k] = v[k]
        qvel[w, d + 3 + k] = om[k]
        qpos[w, a + 4 + k] = q[k]
    qpos[w, a + 3] = q[3]


@wp.kernel
def _pull_dofs_kernel(
    jpos: wp.array(dtype=float),
    jvel: wp.array(dtype=float),
    rows: wp.array2d(dtype=int),
    qadr: wp.array(dtype=int),
    dof: wp.array(dtype=int),
    scale: wp.array(dtype=float),
    offset: wp.array(dtype=float),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
):
    """Each hinge's or slide's PhysX position and speed (deg or m) to `qpos` and `qvel`."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r = rows[w, i]
    qpos[w, qadr[i]] = jpos[r] / scale[i] + offset[i]
    qvel[w, dof[i]] = jvel[r] / scale[i]


@wp.kernel
def _dirty_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    last_qpos: wp.array2d(dtype=float),
    last_qvel: wp.array2d(dtype=float),
    dirty: wp.array(dtype=wp.uint8),
):
    """Mark the worlds whose `qpos` or `qvel` changed since PhysX's were read: their state goes to PhysX."""
    w = wp.tid()
    d = wp.uint8(0)
    for i in range(qpos.shape[1]):
        if qpos[w, i] != last_qpos[w, i]:
            d = wp.uint8(1)
    for i in range(qvel.shape[1]):
        if qvel[w, i] != last_qvel[w, i]:
            d = wp.uint8(1)
    dirty[w] = d


@wp.kernel
def _push_roots_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    dirty: wp.array(dtype=wp.uint8),
    rows: wp.array2d(dtype=int),
    link: wp.array(dtype=int),
    qadr: wp.array(dtype=int),
    dadr: wp.array(dtype=int),
    com: wp.array2d(dtype=wp.vec3),
    pos: wp.array(dtype=float),
    quat: wp.array(dtype=float),
    lin: wp.array(dtype=float),
    ang: wp.array(dtype=float),
    mask: wp.array(dtype=wp.uint8),
):
    """`_pull_roots_kernel` reversed, for the dirty worlds' rows."""
    w, t = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, a, d = rows[w, t], qadr[t], dadr[t]
    mask[r] = dirty[w]
    q = wp.normalize(wp.quat(qpos[w, a + 4], qpos[w, a + 5], qpos[w, a + 6], qpos[w, a + 3]))
    om = wp.quat_rotate(q, wp.vec3(qvel[w, d + 3], qvel[w, d + 4], qvel[w, d + 5]))
    v = wp.vec3(qvel[w, d], qvel[w, d + 1], qvel[w, d + 2]) + wp.cross(om, wp.quat_rotate(q, com[w, link[t]]))
    for k in range(3):
        pos[3 * r + k] = qpos[w, a + k]
        lin[3 * r + k] = v[k]
        ang[3 * r + k] = om[k]
    for k in range(4):
        quat[4 * r + k] = q[k]


@wp.kernel
def _push_dofs_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    dirty: wp.array(dtype=wp.uint8),
    rows: wp.array2d(dtype=int),
    qadr: wp.array(dtype=int),
    dof: wp.array(dtype=int),
    scale: wp.array(dtype=float),
    offset: wp.array(dtype=float),
    jpos: wp.array(dtype=float),
    jvel: wp.array(dtype=float),
    mask: wp.array(dtype=wp.uint8),
):
    """`_pull_dofs_kernel` reversed, for the dirty worlds' rows."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r = rows[w, i]
    mask[r] = dirty[w]
    jpos[r] = (qpos[w, qadr[i]] - offset[i]) * scale[i]
    jvel[r] = qvel[w, dof[i]] * scale[i]


@wp.func
def _input(
    w: int,
    a: int,
    ctrl: wp.array2d(dtype=float),
    act: wp.array2d(dtype=float),
    actadr: wp.array(dtype=int),
    actnum: wp.array(dtype=int),
    ctrlrange: wp.array2d(dtype=wp.vec2),
    ctrllimited: wp.array(dtype=bool),
) -> float:
    """An actuator's input to its gain: its last activation if it has dynamics, else its (clamped) control."""
    if actadr[a] >= 0:
        return act[w, actadr[a] + actnum[a] - 1]
    u = ctrl[w, a]
    if ctrllimited[a]:
        u = wp.clamp(u, ctrlrange[w % ctrlrange.shape[0], a][0], ctrlrange[w % ctrlrange.shape[0], a][1])
    return u


@wp.kernel
def _act_kernel(
    act_dot: wp.array2d(dtype=float),
    dyntype: wp.array(dtype=int),
    dynprm: wp.array2d(dtype=vec10),
    actadr: wp.array(dtype=int),
    actnum: wp.array(dtype=int),
    actlimited: wp.array(dtype=bool),
    actrange: wp.array2d(dtype=wp.vec2),
    dt: float,
    act: wp.array2d(dtype=float),
):
    """Each activation a step on from its last `forward()`'s rate, as MuJoCo's: `filterexact` exactly, else Euler."""
    w, a = wp.tid()  # pyright: ignore[reportAssignmentType]
    for j in range(actadr[a], actadr[a] + actnum[a]):
        x = act[w, j] + act_dot[w, j] * dt
        if dyntype[a] == 3:  # mjDYN_FILTEREXACT
            tau = wp.max(dynprm[w % dynprm.shape[0], a][0], 1.0e-15)
            x = act[w, j] + act_dot[w, j] * tau * (1.0 - wp.exp(-dt / tau))
        if actlimited[a]:
            x = wp.clamp(x, actrange[w % actrange.shape[0], a][0], actrange[w % actrange.shape[0], a][1])
        act[w, j] = x


@wp.kernel
def _tendon_kernel(
    ten_J: wp.array2d(dtype=float),
    ten_length: wp.array2d(dtype=float),
    ten_velocity: wp.array2d(dtype=float),
    actuator_force: wp.array2d(dtype=float),
    stiffness: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    lengthspring: wp.array2d(dtype=wp.vec2),
    gear: wp.array2d(dtype=wp.spatial_vector),
    rowadr: wp.array(dtype=int),
    rownnz: wp.array(dtype=int),
    colind: wp.array(dtype=int),
    tendons: wp.array(dtype=int),
    act_start: wp.array(dtype=int),
    act_id: wp.array(dtype=int),
    qfrc: wp.array2d(dtype=float),
):
    """A tendon's spring, damper and spatial actuators: MuJoCo's forces at the last `forward()`, by its Jacobian."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    t = tendons[i]
    length, rest = ten_length[w, t], lengthspring[w % lengthspring.shape[0], t]
    f = -damping[w % damping.shape[0], t] * ten_velocity[w, t]
    k = stiffness[w % stiffness.shape[0], t]
    if length > rest[1]:
        f += k * (rest[1] - length)
    elif length < rest[0]:
        f += k * (rest[0] - length)
    for j in range(act_start[i], act_start[i + 1]):
        a = act_id[j]
        f += gear[w % gear.shape[0], a][0] * actuator_force[w, a]
    for j in range(rowadr[t], rowadr[t] + rownnz[t]):
        wp.atomic_add(qfrc, w, colind[j], ten_J[w, j] * f)


@wp.kernel
def _push_ctrl_kernel(
    ctrl: wp.array2d(dtype=float),
    act: wp.array2d(dtype=float),
    actuator_force: wp.array2d(dtype=float),
    actadr: wp.array(dtype=int),
    actnum: wp.array(dtype=int),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    qfrc: wp.array2d(dtype=float),
    qfluid: wp.array2d(dtype=float),
    qgravcomp: wp.array2d(dtype=float),
    qtendon: wp.array2d(dtype=float),
    stiffness: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    gear: wp.array2d(dtype=wp.spatial_vector),
    gainprm: wp.array2d(dtype=vec10),
    biasprm: wp.array2d(dtype=vec10),
    ctrlrange: wp.array2d(dtype=wp.vec2),
    forcerange: wp.array2d(dtype=wp.vec2),
    ctrllimited: wp.array(dtype=bool),
    forcelimited: wp.array(dtype=bool),
    biastype: wp.array(dtype=int),
    spring: wp.array2d(dtype=float),
    springref: wp.array2d(dtype=float),
    rows: wp.array2d(dtype=int),
    dof: wp.array(dtype=int),
    jnt: wp.array(dtype=int),
    qadr: wp.array(dtype=int),
    scale: wp.array(dtype=float),
    offset: wp.array(dtype=float),
    act_start: wp.array(dtype=int),
    act_id: wp.array(dtype=int),
    tact_start: wp.array(dtype=int),
    tact_id: wp.array(dtype=int),
    tact_coef: wp.array(dtype=float),
    tendon_start: wp.array(dtype=int),
    tendon_qadr: wp.array(dtype=int),
    tendon_dof: wp.array(dtype=int),
    tendon_coef: wp.array(dtype=float),
    own_start: wp.array(dtype=int),
    own_id: wp.array(dtype=int),
    own_coef: wp.array(dtype=float),
    hold: wp.array(dtype=wp.vec3),
    target: wp.array(dtype=float),
    speed: wp.array(dtype=float),
    effort: wp.array(dtype=float),
):
    """A hinge's or slide's drive: MuJoCo's `c - K q - D qd` as PhysX's `K (target - q) + D (speed - qd) + effort`."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, j = rows[w, i], dof[i]
    c, e = float(0.0), float(qfrc[w, j] + qfluid[w, j] + qgravcomp[w, j] + qtendon[w, j])  # K, D implicit
    for k in range(act_start[i], act_start[i + 1]):
        a = act_id[k]
        u = _input(w, a, ctrl, act, actadr, actnum, ctrlrange, ctrllimited)
        g, b0 = gear[w % gear.shape[0], a][0], float(0.0)
        if biastype[a] != 0:
            b0 = biasprm[w % biasprm.shape[0], a][0]
        c += g * (gainprm[w % gainprm.shape[0], a][0] * u + b0)
    for k in range(tact_start[i], tact_start[i + 1]):  # a tendon actuator's force from the tendon's length and speed
        a = tact_id[k]
        u = _input(w, a, ctrl, act, actadr, actnum, ctrlrange, ctrllimited)
        g = gear[w % gear.shape[0], a][0]
        length, rate = float(0.0), float(0.0)
        for m in range(tendon_start[a], tendon_start[a + 1]):
            length += tendon_coef[m] * qpos[w, tendon_qadr[m]]
            rate += tendon_coef[m] * qvel[w, tendon_dof[m]]
        bias = biasprm[w % biasprm.shape[0], a] * float(biastype[a] != 0)
        f = gainprm[w % gainprm.shape[0], a][0] * u + bias[0] + bias[1] * g * length + bias[2] * g * rate
        if forcelimited[a]:
            f = wp.clamp(f, forcerange[w % forcerange.shape[0], a][0], forcerange[w % forcerange.shape[0], a][1])
        e += g * tact_coef[k] * f
    for k in range(own_start[i], own_start[i + 1]):  # other gains and biases: MuJoCo's force at the last `forward()`
        a = own_id[k]
        e += gear[w % gear.shape[0], a][0] * own_coef[k] * actuator_force[w, a]
    c += spring[w % spring.shape[0], jnt[i]] * springref[w % springref.shape[0], qadr[i]] + hold[i][0] * hold[i][2]
    kp, kd = stiffness[w, i], damping[w, i]
    target[r] = 0.0
    speed[r] = 0.0
    if kp > 0.0:
        target[r] = (c / kp - offset[i]) * scale[i]
    elif kd > 0.0:
        speed[r] = c / kd * scale[i]
    else:
        e += c
    effort[r] = e


@wp.kernel
def _push_wrench_kernel(
    xfrc: wp.array2d(dtype=wp.spatial_vector),
    xipos: wp.array2d(dtype=wp.vec3),
    xpos: wp.array2d(dtype=wp.vec3),
    xquat: wp.array2d(dtype=wp.quat),
    gravity: wp.array(dtype=wp.vec3),
    mass: wp.array2d(dtype=float),
    scene_gravity: wp.vec3,
    rows: wp.array2d(dtype=int),
    link: wp.array(dtype=int),
    com: wp.array2d(dtype=wp.vec3),
    group_start: wp.array(dtype=int),
    group_body: wp.array(dtype=int),
    free: wp.array(dtype=int),
    qfrc: wp.array2d(dtype=float),
    qfluid: wp.array2d(dtype=float),
    qgravcomp: wp.array2d(dtype=float),
    wrench: wp.array(dtype=float),
):
    """Each link's `xfrc_applied`, extra gravity and a free root's generalized forces, at the link's centre of mass."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, g = rows[w, i], gravity[w % gravity.shape[0]] - scene_gravity
    c = xpos[w, link[i]] + mjmath.rot_vec_quat(com[w, i], xquat[w, link[i]])
    f, t = wp.vec3(0.0), wp.vec3(0.0)
    for k in range(group_start[i], group_start[i + 1]):
        b = group_body[k]
        x = xfrc[w, b]
        fb = wp.spatial_top(x) + mass[w % mass.shape[0], b] * g
        f += fb
        t += wp.spatial_bottom(x) + wp.cross(xipos[w, b] - c, fb)
    d = free[i]
    if d >= 0:  # a free joint's force (world) and torque (local) at the body's origin
        q = wp.spatial_vector()
        for k in range(6):
            q[k] = qfrc[w, d + k] + qfluid[w, d + k] + qgravcomp[w, d + k]
        fq = wp.spatial_top(q)
        f += fq
        t += mjmath.rot_vec_quat(wp.spatial_bottom(q), xquat[w, link[i]]) + wp.cross(xpos[w, link[i]] - c, fq)
    for k in range(3):
        wrench[9 * r + k] = f[k]
        wrench[9 * r + 3 + k] = t[k]
        wrench[9 * r + 6 + k] = c[k]


@wp.kernel
def _push_mocap_kernel(
    mocap_pos: wp.array2d(dtype=wp.vec3),
    mocap_quat: wp.array2d(dtype=wp.quat),
    rows: wp.array2d(dtype=int),
    mocap: wp.array(dtype=int),
    offset_pos: wp.array(dtype=wp.vec3),
    offset_quat: wp.array(dtype=wp.quat),
    last_pos: wp.array2d(dtype=wp.vec3),
    last_quat: wp.array2d(dtype=wp.quat),
    pos: wp.array(dtype=float),
    quat: wp.array(dtype=float),
    lin: wp.array(dtype=float),
    ang: wp.array(dtype=float),
    mask: wp.array(dtype=wp.uint8),
):
    """A fixed base on a mocap body: its pose (the body's, times its offset in it) to PhysX, when the body moved."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, m = rows[w, i], mocap[i]
    mq = mocap_quat[w, m]  # wxyz, as MuJoCo Warp's
    p = mocap_pos[w, m] + mjmath.rot_vec_quat(offset_pos[i], mq)
    q = mjmath.mul_quat(mq, offset_quat[i])
    mask[r] = wp.uint8(0)
    if wp.length(p - last_pos[w, i]) + wp.length(q - last_quat[w, i]) > 0.0:
        mask[r] = wp.uint8(1)
    last_pos[w, i] = p
    last_quat[w, i] = q
    for k in range(3):
        pos[3 * r + k] = p[k]
        lin[3 * r + k] = 0.0
        ang[3 * r + k] = 0.0
    for k in range(4):
        quat[4 * r + k] = q[(k + 1) % 4]


@wp.kernel
def _drives_kernel(
    mask: wp.array(dtype=int),
    gear: wp.array2d(dtype=wp.spatial_vector),
    biasprm: wp.array2d(dtype=vec10),
    biastype: wp.array(dtype=int),
    forcerange: wp.array2d(dtype=wp.vec2),
    forcelimited: wp.array(dtype=bool),
    actfrcrange: wp.array2d(dtype=wp.vec2),
    actfrclimited: wp.array(dtype=bool),
    dof_damping: wp.array2d(dtype=float),
    dof_armature: wp.array2d(dtype=float),
    dof_frictionloss: wp.array2d(dtype=float),
    spring: wp.array2d(dtype=float),
    jnt_range: wp.array2d(dtype=wp.vec2),
    jnt_limited: wp.array(dtype=int),
    rows: wp.array2d(dtype=int),
    dof: wp.array(dtype=int),
    jnt: wp.array(dtype=int),
    scale: wp.array(dtype=float),
    offset: wp.array(dtype=float),
    act_start: wp.array(dtype=int),
    act_id: wp.array(dtype=int),
    hold: wp.array(dtype=wp.vec3),
    stiffness: wp.array2d(dtype=float),
    damping: wp.array2d(dtype=float),
    out_stiffness: wp.array(dtype=float),
    out_damping: wp.array(dtype=float),
    out_force: wp.array(dtype=float),
    out_armature: wp.array(dtype=float),
    out_friction: wp.array(dtype=float),
    out_limit: wp.array(dtype=float),
    out_mask: wp.array(dtype=wp.uint8),
    limit_mask: wp.array(dtype=wp.uint8),
):
    """The masked worlds' joint properties: drive gains (per deg on hinges), force bounds, armature, friction, range."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r, j, jn = rows[w, i], dof[i], jnt[i]
    out_mask[r] = wp.uint8(mask[w])
    limit_mask[r] = wp.uint8(mask[w] * jnt_limited[jn])
    if mask[w] == 0:
        return
    kp = float(spring[w % spring.shape[0], jn]) + hold[i][0]
    kd = float(dof_damping[w % dof_damping.shape[0], j]) + hold[i][1]
    bound = float(1.0e30)
    for k in range(act_start[i], act_start[i + 1]):
        a = act_id[k]
        g = gear[w % gear.shape[0], a][0]
        bias = biasprm[w % biasprm.shape[0], a] * float(biastype[a] != 0)
        kp -= g * g * bias[1]
        kd -= g * g * bias[2]
        if forcelimited[a]:
            f = forcerange[w % forcerange.shape[0], a]
            bound = wp.min(bound, wp.abs(g) * wp.max(-f[0], f[1]))
    if actfrclimited[jn]:
        f = actfrcrange[w % actfrcrange.shape[0], jn]
        bound = wp.min(bound, wp.max(-f[0], f[1]))
    stiffness[w, i] = kp
    damping[w, i] = kd
    out_stiffness[r] = kp / scale[i]
    out_damping[r] = kd / scale[i]
    out_force[r] = bound
    out_armature[r] = dof_armature[w % dof_armature.shape[0], j]
    out_friction[r] = dof_frictionloss[w % dof_frictionloss.shape[0], j]
    lim = jnt_range[w % jnt_range.shape[0], jn]
    out_limit[2 * r] = (lim[0] - offset[i]) * scale[i]
    out_limit[2 * r + 1] = (lim[1] - offset[i]) * scale[i]


@wp.kernel
def _bodies_kernel(
    mask: wp.array(dtype=int),
    body_mass: wp.array2d(dtype=float),
    body_inertia: wp.array2d(dtype=wp.vec3),
    body_ipos: wp.array2d(dtype=wp.vec3),
    body_iquat: wp.array2d(dtype=wp.quat),
    rows: wp.array2d(dtype=int),
    group_start: wp.array(dtype=int),
    group_body: wp.array(dtype=int),
    group_pos: wp.array(dtype=wp.vec3),
    group_rot: wp.array(dtype=wp.mat33),
    com: wp.array2d(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    inertia: wp.array(dtype=float),
    com_pos: wp.array(dtype=float),
    com_quat: wp.array(dtype=float),
    out_mask: wp.array(dtype=wp.uint8),
):
    """The masked worlds' links: their weld groups' masses, centres of mass and inertias (in the link frame)."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r = rows[w, i]
    out_mask[r] = wp.uint8(mask[w])
    if mask[w] == 0:
        return
    total, moment = float(0.0), wp.vec3(0.0)
    for k in range(group_start[i], group_start[i + 1]):
        b = group_body[k]
        m = body_mass[w % body_mass.shape[0], b]
        total += m
        moment += m * (group_pos[k] + group_rot[k] * body_ipos[w % body_ipos.shape[0], b])
    c = moment / wp.max(total, 1.0e-12)
    tensor = wp.mat33(0.0)
    for k in range(group_start[i], group_start[i + 1]):
        b = group_body[k]
        m = body_mass[w % body_mass.shape[0], b]
        R = group_rot[k] * mjmath.quat_to_mat(body_iquat[w % body_iquat.shape[0], b])
        x = group_pos[k] + group_rot[k] * body_ipos[w % body_ipos.shape[0], b] - c
        tensor += R * wp.diag(body_inertia[w % body_inertia.shape[0], b]) * wp.transpose(R)
        tensor += m * (wp.dot(x, x) * wp.identity(n=3, dtype=float) - wp.outer(x, x))
    com[w, i] = c
    mass[r] = wp.max(total, 1.0e-6)
    for a in range(3):
        tensor[a, a] = wp.max(tensor[a, a], 1.0e-9)
        com_pos[3 * r + a] = c[a]
        com_quat[4 * r + a] = 0.0
        for e in range(3):
            inertia[9 * r + 3 * e + a] = tensor[a, e]
    com_quat[4 * r + 3] = 1.0


@wp.kernel
def _friction_kernel(
    mask: wp.array(dtype=int),
    geom_friction: wp.array2d(dtype=wp.vec3),
    rows: wp.array2d(dtype=int),
    geoms: wp.array2d(dtype=int),
    friction: wp.array2d(dtype=float),
    out_mask: wp.array(dtype=wp.uint8),
):
    """The masked worlds' link shapes' friction, MuJoCo's sliding coefficient for both PhysX's."""
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    r = rows[w, i]
    out_mask[r] = wp.uint8(mask[w])
    if mask[w] == 0:
        return
    for k in range(geoms.shape[1]):
        g = geoms[i, k]
        if g >= 0:
            friction[r, k] = geom_friction[w % geom_friction.shape[0], g][0]


# --- simulator -------------------------------------------------------------
class PhysXSim(EngineSim):
    """MuJoCo models' worlds on GPU PhysX (ovphysx): an articulation per tree, a link per weld group, drives.

    Args:
        model: As `Sim`'s: a model, a spec, or scenes (each world PhysX geometry from its starting scene).
        nworld: The worlds, or each scene's.
        config: PhysX's settings (`PhysXConfig`).
        kwargs: `Sim`'s other arguments (`data`, `dt`, `key`, `njmax`, ...).

    Example:
        >>> # xdoctest: +REQUIRES(module:ovphysx)
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><freejoint/>'
        >>> model = mujoco.MjModel.from_xml_string(xml + '<geom size=".1"/></body></worldbody></mujoco>')
        >>> sim = PhysXSim(model, nworld=4, substeps=250)
        >>> sim.step()  # 0.5 s: the ball rests on the plane
        >>> np.allclose(sim.data.qpos.numpy()[:, 2], 0.1, atol=2e-3)
        True
    """

    physics: str = "physx"

    def __init__(self, model: Any, nworld: Any, config: Optional[PhysXConfig] = None, **kwargs: Any):
        super().__init__(model, nworld, **kwargs)
        if not self.device.is_cuda:
            raise ValueError("PhysXSim runs on a CUDA device")
        self._args["config"] = config
        self.config = config = config or PhysXConfig()
        scenes = self._args["model"]
        if isinstance(scenes, (mujoco.MjModel, mujoco.MjSpec)):  # one scene: the compiled model
            templates = [(0, self.mjm)]
        else:  # each scene with worlds, at its first world
            first = np.r_[0, np.cumsum(self._counts)[:-1]]
            templates = [(int(first[i]), s.compile()) for i, s in enumerate(scenes) if self._counts[i]]
        index = {int(s): k for k, s in enumerate(np.flatnonzero(self._counts))}
        template_of = [index[int(s)] for s in np.repeat(np.arange(len(self._counts)), self._counts)]
        usda, self._layout = self._build_usd(templates, config)
        self._start(usda, templates, template_of)
        self._ready = True

    # --- scene ------------------------------------------------------------
    def _build_usd(self, templates: List[Tuple[int, mujoco.MjModel]], cfg: PhysXConfig) -> Tuple[str, List[Dict]]:
        """The stage's USDA: the physics scene and each template's world at `/World/envs/env{w}`; each one's layout."""
        from ovphysx.samples.python_samples.schema_support import physx_schema_paths
        from pxr import Gf, Plug, Sdf, Usd, UsdGeom, UsdPhysics

        from robokit.sim.mjcf_scene import to_usd

        Plug.Registry().RegisterPlugins([str(p) for p in physx_schema_paths()])
        m0 = self.mjm
        layer = Sdf.Layer.CreateAnonymous(".usda")
        stage = Usd.Stage.Open(layer)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Xform.Define(stage, "/World/envs")
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        off = m0.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        g = np.zeros(3) if off else np.asarray(m0.opt.gravity, dtype=float)  # per-world changes still push (wrench)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(*(g / max(np.linalg.norm(g), 1e-12)).tolist()))
        scene.CreateGravityMagnitudeAttr(float(np.linalg.norm(g)))
        n = self.nworld
        _apply(scene.GetPrim(), "PhysxSceneAPI", physxScene__solverType="TGS", physxScene__broadphaseType="GPU",
               physxScene__enableGPUDynamics=True, physxScene__enableCCD=False, physxScene__enableStabilization=False,
               physxScene__enableSceneQuerySupport=False, physxScene__bounceThreshold=0.2,
               physxScene__frictionOffsetThreshold=0.01, physxScene__frictionCorrelationDistance=0.0005,
               physxScene__timeStepsPerSecond=max(1, round(1.0 / m0.opt.timestep)),
               physxScene__gpuMaxRigidContactCount=max(2**19, 2048 * n),
               physxScene__gpuMaxRigidPatchCount=max(2**17, 512 * n),
               physxScene__gpuFoundLostPairsCapacity=max(2**18, 2048 * n),
               physxScene__gpuFoundLostAggregatePairsCapacity=max(2**18, 4096 * n),
               physxScene__gpuTotalAggregatePairsCapacity=max(2**18, 2048 * n),
               physxScene__gpuCollisionStackSize=2**26, physxScene__gpuHeapCapacity=2**26,
               physxScene__gpuTempBufferCapacity=2**24, physxScene__gpuMaxNumPartitions=8)  # fmt: skip
        iterations = cfg.position_iterations or int(np.clip(m0.opt.iterations, 4, 32))
        layouts = []
        for w, m in templates:
            source = Usd.Stage.Open(to_usd(m, split_joints=True))
            while instances := [p for p in source.Traverse() if p.IsInstance()]:  # no prototypes outside the world
                for prim in instances:
                    prim.SetInstanceable(False)
            flat = source.Flatten()
            root = f"/World/envs/env{w}"
            Sdf.CopySpec(flat, Sdf.Path("/" + flat.defaultPrim), layer, Sdf.Path(root))
            layouts.append(_edit_world(stage, root, m, cfg, iterations))
        groups = [f"/World/collisionGroups/scene{k}" for k in range(len(templates))]
        for k, (w, _) in enumerate(templates if len(templates) > 1 else []):  # the templates share environment 0
            group = UsdPhysics.CollisionGroup.Define(stage, groups[k])
            group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(f"/World/envs/env{w}")
            group.CreateFilteredGroupsRel().SetTargets([g for i, g in enumerate(groups) if i != k])
        return layer.ExportToString(), layouts

    def _start(self, usda: str, templates: List[Tuple[int, mujoco.MjModel]], template_of: List[int]):
        """Load the stage into PhysX, clone each template's world, and lay out the rows of every query."""
        import ovphysx
        import ovstage
        from ovphysx import PhysX
        from ovphysx import PhysXConfig as OvPhysXConfig
        from ovphysx.population import physics_population_descs
        from ovphysx.samples.python_samples.schema_support import physx_schema_paths
        from ovphysx.types import SimObjectType as T

        index = self.device.ordinal
        self._stream = int(self.stream.cuda_stream)
        ovstage.population.register_usd_schemas(
            [*[str(p) for p in physx_schema_paths()], str(ovphysx.newton_schema_root())]
        )
        config = OvPhysXConfig(carbonite_overrides={"/physics/suppressReadback": True})  # state stays on the GPU
        self.physx = physx = PhysX(config=config, active_cuda_gpus=str(index))
        self.stage = stage = ovstage.Stage(f"robokit{id(self)}")
        descs = physics_population_descs(rendering=False)
        ovstage.population.open_usd_from_string_with_desc(
            stage, usda, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=descs
        )
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage, read_ordinal=1))
        for k, (w0, _) in enumerate(templates):
            targets = [w for w in range(self.nworld) if template_of[w] == k and w != w0]
            if targets:
                physx.wait_task(physx.clone(f"/World/envs/env{w0}", [f"/World/envs/env{w}" for w in targets]))
        physx.warmup()  # a DirectGPU scene takes writes once warm; no step before MuJoCo's state is in
        physx.wait_all()
        self._queries = {t: physx.query(t).wait() for t in (T.ARTICULATION, T.ARTICULATION_JOINT, T.ARTICULATION_LINK)}
        self.T = T
        paths = {t: self._paths(q) for t, q in self._queries.items()}

        # each world's rows: its template's objects by name, at /World/envs/env{w}/...
        def rows(kind: str, query: Any, count: int) -> np.ndarray:
            out = np.full((self.nworld, count), -1, dtype=np.int32)
            for r, path in enumerate(paths[query]):
                parts = path.split("/")
                w = int(parts[3][3:])
                slot = self._layout[template_of[w]][kind].get("/".join(parts[4:]))
                if slot is not None:
                    out[w, slot] = r
            if (out < 0).any():
                raise RuntimeError(f"PhysXSim: PhysX lacks some of the scene's {kind}")
            return out

        lay, m = self._layout[0], self.mjm
        dev = self.device
        a = lambda x, dtype=int: wp.array(np.asarray(x), dtype=dtype, device=dev)
        roots, dofs, links = lay["roots"], lay["dof_joints"], lay["links"]
        self._root_rows = a(rows("root_paths", T.ARTICULATION, len(roots)))
        self._root_link = a([links.index(r) for r in roots])
        self._root_qadr = a(m.jnt_qposadr[m.body_jntadr[roots]] if roots else [])
        self._root_dadr = a(m.jnt_dofadr[m.body_jntadr[roots]] if roots else [])
        self._dof_rows = a(rows("dof_paths", T.ARTICULATION_JOINT, len(dofs)))
        jnt = np.asarray(dofs, dtype=int)
        self._dof_jnt, self._dof_qadr, self._dof_dof = a(jnt), a(m.jnt_qposadr[jnt]), a(m.jnt_dofadr[jnt])
        hinge = m.jnt_type[jnt] == int(mujoco.mjtJoint.mjJNT_HINGE)
        self._dof_scale = a(np.where(hinge, DEG, 1.0), float)
        self._dof_offset = a(m.qpos0[m.jnt_qposadr[jnt]] + np.asarray(lay["dof_shift"]), float)
        self._link_rows = a(rows("link_paths", T.ARTICULATION_LINK, len(links)))
        self._link_body = a(links)
        self._link_free = a([m.jnt_dofadr[m.body_jntadr[b]] if b in roots else -1 for b in links])
        groups = lay["groups"]
        self._group_start = a(np.r_[0, np.cumsum([len(g) for g in groups])])
        self._group_body = a([b for g in groups for b, _, _ in g] or [0])
        self._group_pos = a([x for g in groups for _, x, _ in g] or [np.zeros(3)], wp.vec3)
        self._group_rot = a([R for g in groups for _, _, R in g] or [np.eye(3)], wp.mat33)
        self._link_com = wp.zeros((self.nworld, len(links)), dtype=wp.vec3, device=dev)
        # each dof's joint actuators, tendon actuators with each tendon joint's coefficient, and those of MuJoCo's force
        acts: List[List[int]] = [[] for _ in dofs]
        tacts: List[List[Tuple[int, float]]] = [[] for _ in dofs]
        owns: List[List[Tuple[int, float]]] = [[] for _ in dofs]
        tendon: List[List[Tuple[int, int, float]]] = [[] for _ in range(m.nu)]
        # tendons with springs, dampers or spatial paths' actuators: MuJoCo's forces through their Jacobians
        spatial: Dict[int, List[int]] = {int(t): [] for t in np.flatnonzero(m.tendon_stiffness + m.tendon_damping)}
        slot = {int(j): i for i, j in enumerate(dofs)}
        for u in range(m.nu):
            trn, target = int(m.actuator_trntype[u]), int(m.actuator_trnid[u, 0])
            own = bool(m.actuator_gaintype[u] or m.actuator_biastype[u] > 1)  # not a drive: explicit, from MuJoCo
            if trn == int(mujoco.mjtTrn.mjTRN_JOINT) and target in slot:
                (owns[slot[target]].append((u, 1.0)) if own else acts[slot[target]].append(u))
            elif trn == int(mujoco.mjtTrn.mjTRN_TENDON):
                adr, num = m.tendon_adr[target], m.tendon_num[target]
                if any(m.wrap_type[k] != int(mujoco.mjtWrap.mjWRAP_JOINT) for k in range(adr, adr + num)):
                    spatial.setdefault(target, []).append(u)
                    continue
                for k in range(adr, adr + num):
                    j = int(m.wrap_objid[k])
                    if own:
                        owns[slot[j]].append((u, float(m.wrap_prm[k])))
                        continue
                    tendon[u].append((int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), float(m.wrap_prm[k])))
                    tacts[slot[j]].append((u, float(m.wrap_prm[k])))
            elif trn != int(mujoco.mjtTrn.mjTRN_JOINT):
                raise ValueError(f"PhysXSim: actuator transmission {mujoco.mjtTrn(trn).name} is not supported")
        csr = lambda lists: np.r_[0, np.cumsum([len(x) for x in lists])]
        self._act_start, self._act_id = a(csr(acts)), a([u for x in acts for u in x] or [0])
        self._tact_start = a(csr(tacts))
        self._tact_id, self._tact_coef = (
            a([u for x in tacts for u, _ in x] or [0]),
            a([c for x in tacts for _, c in x] or [0.0], float),
        )
        self._tendon_start = a(csr(tendon))
        self._tendon_qadr = a([q for x in tendon for q, _, _ in x] or [0])
        self._tendon_dof = a([d for x in tendon for _, d, _ in x] or [0])
        self._tendon_coef = a([c for x in tendon for _, _, c in x] or [0.0], float)
        self._own_start = a(csr(owns))
        self._own_id = a([u for x in owns for u, _ in x] or [0])
        self._own_coef = a([c for x in owns for _, c in x] or [0.0], float)
        self._ntendons, self._tendons = len(spatial), a(sorted(spatial) or [0])
        self._tendon_act_start = a(csr([spatial[t] for t in sorted(spatial)]))
        self._tendon_act_id = a([u for t in sorted(spatial) for u in spatial[t]] or [0])
        self._qtendon = wp.zeros((self.nworld, m.nv), dtype=float, device=dev)
        mocap = lay["mocap"]  # each mocap-borne base: its mocap body, its pose in that body's
        self._mocap_rows = a(rows("mocap_paths", T.ARTICULATION, len(mocap)))
        self._mocap_ids = a([m.body_mocapid[b] for b, _, _ in mocap] or [0])
        self._mocap_pos = a([p for _, p, _ in mocap] or [np.zeros(3)], wp.vec3)
        self._mocap_quat = a([q for _, _, q in mocap] or [np.r_[1.0, 0, 0, 0]], wp.quat)
        never = np.full((self.nworld, max(len(mocap), 1), 4), 1.0e30)  # the first push writes them all
        self._mocap_last = (a(never[..., :3], wp.vec3), a(never, wp.quat))
        self._shape_geoms = a(lay["shape_geoms"])
        # each dof's joint held by a one-joint equality: MuJoCo's soft constraint as a spring-damper (K, D, position)
        hold = np.zeros((len(dofs), 3))
        for e in np.flatnonzero((m.eq_type == mujoco.mjtEq.mjEQ_JOINT) & (m.eq_obj2id < 0) & m.eq_active0):
            j, (tau, zeta), dmax = int(m.eq_obj1id[e]), m.eq_solref[e], m.eq_solimp[e, 1]
            tau, mass = max(tau, 2 * m.opt.timestep) if tau > 0 else tau, 1 / m.dof_invweight0[m.jnt_dofadr[j]]
            k, b = (1 / (dmax * (tau * zeta) ** 2), 2 / tau) if tau > 0 else (-tau / dmax, -zeta)
            if j in slot:
                hold[slot[j]] = mass * k, mass * b, m.qpos0[m.jnt_qposadr[j]] + m.eq_data[e, 0]
        self._hold = a(hold, wp.vec3)
        self._stiffness = wp.zeros((self.nworld, len(dofs)), dtype=float, device=dev)
        self._damping = wp.zeros((self.nworld, len(dofs)), dtype=float, device=dev)
        self._dirty = wp.zeros(self.nworld, dtype=wp.uint8, device=dev)
        self._mask = wp.zeros(self.nworld, dtype=int, device=dev)
        self._last = (wp.zeros_like(self._d.qpos), wp.zeros_like(self._d.qvel))
        self._scene_gravity = wp.vec3(*np.asarray(m.opt.gravity, dtype=float).tolist())
        self._write_once(self._queries[T.ARTICULATION_JOINT], {"jointMaxVelocity": 1.0e7, "jointDriveType": 1})
        self._pending = None
        self._write_model(np.ones(self.nworld, dtype=bool))
        self._fill(self._sessions(), force=True, close=True)
        self.physx.update_articulations_kinematic(query=self._queries[T.ARTICULATION], cuda_stream=self._stream)
        self._graph = None

    def _paths(self, query: Any) -> List[str]:
        """Each row's prim path of a query, read once."""
        import ovstage

        T = self.T
        attribute = {T.ARTICULATION: "rootPosition", T.ARTICULATION_JOINT: "jointPosition"}.get(
            query.object_type, "position"
        )
        result = self.physx.read(query, [attribute], cuda_stream=self._stream).wait()
        out: List[str] = []
        with ovstage.PathDictionary(self.stage) as d:
            while (g := result.fetch_next().wait()) is not None:
                h = d.get_paths(g.prim_list)
                out += [d.path_to_string(h[g.prim_offset + i]) for i in range(g.prim_count)]
        result.close().wait()
        return out

    def _session(self, query: Any, attributes: List[str], masked: bool = False) -> Dict[str, Any]:
        """A write session: each attribute's group and a flat float device view to fill (and a device row mask)."""
        session = self.physx.write(query, attributes).wait()
        groups: Dict[str, Any] = {}
        while (g := session.fetch_next().wait()) is not None:
            groups[attributes[g.attribute_index]] = g
        views = {  # host columns (model properties) fill a device copy first
            k: _flat(t) if t.device.is_cuda else wp.zeros(t.size, dtype=float, device=self.device)
            for k, t in ((k, g.tensors[0]) for k, g in groups.items())
        }
        rows = next(iter(groups.values())).tensors[0].shape[0] if groups else 0
        mask = wp.zeros(rows, dtype=wp.uint8, device=self.device) if masked else None
        return {"session": session, "groups": groups, "views": views, "mask": mask, "names": attributes}

    def _commit(self, w: Dict[str, Any], close: bool = True):
        """Commit a session's groups: device ones on the stream, host ones (a host sync) from their device copy."""
        for name in w["names"]:
            g = w["groups"].get(name)
            if g is None:
                continue
            t, mask = g.tensors[0], w["mask"]
            if t.device.is_cuda:
                w["session"].commit(g, cuda_stream=self._stream, mask=mask).wait()
            else:
                t.assign(w["views"][name].numpy().reshape(t.shape))  # float32 columns
                host = None if mask is None else wp.array(mask.numpy(), dtype=wp.uint8, device="cpu")
                w["session"].commit(g, mask=host).wait()
        if close:
            w["session"].close().wait()

    def _write_once(self, query: Any, values: Dict[str, float]):
        """Fill whole columns with a value each and commit them."""
        w = self._session(query, list(values))
        for name, value in values.items():
            g = w["groups"].get(name)
            if g is not None:
                g.tensors[0].fill_(value)
                w["session"].commit(g, cuda_stream=self._stream if g.tensors[0].device.is_cuda else 0).wait()
        w["session"].close().wait()

    def _read(self, query: Any, attributes: List[str]) -> Tuple[Any, Dict[str, wp.array]]:
        """Read columns on the simulator's stream: the open result (close it after use) and flat views by name."""
        import ovstage

        result = self.physx.read(query, attributes, cuda_stream=self._stream).wait()
        out = {}
        with ovstage.PathDictionary(self.stage) as d:
            while (g := result.fetch_next().wait()) is not None:
                out[d.token_to_string(g.attribute)] = _flat(g.tensors[0])
        return result, out

    # --- EngineSim --------------------------------------------------------
    def _sessions(self) -> Dict[str, Dict[str, Any]]:
        """Write sessions for a physics step's inputs: the state (of the worlds that changed), drives, link wrenches."""
        T, lay, q = self.T, self._layout[0], self._queries
        out = {}
        if lay["roots"] or lay["mocap"]:
            out["roots"] = self._session(q[T.ARTICULATION], _ROOT, masked=True)
        if lay["dof_joints"]:
            out["dofs"] = self._session(q[T.ARTICULATION_JOINT], ["jointPosition", "jointVelocity"], masked=True)
            out["drives"] = self._session(q[T.ARTICULATION_JOINT], _DRIVE)
        if lay["links"]:
            out["wrench"] = self._session(q[T.ARTICULATION_LINK], ["wrench"])
        return out

    def _fill(self, sessions: Dict[str, Dict[str, Any]], force: bool = False, close: bool = False):
        """Fill the sessions from MuJoCo's data and commit them; `force`: every world's state, not just the changed."""
        d, m, dev, lay = self._d, self._m, self.device, self._layout[0]
        if force:
            self._dirty.fill_(1)
        else:
            wp.launch(_dirty_kernel, dim=self.nworld, device=dev,
                      inputs=[d.qpos, d.qvel, self._last[0], self._last[1], self._dirty])  # fmt: skip
        if "roots" in sessions:
            w = sessions["roots"]
            v = w["views"]
            wp.launch(_push_roots_kernel, dim=(self.nworld, len(lay["roots"])), device=dev, inputs=[
                d.qpos, d.qvel, self._dirty, self._root_rows, self._root_link, self._root_qadr, self._root_dadr,
                self._link_com, v["rootPosition"], v["rootOrientation"], v["rootLinearVelocity"],
                v["rootAngularVelocity"], w["mask"]])  # fmt: skip
            wp.launch(_push_mocap_kernel, dim=(self.nworld, len(lay["mocap"])), device=dev, inputs=[
                d.mocap_pos, d.mocap_quat, self._mocap_rows, self._mocap_ids, self._mocap_pos, self._mocap_quat,
                *self._mocap_last, v["rootPosition"], v["rootOrientation"], v["rootLinearVelocity"],
                v["rootAngularVelocity"], w["mask"]])  # fmt: skip
            self._commit(w, close)
        if "dofs" in sessions:
            w = sessions["dofs"]
            v = w["views"]
            wp.launch(_push_dofs_kernel, dim=(self.nworld, len(lay["dof_joints"])), device=dev, inputs=[
                d.qpos, d.qvel, self._dirty, self._dof_rows, self._dof_qadr, self._dof_dof, self._dof_scale,
                self._dof_offset, v["jointPosition"], v["jointVelocity"], w["mask"]])  # fmt: skip
            self._commit(w, close)
        if "drives" in sessions:
            w = sessions["drives"]
            v = w["views"]
            for view in v.values():  # PhysX's rows no MuJoCo joint has: nothing, not stale memory
                view.zero_()
            self._qtendon.zero_()
            if self._ntendons:
                wp.launch(_tendon_kernel, dim=(self.nworld, self._ntendons), device=dev, inputs=[
                    d.ten_J, d.ten_length, d.ten_velocity, d.actuator_force, m.tendon_stiffness, m.tendon_damping,
                    m.tendon_lengthspring, m.actuator_gear, m.ten_J_rowadr, m.ten_J_rownnz, m.ten_J_colind,
                    self._tendons, self._tendon_act_start, self._tendon_act_id, self._qtendon])  # fmt: skip
            wp.launch(_push_ctrl_kernel, dim=(self.nworld, len(lay["dof_joints"])), device=dev, inputs=[
                d.ctrl, d.act, d.actuator_force, m.actuator_actadr, m.actuator_actnum, d.qpos, d.qvel, d.qfrc_applied, d.qfrc_fluid, d.qfrc_gravcomp, self._qtendon, self._stiffness,
                self._damping, m.actuator_gear, m.actuator_gainprm, m.actuator_biasprm, m.actuator_ctrlrange, m.actuator_forcerange,
                m.actuator_ctrllimited, m.actuator_forcelimited, m.actuator_biastype, m.jnt_stiffness, m.qpos_spring,
                self._dof_rows, self._dof_dof, self._dof_jnt, self._dof_qadr, self._dof_scale, self._dof_offset,
                self._act_start, self._act_id, self._tact_start, self._tact_id, self._tact_coef, self._tendon_start,
                self._tendon_qadr, self._tendon_dof, self._tendon_coef, self._own_start, self._own_id,
                self._own_coef, self._hold, v["jointPositionTarget"],
                v["jointVelocityTarget"], v["jointActuationForce"]])  # fmt: skip
            self._commit(w, close)
        if "wrench" in sessions:
            w = sessions["wrench"]
            w["views"]["wrench"].zero_()  # the fixed bases' and split links' rows too
            wp.launch(_push_wrench_kernel, dim=(self.nworld, len(lay["links"])), device=dev, inputs=[
                d.xfrc_applied, d.xipos, d.xpos, d.xquat, m.opt.gravity, m.body_mass, self._scene_gravity,
                self._link_rows, self._link_body, self._link_com, self._group_start, self._group_body,
                self._link_free, d.qfrc_applied, d.qfrc_fluid, d.qfrc_gravcomp,
                w["views"]["wrench"]])  # fmt: skip
            self._commit(w, close)

    def _drain(self, reads: Dict[str, Dict[str, wp.array]]):
        """PhysX's root and joint state just read to MuJoCo's `qpos` and `qvel`."""
        d, dev, lay = self._d, self.device, self._layout[0]
        if "roots" in reads:
            v = reads["roots"]
            wp.launch(_pull_roots_kernel, dim=(self.nworld, len(lay["roots"])), device=dev, inputs=[
                v["rootPosition"], v["rootOrientation"], v["rootLinearVelocity"], v["rootAngularVelocity"],
                self._root_rows, self._root_link, self._root_qadr, self._root_dadr, self._link_com, d.qpos, d.qvel])  # fmt: skip
        if "dofs" in reads:
            v = reads["dofs"]
            wp.launch(_pull_dofs_kernel, dim=(self.nworld, len(lay["dof_joints"])), device=dev, inputs=[
                v["jointPosition"], v["jointVelocity"], self._dof_rows, self._dof_qadr, self._dof_dof,
                self._dof_scale, self._dof_offset, d.qpos, d.qvel])  # fmt: skip
        wp.copy(self._last[0], d.qpos)
        wp.copy(self._last[1], d.qvel)

    def _capture(self):
        """Record a physics step's push and pull as CUDA graphs over write sessions and reads kept open."""
        import gc
        import sys

        self._release()
        T, lay, q = self.T, self._layout[0], self._queries
        reads = {k: v for k, v in (("roots", (q[T.ARTICULATION], _ROOT)),
                                   ("dofs", (q[T.ARTICULATION_JOINT], ["jointPosition", "jointVelocity"])))
                 if lay["roots" if k == "roots" else "dof_joints"]}  # fmt: skip
        for query, attributes in reads.values():  # a read outside the capture leaves the columns the captured reuse
            self._read(query, attributes)[0].close().wait()
        sessions = self._sessions()
        self.physx.update_articulations_kinematic(query=q[T.ARTICULATION], cuda_stream=self._stream)  # once outside
        self.physx.wait_all()
        wp.load_module(sys.modules[__name__], device=self.device)
        gc.collect()  # as Sim's captures: no collection may free CUDA modules during one
        gc.disable()
        try:
            with wp.ScopedCapture(device=self.device, stream=self.stream) as push:
                self._fill(sessions)
                self.physx.update_articulations_kinematic(query=q[T.ARTICULATION], cuda_stream=self._stream)
            with wp.ScopedCapture(device=self.device, stream=self.stream) as pull:
                opened = {k: self._read(query, attributes) for k, (query, attributes) in reads.items()}
                self._drain({k: views for k, (_, views) in opened.items()})
        finally:
            gc.enable()
        self._open = (sessions, opened)  # the graphs read and write their arrays: keep them alive
        self._graph = (self.graph_revision, push.graph, pull.graph)

    def _release(self):
        """Close the captured sessions and reads."""
        sessions, opened = self.__dict__.get("_open", ({}, {}))
        for x in [w["session"] for w in sessions.values()] + [result for result, _ in opened.values()]:
            x.close().wait()
        self._open, self._graph = ({}, {}), None

    def _push(self):
        if self._pending is not None:  # the reset worlds' model rows, as the task left them after `reset`
            self._write_model(self._pending)
            self._pending = None
        if self._graph is None or self._graph[0] != self.graph_revision:  # arrays the graphs read were replaced
            self._capture()
        wp.capture_launch(self._graph[1], stream=self.stream)

    def _advance(self, dt: float):
        m = self._m
        if self.mjm.na:  # MuJoCo's activations, which PhysX lacks
            wp.launch(_act_kernel, dim=(self.nworld, self.mjm.nu), device=self.device, stream=self.stream, inputs=[
                self._d.act_dot, m.actuator_dyntype, m.actuator_dynprm, m.actuator_actadr, m.actuator_actnum,
                m.actuator_actlimited, m.actuator_actrange, dt, self._d.act])  # fmt: skip
        wp.synchronize_stream(self.stream)  # the replayed writes land before PhysX steps
        self.physx.step(dt)
        self.physx.wait_all()  # and the step before the replayed reads

    def _pull(self):
        wp.capture_launch(self._graph[2], stream=self.stream)

    def _push_model(self, mask: np.ndarray):
        """Mark the masked worlds' model rows for the next step, after the task has set them (`_write_model`)."""
        self._pending = mask if self._pending is None else self._pending | mask

    def _write_model(self, mask: np.ndarray):
        """The masked worlds' joint properties, link inertias and shape friction, where they changed (host writes)."""
        T, m, dev, lay = self.T, self._m, self.device, self._layout[0]
        ready, batched = self.__dict__.get("_ready", False), set(self.batched_model())
        pushed: Dict[str, np.ndarray] = self.__dict__.setdefault("_pushed", {})

        def changed(fields: set) -> bool:
            """Set `_mask` to the masked worlds whose rows of `fields` differ from PhysX's (at the start: all)."""
            worlds = np.zeros(self.nworld, dtype=bool) if ready else np.ones(self.nworld, dtype=bool)
            for f in sorted(fields & batched if ready else fields):
                a = getattr(m, f).numpy()
                rows = np.broadcast_to(a.reshape(len(a), -1), (self.nworld, a[0].size))
                if ready:
                    diff = mask & (rows != pushed[f]).any(1) if f in pushed else mask
                    worlds |= diff
                    rows = np.where(diff[:, None], rows, pushed[f]) if f in pushed else rows
                pushed[f] = rows.copy()
            wp.launch(_mask_kernel, dim=self.nworld, inputs=[wp.array(worlds, dtype=wp.bool, device=dev)],
                      outputs=[self._mask], device=dev)  # fmt: skip
            return bool(worlds.any())

        joint_fields = {"actuator_gear", "actuator_biasprm", "actuator_forcerange", "jnt_actfrcrange", "dof_damping",
                        "dof_armature", "dof_frictionloss", "jnt_stiffness", "jnt_range"}  # fmt: skip
        if lay["dof_joints"] and changed(joint_fields):
            names = [
                "jointStiffness",
                "jointDamping",
                "jointMaxForce",
                "jointArmature",
                "jointStaticFriction",
                "jointDynamicFriction",
                "jointViscousFriction",
            ]  # fmt: skip  (viscous: 0, damping is the drive's)
            w = self._session(self._queries[T.ARTICULATION_JOINT], names, masked=True)
            limits = self._session(self._queries[T.ARTICULATION_JOINT], ["jointLimit"], masked=True)
            v = w["views"]
            wp.launch(_drives_kernel, dim=(self.nworld, len(lay["dof_joints"])), device=dev, inputs=[
                self._mask, m.actuator_gear, m.actuator_biasprm, m.actuator_biastype, m.actuator_forcerange,
                m.actuator_forcelimited, m.jnt_actfrcrange, m.jnt_actfrclimited, m.dof_damping, m.dof_armature,
                m.dof_frictionloss, m.jnt_stiffness, m.jnt_range, m.jnt_limited, self._dof_rows, self._dof_dof,
                self._dof_jnt, self._dof_scale, self._dof_offset, self._act_start, self._act_id, self._hold,
                self._stiffness, self._damping, v["jointStiffness"], v["jointDamping"], v["jointMaxForce"], v["jointArmature"],
                v["jointStaticFriction"], limits["views"]["jointLimit"], w["mask"], limits["mask"]])  # fmt: skip
            wp.copy(v["jointDynamicFriction"], v["jointStaticFriction"])
            zero = self._session(self._queries[T.ARTICULATION_JOINT], ["jointDynamicFriction"], masked=True)
            wp.copy(zero["mask"], w["mask"])
            self._commit(zero)  # PhysX takes no dynamic friction above the static: zero it, then both
            self._commit(w)
            if not ready or "jnt_range" in batched:  # else the USD's
                self._commit(limits)
            else:
                limits["session"].close().wait()
        if lay["links"] and changed({"body_mass", "body_inertia", "body_ipos", "body_iquat"}):
            w = self._session(self._queries[T.ARTICULATION_LINK],
                              ["mass", "inertia", "centerOfMassPosition", "centerOfMassOrientation"], masked=True)  # fmt: skip
            v = w["views"]
            wp.launch(_bodies_kernel, dim=(self.nworld, len(lay["links"])), device=dev, inputs=[
                self._mask, m.body_mass, m.body_inertia, m.body_ipos, m.body_iquat, self._link_rows,
                self._group_start, self._group_body, self._group_pos, self._group_rot, self._link_com, v["mass"],
                v["inertia"], v["centerOfMassPosition"], v["centerOfMassOrientation"],
                w["mask"]])  # fmt: skip
            self._commit(w)
            self._graph = None  # a captured link wrench write is bound to the centres of mass it saw
        if lay["links"] and changed({"geom_friction"}) and ready:  # at the start: the USD's materials
            w = self._session(self._queries[T.ARTICULATION_LINK], ["staticFriction", "dynamicFriction"], masked=True)
            for name in ("staticFriction", "dynamicFriction"):
                friction = w["views"][name].reshape(tuple(w["groups"][name].tensors[0].shape))
                wp.launch(_friction_kernel, dim=(self.nworld, len(lay["links"])), device=dev, inputs=[
                    self._mask, m.geom_friction, self._link_rows, self._shape_geoms, friction, w["mask"]])  # fmt: skip
            self._commit(w)

    def set_scene(self, mask: wp.array, scene: wp.array):
        """MuJoCo's rows only, as Newton: PhysX's worlds keep the geometry they were built with."""
        warnings.warn(
            "PhysXSim.set_scene: PhysX keeps each world's built geometry; only MuJoCo's rows change", stacklevel=2
        )
        super().set_scene(mask, scene)

    def close(self):
        """Release PhysX and its stage."""
        if self.__dict__.get("physx") is None:
            return
        self._release()
        for q in self._queries.values():
            q.close().wait()
        self.physx.wait_all()
        self.physx.wait_task(self.physx.detach_ovstage())
        self.stage.destroy()
        self.physx.destroy()
        self.physx = None


def _flat(t: Any) -> wp.array:
    """A flat float view of an ovphysx tensor."""
    return wp.array(ptr=t.ptr, dtype=float, shape=(t.size,), device=t.device)


def _apply(prim: Any, api: str, **attrs: Any):
    """Apply a registered PhysX schema and author its attributes in their schema types (`a__b` names `a:b`)."""
    from pxr import Sdf, Usd

    if Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(api.split(":", maxsplit=1)[0]) is None:
        prim.AddAppliedSchema(api)
    else:
        prim.ApplyAPI(api) if ":" not in api else prim.AddAppliedSchema(api)
    definition = prim.GetPrimDefinition()
    for name, value in attrs.items():
        name = name.replace("__", ":")
        spec = definition.GetSchemaAttributeSpec(name)
        kind = (spec.typeName if spec else
                {bool: Sdf.ValueTypeNames.Bool, int: Sdf.ValueTypeNames.Int, str: Sdf.ValueTypeNames.Token}.get(
                    type(value), Sdf.ValueTypeNames.Float))  # fmt: skip
        prim.CreateAttribute(name, kind, custom=spec is None).Set(value)


def _collides(m: mujoco.MjModel, g1: int, g2: int, excluded: set, pairs: set) -> bool:
    """Whether MuJoCo collides geoms `g1` and `g2`: their bitmasks, excludes, welds and parents, or a `<pair>`."""
    if m.opt.disableflags & (int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)):
        return False
    if (min(g1, g2), max(g1, g2)) in pairs:
        return True
    b1, b2 = m.body_weldid[m.geom_bodyid[g1]], m.body_weldid[m.geom_bodyid[g2]]
    if b1 == b2 or (min(b1, b2), max(b1, b2)) in excluded:
        return False
    parent = lambda b: m.body_weldid[m.body_parentid[b]]
    filterparent = not m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    if filterparent and b1 and b2 and (parent(b1) == b2 or parent(b2) == b1):
        return False
    ct, ca = m.geom_contype, m.geom_conaffinity
    return bool(ct[g1] & ca[g2] or ct[g2] & ca[g1])


def _edit_world(stage: Any, root: str, m: mujoco.MjModel, cfg: PhysXConfig, iterations: int) -> Dict[str, Any]:
    """Make the converted world at `root` PhysX's (see `PhysXSim`); its objects' paths under `root`, by MuJoCo id."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    O = mujoco.mjtObj
    rel = lambda p: str(p.GetPath())[len(root) + 1 :]
    ident = lambda t, kind, name: (
        mujoco.mj_name2id(m, t, name)
        if mujoco.mj_name2id(m, t, name) >= 0
        else (int(name[len(kind) :]) if name.startswith(kind) and name[len(kind) :].isdigit() else -1)
    )  # `to_mjcf` names an unnamed object `{kind}{i}`
    bodies: Dict[int, Any] = {}
    joints: Dict[int, Any] = {}
    geoms: Dict[int, Any] = {}
    fixed: Dict[str, Any] = {}  # each fixed joint by its child body's path
    splits: List[Any] = []  # `to_mjcf(split_joints=True)`'s massless links, a body's joints but its last on them
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        name = prim.GetMetadata("displayName") or prim.GetName()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and re.fullmatch(r".+__j\d+", name):
            splits.append(prim)
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[ident(O.mjOBJ_BODY, "body", name)] = prim
        elif prim.IsA(UsdPhysics.Joint) and ident(O.mjOBJ_EQUALITY, "equality", name) >= 0:
            pass  # an equality's loop closure (a connect's ball joint), which PhysX keeps
        elif prim.IsA(UsdPhysics.FixedJoint):
            fixed[str(UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()[0])] = prim
        elif prim.IsA(UsdPhysics.Joint):
            joints[ident(O.mjOBJ_JOINT, "joint", name)] = prim
        elif prim.HasAPI(UsdPhysics.CollisionAPI):
            geoms[ident(O.mjOBJ_GEOM, "geom", name)] = prim
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):  # ours below, one per kinematic tree
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAppliedSchema("NewtonArticulationRootAPI")
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):  # ours below, from MuJoCo's own rules
            prim.RemoveAPI(UsdPhysics.FilteredPairsAPI)
            prim.RemoveProperty("physics:filteredPairs")
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            _apply(prim, "PhysxMaterialAPI", physxMaterial__frictionCombineMode="max",
                   physxMaterial__restitutionCombineMode="max")  # fmt: skip
    if -1 in bodies or -1 in joints or -1 in geoms:
        raise ValueError("PhysXSim: a USD prim names no MuJoCo object")
    data = mujoco.MjData(m)
    mujoco.mj_kinematics(m, data)
    for g, prim in geoms.items():  # a height field (`to_usd`'s mesh of its grid) collides as triangles, not a hull
        if m.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_HFIELD):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    weld = np.where(m.body_mocapid[m.body_weldid] >= 0, 0, m.body_weldid)  # mocap bodies and theirs: not dynamic
    colliding = {int(b) for b in m.geom_bodyid[list(geoms)]}
    carriers = [b for b in bodies if m.body_mocapid[b] >= 0 and b in {int(m.body_weldid[c]) for c in colliding}]
    for prim in splits:
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
        _apply(prim, "PhysxRigidBodyAPI", physxRigidBody__linearDamping=0.0, physxRigidBody__angularDamping=0.0,
               physxRigidBody__maxAngularVelocity=1.0e7)  # fmt: skip
    for b, prim in bodies.items():  # static: welded to the world or a mocap body (which, colliding, is a link)
        joint = fixed.get(str(prim.GetPath()))
        if joint is not None and weld[b] != b:  # welded: to the world, or into its weld root's link
            joint.SetActive(False)
        if weld[b] != b and b not in carriers:
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            prim.RemoveAPI(UsdPhysics.MassAPI)
            for attr in ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes",
                         "physics:kinematicEnabled"):  # fmt: skip
                prim.RemoveProperty(attr)
            continue
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)  # the converter marks some kinematic
        _apply(prim, "PhysxRigidBodyAPI", physxRigidBody__linearDamping=0.0, physxRigidBody__angularDamping=0.0,
               physxRigidBody__sleepThreshold=0.0, physxRigidBody__stabilizationThreshold=0.0,
               physxRigidBody__maxAngularVelocity=1.0e7, physxRigidBody__maxDepenetrationVelocity=1.0,
               physxRigidBody__enableGyroscopicForces=True, physxRigidBody__solverPositionIterationCount=iterations,
               physxRigidBody__solverVelocityIterationCount=cfg.velocity_iterations)  # fmt: skip
    for prim in geoms.values():
        _apply(prim, "PhysxCollisionAPI", physxCollision__contactOffset=cfg.contact_offset,
               physxCollision__restOffset=0.0)  # fmt: skip
    shift = dict.fromkeys(joints, 0.0)  # each joint's MuJoCo position at PhysX's zero
    for j, prim in joints.items():
        kind = int(m.jnt_type[j])
        if kind not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"PhysXSim: joint {m.joint(j).name}'s type {mujoco.mjtJoint(kind).name} is not supported")
        axis_kind = "angular" if kind == int(mujoco.mjtJoint.mjJNT_HINGE) else "linear"
        drive = UsdPhysics.DriveAPI.Apply(prim, axis_kind)
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
        joint = UsdPhysics.Joint(prim)
        parent = int(m.body_parentid[m.jnt_bodyid[j]])
        first = j == m.body_jntadr[m.jnt_bodyid[j]]  # a body's later joints hang on its split links
        if first and weld[parent] not in (0, parent):  # a welded body is part of its weld root's link: hang it there
            link = int(weld[parent])
            R = data.xmat[link].reshape(3, 3).T
            pos, rot = R @ (data.xpos[parent] - data.xpos[link]), R @ data.xmat[parent].reshape(3, 3)
            q, frame = joint.GetLocalRot0Attr().Get(), np.zeros(9)
            mujoco.mju_quat2Mat(frame, np.array([q.GetReal(), *q.GetImaginary()]))
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (rot @ frame.reshape(3, 3)).ravel())
            joint.GetBody0Rel().SetTargets([bodies[link].GetPath()])
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*(pos + rot @ np.array(joint.GetLocalPos0Attr().Get())).tolist()))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(*quat.tolist()))
        lo, hi = m.jnt_range[j]
        q0 = m.qpos0[m.jnt_qposadr[j]]  # at PhysX's zero
        if m.jnt_limited[j] and not lo <= q0 <= hi:  # PhysX's limits misbehave unless its zero is in range: move it
            shift[j] = c = (lo + hi) / 2 - q0
            axis = np.eye(3)["XYZ".index(prim.GetAttribute("physics:axis").Get())]
            q, frame = joint.GetLocalRot0Attr().Get(), np.zeros(9)
            mujoco.mju_quat2Mat(frame, np.array([q.GetReal(), *q.GetImaginary()]))
            frame = frame.reshape(3, 3)
            if axis_kind == "angular":
                turn, quat = np.zeros(4), np.zeros(4)
                mujoco.mju_axisAngle2Quat(turn, axis, c)
                mujoco.mju_mulQuat(quat, np.array([q.GetReal(), *q.GetImaginary()]), turn)
                joint.GetLocalRot0Attr().Set(Gf.Quatf(*quat.tolist()))
            else:
                joint.GetLocalPos0Attr().Set(
                    Gf.Vec3f(*(np.array(joint.GetLocalPos0Attr().Get()) + frame @ axis * c).tolist())
                )
            unit = DEG if axis_kind == "angular" else 1.0
            prim.GetAttribute("physics:lowerLimit").Set(float((lo - q0 - c) * unit))
            prim.GetAttribute("physics:upperLimit").Set(float((hi - q0 - c) * unit))
    # links: each moving weld group's root, its bodies' colliders on it, as MuJoCo welds them
    links = [b for b in range(1, m.nbody) if weld[b] == b]
    roots = [b for b in links if weld[m.body_parentid[b]] == 0]
    free = [b for b in roots if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == int(mujoco.mjtJoint.mjJNT_FREE)]
    tree = {}
    for b in links:  # each link's tree (parents first)
        tree[b] = b if b in roots else tree[int(weld[m.body_parentid[b]])]
    welds = m.body_weldid  # MuJoCo's, as `_collides` compares them (a mocap body its own, not the world)
    excluded = {(min(welds[a], welds[b]), max(welds[a], welds[b])) for a, b in
                ((int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature)}  # fmt: skip
    pairs = {(min(a, b), max(a, b)) for a, b in zip(m.pair_geom1, m.pair_geom2)}
    gs = sorted(geoms)
    body = lambda g: int(weld[m.geom_bodyid[g]])  # its link, or 0: static
    collide = {(g1, g2): _collides(m, g1, g2, excluded, pairs) for i, g1 in enumerate(gs) for g2 in gs[i + 1 :]
               if body(g1) != body(g2) and (weld[body(g1)] or weld[body(g2)])}  # fmt: skip
    self_collide = dict.fromkeys([*roots, *carriers], False)
    for (g1, g2), c in collide.items():
        if c and body(g1) in tree and body(g2) in tree and tree[body(g1)] == tree[body(g2)]:
            self_collide[tree[body(g1)]] = True
    mocap = []  # the fixed bases on mocap bodies: (base, mocap body, the base's pose in it)
    for r in [*roots, *carriers]:
        prim, at = bodies[r], r  # the base, where it starts
        if r not in free and r not in carriers:  # PhysX's fixed base: a link where the root's joint hangs
            at = int(m.body_parentid[r])
            joint = UsdPhysics.Joint(joints[int(m.body_jntadr[r])])
            parent = (joint.GetBody0Rel().GetTargets() or [stage.GetPrimAtPath(root).GetPath()])[0]
            prim = UsdGeom.Xform.Define(stage, parent.AppendChild(f"physx_base{r}")).GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.0)
            joint.GetBody0Rel().SetTargets([prim.GetPath()])
        if r not in free:  # fixed to the world where it is (not to a mocap body, which PhysX would then join)
            fix = UsdPhysics.FixedJoint.Define(stage, prim.GetPath().AppendChild("physx_fix"))
            fix.CreateBody1Rel().SetTargets([prim.GetPath()])
            prim = fix.GetPrim()  # the articulation root, a leaf: none nests in a mocap body's
            c = int(m.body_weldid[at])
            if m.body_mocapid[c] >= 0:
                R = data.xmat[c].reshape(3, 3)
                q = np.empty(4)
                mujoco.mju_mulQuat(q, data.xquat[c] * [1, -1, -1, -1], data.xquat[at])
                mocap.append((rel(prim), c, R.T @ (data.xpos[at] - data.xpos[c]), q))
        UsdPhysics.ArticulationRootAPI.Apply(prim)
        _apply(prim, "PhysxArticulationAPI", physxArticulation__enabledSelfCollisions=self_collide[r],
               physxArticulation__solverPositionIterationCount=iterations,
               physxArticulation__solverVelocityIterationCount=cfg.velocity_iterations,
               physxArticulation__sleepThreshold=0.0, physxArticulation__stabilizationThreshold=0.0)  # fmt: skip
    # MuJoCo's filters PhysX lacks: a body and a body (or a static geom) none of whose geoms collide, else geom pairs
    by_pair: Dict[Tuple[int, int], List[Tuple[int, int, bool]]] = {}
    for (g1, g2), c in collide.items():
        b1, b2 = body(g1), body(g2)
        if weld[b1] == 0:  # the dynamic one first
            b1, b2, g1, g2 = b2, b1, g2, g1
        if b2 in tree and tree[b1] == tree[b2] and not self_collide[tree[b1]]:
            continue
        key = (b1, b2 if weld[b2] else -1 - g2)  # a static geom on its own
        by_pair.setdefault(key, []).append((g1, g2, c))
    filters: Dict[Any, List[Any]] = {}
    for (b1, b2), items in by_pair.items():
        if not any(c for _, _, c in items):
            filters.setdefault(bodies[b1], []).append((bodies[b2] if b2 >= 0 else geoms[-1 - b2]).GetPath())
            continue
        for g1, g2, c in items:
            if not c:
                filters.setdefault(geoms[g1], []).append(geoms[g2].GetPath())
    for prim, targets in filters.items():
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(sorted(set(targets)))
    shape_geoms = [[g for g in geoms if body(g) == b] for b in links]  # PhysX's shapes: in USD order
    width = max([len(x) for x in shape_geoms] + [1])
    groups = []  # each link's bodies with their frames in the link's
    for b in links:
        R = data.xmat[b].reshape(3, 3)
        groups.append([(int(c), R.T @ (data.xpos[c] - data.xpos[b]), R.T @ data.xmat[c].reshape(3, 3))
                       for c in range(1, m.nbody) if weld[c] == b])  # fmt: skip
    return {
        "roots": free,
        "root_paths": {rel(bodies[b]): i for i, b in enumerate(free)},
        "dof_joints": sorted(joints),
        "dof_paths": {rel(joints[j]): i for i, j in enumerate(sorted(joints))},
        "dof_shift": [shift[j] for j in sorted(joints)],
        "links": links,
        "groups": groups,
        "link_paths": {rel(bodies[b]): i for i, b in enumerate(links)},
        "mocap": [x[1:] for x in mocap],
        "mocap_paths": {x[0]: i for i, x in enumerate(mocap)},
        "shape_geoms": np.array([x + [-1] * (width - len(x)) for x in shape_geoms], dtype=np.int32).reshape(-1, width),
        "filters": sum(len(t) for t in filters.values()),
    }


__all__ = ["PhysXSim"]
