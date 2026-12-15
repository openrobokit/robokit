"""SuperMimic's task: a humanoid tracks clips at 50 Hz, worlds updated in place: `G1_LAFAN1`, `H1_CLIPS`, `T1_CLIPS`."""

# The G1 scene is mjlab's (Apache-2.0), its robot Unitree's G1 (BSD-3).

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit.assets.datasets import lafan1
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import Layout, SimDriver
from robokit.xform.utils import (
    axis_angle_to_matrix,
    matmul3,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    matvec3,
    quaternion_to_matrix,
    yaw_matrix,
)


SCENE = Path(__file__).with_name("g1_lafan1_scene")
ROBOTS = {  # each robot's tracked bodies (the feet 4th and 7th), the body its CoM draws move, its feet's contact height
    "g1": (("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
           "torso_link", 0.045),
    "h1": (("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            "right_shoulder_roll_link", "right_elbow_link"), "torso_link", 0.081),
    "t1": (("waist_yaw_link", "left_hip_roll_link", "left_knee_pitch_link", "left_ankle_roll_link",
            "right_hip_roll_link", "right_knee_pitch_link", "right_ankle_roll_link", "trunk",
            "left_shoulder_roll_link", "left_elbow_yaw_link", "left_wrist_roll_link", "right_shoulder_roll_link",
            "right_elbow_yaw_link", "right_wrist_roll_link"), "trunk", 0.053),
}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Constants:
    """The task's constants."""

    control_dt: float = 0.02
    decimation: int = 4  # physics steps per control step
    bin_frames: int = 50  # reset bin length
    goal_q_offset: int = 15  # the first future frame's joint positions in the goal
    max_step_reward: float = (4 * 1.0 + 2 * 0.5) * 0.02
    body_std: tuple = (0.3, 0.4, 1.0, 3.14)  # body position, rotation, velocities
    root_std: tuple = (0.3, 0.4)  # root position, rotation
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    noise: tuple = (
        0.01,
        0.5,
        0.2,
        0.05,
        0.0,
        0.05,
    )  # observation noise: q, qd, angular velocity, gravity, action, ref rotation


K = Constants()


def _rot_angle_sq(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """The squared angle (rad^2) of the rotation between rotation matrices `Ra` and `Rb`."""
    return torch.arccos((((Ra * Rb).sum((-1, -2)) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)) ** 2


def _uniform(n: int, half: torch.Tensor) -> torch.Tensor:
    """`n` rows of noise uniform in [-`half`, `half`]."""
    return (2 * torch.rand(n, half.shape[0], device=half.device) - 1) * half


def build_model(robot: str = "g1") -> mujoco.MjModel:
    """The robot (`ROBOTS`) on a floor: the G1 `SCENE`'s; the H1 and T1 their URDFs' shapes, velocity tasks' motors."""
    meta = json.loads((SCENE / "meta.json").read_text())
    if robot == "g1":
        xml = (SCENE / "scene.xml").read_text()
        root = lafan1.g1_dir(sorted(set(re.findall(r'file="meshes/([^"]+)"', xml))))  # the clips and the meshes
        xml = xml.replace('meshdir="assets"', f'meshdir="{root / "robot_description/g1"}"')
        m = mujoco.MjModel.from_xml_string(xml)
        for k, v in meta["exact"].items():
            getattr(m, k)[:] = np.asarray(v, dtype=np.float64).reshape(getattr(m, k).shape)
    else:  # (imported here: a robot's assets download on import)
        from robokit.assets.robots.humanoids import booster_t1, unitree_h1
        from robokit.tasks.locomotion import h1_velocity, t1_velocity

        spec = mujoco.MjSpec.from_file(str({"h1": unitree_h1, "t1": booster_t1}[robot].URDF_PATH))
        spec.modelname = robot
        for geom in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(geom)
        for mesh in list(spec.meshes):
            spec.delete(mesh)
        for side in ("left", "right") if robot == "h1" else ():  # the H1's velocity task's feet, not its thin boxes
            ankle = spec.body(f"{side}_ankle_link")
            for geom in list(ankle.geoms):
                spec.delete(geom)
            for x0, x1, y in ((-0.033, 0.118, -0.026), (0.025, 0.14, 0.026)):
                ankle.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(x0, y, -0.055, x1, y, -0.055), size=(0.016, 0, 0)
                )
        for geom in spec.geoms:
            geom.contype, geom.conaffinity = 0, 1
        spec.worldbody.first_body().add_freejoint(name="root")
        home = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        for joint in spec.joints[1:]:
            name = joint.name.removesuffix("_joint")
            role = name.removeprefix("left_").removeprefix("right_")
            actuator = spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            if robot == "h1":
                value, kp, kv, effort = h1_velocity.MOTORS[role]
                actuator.set_to_position(kp=kp, kv=kv)
                actuator.forcelimited, actuator.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, (-effort, effort)
            else:  # (the wrists, which its velocity task drops: the arms' gain, 7 Nm)
                value, (gain, force) = t1_velocity.HOME.get(name, 0.0), t1_velocity.MOTORS.get(role, (20, 7))[:2]
                joint.actfrcrange, joint.armature, joint.frictionloss = (-force, force), 0.005, 0.1
                joint.damping[0] = 2.0 if gain == 20 else 3.0
                actuator.set_to_position(kp=gain)
                actuator.ctrllimited, actuator.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, joint.range
            home.append(value)
        spec.add_key(name="init_state", qpos=home, ctrl=home[7:])
        floor = spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))
        floor.friction = (1.0, 0.005, 0.0001)
        m = spec.compile()
    opts = "timestep integrator cone solver iterations tolerance ls_iterations ls_tolerance ccd_iterations impratio"
    for k in opts.split():
        setattr(m.opt, k, meta["sim"][k])
    return m


def robot_meta(m: mujoco.MjModel) -> Dict[str, Any]:
    """The robot's kinematic tree, joints, motors and tracked bodies (`ROBOTS`) from its model; `meta.json`'s draws."""
    meta = json.loads((SCENE / "meta.json").read_text())
    tracked, com_body, contact_z = ROBOTS[m.names.split(b"\0", 1)[0].decode()]  # (the model's name)
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert len(hinges) == m.njnt - 1 == m.nu
    kin = [int(m.jnt_bodyid[0])] + [int(m.jnt_bodyid[j]) for j in hinges]  # bodies with a joint, parents first
    assert len(set(kin)) == len(kin)
    assert not np.abs(m.jnt_pos[hinges]).any()
    assert not np.abs(m.qpos0[m.jnt_qposadr[hinges]]).any()
    R, p, parent = np.tile(np.eye(3), (m.nbody, 1, 1)), np.zeros((m.nbody, 3)), [-1]
    local = quaternion_to_matrix(torch.tensor(m.body_quat)).numpy()  # each body in its parent's frame
    for b, up in [(b, m.body_parentid[b]) for b in range(1, m.nbody) if b != kin[0]]:  # at zero joints, parents first
        R[b], p[b] = R[up] @ local[b], p[up] + R[up] @ m.body_pos[b]  # (the root at the origin)
    for b in kin[1:]:
        up = int(m.body_parentid[b])
        while up not in kin:
            up = int(m.body_parentid[up])
        parent.append(kin.index(up))
    off_p = [R[kin[i]].T @ (p[b] - p[kin[i]]) if i >= 0 else np.zeros(3) for b, i in zip(kin, parent)]
    off_R = [R[kin[i]].T @ R[b] if i >= 0 else np.eye(3) for b, i in zip(kin, parent)]
    act = [int(np.flatnonzero(m.actuator_trnid[:, 0] == j)[0]) for j in hinges]
    inf = np.full(len(hinges), np.inf)
    effort = np.minimum(
        np.where(m.jnt_actfrclimited[hinges], m.jnt_actfrcrange[hinges, 1], inf),
        np.where(m.actuator_forcelimited[act], m.actuator_forcerange[act, 1], inf),
    )
    names = [m.joint(j).name.split("/")[-1] for j in hinges]  # (no prefix)
    bodies = [m.body(b).name.split("/")[-1] for b in kin]
    mirror = [names.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for n in names]
    axes = np.einsum(
        "jab,jb->ja", R[m.jnt_bodyid[hinges]], m.jnt_axis[hinges]
    )  # a mirror (y to -y) turns a rotation about a into one about (-a_x, a_y, -a_z)
    sign = np.einsum("ij,ij->i", axes[mirror], axes * [-1.0, 1.0, -1.0])
    assert np.isfinite(effort).all()
    assert np.allclose(np.abs(sign), 1.0, atol=1e-3)
    return {
        **{k: meta[k] for k in ("dr", "sim", "com_range")},
        "joint_names": names,
        "qpos_adr": m.jnt_qposadr[hinges].tolist(),
        "actuator_of_joint": act,
        "q_lo": m.jnt_range[hinges, 0].tolist(),
        "q_hi": m.jnt_range[hinges, 1].tolist(),
        "default_joint_pos": m.key_qpos[0, 7:].tolist(),
        "action_scale": (0.25 * effort / m.actuator_gainprm[act, 0]).tolist(),
        "tracked_bodies": list(tracked),
        "kin_tracked_idx": [bodies.index(b) for b in tracked],
        "feet": [3, 6],
        "contact_z": contact_z,
        "kin_body_names": bodies,
        "kin_parent": parent,
        "kin_joint_idx": list(range(-1, len(hinges))),
        "kin_axes": m.jnt_axis[[0, *hinges]].tolist(),
        "kin_off_p": np.stack(off_p).tolist(),
        "kin_off_R": np.stack(off_R).tolist(),
        "com_body_id": kin[bodies.index(com_body)],
        "robot_geom_ids": np.flatnonzero(m.body_rootid[m.geom_bodyid] == kin[0]).tolist(),
        "mirror": mirror,
        "mirror_sign": np.round(sign).tolist(),
    }


# --- the task: kinematics, clips, MDP ----------------------------------------
class Task:
    """The robot (its states S = (p, R, v, w, q, qd)), the clips at 50 Hz and the MDP.

    Args:
        dev: Where its tensors live.
        motion_dir: The clips' CSVs (30 fps: root position, xyzw quaternion, joints); empty: LAFAN1's 40 G1 clips.
        model: The robot's model (`build_model`), for its description (`robot_meta`) and states' layout; None: the G1.
    """

    K = K  # its constants, for a learner

    def __init__(self, dev: torch.device, motion_dir: str = "", model: Optional[mujoco.MjModel] = None):
        m = build_model() if model is None else model
        meta = self.meta = robot_meta(m)
        f32: Dict[str, Any] = {"dtype": torch.float32, "device": dev}
        self.parent, self.joint_idx, self.tracked = meta["kin_parent"], meta["kin_joint_idx"], meta["kin_tracked_idx"]
        assert self.parent[0] < 0
        assert all(0 <= b < i for i, b in enumerate(self.parent) if i)
        self.axes = [tuple(float(x) for x in a) for a in meta["kin_axes"]]  # (python floats under torch.compile)
        self.axes_t, self.off_p, self.off_R = (
            torch.tensor(meta[k], **f32) for k in ("kin_axes", "kin_off_p", "kin_off_R")
        )
        self.q_lo, self.q_hi, self.default_q = (
            torch.tensor(meta[k], **f32) for k in ("q_lo", "q_hi", "default_joint_pos")
        )
        self.J = J = len(meta["joint_names"])
        self.layout = Layout.build(m, base=True)  # the root's free joint, then the joints
        assert self.layout.dim == 13 + 2 * J
        mid, half = (self.q_lo + self.q_hi) / 2, (self.q_hi - self.q_lo) / 2 * K.soft_limit_factor
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.feet, self.contact_z = meta["feet"], meta["contact_z"]
        self.obs_noise = torch.cat([torch.full((n,), s, device=dev) for n, s in zip((J, J, 3, 3, J, 6), K.noise)])
        self.critic_extra = J + len(self.tracked) * 3 + 3 + 6 + 1 + J + 3
        cols, lens = [[] for _ in range(6)], []  # the clips: 30 fps to 50 Hz (linear, slerp), central differences
        for f in sorted((Path(motion_dir) if motion_dir else lafan1.g1_dir() / "g1").glob("*.csv")):
            raw = torch.tensor(np.loadtxt(f, delimiter=",").astype(np.float32), device=dev)
            assert raw.shape[1] == 7 + J, f"{f}: {raw.shape[1]} columns, not 7 + {J}"
            p, quat, j = raw[:, :3], torch.cat((raw[:, 6:7], raw[:, 3:6]), -1), raw[:, 7:]
            n = int(np.floor((raw.shape[0] - 1) / 30.0 / K.control_dt)) + 1
            t = torch.arange(n, device=dev, dtype=torch.float32) * K.control_dt * 30.0
            i0 = torch.floor(t).long().clamp_max(raw.shape[0] - 2)
            a, q0, q1 = (t - i0.float()).clamp(0, 1)[:, None], quat[i0], quat[i0 + 1]
            dot = (q0 * q1).sum(-1, keepdim=True)
            q1, th = torch.where(dot < 0, -q1, q1), torch.arccos(dot.abs().clamp_max(1.0))
            s = torch.sin(th)
            w0 = torch.where(s < 1e-6, 1 - a, torch.sin((1 - a) * th) / (s + 1e-12))
            R = quaternion_to_matrix(w0 * q0 + torch.where(s < 1e-6, a, torch.sin(a * th) / (s + 1e-12)) * q1)
            hi, lo = (torch.arange(n, device=dev) + 1).clamp_max(n - 1), (torch.arange(n, device=dev) - 1).clamp_min(0)
            dt = ((hi - lo).float() * K.control_dt)[:, None]
            p, j = p[i0] * (1 - a) + p[i0 + 1] * a, j[i0] * (1 - a) + j[i0 + 1] * a
            w = matrix_to_axis_angle(matmul3(R[hi], R[lo].mT)) / dt
            for col, x in zip(cols, (p, R, (p[hi] - p[lo]) / dt, w, j, (j[hi] - j[lo]) / dt)):
                col.append(x)
            lens.append(n)
        assert lens, f"no clips in {motion_dir}"
        self.root_p, self.root_R, self.root_v, self.root_w, self.q, self.qd = (torch.cat(x) for x in cols)
        self.body_p, self.body_R, self.body_v, self.body_w = self.fk(*(torch.cat(x) for x in cols))
        self.root_v_local, self.root_w_local = (
            matvec3(self.root_R.mT, self.root_v),
            matvec3(self.root_R.mT, self.root_w),
        )
        cs, nb = np.concatenate(([0], np.cumsum(lens[:-1]))), [math.ceil(n / K.bin_frames) for n in lens]
        clip_id = np.concatenate([np.full(n, i) for i, n in enumerate(lens)])
        bin_clip = [c for c in range(len(lens)) for _ in range(nb[c])]
        bin_start = [int(cs[c]) + b * K.bin_frames for c in range(len(lens)) for b in range(nb[c])]
        frame_bin = np.zeros(len(clip_id), np.int64)
        for b, (c, s) in enumerate(zip(bin_clip, bin_start)):
            frame_bin[s : min(s + K.bin_frames, int(cs[c] + lens[c]))] = b
        z, vh = self.body_p[:, self.feet, 2], torch.linalg.vector_norm(self.body_v[:, self.feet, :2], dim=-1)
        ci = torch.tensor(clip_id, device=dev)
        floor = torch.stack([torch.quantile(z[ci == c], 0.05, dim=0) for c in range(len(lens))])[ci]
        self.ref_contact = ((z < floor + 0.015) & (vh < 0.5)).float()
        self.clip_id = ci
        self.clip_start, self.clip_end, self.bin_clip, self.bin_start, self.frame_bin = (
            torch.tensor(np.asarray(x), dtype=torch.long, device=dev)
            for x in (cs, cs + np.asarray(lens) - 1, bin_clip, bin_start, frame_bin)
        )
        self.num_frames, self.num_bins = len(clip_id), len(bin_start)

    def fk(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        *,
        every: bool = False,
    ) -> tuple:
        """Tracked-body (`every`: every body's) world positions (..., n, 3), rotations (..., n, 3, 3), velocities."""
        P, Rs, V, W = [p], [R], [v], [w]
        for i in range(1, len(self.parent)):
            par, j, (x, y, z) = self.parent[i], self.joint_idx[i], self.axes[i]
            pi, R_off = P[par] + matvec3(Rs[par], self.off_p[i]), matmul3(Rs[par], self.off_R[i])
            angle = q[..., j]  # (one select of q: two make a far slower backward)
            c, s = torch.cos(angle), torch.sin(angle)
            C = 1 - c
            Ra = torch.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C,
                              y * z * C - x * s, z * x * C - y * s, z * y * C + x * s, c + z * z * C), -1)  # fmt: skip
            Ra = Ra.unflatten(-1, (3, 3))
            Rs.append(matmul3(R_off, Ra)), W.append(W[par] + matvec3(R_off, self.axes_t[i]) * qd[..., j : j + 1])
            V.append(V[par] + torch.linalg.cross(W[par], pi - P[par], dim=-1)), P.append(pi)
        bodies = range(len(P)) if every else self.tracked
        return tuple(torch.stack([X[i] for i in bodies], -3 if X is Rs else -2) for X in (P, Rs, V, W))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """K future frames relative to the current reference frame, held at the clip's last frame (..., K*(15+2J))."""
        end = self.clip_end[self.clip_id[f]][..., None]
        fut = torch.minimum(f[..., None] + torch.arange(1, K + 1, device=f.device), end)
        Ht = yaw_matrix(self.root_R[f]).mT[..., None, :, :]
        dp, rot = (
            matvec3(Ht, self.root_p[fut] - self.root_p[f][..., None, :]),
            matmul3(Ht, self.root_R[fut])[..., :, :2].flatten(-2),
        )
        g = torch.cat((dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1)
        return g.reshape((*f.shape, -1))

    def obs(self, S: tuple, a_prev: torch.Tensor, xi: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        _p, R, _v, w, q, qd = S
        rel = matmul3(R.mT, self.root_R[f])[..., :, :2].flatten(-2)
        q_rel = q - self.default_q - xi[..., 1 : 1 + self.J]
        return torch.cat((q_rel, qd, matvec3(R.mT, w), -R[..., 2, :], a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def anchored_ref(self, p: torch.Tensor, R: torch.Tensor, f: torch.Tensor) -> tuple:
        rp, rR = self.root_p[f], self.root_R[f]
        dR, anchor = yaw_matrix(matmul3(R, rR.mT)), torch.cat((p[..., :2], rp[..., 2:3]), -1)
        return rp, rR, dR, anchor[..., None, :] + matvec3(dR[..., None, :, :], self.body_p[f] - rp[..., None, :])

    def reward(
        self,
        S: tuple,
        f: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        w_contact: float = 0.0,
        fk: Optional[tuple] = None,
    ) -> tuple:
        """Per-step reward (times dt) and the anchored reference (rp, rR, ref_bp) for the critic features."""
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = fk if fk is not None else self.fk(p, R, v, w, q, qd)
        rp, rR, dR, ref_bp = self.anchored_ref(p, R, f)
        e = (((ref_bp - bp) ** 2).sum(-1).mean(-1), _rot_angle_sq(matmul3(dR[..., None, :, :], self.body_R[f]), bR).mean(-1),
             ((self.body_v[f] - bv) ** 2).sum(-1).mean(-1), ((self.body_w[f] - bw) ** 2).sum(-1).mean(-1),
             ((rp - p) ** 2).sum(-1), _rot_angle_sq(rR, R))  # fmt: skip
        r = sum(wt * torch.exp(-x / s**2) for x, s, wt in zip(e, K.body_std + K.root_std, (1, 1, 1, 1, 0.5, 0.5)))
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r + K.w_action_rate * ((a - a_prev) ** 2).sum(-1) + K.w_joint_limit * r_lim) * K.control_dt
        if w_contact > 0:
            c_ref, feet = self.ref_contact[f], self.feet  # (feet as slices, not a list index: a far lighter backward)
            c_sim = torch.sigmoid((self.contact_z - torch.stack([bp[..., i, 2] for i in feet], -1)) / 0.005)
            slip = torch.stack([bv[..., i, 0] ** 2 + bv[..., i, 1] ** 2 for i in feet], -1)
            r = r + w_contact * ((1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)).mean(-1) * K.control_dt
        return r, (rp, rR, ref_bp)

    def termination(self, S: tuple, f: torch.Tensor, soft: bool = False) -> torch.Tensor:
        e_z, e_tilt = (self.root_p[f][..., 2] - S[0][..., 2]).abs(), (self.root_R[f][..., 2, 2] - S[1][..., 2, 2]).abs()
        if soft:
            e_z, e_tilt = torch.sigmoid((e_z - K.term_height) / 0.02), torch.sigmoid((e_tilt - K.term_tilt) / 0.04)
            return 1 - (1 - e_z) * (1 - e_tilt)
        return (e_z > K.term_height) | (e_tilt > K.term_tilt)

    def critic_features(
        self, S: tuple, f: torch.Tensor, xi_n: torch.Tensor, bp: Optional[torch.Tensor] = None, anch: tuple = ()
    ) -> torch.Tensor:
        """Invariant state, q_ref - q, body and root errors in the heading frame, ref rotation (6D), sim context."""
        p, R, v, w, q, qd = S
        Ht = yaw_matrix(R).mT
        if bp is None:
            bp, (rp, rR, _, ref_bp) = self.fk(p, R, v, w, q, qd)[0], self.anchored_ref(p, R, f)
        else:
            rp, rR, ref_bp = anch
        e_body = matvec3(Ht[..., None, :, :], ref_bp - bp).reshape((*bp.shape[:-2], -1))
        rel = matmul3(R.mT, rR)[..., :, :2].flatten(-2)
        return torch.cat((self.layout.features(S), self.q[f] - q, e_body, matvec3(Ht, rp - p), rel, xi_n), -1)


# --- the task as an EnvConfig ------------------------------------------------
def build_scene(njmax: int = 256, robot: str = "g1") -> Scene:
    """The robot (`build_model`) in `num_envs` worlds on `physics`, `njmax` constraint rows each."""
    nconmax = json.loads((SCENE / "meta.json").read_text())["sim"]["nconmax"]
    return Scene(build_model(robot), substeps=K.decimation, njmax=njmax, nconmax=nconmax)


class Clips(Component):
    """The task (`Task`); each world's reference frame, episode returns and sim context xi; the reset bins; in place.

    Args:
        gamma: The discount of the episode returns that weight the reset bins.
        fail_reset: The share of resets drawn near recent failures.
        eval_mode: Nominal friction and CoM, no reset noise, no timeout; the probes' and evaluation's worlds.
        seed: The friction and CoM draws' seed.
        motion_dir: The clips' CSVs (30 fps); empty: LAFAN1's 40 G1 clips.
        task: The robot, the clips and the MDP, which a run's envs share; None: built from `motion_dir` on `env.device`.
    """

    def __init__(
        self,
        env: Env,
        gamma: float = 0.99,
        fail_reset: float = 0.3,
        eval_mode: bool = False,
        seed: int = 0,
        motion_dir: str = "",
        task: Optional[Task] = None,
    ):
        task = Task(torch.device(env.device), motion_dir, env.sim.mjm) if task is None else task
        N = env.num_envs
        meta, dev, J, dr = task.meta, task.q.device, task.J, task.meta["dr"]
        self.task, self.N, self.J, self.eval_mode = task, N, J, eval_mode
        self.gamma, self.fail_reset = gamma, fail_reset
        assert meta["qpos_adr"] == list(range(7, 7 + J))
        assert meta["actuator_of_joint"] == list(range(J))
        f32: Dict[str, Any] = {"dtype": torch.float32, "device": dev}
        self.alpha = torch.tensor(meta["action_scale"], **f32)
        self.reset_pos, self.reset_rot = torch.tensor(dr["reset_pos"], **f32), torch.tensor(dr["reset_rot"], **f32)
        self.reset_lin_vel = torch.tensor(dr["reset_lin_vel"], **f32)
        self.reset_ang_vel = torch.tensor(dr["reset_ang_vel"], **f32)
        self.reset_joint_pos, self.reset_joint_vel = dr["reset_joint_pos"], dr["reset_joint_vel"]
        lo, hi = dr["friction_range"]
        self.offset_half = max(dr["joint_offset"].get(".*", 0.01), 1e-6)  # sim context: friction, joint offsets, CoM
        self.xi_center = torch.tensor([(lo + hi) / 2] + [0.0] * (J + 3), **f32)
        self.xi_scale = torch.tensor([(hi - lo) / 2] + [self.offset_half] * J + [0.05] * 3, **f32)
        sim = env.sim
        g, cr = torch.Generator(device=dev).manual_seed(seed), torch.tensor(meta["com_range"], **f32)
        fric = lo + (hi - lo) * torch.rand(N, 1, device=dev, generator=g)
        com = cr[:, 0] + (cr[:, 1] - cr[:, 0]) * torch.rand(N, 3, device=dev, generator=g)
        fric, com = (torch.ones_like(fric), torch.zeros_like(com)) if eval_mode else (fric, com)
        wp.to_torch(sim.model.geom_friction)[:, torch.tensor(meta["robot_geom_ids"], device=dev), 0] = fric
        wp.to_torch(sim.model.body_ipos)[:, meta["com_body_id"]] += com  # (without set_const)
        d, nb = sim.data.torch, task.num_bins
        self.qpos, self.qvel, self.ctrl, self.time = d.qpos, d.qvel, d.ctrl, d.time
        self.qacc_warmstart, self.steps = d.qacc_warmstart, env.steps
        self.xi, self.qpos0 = torch.cat((fric, torch.zeros(N, J, **f32), com), -1), self.qpos.clone()
        self.f, self.f_step, self.start_bin = (torch.zeros(N, dtype=torch.long, device=dev) for _ in range(3))
        self.r = torch.zeros(N, **f32)  # the last step's, as `term` and `done`
        self.term, self.done = (torch.zeros(N, dtype=torch.bool, device=dev) for _ in range(2))
        self.ep_disc_ret, self.ep_ret = torch.zeros(N, **f32), torch.zeros(N, **f32)
        self.bin_G, self.bin_fail, self.bin_w_avg, self.focus_q = (torch.zeros(nb, **f32) for _ in range(4))
        self.focus_share = torch.zeros((), **f32)
        self.done_eval, self.failed_eval = (torch.zeros(N, dtype=torch.bool, device=dev) for _ in range(2))
        self.gate: Optional[torch.Tensor] = None  # any reset on any GPU; None: any reset here
        self.frames: Optional[torch.Tensor] = None  # the reset's frames; None: sampled from the bins
        prev = torch.arange(nb, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (task.bin_clip[prev.clamp_min(0)] == task.bin_clip), prev, prev + 1)

    def xi_norm(self, xi: torch.Tensor) -> torch.Tensor:
        """The sim context, normalized."""
        return (xi - self.xi_center) / self.xi_scale

    def state(self) -> tuple:
        """The worlds' states S = (p, R, v, w, q, qd)."""
        return self.task.layout.state(self.qpos, self.qvel)

    def pd_targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The joints' PD targets: the default pose, the world's joint offsets, plus the scaled action."""
        return self.task.default_q + self.xi[:, 1 : 1 + self.J] + self.alpha * action

    @torch.compile(dynamic=False)
    def proprio(self, env: Env) -> torch.Tensor:
        """The policy's observation without noise (`Task.obs`), the last action its `a_prev`."""
        return self.task.obs(self.state(), env.action, self.xi, self.f)

    def goal(self, env: Env, frames: int = 10) -> torch.Tensor:
        """The next `frames` reference frames (`Task.goal`)."""
        return self.task.goal(self.f, frames)

    def critic(self, env: Env, frames: int = 10) -> torch.Tensor:
        """The critic's features (`Task.critic_features`) and the goal."""
        return torch.cat(
            (self.task.critic_features(self.state(), self.f, self.xi_norm(self.xi)), self.goal(env, frames)), -1
        )

    def reward(self, env: Env) -> torch.Tensor:
        """The step's reward `r` (`Task.reward`, already times dt)."""
        return self.r

    def fell(self, env: Env) -> torch.Tensor:
        """The step's terminations `term` (`Task.termination`)."""
        return self.term

    def ended(self, env: Env) -> torch.Tensor:
        """The step's episode ends `done`: a fall, the clip's end or the timeout."""
        return self.done

    def init_state(self):
        """The bins' statistics and the joint offsets back to their start; then reset every world (`Env.reset`)."""
        for x in (self.qvel, self.ctrl, self.qacc_warmstart, self.time, self.f, self.ep_disc_ret, self.ep_ret):
            x.zero_()
        for x in (self.bin_G, self.bin_fail, self.focus_share, self.done_eval, self.failed_eval):
            x.zero_()
        self.qpos.copy_(self.qpos0)
        self.xi[:, 1 : 1 + self.J] = 0
        self.bin_w_avg.fill_(1.0 / self.task.num_bins), self.focus_q.fill_(1.0 / self.task.num_bins)

    @torch.compile(dynamic=False)
    def restart(self, env: Env, mask: torch.Tensor):
        """Reset the masked worlds onto reference frames: `frames`, or sampled from the bins."""
        t, N, J, dev, frames = self.task, self.N, self.J, self.f.device, self.frames
        if frames is None:  # the reset bins: low return, the probes' focus, near recent failures
            nb, gate = t.num_bins, mask.any() if self.gate is None else self.gate
            soft = torch.softmax(-25.0 * self.bin_G / (K.max_step_reward / (1 - self.gamma)), 0)
            w_avg = torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg)
            probs = 0.5 / nb + 0.4 * soft + 0.1 * w_avg / w_avg.sum()
            fail = torch.zeros(nb, device=dev).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp_min(1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
            probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
            cdf = torch.cumsum(probs.clamp_min(1e-30), 0)
            bins = torch.searchsorted(cdf, torch.rand(N, device=dev) * cdf[-1], right=True).clamp_max(nb - 1)
            end = torch.minimum(t.bin_start[bins] + K.bin_frames, t.clip_end[t.bin_clip[bins]])
            frames = t.bin_start[bins] + (torch.rand(N, device=dev) * (end - t.bin_start[bins])).long()
        else:
            bins, w_avg = t.frame_bin[frames], self.bin_w_avg
        p, R, v, w, q, qd = (x[frames] for x in (t.root_p, t.root_R, t.root_v, t.root_w, t.q, t.qd))
        if not self.eval_mode:
            p, R = p + _uniform(N, self.reset_pos), matmul3(axis_angle_to_matrix(_uniform(N, self.reset_rot)), R)
            v, w = v + _uniform(N, self.reset_lin_vel), w + _uniform(N, self.reset_ang_vel)
            q = q + (2 * torch.rand(N, J, device=dev) - 1) * self.reset_joint_pos
            if self.reset_joint_vel > 0:
                qd = qd + (2 * torch.rand(N, J, device=dev) - 1) * self.reset_joint_vel
        q, m1 = torch.minimum(torch.maximum(q, t.q_lo), t.q_hi), mask[:, None]
        self.qpos.copy_(torch.where(m1, torch.cat((p, matrix_to_quaternion(R), q), -1), self.qpos))
        self.qvel.copy_(torch.where(m1, torch.cat((v, matvec3(R.mT, w), qd), -1), self.qvel))
        self.ctrl.copy_(torch.where(m1, q, self.ctrl)), self.time.copy_(torch.where(mask, 0.0, self.time))
        self.qacc_warmstart.copy_(torch.where(m1, 0.0, self.qacc_warmstart))
        if not self.eval_mode:
            new = (2 * torch.rand(N, J, device=dev) - 1) * self.offset_half
            self.xi[:, 1 : 1 + J] = torch.where(m1, new, self.xi[:, 1 : 1 + J])
        self.bin_w_avg.copy_(w_avg), self.f.copy_(torch.where(mask, frames, self.f))
        self.start_bin.copy_(torch.where(mask, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(mask, 0), self.ep_ret.masked_fill_(mask, 0)

    @torch.compile(dynamic=False)
    def step(self, env: Env):
        """Score the step at the next frame (`r`, `term`, `done`), then advance the frame."""
        t, S1, f = self.task, self.state(), self.f
        r, term = t.reward(S1, f + 1, env.action, env.last_action)[0], t.termination(S1, f + 1)
        timeout = (self.steps >= 500) & (not self.eval_mode)
        done = term | (f + 1 >= t.clip_end[t.clip_id[f]]) | timeout
        self.r.copy_(r), self.term.copy_(term), self.done.copy_(done), self.f_step.copy_(f)
        self.ep_disc_ret.add_(self.gamma ** (self.steps - 1).float() * r), self.ep_ret.add_(r)
        self.f.add_(1)
        if self.eval_mode:
            self.failed_eval.logical_or_(term & ~self.done_eval), self.done_eval.logical_or_(done)

    def bin_sums(self) -> torch.Tensor:
        """Per-bin sums and counts of the ended episodes' returns (start bin), failures (frame bin), and the count."""
        dw, T, discount, term = self.done.float(), self.steps.float(), self.gamma, self.term
        G = self.ep_disc_ret + torch.where(term, 0.0, discount**T * (self.ep_ret / T) / (1 - discount))
        fb = self.task.frame_bin[self.f_step.clamp_max(self.task.num_frames - 1)]
        zero, sb = torch.zeros_like(self.bin_G), self.start_bin
        sums = [zero.index_add(0, i, x) for i, x in ((sb, G * dw), (sb, dw), (fb, term.float() * dw), (fb, dw))]
        return torch.cat((*sums, dw.sum()[None]))

    def tally(self, red: torch.Tensor) -> torch.Tensor:
        """The reset bins' statistics of the ended episodes (`red`: every GPU's `bin_sums`); the resets' gate."""
        sG, cG, sF, cF, n = (*red[:-1].view(4, -1), red[-1])
        dw, T = self.done.float(), self.steps.float()
        self.bin_G.copy_(torch.where(cG > 0, 0.8 * self.bin_G + 0.2 * sG / cG.clamp_min(1), self.bin_G))
        bf = torch.where(n > 0, self.bin_fail * 0.999, self.bin_fail)
        self.bin_fail.copy_(torch.where(cF > 0, 0.9 * bf + 0.1 * sF / cF.clamp_min(1), bf))
        ret = (self.ep_ret / (T * K.max_step_reward) * dw).sum()
        if self.gate is not None:
            self.gate.copy_(n > 0)
        return torch.stack((dw.sum(), (T * dw).sum(), ret, self.term.float().sum()))  # n_done, len, return, term


G1_LAFAN1 = EnvConfig(
    num_envs=4096,
    dt=K.control_dt,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(Clips.pd_targets, device="robot"),
    observations={
        "policy": [Observation(Clips.proprio), Observation(Clips.goal)],
        "critic": [Observation(Clips.critic)],
    },
    components={"clips": Clips},
    rewards={"tracking": Reward(Clips.reward, weight=1 / K.control_dt)},  # Task.reward, already times dt
    terminations={
        "fell": Termination(Clips.fell),
        "clip_end": Termination(Clips.ended, time_out=True),  # (term too, which `fell` claims first)
    },
    resets={"clips": Reset(Clips.restart)},
)
"""The G1 tracking the 40 LAFAN1 clips as `helpers.rl.supermimic` sees it: reset bins, sim context, 10 s episodes."""
H1_CLIPS = dataclasses.replace(G1_LAFAN1, scene=Build(build_scene, robot="h1"))
"""`G1_LAFAN1` on the H1, tracking the clips of SuperMimic's `motion_dir` (19 joints)."""
T1_CLIPS = dataclasses.replace(G1_LAFAN1, scene=Build(build_scene, robot="t1"))
"""`G1_LAFAN1` on the T1, tracking the clips of SuperMimic's `motion_dir` (29 joints)."""


__all__ = [
    "G1_LAFAN1",
    "H1_CLIPS",
    "ROBOTS",
    "T1_CLIPS",
    "Clips",
    "Constants",
    "K",
    "Task",
    "build_model",
    "build_scene",
    "robot_meta",
]
